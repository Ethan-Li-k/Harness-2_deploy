"""OpenAI-compatible recording proxy. Run beside vLLM, behind the existing SSH tunnel."""

import argparse
import asyncio
import logging
from pathlib import Path
from uuid import uuid4

from aiohttp import ClientError, ClientSession, ClientTimeout, web

from pear.deploy.recording import ATTEMPT_HEADER, SESSION_HEADER, TASK_HEADER, checked_id, read_json
from pear.deploy.server.archive import ArchiveInputError, DiskWriter, RequestArchive, save_execution
from pear.utils.file_lock import FileLock

logger = logging.getLogger(__name__)


class RecordingProxy:
    def __init__(self, upstream: str, root: Path):
        self.upstream = upstream.rstrip("/")
        self.root = Path(root)
        self.writer = DiskWriter()
        self.client = None
        self.owner = None

    def app(self):
        app = web.Application(client_max_size=128 * 1024**2)
        app.cleanup_ctx.append(self.lifecycle)
        app.router.add_get("/health", self.health)
        app.router.add_get("/v1/pear/health", self.health)
        app.router.add_get("/v1/models", self.models)
        app.router.add_post("/v1/chat/completions", self.chat)
        app.router.add_post("/v1/pear/tasks/{task}/attempts/{attempt}/execution", self.execution)
        return app

    async def lifecycle(self, app):
        self.root.mkdir(parents=True, exist_ok=True)
        self.owner = FileLock(self.root / "archive.lock")
        self.writer.start()
        self.client = ClientSession(
            timeout=ClientTimeout(total=None, sock_connect=10, sock_read=1800), auto_decompress=False
        )
        try:
            yield
        finally:
            await self.client.close()
            await self.writer.close()
            self.owner.close()

    async def health(self, request):
        return web.json_response(
            {"recording": self.writer.error is None, "execution_upload": True, "protocol": 1},
            status=200 if self.writer.error is None else 503,
        )

    @staticmethod
    def upstream_headers(request):
        # Credentials are forwarded, never archived. Require SSH to reach this loopback service.
        headers = {"Content-Type": "application/json", "Accept-Encoding": "identity"}
        if "Authorization" in request.headers:
            headers["Authorization"] = request.headers["Authorization"]
        return headers

    async def models(self, request):
        if self.writer.error is not None:
            raise web.HTTPServiceUnavailable(text="Cloud archive is unavailable; check server logs")
        try:
            async with self.client.get(self.upstream + "/v1/models", headers=self.upstream_headers(request)) as reply:
                return web.Response(
                    body=await reply.read(),
                    status=reply.status,
                    headers={"Content-Type": reply.headers.get("Content-Type", "application/json")},
                )
        except (ClientError, TimeoutError) as error:
            raise web.HTTPServiceUnavailable(text="vLLM is not ready") from error

    async def chat(self, request):
        try:
            payload = await request.json(loads=read_json)
            if not isinstance(payload, dict) or not isinstance(payload.get("messages"), list):
                raise ValueError("Expected chat messages")
            task = request.headers.get(TASK_HEADER)
            attempt = request.headers.get(ATTEMPT_HEADER)
            if (task is None) != (attempt is None):
                raise ValueError("Both task and attempt headers are required")
            task = checked_id(task or "untracked-" + uuid4().hex)
            attempt = checked_id(attempt or uuid4().hex)
            session = checked_id(request.headers.get(SESSION_HEADER, "unknown"))
        except (ValueError, TypeError) as error:
            raise web.HTTPBadRequest(text=str(error)) from error
        archive = RequestArchive(self.root, task, attempt, uuid4().hex, session)
        # Disk work is on the writer thread. Persist inputs before allowing a request to reach the model.
        try:
            await self.writer.submit(archive.begin, payload, wait=True)
        except ArchiveInputError as error:
            raise web.HTTPBadRequest(text=str(error)) from error
        except Exception as error:
            raise web.HTTPServiceUnavailable(text="Could not archive inference input") from error

        response = None
        state, failure = "interrupted", None
        try:
            async with self.client.post(
                self.upstream + "/v1/chat/completions", json=payload, headers=self.upstream_headers(request)
            ) as upstream:
                content_type = upstream.headers.get("Content-Type", "application/json")
                await self.writer.submit(archive.response, upstream.status, content_type)
                response = web.StreamResponse(
                    status=upstream.status,
                    headers={"Content-Type": content_type, "X-Pear-Request-ID": archive.identity["request_id"]},
                )
                await response.prepare(request)
                async for chunk in upstream.content.iter_chunked(65536):
                    await self.writer.submit(archive.chunk, chunk)
                    await response.write(chunk)
                state = "finished" if upstream.status == 200 else "upstream_error"
        except asyncio.CancelledError:
            state, failure = "client_disconnected", "Client connection cancelled"
            raise
        except (ConnectionResetError, ClientError, TimeoutError, RuntimeError) as error:
            state, failure = "interrupted", str(error)
            if response is None:
                raise web.HTTPBadGateway(text="Upstream inference failed") from error
            # Do not turn a truncated stream into a successful JSON response.
            raise
        finally:
            try:
                await asyncio.shield(self.writer.submit(archive.finish, state, failure, wait=True))
            except asyncio.CancelledError:
                pass  # the shielded job stays queued and shutdown drains it
            except Exception:
                logger.exception("Inference archive finalization failed: %s", archive.identity)
                if response is not None:
                    response.force_close()
        await response.write_eof()
        return response

    async def execution(self, request):
        try:
            task, attempt = checked_id(request.match_info["task"]), checked_id(request.match_info["attempt"])
            if request.content_length is not None and request.content_length > 4 * 1024**2:
                raise ValueError("Execution record is too large")
            envelope = await request.clone(client_max_size=4 * 1024**2).json(loads=read_json)
            if (
                not isinstance(envelope, dict)
                or not isinstance(envelope.get("result"), dict)
                or type(envelope.get("revision_ns")) is not int
                or envelope["revision_ns"] <= 0
                or envelope.get("task_id") != task
                or envelope.get("attempt_id") != attempt
            ):
                raise ValueError("Invalid execution envelope")
        except (ValueError, TypeError) as error:
            raise web.HTTPBadRequest(text=str(error)) from error
        try:
            result = await self.writer.submit(save_execution, self.root, task, attempt, envelope, wait=True)
        except Exception as error:
            raise web.HTTPServiceUnavailable(text="Execution record was not acknowledged") from error
        return web.json_response(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", default="http://127.0.0.1:8001")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--record-dir", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    web.run_app(
        RecordingProxy(args.upstream, args.record_dir).app(), host=args.host, port=args.port, handler_cancellation=True
    )


if __name__ == "__main__":
    main()
