"""Ordered disk recording, off the HTTP event loop. No model or GPU dependencies."""

import asyncio
import base64
import codecs
import copy
import hashlib
import json
import logging
import time
from pathlib import Path

from pear.agent_loop.protocol import JsonBlockProtocol
from pear.deploy.recording import canonical, digest, read_json
from pear.utils.file_utils import write_text_atomically

logger = logging.getLogger(__name__)


def save_json(path: Path, value):
    write_text_atomically(path, canonical(value).decode() + "\n")


class ArchiveInputError(ValueError):
    """An invalid request, rather than a failure of the archive storage."""


class DiskWriter:
    """One bounded queue serializes writes; a disk failure is visible and rejects new recordings."""

    def __init__(self, capacity=128):
        self.queue = asyncio.Queue(maxsize=capacity)
        self.error = None
        self.worker = None

    def start(self):
        self.worker = asyncio.create_task(self.run())

    async def submit(self, operation, *args, wait=False):
        if self.error is not None:
            raise RuntimeError("Cloud archive is unavailable") from self.error
        future = asyncio.get_running_loop().create_future() if wait else None
        await self.queue.put((operation, args, future))
        if future is not None:
            return await asyncio.shield(future)

    async def run(self):
        while True:
            job = await self.queue.get()
            try:
                if job is None:
                    return
                operation, args, future = job
                try:
                    if self.error is not None:
                        raise RuntimeError("Cloud archive is unavailable") from self.error
                    result = await asyncio.to_thread(operation, *args)
                    if future is not None and not future.done():
                        future.set_result(result)
                except Exception as error:
                    if not isinstance(error, ArchiveInputError):
                        self.error = error
                        logger.exception("Cloud recording failed")
                    if future is not None and not future.done():
                        future.set_exception(error)
            finally:
                self.queue.task_done()

    async def close(self):
        await self.queue.put(None)
        await self.worker


class RequestArchive:
    def __init__(self, root, task_id, attempt_id, request_id, session_id):
        self.task = Path(root) / "tasks" / task_id
        self.directory = self.task / "attempts" / attempt_id / "requests" / request_id
        self.identity = dict(task_id=task_id, attempt_id=attempt_id, request_id=request_id, session_id=session_id)
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.buffer = ""
        self.choices = {}
        self.usage = None
        self.done = False
        self.parse_errors = 0
        self.is_stream = True
        self.http_status = None

    def begin(self, payload):
        self.directory.mkdir(parents=True, exist_ok=False)
        images = self.task / "images"
        images.mkdir(exist_ok=True)
        index_path = self.task / "image_index.json"
        index = json.loads(index_path.read_text()) if index_path.exists() else {}
        recorded = copy.deepcopy(payload)
        for message in recorded.get("messages", []):
            if not isinstance(message, dict):
                raise ArchiveInputError("Each message must be an object")
            if not isinstance(message.get("content"), list):
                continue
            for part in message["content"]:
                if not isinstance(part, dict):
                    raise ArchiveInputError("Each message content part must be an object")
                if part.get("type") != "image_url":
                    continue
                image_url = part.get("image_url") or {}
                url = image_url.get("url", "") if isinstance(image_url, dict) else image_url
                image_id = part.get("uuid")
                if not isinstance(url, str):
                    raise ArchiveInputError("Image URL must be a string")
                if url.startswith("data:image/") and ";base64," in url:
                    header, encoded = url.split(",", 1)
                    try:
                        data = base64.b64decode(encoded, validate=True)
                    except ValueError as error:
                        raise ArchiveInputError("Invalid base64 image") from error
                    extension = {
                        "data:image/jpeg;base64": "jpg",
                        "data:image/png;base64": "png",
                        "data:image/webp;base64": "webp",
                    }.get(header, "bin")
                    filename = hashlib.sha256(data).hexdigest() + "." + extension
                    image_path = images / filename
                    if not image_path.exists():
                        image_path.write_bytes(data)
                    reference = "images/" + filename  # relative to the task directory
                    if image_id is not None:
                        previous = index.get(str(image_id))
                        if previous is not None and previous != reference:
                            raise ArchiveInputError("An image UUID was reused for different image bytes")
                        index[str(image_id)] = reference
                    part["image_url"] = {"url": "archive:" + reference}
                    part["archive_image"] = reference
                elif image_id is not None and not url:
                    part["archive_image"] = index.get(str(image_id))
                    part["archive_image_missing"] = str(image_id) not in index
        save_json(index_path, index)
        save_json(self.directory / "request.json", {**self.identity, "received_at": time.time(), "payload": recorded})
        save_json(self.directory / "status.json", {"state": "receiving", "execution_known": False})
        (self.directory / "response.raw").touch()

    def response(self, status, content_type):
        self.http_status = status
        self.is_stream = "text/event-stream" in content_type

    def chunk(self, data):
        with (self.directory / "response.raw").open("ab") as file:
            file.write(data)
        self.buffer += self.decoder.decode(data)
        if not self.is_stream:
            return
        self.buffer = self.buffer.replace("\r\n", "\n")
        while "\n\n" in self.buffer:
            event, self.buffer = self.buffer.split("\n\n", 1)
            payload = "\n".join(line[5:].lstrip() for line in event.splitlines() if line.startswith("data:"))
            if payload == "[DONE]":
                self.done = True
            elif payload:
                self.parse(payload)

    def parse(self, text):
        try:
            payload = read_json(text)
            if payload.get("usage") is not None:
                self.usage = payload["usage"]
            for choice in payload.get("choices", []):
                output = self.choices.setdefault(
                    str(choice.get("index", 0)), {"reasoning": "", "answer": "", "finish_reason": None}
                )
                delta = choice.get("delta", choice.get("message", {}))
                output["reasoning"] += delta.get("reasoning") or delta.get("reasoning_content") or ""
                output["answer"] += delta.get("content") or ""
                if choice.get("finish_reason") is not None:
                    output["finish_reason"] = choice["finish_reason"]
        except (ValueError, TypeError, AttributeError):
            self.parse_errors += 1

    def finish(self, state, error=None):
        self.buffer += self.decoder.decode(b"", final=True)
        if not self.is_stream and self.buffer:
            self.parse(self.buffer)
        for output in self.choices.values():
            blocks = list(JsonBlockProtocol.JSON_BLOCK_PATTERN.finditer(output["answer"]))
            try:
                output["suggested_action"] = read_json(blocks[-1].group(1)) if blocks else None
            except ValueError:
                output["suggested_action"] = None
        complete = state == "finished" and self.http_status == 200 and (self.done or not self.is_stream)
        record = {
            **self.identity,
            "state": state,
            "http_status": self.http_status,
            "stream_complete": complete,
            "choices": self.choices,
            "usage": self.usage,
            "parse_errors": self.parse_errors,
            "error": error,
            "finished_at": time.time(),
        }
        save_json(self.directory / "output.json", record)
        save_json(self.directory / "status.json", {"state": state, "stream_complete": complete})


def save_execution(root, task_id, attempt_id, envelope):
    """Keep immutable revisions; an old retry cannot replace a newer result."""
    directory = Path(root) / "tasks" / task_id / "attempts" / attempt_id
    versions = directory / "executions"
    versions.mkdir(parents=True, exist_ok=True)
    checksum = digest(envelope)
    version = versions / f"{checksum}.json"
    if not version.exists():
        save_json(version, envelope)
    latest = directory / "execution.json"
    previous = json.loads(latest.read_text()) if latest.exists() else None
    if previous is None or envelope["revision_ns"] > previous["revision_ns"]:
        save_json(latest, envelope)
    return {"stored": True, "sha256": checksum}
