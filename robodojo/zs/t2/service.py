"""T2 tool service (T039): HTTP on 127.0.0.1 only, per-round random token. Requests are queued and executed by the
runner's main thread (Toolbox.call), one at a time; the HTTP thread only waits for the answer.

  POST /call   {"cmd": "...", "args": {...}}   header X-ZS-T2-Token
  GET  /       {"round": n, "time_left_s": ...}
The endpoint (url + token) is written to zs/t2/run/current.json (mode 600) and passed to the agent in ZS_T2_ENDPOINT.
"""
from __future__ import annotations

import json
import os
import queue
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class Job:
    def __init__(self, cmd: str, args: dict):
        self.cmd, self.args = cmd, args
        self.done = threading.Event()
        self.result: dict | None = None


class ToolService:
    def __init__(self, port: int = 0, info_fn=None, call_timeout_s: float = 900.0):
        self.token = secrets.token_hex(16)
        self.jobs: "queue.Queue[Job]" = queue.Queue()
        self.info_fn = info_fn or (lambda: {})
        self.call_timeout_s = call_timeout_s
        self.closed = False
        svc = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _reply(self, obj, code=200):
                b = json.dumps(obj, ensure_ascii=False, default=str).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                if self.headers.get("X-ZS-T2-Token") != svc.token:
                    return self._reply({"ok": False, "error": "token"}, 403)
                self._reply(dict(ok=True, **svc.info_fn()))

            def do_POST(self):
                if self.headers.get("X-ZS-T2-Token") != svc.token:
                    return self._reply({"ok": False, "error": "token"}, 403)
                if svc.closed:
                    return self._reply({"ok": False, "error": "本轮已结束，工具服务关闭"}, 410)
                try:
                    req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                    job = Job(str(req.get("cmd", "")), dict(req.get("args") or {}))
                except Exception as e:  # noqa: BLE001
                    return self._reply({"ok": False, "error": f"请求格式不对：{e}"}, 400)
                svc.jobs.put(job)
                if not job.done.wait(svc.call_timeout_s):
                    return self._reply({"ok": False, "error": "工具执行超时（主线程忙或本轮已结束）"}, 504)
                self._reply(job.result)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", int(port)), H)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self._th = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self._th.start()

    def endpoint(self) -> dict:
        return {"url": self.url, "token": self.token}

    def write_endpoint(self, path: Path, **extra):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(dict(self.endpoint(), **extra), f, ensure_ascii=False)
        tmp.replace(path)

    def next_job(self, timeout: float = 0.1) -> Job | None:
        try:
            return self.jobs.get(timeout=timeout)
        except queue.Empty:
            return None

    def close(self):
        self.closed = True
        while True:                      # answer anything still queued
            try:
                j = self.jobs.get_nowait()
            except queue.Empty:
                break
            j.result = {"ok": False, "error": "本轮已结束"}
            j.done.set()
        self.httpd.shutdown()
        self.httpd.server_close()
