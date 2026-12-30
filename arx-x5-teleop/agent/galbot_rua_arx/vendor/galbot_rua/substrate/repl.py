"""Persistent in-process Python REPL and BaseBenchLiveAdapter helper."""
from __future__ import annotations

import base64
import contextlib
import io
import json
import math
import re
import threading
import time
import traceback
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from .base_adapter import BaseBenchAdapter, MotionCancelled


class PersistentRoboRepl:
    """Thread-safe persistent Python REPL for in-process `robo` execution across turns."""

    def __init__(self, robo: Any, extra_globals: dict[str, Any] | None = None) -> None:
        self.robo = robo
        self._lock = threading.Lock()
        self._active_stdout_buf: io.StringIO | None = None
        self.namespace: dict[str, Any] = {
            "__name__": "__main__",
            "robo": robo,
            "np": np,
            "numpy": np,
            "math": math,
            "json": json,
            "re": re,
            "time": time,
            "cv2": cv2,
        }
        if extra_globals:
            self.namespace.update(extra_globals)

    def peek_live_stdout(self) -> str:
        """Non-blocking snapshot of stdout printed so far by the currently running cell."""
        buf = self._active_stdout_buf
        if buf is None:
            return ""
        try:
            return str(buf.getvalue() or "")
        except Exception:
            return ""

    def execute(self, code: str) -> dict[str, Any]:
        src = (code or "").strip()
        if not src:
            return {
                "stdout": "",
                "value": None,
                "error": None,
                "interrupted": False,
                "images": [],
                "image_names": [],
                "elapsed_s": 0.0,
                "steps_used": 0,
            }
        t0 = time.monotonic()
        with self._lock:
            buf = io.StringIO()
            self._active_stdout_buf = buf
            if hasattr(self.robo, "_begin_cell"):
                self.robo._begin_cell()
            steps_before = int(self.robo._steps_counter()) if hasattr(self.robo, "_steps_counter") else 0
            err_text: str | None = None
            interrupted = False
            phys_fail = False
            hard_fail: str | None = None
            terminal = False
            try:
                compiled = compile(src, "<cell>", "exec")
                with contextlib.redirect_stdout(buf):
                    exec(compiled, self.namespace, self.namespace)
            except MotionCancelled as exc:
                interrupted = True
                err_text = f"MotionCancelled: {exc}" if str(exc) else "MotionCancelled"
            except BaseException as exc:
                if type(exc).__name__ == "GuardPruneError":
                    hard_fail = f"guard_prune: {exc}"
                    err_text = f"GuardPruneError: {exc}"
                else:
                    tb = traceback.format_exc()
                    lines = tb.strip().splitlines()
                    err_text = "\n".join(lines[-14:])
            finally:
                self._active_stdout_buf = None
            steps_after = int(self.robo._steps_counter()) if hasattr(self.robo, "_steps_counter") else steps_before
            images: list[str] = []
            image_names: list[str] = []
            if hasattr(self.robo, "_drain_cell_images"):
                for nm, raw_png in self.robo._drain_cell_images():
                    if isinstance(raw_png, (bytes, bytearray)):
                        b64_s = base64.b64encode(bytes(raw_png)).decode("ascii")
                    elif isinstance(raw_png, str) and raw_png:
                        b64_s = raw_png
                    else:
                        continue
                    image_names.append(str(nm))
                    images.append(b64_s)
            if hasattr(self.robo, "_drain_cell_flags"):
                flags = self.robo._drain_cell_flags()
                phys_fail = bool(flags.get("phys_fail"))
                hard_fail = flags.get("hard_fail") or hard_fail
                terminal = bool(flags.get("terminal"))
            stdout = buf.getvalue()
            if hasattr(self.robo, "_cell_footer"):
                try:
                    footer = str(self.robo._cell_footer() or "").strip()
                    if footer:
                        stdout = f"{stdout.rstrip()}\n{footer}\n" if stdout.strip() else f"{footer}\n"
                except Exception:
                    pass
            if len(stdout) > 12000:
                stdout = stdout[:4000] + "\n... [stdout truncated] ...\n" + stdout[-6000:]
            return {
                "stdout": stdout,
                "value": None,
                "error": err_text,
                "interrupted": interrupted,
                "phys_fail": phys_fail,
                "hard_fail": hard_fail,
                "terminal": terminal,
                "images": images,
                "image_names": image_names,
                "elapsed_s": round(time.monotonic() - t0, 3),
                "steps_used": max(0, steps_after - steps_before),
            }


def extract_rpc_base_url(runtime_kwargs: dict[str, Any] | None) -> str | None:
    """Extract `http://127.0.0.1:<port>` base URL from an env RPC `runtime_kwargs` dict."""
    if not isinstance(runtime_kwargs, dict):
        return None
    for key in ("env_rpc", "rpc", "env_client", "env"):
        obj = runtime_kwargs.get(key)
        if obj is None:
            continue
        for attr in ("_base_url", "base_url", "url", "endpoint"):
            val = getattr(obj, attr, None)
            if isinstance(val, str) and val.startswith("http"):
                return val.rstrip("/")
        for sub in ("_rpc", "rpc", "_client", "client"):
            inner = getattr(obj, sub, None)
            if inner is None:
                continue
            for attr in ("_base_url", "base_url", "url", "endpoint"):
                val = getattr(inner, attr, None)
                if isinstance(val, str) and val.startswith("http"):
                    return val.rstrip("/")
    return None


class BaseBenchLiveAdapter(BaseBenchAdapter):
    """Shared BaseBenchAdapter for in-process REPL benchmarks (LIBERO, RoboTwin, RoboCasa, RUABench, RoboColiseum)."""

    supports_demos: bool = False

    def __init__(
        self,
        *,
        task_name: str,
        instruction: str,
        seed: int,
        robo: Any,
        daemons: Sequence[Any] = (),
        on_close: Callable[[], None] | None = None,
    ) -> None:
        self.task_name = str(task_name)
        self.instruction = str(instruction)
        self.seed = int(seed)
        self.robo = robo
        self._daemons = list(daemons)
        self._on_close = on_close
        self.cancel_event = threading.Event()
        if hasattr(self.robo, "_bind_cancel_event"):
            self.robo._bind_cancel_event(self.cancel_event)
        self.repl = PersistentRoboRepl(self.robo)
        self._verdict: dict[str, Any] | None = None
        self._closed = False
        self._lock = threading.Lock()
        self._env_endpoint: str | None = None

    def detach_env_server(self) -> tuple[list[Any], str | None]:
        """Transfer ownership of warm `env_server` daemons + endpoint URL so `close()` keeps the server alive."""
        daemons = list(self._daemons)
        self._daemons = []
        return daemons, self._env_endpoint

    def bind_guard_api(self, guard_engine: Any = None) -> Any:
        """Inject unified `guard` runtime API into persistent REPL namespace when Code-as-Guard is enabled."""
        from ..core.guard_api import CodeAsGuardRuntimeAPI

        proj_fn = getattr(self, "project_world_to_pixel", None)
        api = CodeAsGuardRuntimeAPI(
            robo=self.robo,
            backend=self.backend_name,
            adapter=self,
            guard_engine=guard_engine,
            cancel_event=self.cancel_event,
            project_fn=proj_fn if callable(proj_fn) else None,
        )
        self.repl.namespace["guard"] = api
        return api

    def peek_live_stdout(self) -> str:
        return self.repl.peek_live_stdout() if hasattr(self.repl, "peek_live_stdout") else ""

    def exec_code(self, code: str) -> dict[str, Any]:
        self.cancel_event.clear()
        return self.repl.execute(code)

    def quick_action(self, action: str) -> dict[str, Any]:
        if action == "state":
            return self.exec_code("print(robo.state())")
        return self.exec_code("")

    def cancel(self) -> dict[str, Any]:
        t0 = time.monotonic()
        self.cancel_event.set()
        return {"ok": True, "cancelled": True, "latency_ms": round((time.monotonic() - t0) * 1000.0, 2)}

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self.cancel_event.set()
        if self._on_close is not None:
            with contextlib.suppress(Exception):
                self._on_close()
        for d in reversed(self._daemons):
            with contextlib.suppress(Exception):
                d.stop()


__all__ = ["BaseBenchLiveAdapter", "PersistentRoboRepl", "extract_rpc_base_url"]
