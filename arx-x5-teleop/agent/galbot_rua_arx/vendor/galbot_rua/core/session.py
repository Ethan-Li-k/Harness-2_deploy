"""Unified SessionController managing async cell execution, preemption, telemetry & optional MP4 recording."""
from __future__ import annotations

import json
from pathlib import Path
import threading
import time
from typing import Any
import uuid

import cv2
import numpy as np

from ..substrate.base_adapter import BaseBenchAdapter


class SessionController:
    """Thread-safe session controller powering all 6 simulation benchmarks and both real Galbot robots."""

    def __init__(
        self,
        adapter: BaseBenchAdapter,
        *,
        session_id: str | None = None,
        out_dir: Path | str | None = None,
        record_mp4: bool = False,
        disable_recording: bool = False,
    ) -> None:
        self.session_id = session_id or f"rua_{uuid.uuid4().hex[:8]}"
        self.adapter = adapter
        self.created_at = time.time()
        self.out_dir = Path(out_dir) if out_dir else None
        self._disable_recording = bool(disable_recording)
        if self.out_dir:
            self.out_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._exec_state = "IDLE"
        self._cell_seq = 0
        self._cells: list[dict[str, Any]] = []
        self._events: list[dict[str, Any]] = []
        self._active_thread: threading.Thread | None = None
        self._closed = False
        self._video_writer: cv2.VideoWriter | None = None
        self._rec_thread: threading.Thread | None = None
        self._rec_lock = threading.Lock()

        if record_mp4 and self.out_dir and not self._disable_recording:
            self._start_recorder()

    def _log_event(self, kind: str, payload: dict[str, Any]) -> None:
        ev = {"ts": round(time.time(), 3), "kind": kind, **payload}
        with self._lock:
            self._events.append(ev)
            if len(self._events) > 500:
                self._events = self._events[-500:]
        if self.out_dir:
            try:
                with (self.out_dir / "events.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(ev, ensure_ascii=False) + "\n")
            except OSError:
                pass

    def _render_strip_rgb(self) -> np.ndarray:
        """Compact multi-view horizontal strip compositor (1280x480) for clean MP4 archival."""
        frames = self.adapter.latest_frames()
        tiles: list[np.ndarray] = []
        order = self.adapter.audit_camera_order()
        keys = [k for k, _ in order if k in frames] or list(frames.keys())
        for k in keys[:3]:
            rgb = frames.get(k)
            if rgb is None:
                continue
            arr = np.asarray(rgb, dtype=np.uint8)[:, :, :3]
            tiles.append((k, arr))
        if not tiles:
            return np.full((480, 1280, 3), (20, 24, 34), dtype=np.uint8)
        n = len(tiles)
        tw = max(1, 1280 // n)
        th = 480
        canvas = np.full((th, 1280, 3), (18, 22, 30), dtype=np.uint8)
        for i, (nm, arr) in enumerate(tiles):
            rs = cv2.resize(arr, (tw, th), interpolation=cv2.INTER_AREA)
            cv2.rectangle(rs, (6, 6), (min(tw - 6, 12 + len(nm) * 9), 28), (12, 16, 24), -1)
            cv2.putText(rs, nm, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 240, 120), 1, cv2.LINE_AA)
            x0 = i * tw
            canvas[:, x0 : x0 + tw] = rs
        return canvas

    def _start_recorder(self) -> None:
        if not self.out_dir:
            return
        mp4_path = str(self.out_dir / "rollout.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._video_writer = cv2.VideoWriter(mp4_path, fourcc, 10.0, (1280, 480))

        def _loop() -> None:
            while not self._closed:
                t0 = time.monotonic()
                try:
                    rgb = self._render_strip_rgb()
                    with self._rec_lock:
                        if not self._closed and self._video_writer is not None:
                            self._video_writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                except Exception:
                    pass
                time.sleep(max(0.02, 0.10 - (time.monotonic() - t0)))

        self._rec_thread = threading.Thread(target=_loop, name=f"rec-{self.session_id}", daemon=True)
        self._rec_thread.start()

    def state_dict(self) -> dict[str, Any]:
        snap = self.adapter.state_snapshot()
        with self._lock:
            snap["session_id"] = self.session_id
            snap["exec_state"] = self._exec_state
            snap["cell_count"] = self._cell_seq
            snap["uptime_s"] = round(time.time() - self.created_at, 1)
        return snap

    def list_cells(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._cells)

    def submit_code(self, code: str, *, wait: bool = False, preempt: bool = False) -> dict[str, Any]:
        code_s = (code or "").strip()
        if not code_s:
            return {"error": "Empty code"}
        with self._lock:
            if self._exec_state == "RUNNING":
                if not preempt:
                    return {"error": "A cell is currently running."}
                self._exec_state = "CANCELLING"
        if preempt:
            self.adapter.cancel()
            t = self._active_thread
            if t is not None and t.is_alive():
                t.join(timeout=3.0)

        with self._lock:
            self._cell_seq += 1
            cid = self._cell_seq
            self._exec_state = "RUNNING"
            entry: dict[str, Any] = {
                "cell_id": cid,
                "code": code_s,
                "status": "running",
                "stdout": "",
                "error": None,
                "interrupted": False,
                "elapsed_s": 0.0,
                "started_at": round(time.time(), 3),
            }
            self._cells.append(entry)

        self._log_event("cell_start", {"cell_id": cid, "code": code_s[:240]})
        transient_images: dict[str, list[Any]] = {"images": [], "image_names": []}

        def _worker() -> None:
            res = self.adapter.exec_code(code_s)
            transient_images["images"] = list(res.get("images") or [])
            transient_images["image_names"] = list(res.get("image_names") or [])
            with self._lock:
                entry["stdout"] = res.get("stdout") or ""
                if res.get("value") is not None:
                    entry["value"] = res.get("value")
                entry["error"] = res.get("error")
                entry["interrupted"] = bool(res.get("interrupted"))
                if res.get("phys_fail"):
                    entry["phys_fail"] = True
                if res.get("hard_fail"):
                    entry["hard_fail"] = str(res.get("hard_fail"))
                if res.get("terminal"):
                    entry["terminal"] = True
                if res.get("episode_finished"):
                    entry["episode_finished"] = True
                entry["elapsed_s"] = float(res.get("elapsed_s") or 0.0)
                entry["steps_used"] = int(res.get("steps_used") or 0)
                entry["images_count"] = len(transient_images["images"])
                entry["status"] = "interrupted" if entry["interrupted"] else ("error" if entry["error"] else "ok")
                if self._exec_state != "FINISHED":
                    self._exec_state = "IDLE"
            self._log_event("cell_end", {"cell_id": cid, "status": entry["status"], "elapsed_s": entry["elapsed_s"], "images_count": entry["images_count"]})
            if self.out_dir:
                try:
                    with (self.out_dir / "cells.jsonl").open("a", encoding="utf-8") as f:
                        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                except OSError:
                    pass

        th = threading.Thread(target=_worker, name=f"cell-{self.session_id}-{cid}", daemon=True)
        self._active_thread = th
        th.start()
        if wait:
            th.join()
            out = dict(entry)
            out["images"] = transient_images["images"]
            out["image_names"] = transient_images["image_names"]
            return out
        return dict(entry)

    def steer(self, arm: str, dxyz: tuple[float, float, float] | list[float], *, reason: str = "") -> dict[str, Any]:
        res = self.adapter.steer(arm, dxyz)
        self._log_event("steer", {"arm": arm, "dxyz": list(dxyz)[:3], "reason": reason[:160], **res})
        return res

    def halt(self) -> dict[str, Any]:
        with self._lock:
            was_running = self._exec_state == "RUNNING"
            if was_running:
                self._exec_state = "CANCELLING"
        res = self.adapter.cancel()
        self._log_event("halt", {"was_running": was_running, **res})
        return {"was_running": was_running, **res}

    def finish(self) -> dict[str, Any]:
        self.halt()
        t = self._active_thread
        if t is not None and t.is_alive():
            t.join(timeout=3.0)
        verdict = self.adapter.finish()
        with self._lock:
            self._exec_state = "FINISHED"
        self._log_event("finish", verdict)
        if self.out_dir:
            try:
                (self.out_dir / "result.json").write_text(json.dumps(verdict, indent=2, ensure_ascii=False) + "\n")
            except OSError:
                pass
        return verdict

    def close(self) -> None:
        self._closed = True
        with self._rec_lock:
            if self._video_writer is not None:
                try:
                    self._video_writer.release()
                except Exception:
                    pass
                self._video_writer = None
        if self._rec_thread is not None and self._rec_thread.is_alive():
            self._rec_thread.join(timeout=2.0)
        self.adapter.close()


# Backward-compatible alias
LiveSessionEngine = SessionController

__all__ = ["LiveSessionEngine", "SessionController"]
