"""Non-blocking 3-camera + combined H.264 MP4 recorder directly over zs NodeLink."""
from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np


class _PipeWriter:
    """Writes RGB24 frames to an H.264 MP4 via ffmpeg (falls back to cv2 mp4v if ffmpeg unavailable)."""

    def __init__(self, path: Path, width: int, height: int, fps: float) -> None:
        self.path = Path(path)
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self.frames = 0
        self._proc: subprocess.Popen | None = None
        self._cv: cv2.VideoWriter | None = None
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            cmd = [
                ffmpeg,
                "-y",
                "-loglevel", "error",
                "-f", "rawvideo",
                "-vcodec", "rawvideo",
                "-pix_fmt", "rgb24",
                "-s", f"{self.width}x{self.height}",
                "-r", f"{self.fps:.3f}",
                "-i", "-",
                "-an",
                "-c:v", "libx264",
                "-preset", "ultrafast",
                "-crf", "20",
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                str(self.path),
            ]
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        else:
            self._cv = cv2.VideoWriter(
                str(self.path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                self.fps,
                (self.width, self.height),
            )

    def write_rgb(self, rgb: np.ndarray) -> None:
        arr = np.asarray(rgb, dtype=np.uint8)
        if arr.shape[1] != self.width or arr.shape[0] != self.height:
            arr = cv2.resize(arr, (self.width, self.height), interpolation=cv2.INTER_AREA)
        arr = np.ascontiguousarray(arr[:, :, :3])
        if self._proc is not None and self._proc.stdin is not None:
            try:
                self._proc.stdin.write(arr.tobytes())
                self.frames += 1
            except BrokenPipeError:
                pass
        elif self._cv is not None:
            self._cv.write(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
            self.frames += 1

    def close(self) -> dict[str, Any]:
        err = ""
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
            except Exception:
                pass
            try:
                self._proc.wait(timeout=15)
                if self._proc.stderr:
                    stderr_b = self._proc.stderr.read()
                    if stderr_b:
                        err = stderr_b.decode("utf-8", errors="ignore").strip()
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
                err = "ffmpeg finalize timeout"
            self._proc = None
        if self._cv is not None:
            self._cv.release()
            self._cv = None
        size = self.path.stat().st_size if self.path.is_file() else 0
        return {"path": str(self.path), "frames": self.frames, "bytes": size, "error": err or None}


class ThreeCamRecorder:
    """Records cam_high, cam_left_wrist, cam_right_wrist, and 3-view mosaic continuously."""

    CAMS = (
        ("cam_high", "HEAD (cam_high)"),
        ("cam_left_wrist", "LEFT WRIST"),
        ("cam_right_wrist", "RIGHT WRIST"),
    )

    def __init__(
        self,
        link: Any,
        out_dir: Path,
        *,
        fps: float = 20.0,
        label: str = "",
    ) -> None:
        self.link = link
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.fps = max(1.0, min(30.0, float(fps)))
        self.label = label
        self._stop_ev = threading.Event()
        self._thread: threading.Thread | None = None
        self._writers: dict[str, _PipeWriter] = {}
        self._ts_fh: Any = None
        self._started_wall = 0.0
        self._started_mono = 0.0
        self._summary: dict[str, Any] = {}

    def start(self) -> None:
        self._started_wall = time.time()
        self._started_mono = time.monotonic()
        for key, _ in self.CAMS:
            self._writers[key] = _PipeWriter(self.out_dir / f"{key}.mp4", 640, 480, self.fps)
        self._writers["all_3views"] = _PipeWriter(self.out_dir / "all_3views.mp4", 1920, 480, self.fps)
        self._ts_fh = (self.out_dir / "timestamps.jsonl").open("w", encoding="utf-8")
        self._stop_ev.clear()
        self._thread = threading.Thread(target=self._loop, name="arx-3cam-rec", daemon=True)
        self._thread.start()

    def _annotate(self, img: np.ndarray, title: str, elapsed_s: float) -> np.ndarray:
        out = img.copy()
        text = f"{title} | t={elapsed_s:6.2f}s"
        if self.label:
            text += f" | {self.label}"
        cv2.rectangle(out, (0, 0), (min(640, 12 + len(text) * 9), 28), (15, 18, 26), -1)
        cv2.putText(out, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 240, 120), 1, cv2.LINE_AA)
        return out

    def _loop(self) -> None:
        period = 1.0 / self.fps
        frame_idx = 0
        next_t = time.monotonic()
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        while not self._stop_ev.is_set():
            now_m = time.monotonic()
            now_w = time.time()
            elapsed = now_m - self._started_mono
            try:
                _q, q_t, _fault, ims, ts = self.link.snapshot()
            except Exception:
                ims, ts, q_t = {}, {}, 0.0

            tiles = []
            ages_ms = {}
            for key, title in self.CAMS:
                raw = ims.get(key)
                frame = np.asarray(raw, dtype=np.uint8) if raw is not None else blank
                if frame.shape[0] != 480 or frame.shape[1] != 640:
                    frame = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_AREA)
                self._writers[key].write_rgb(frame)
                tiles.append(self._annotate(frame, title, elapsed))
                ct = ts.get(key, 0.0)
                ages_ms[key] = round((now_m - ct) * 1000.0, 1) if ct else None

            mosaic = np.concatenate(tiles, axis=1)
            self._writers["all_3views"].write_rgb(mosaic)

            if self._ts_fh is not None:
                self._ts_fh.write(json.dumps({
                    "frame": frame_idx,
                    "wall_ts": round(now_w, 4),
                    "elapsed_s": round(elapsed, 4),
                    "joint_age_ms": round((now_m - q_t) * 1000.0, 1) if q_t else None,
                    "cam_age_ms": ages_ms,
                }) + "\n")
                if frame_idx % 30 == 0:
                    self._ts_fh.flush()

            frame_idx += 1
            next_t += period
            sleep_s = next_t - time.monotonic()
            if sleep_s > 0:
                self._stop_ev.wait(sleep_s)
            elif sleep_s < -period * 3:
                next_t = time.monotonic()

    def stop(self) -> dict[str, Any]:
        self._stop_ev.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        if self._ts_fh is not None:
            try:
                self._ts_fh.flush()
                self._ts_fh.close()
            except Exception:
                pass
            self._ts_fh = None
        files = {}
        for key, writer in self._writers.items():
            files[key] = writer.close()
        self._writers.clear()
        self._summary = {
            "dir": str(self.out_dir),
            "fps": self.fps,
            "duration_s": round(time.monotonic() - self._started_mono, 2) if self._started_mono else 0.0,
            "files": files,
        }
        return self._summary
