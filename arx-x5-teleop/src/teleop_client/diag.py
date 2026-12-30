"""Diagnosis CSV logs shared by the teleop layers (all off unless asked for).

``VR_POSE_LOG_DIR=<dir>`` switches them on (``robodojo/record_chain.sh`` sets it). Every file starts
with a ``# mono0=... wall0=...`` comment tying the monotonic clock of its ``t`` column (the clock of the
recorder's ``capture_time``) to wall time. Logging is best effort: a write error closes that file with one
warning and never reaches the teleop loop. The VR-specific logs are in ``teleop_client/vr/diag_log.py``;
``ArmLog`` (the IK stages of one arm per tick) lives here because the core handler writes it.
"""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
from typing import TextIO

import numpy as np

logger = logging.getLogger(__name__)

ENV_DIR = "VR_POSE_LOG_DIR"
_FLUSH_EVERY = 30
_NAN = float("nan")


def log_dir() -> str | None:
    value = os.environ.get(ENV_DIR, "").strip()
    return value or None


# Every write goes through one background thread, so a slow disk (a recording is writing video at the
# same time) can never block the control tick or hold the VR receive lock: callers only format a line and
# put it on a bounded queue; when the queue is full the line is dropped (and counted), never waited for.
_QUEUE: queue.Queue = queue.Queue(maxsize=50000)
_THREAD: threading.Thread | None = None
_THREAD_LOCK = threading.Lock()


def _writer_loop() -> None:
    while True:
        try:
            kind, log, payload = _QUEUE.get(timeout=1.0)
        except queue.Empty:
            try:
                for log in tuple(_OPEN):
                    log._flush_quietly()
            except RuntimeError:  # the set changed while iterating: next idle tick
                pass
            continue
        try:
            if kind == "row":
                log._write_line(payload)
            else:  # "close": payload is an Event
                log._close_file()
                payload.set()
        except Exception as error:  # noqa: BLE001 - never kill the writer
            logger.warning("VR %s log writer: %s", getattr(log, "prefix", "?"), error)
        finally:
            _QUEUE.task_done()


def _ensure_writer() -> None:
    global _THREAD
    with _THREAD_LOCK:
        if _THREAD is None or not _THREAD.is_alive():
            _THREAD = threading.Thread(target=_writer_loop, name="vr-diag-log", daemon=True)
            _THREAD.start()


def flush(timeout: float = 5.0) -> None:
    """Wait until every queued line is written (tests, shutdown)."""
    deadline = time.monotonic() + timeout
    while _QUEUE.unfinished_tasks and time.monotonic() < deadline:
        time.sleep(0.005)


_OPEN: set = set()


class CsvLog:
    """One CSV file: clock comment, header, rows; never raises into the caller."""

    columns: tuple[str, ...] = ()
    prefix = "log"

    def __init__(self, directory: str, label: str) -> None:
        os.makedirs(directory, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.path = os.path.join(directory, f"{self.prefix}_{label}_{stamp}.csv")
        self._file: TextIO | None = open(self.path, "w", encoding="utf-8")  # noqa: SIM115
        self._file.write(f"# mono0={time.monotonic():.6f} wall0={time.time():.6f}\n")
        self._file.write(",".join(self.columns) + "\n")
        self._rows = 0
        self._dropped = 0
        _OPEN.add(self)
        logger.info("VR log (%s %s): %s", self.prefix, label, self.path)

    @classmethod
    def from_env(cls, label: str):
        directory = log_dir()
        if directory is None:
            return None
        try:
            return cls(directory, label)
        except OSError as error:
            logger.warning("VR %s log disabled: %s", cls.prefix, error)
            return None

    def _row(self, values: list) -> None:
        if self._file is None:
            return
        line = ",".join(v if isinstance(v, str) else f"{v:.7g}" for v in values) + "\n"
        _ensure_writer()
        try:
            _QUEUE.put_nowait(("row", self, line))
        except queue.Full:
            self._dropped += 1
            if self._dropped in (1, 1000):
                logger.warning("VR %s log: writer is behind, dropping lines (%d so far)", self.prefix, self._dropped)

    # --- run on the writer thread only
    def _write_line(self, line: str) -> None:
        if self._file is None:
            return
        try:
            self._file.write(line)
            self._rows += 1
            if self._rows % _FLUSH_EVERY == 0:
                self._file.flush()
        except (OSError, ValueError) as error:
            logger.warning("VR %s log stopped: %s", self.prefix, error)
            self._close_file()

    def _flush_quietly(self) -> None:
        try:
            if self._file is not None:
                self._file.flush()
        except (OSError, ValueError):
            self._close_file()

    def _close_file(self) -> None:
        file, self._file = self._file, None
        _OPEN.discard(self)
        if file is not None:
            try:
                file.close()
            except OSError:
                pass

    def close(self) -> None:
        """Flush what is queued, then close (waits for the writer, at most 5 s)."""
        if self._file is None:
            return
        done = threading.Event()
        _ensure_writer()
        _QUEUE.put(("close", self, done))
        done.wait(5.0)


class ArmLog(CsvLog):
    """Arm level: the stages one IK tick goes through (arm joints J1..J6, radians)."""

    prefix = "arm"
    _STAGES = ("ik", "proj", "cand", "act", "meas")
    columns = (("t", "active", "moving", "step_capped", "grip_act", "note")
               + tuple(f"{stage}{j}" for stage in _STAGES for j in range(1, 7)))

    def write(
        self,
        now: float,
        active: bool,
        moving: bool,
        step_capped: bool,
        grip_act: float,
        note: str,
        stages: dict[str, np.ndarray],
    ) -> None:
        text = note.replace(",", ";").replace("\n", " ")[:160]
        row: list = [float(now), int(active), int(moving), int(step_capped), float(grip_act), text]
        for stage in self._STAGES:
            values = stages.get(stage)
            row.extend((_NAN,) * 6 if values is None else map(float, np.asarray(values)[:6]))
        self._row(row)
