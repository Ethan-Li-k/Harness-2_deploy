"""Causal Epoch Fencing & Frame Freshness Gate for Full-Duplex Streaming Control."""
from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import Any, Callable

import numpy as np


def monotonic_us() -> int:
    return int(time.monotonic_ns() // 1000)


@dataclass(frozen=True)
class EpochEvent:
    epoch_id: int
    ts_us: int
    source: str
    reason: str
    directive: str | None = None


class EpochController:
    """Thread-safe monotonic epoch fence with instant preemption callbacks & human steering queue."""

    def __init__(self, initial_directive: str = "") -> None:
        self._lock = threading.Lock()
        self._epoch_id: int = 1
        self._directive: str = initial_directive
        self._human_overrides: list[str] = []
        self._callbacks: list[Callable[[int, str], None]] = []
        self._history: list[EpochEvent] = [
            EpochEvent(epoch_id=1, ts_us=monotonic_us(), source="init", reason="session_start", directive=initial_directive)
        ]

    @property
    def epoch_id(self) -> int:
        with self._lock:
            return self._epoch_id

    @property
    def directive(self) -> str:
        with self._lock:
            return self._directive

    def permits(self, epoch_id: int) -> bool:
        with self._lock:
            return int(epoch_id) == self._epoch_id

    def add_preempt_listener(self, fn: Callable[[int, str], None]) -> None:
        with self._lock:
            self._callbacks.append(fn)

    def preempt(
        self,
        reason: str,
        *,
        source: str = "guard",
        new_directive: str | None = None,
        human_note: str | None = None,
    ) -> int:
        with self._lock:
            self._epoch_id += 1
            new_id = self._epoch_id
            if new_directive is not None:
                self._directive = str(new_directive)
            if human_note:
                self._human_overrides.append(str(human_note).strip())
            ev = EpochEvent(
                epoch_id=new_id,
                ts_us=monotonic_us(),
                source=source,
                reason=str(reason)[:300],
                directive=new_directive,
            )
            self._history.append(ev)
            if len(self._history) > 120:
                self._history = self._history[-120:]
            cbs = list(self._callbacks)
        for cb in cbs:
            try:
                cb(new_id, reason)
            except Exception:
                pass
        return new_id

    def pop_human_notes(self) -> list[str]:
        with self._lock:
            notes = list(self._human_overrides)
            self._human_overrides.clear()
            return notes

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "epoch_id": self._epoch_id,
                "directive": self._directive,
                "pending_human_notes": list(self._human_overrides),
                "recent_events": [
                    {"epoch_id": e.epoch_id, "ts_us": e.ts_us, "source": e.source, "reason": e.reason}
                    for e in self._history[-8:]
                ],
            }


class FrameFreshnessGate:
    """Tracks monotonic camera frame timestamps, L1 change deduplication, and post-action freshness."""

    def __init__(self, *, static_l1_threshold: float = 1.5) -> None:
        self._lock = threading.Lock()
        self._static_thr = float(static_l1_threshold)
        self._last_frame_us: int = 0
        self._last_changed_us: int = 0
        self._last_action_end_us: int = 0
        self._last_supervised_us: int = 0
        self._last_small: np.ndarray | None = None
        self._frame_seq: int = 0
        self._changed_seq: int = 0

    def _downsample(self, rgb: np.ndarray) -> np.ndarray:
        return np.asarray(rgb[::8, ::8, :3], dtype=np.float32)

    def observe_frame(self, rgb: np.ndarray | None) -> tuple[int, bool, float]:
        if rgb is None or getattr(rgb, "ndim", 0) != 3:
            return self._frame_seq, False, 0.0
        now_us = monotonic_us()
        small = self._downsample(rgb)
        with self._lock:
            self._frame_seq += 1
            self._last_frame_us = now_us
            if self._last_small is None or self._last_small.shape != small.shape:
                self._last_small = small
                self._last_changed_us = now_us
                self._changed_seq = self._frame_seq
                return self._frame_seq, True, 255.0
            diff = float(np.mean(np.abs(small - self._last_small)))
            changed = diff >= self._static_thr
            if changed:
                self._last_small = small
                self._last_changed_us = now_us
                self._changed_seq = self._frame_seq
            return self._frame_seq, changed, round(diff, 3)

    def mark_action_completed(self) -> int:
        now_us = monotonic_us()
        with self._lock:
            self._last_action_end_us = now_us
            return now_us

    def mark_supervised(self) -> int:
        now_us = monotonic_us()
        with self._lock:
            self._last_supervised_us = now_us
            return now_us

    def is_fresh_for_watcher(self, *, min_interval_ms: float = 1800.0) -> bool:
        now_us = monotonic_us()
        with self._lock:
            if self._frame_seq == 0:
                return False
            if (now_us - self._last_supervised_us) < int(min_interval_ms * 1000.0):
                return False
            return (
                self._last_changed_us > self._last_supervised_us
                or (self._last_action_end_us > self._last_supervised_us and self._last_frame_us > self._last_action_end_us)
            )

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "frame_seq": self._frame_seq,
                "changed_seq": self._changed_seq,
                "last_frame_us": self._last_frame_us,
                "last_changed_us": self._last_changed_us,
                "last_action_end_us": self._last_action_end_us,
            }


__all__ = ["EpochController", "EpochEvent", "FrameFreshnessGate", "monotonic_us"]
