"""Pluggable Aux VLM Watcher for Paper Table 4B Ablation (`guard_mode="aux_vlm"`).

Implements the exact same lifecycle interface as `CodeAsGuardEngine` (`on_episode_start`,
`on_stage_start`, `on_stage_end`, `tick_10hz`, `verify_post_stage`, `verify_speculative_commit`,
`stats`) so the unified engine can swap `<4 ms` local CPU Code-as-Guard for a cloud Aux VLM
watcher with zero control-loop branching, logging exact watcher latency and auxiliary token cost.
"""
from __future__ import annotations

import threading
import time
from typing import Any, Callable, Sequence

import numpy as np

from .vlm_client import UnifiedVLMClient, build_dual_strip_jpeg_b64, encode_rgb_jpeg_b64


_AUX_WATCHER_INSTRUCTIONS = (
    "You are a robot execution anomaly monitor. Inspect the reference vs current camera image. "
    "Return strictly JSON: {\"verdict\": \"CONTINUE\" | \"PREEMPT\", \"reason\": \"...\"}. "
    "Emit PREEMPT ONLY if a held object dropped, the target object was knocked/pushed away significantly, "
    "or a severe collision/spill occurred; otherwise return CONTINUE."
)


class AuxVLMWatcher:
    """Drop-in cloud VLM watcher replacement for Code-as-Guard (Paper Table 4B)."""

    def __init__(
        self,
        client: UnifiedVLMClient,
        *,
        model: str | None = None,
        min_interval_s: float = 1.8,
        min_remaining_s: float = 0.0,
    ) -> None:
        self.client = client
        self.model = str(model or client.fast_model)
        self.min_interval_s = max(0.5, float(min_interval_s))
        self.min_remaining_s = max(0.0, float(min_remaining_s))
        self.enabled = True
        self._lock = threading.RLock()
        self._task_name = ""
        self._instruction = ""
        self._active_epoch = 0
        self._active_label = ""
        self._pre_rgb: np.ndarray | None = None
        self._last_check_at = 0.0
        self._checks = 0
        self._aborts = 0
        self._aux_tokens = 0
        self._latencies_ms: list[float] = []
        self._events: list[dict[str, Any]] = []

    def on_episode_start(self, *, backend: str, task_name: str, instruction: str = "", init_rgb: np.ndarray | None = None) -> None:
        with self._lock:
            self._task_name = str(task_name or "")
            self._instruction = str(instruction or "")
            self._last_check_at = 0.0

    def on_stage_start(
        self,
        *,
        stage_epoch: int,
        stage_label: str,
        stage_code: str,
        start_arms: dict[str, Any] | None = None,
        start_state: dict[str, Any] | None = None,
        primary_rgb: np.ndarray | None = None,
        robot_mask: np.ndarray | None = None,
        is_speculative: bool = False,
    ) -> Any:
        with self._lock:
            self._active_epoch = int(stage_epoch)
            self._active_label = str(stage_label or "")
            self._pre_rgb = np.asarray(primary_rgb, dtype=np.uint8).copy() if primary_rgb is not None else None
        return None

    def on_stage_end(self) -> None:
        with self._lock:
            self._active_epoch = 0
            self._active_label = ""

    def consume_turn_cooldown(self) -> bool:
        return False

    def record_stage_progress_ok(self) -> None:
        pass

    def record_tcp_abort_ms(self, ms: float) -> None:
        pass

    def record_runtime_api_event(self, kind: str, payload: dict[str, Any] | None = None) -> None:
        pass

    def begin_speculative_window(self, **kwargs: Any) -> None:
        pass

    def verify_post_stage(self, **kwargs: Any) -> Any:
        from .guard import GuardVerdict
        return GuardVerdict(triggered=False)

    def verify_speculative_commit(self, **kwargs: Any) -> Any:
        from .guard import GuardVerdict
        return GuardVerdict(triggered=False)

    def tick_10hz(
        self,
        *,
        stage_epoch: int,
        primary_rgb: np.ndarray | None,
        state: dict[str, Any] | None,
        active_moves: dict[str, Any] | None = None,
        robot_mask: np.ndarray | None = None,
        anchor_registry: Any = None,
        project_fn: Callable[[Sequence[float]], tuple[float, float] | None] | None = None,
        active_spec_parent_id: str = "",
    ) -> Any:
        from .guard import GuardVerdict

        if primary_rgb is None:
            return GuardVerdict(triggered=False)
        now = time.monotonic()
        with self._lock:
            if int(stage_epoch) != self._active_epoch or (now - self._last_check_at) < self.min_interval_s:
                return GuardVerdict(triggered=False)
            self._last_check_at = now
            pre_rgb = self._pre_rgb
            lbl = self._active_label
            instr = self._instruction
        if self.min_remaining_s > 0.0 and isinstance(state, dict) and state.get("sim_rem_s") is not None:
            try:
                if float(state["sim_rem_s"]) < self.min_remaining_s:
                    return GuardVerdict(triggered=False, reason="time_budget_suppressed")
            except (TypeError, ValueError):
                pass
        img_b64 = (
            build_dual_strip_jpeg_b64(pre_rgb, primary_rgb, head_label="REF", wrist_label="CURRENT")
            if pre_rgb is not None
            else encode_rgb_jpeg_b64(primary_rgb, max_edge=512, quality=76)
        )
        t0 = time.perf_counter()
        fv = self.client.supervise_fast(
            instructions=_AUX_WATCHER_INSTRUCTIONS,
            prompt_text=f"Task: {instr[:200]}\nActive stage: {lbl}",
            image_b64=img_b64,
            model=self.model,
        )
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        toks = int((fv.usage or {}).get("total_tokens") or 0)
        with self._lock:
            self._checks += 1
            self._aux_tokens += toks
            self._latencies_ms.append(lat_ms)
            if fv.verdict == "PREEMPT":
                self._aborts += 1
                self._events.append({"ts": round(time.time(), 3), "verdict": fv.verdict, "reason": fv.reason, "lat_ms": lat_ms})
        if fv.verdict == "PREEMPT":
            return GuardVerdict(
                triggered=True,
                layer="aux_vlm",
                action="abort",
                reason=f"aux_vlm_preempt: {fv.reason}",
                metrics={"aux_model": self.model, "aux_tokens": toks, "latency_ms": lat_ms},
                cpu_ms=lat_ms,
            )
        return GuardVerdict(triggered=False, cpu_ms=lat_ms)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            arr = np.asarray(self._latencies_ms, dtype=np.float64) if self._latencies_ms else None
            return {
                "guard_enabled": True,
                "guard_mode": "aux_vlm",
                "aux_model": self.model,
                "aux_checks": self._checks,
                "guard_aborts_total": self._aborts,
                "aux_tokens_total": self._aux_tokens,
                "guard_cpu_ms_med": round(float(np.median(arr)), 2) if arr is not None else 0.0,
                "guard_cpu_ms_p95": round(float(np.percentile(arr, 95)), 2) if arr is not None else 0.0,
                "guard_events": list(self._events[-20:]),
            }


__all__ = ["AuxVLMWatcher"]
