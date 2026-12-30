"""Unified Serial & Streaming Guarded Execution Runtime (`GalbotRUAEngine`, Paper §§2-3).

Replaces 5,074 lines of legacy `skydive_v*` branches with a single clean engine driven by
the 5 orthogonal switches in `RunConfig`:
  - `execution_mode`: `streaming` | `serial` | `direct_eef`
  - `brain_mode`:     `tri_speed` | `l1_only` | `l2_only` | `fixed`
  - `kv_cache_mode`:  `shared_append_only` | `split_no_kv`
  - `guard_mode`:     `full_l0_l3` | `l1_only` | `l1_l2` | `aux_vlm` | `off`
  - `guard_min_remaining_s`: Eq. (4) time-budgeted rollback gate
"""
from __future__ import annotations

import ast
import base64
from dataclasses import dataclass
import io
import itertools
import json
import math
from pathlib import Path
import queue
import re
import threading
import time
import tokenize
from typing import Any, Callable, Sequence

from ..boundary import require_public
from ..config import RunConfig
from ..driver import (
    DEFAULT_MAX_IMAGE_EDGE,
    _build_live_start_now_diff_urls,
    _count_images_in_items,
    _extract_python_defs,
    _format_stage_commit_text,
    _is_physical_failure_output,
    _stage_notice,
    _stage_ready,
    build_responses_tools,
    format_tool_output,
)
from ..substrate.direct_eef import DirectEEFRunner
from .aux_watcher import AuxVLMWatcher
from .brain_router import BrainRouter, build_runtime_protocol, build_streaming_tool_tip
from .epoch import EpochController, FrameFreshnessGate
from .guard import CodeAsGuardEngine
from .session import SessionController
from .stage_parser import CodeStage, StreamingJsonCodeExtractor, StreamingPythonChunker
from .vlm_client import SlowStreamResult, UnifiedVLMClient, encode_rgb_jpeg_b64, usage_cache_stats


# ---------------------------------------------------------------------------
# AST Lookahead Safety Guards (zero-loss Cross-Turn Physics <-> TTFT overlap)
# ---------------------------------------------------------------------------

_ALLOWED_SAFE_RETRACT_ATTRS = frozenset({
    "home", "state", "image", "scene_diff",
    "max", "min", "abs", "array", "asarray", "norm", "round", "format",
})
_ALLOWED_SAFE_RETRACT_BUILTINS = frozenset({
    "print", "len", "round", "str", "repr", "abs", "max", "min", "getattr", "float", "int", "list", "tuple",
})
_RETRACT_LABEL_HINTS = ("home", "retract", "withdraw", "clear", "return", "lift clear", "back off")
_FORBIDDEN_RETRACT_TOKENS = (
    "close", "grasp", "pick", "place", "pour", "strike", "push", "hinge",
    "settle_contact", "guarded_push", "bimanual", "descend", "lower", "insert",
)
_SPEC_MEASUREMENT_TOKENS = (
    "back_project", "surface_profile", "ray_at_z", "segment", "preview_move",
    "locate", "probe", "scene_diff", ".show(", "views(",
)
_LOOKAHEAD_FORBIDDEN_TOKENS = (
    "back_project", "surface_profile", "ray_at_z", "triangulate", "segment",
    "preview_move", "locate", "probe", "scene_diff", ".show(", "views(",
    "display(", ".image(", "robo.anchor(", "def ", "class ", "while ",
    "settle_contact", "guarded_push", "pick_and_lift", "bimanual", "pour",
    "strike", "insert", "push", "press", "screw", "twist", "grasp", "close",
    "stop_on_contact=false", "stop_on_contact = false", "wait(", "idle(",
)
_OPTIMISTIC_SHOW_FORBIDDEN_TOKENS = tuple(
    t for t in _LOOKAHEAD_FORBIDDEN_TOKENS if t != ".show("
) + ("for ", "fit(", "prev(")
_OPTIMISTIC_SHOW_BAD_LABELS = (
    "inspect", "standoff", "aim", "survey", "scan", "wrist",
    "align", "check_grasp", "verify", "wait", "toast", "opponent",
)
_SHOW_CALL_RE = re.compile(r"\.show\s*\(([^)]*)\)")
_SAFE_HEAD_SHOW_ARGS = frozenset({
    "", '"cam_head"', "'cam_head'", "h", "head", '"head"', "'head'",
    '"agentview"', "'agentview'", '"external"', "'external'", '"main"', "'main'",
})
_LOOKAHEAD_TAIL_HINTS = (
    "home", "retract", "withdraw", "clear", "park", "return", "lift", "open",
    "release", "transit", "move_both", "move_to", "approach", "next", "reset",
    "back", "stage", "reposition", "origin", "standby", "pregrasp", "pre-grasp", "safe",
)
_LOOKAHEAD_MOTION_TOKENS = (
    "robo.home(", "robo.move_to(", "robo.move_tcp(", "robo.move_delta(",
    "robo.move_pose(", "robo.move_both(", "robo.move_dual(", "robo.navigate_to(",
    "robo.move_base(", "robo.set_gripper(", "robo.release(", "robo.set_hand(",
    "robo.grasp_hand(", "robo.place_and_retract(", "robo.pick_and_place(",
    "robo.intercept_and_pick(", "robo.press_button(",
)
_NON_MOTION_CALL_NAMES = frozenset({
    "print", "len", "str", "int", "float", "bool", "round", "abs", "min", "max",
    "sum", "list", "dict", "tuple", "set", "range", "enumerate", "zip", "sorted",
    "isinstance", "type", "repr", "format", "array", "asarray", "zeros", "ones",
    "norm", "sqrt", "sin", "cos", "atan2", "degrees", "radians", "clip", "sleep",
})
_CALL_NAME_RE = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(")


def _strip_python_comments(src: str) -> str:
    try:
        toks = [tok for tok in tokenize.generate_tokens(io.StringIO(src).readline) if tok.type != tokenize.COMMENT]
        return tokenize.untokenize(toks)
    except Exception:
        out = []
        for ln in src.splitlines():
            if "#" in ln and "'" not in ln and '"' not in ln:
                ln = ln.split("#", 1)[0]
            out.append(ln)
        return "\n".join(out)


def _is_open_only_set_gripper(call_node: ast.Call) -> bool:
    src_args = [ast.unparse(a).lower() for a in call_node.args]
    src_kw = {k.arg: ast.unparse(k.value).lower() for k in call_node.keywords if k.arg}
    if any("close" in s for s in src_args) or any("close" in s for s in src_kw.values()):
        return False
    return (
        any("open" in s or s == "-1" for s in src_args)
        or "open" in src_kw.get("command", "")
        or src_kw.get("command", "") == "-1"
    )


def is_safe_retract_stage(code: str, label: str = "") -> bool:
    src = (code or "").strip()
    if not src or len(src) > 650:
        return False
    low_src = src.lower()
    low_lbl = (label or "").lower()
    if ".show(" in low_src or "views(" in low_src:
        return False
    if any(tok in low_src for tok in _FORBIDDEN_RETRACT_TOKENS):
        return False
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return False
    has_home = False
    has_open = False
    has_move = False
    label_is_retract = any(h in low_lbl for h in _RETRACT_LABEL_HINTS)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Attribute):
                attr = fn.attr
                if attr == "home":
                    has_home = True
                elif attr == "set_gripper":
                    if not _is_open_only_set_gripper(node):
                        return False
                    has_open = True
                elif attr in ("move_to", "move_both", "move_pose", "move_dual"):
                    has_move = True
                elif attr not in _ALLOWED_SAFE_RETRACT_ATTRS:
                    return False
            elif isinstance(fn, ast.Name):
                if fn.id in _ALLOWED_SAFE_RETRACT_BUILTINS or fn.id in ("held", "tcp", "grip_open"):
                    continue
                if fn.id in ("mv", "lm", "rm", "dual", "lift", "retract"):
                    has_move = True
                    continue
                return False
            else:
                return False
    return has_home or (has_move and (label_is_retract or has_open))


def is_speculative_retract_stage(code: str, label: str = "", *, multi_stage: bool = False, allow_free_space: bool = True) -> bool:
    src = (code or "").strip()
    if not src:
        return False
    code_nc = _strip_python_comments(src).strip()
    if not code_nc:
        return False
    low = code_nc.lower()
    if any(tok in low for tok in _SPEC_MEASUREMENT_TOKENS) or "triangulate" in low:
        return False
    if is_safe_retract_stage(code_nc, label):
        return True
    max_len = 1050 if allow_free_space else 950
    if (not multi_stage and not allow_free_space) or len(code_nc) > max_len:
        return False
    if any(tok in low for tok in _LOOKAHEAD_FORBIDDEN_TOKENS):
        return False
    if "set_gripper" in low and (", 1)" in low or ",1)" in low or "close" in low):
        return False
    low_lbl = (label or "").lower()
    if "robo.home(" in low:
        return True
    has_motion_tok = any(tok in low for tok in _LOOKAHEAD_MOTION_TOKENS)
    if allow_free_space and has_motion_tok:
        if any(bad in low_lbl for bad in ("inspect", "aim", "wrist", "wait", "toast", "opponent")):
            return False
        return True
    if not any(h in low_lbl for h in _LOOKAHEAD_TAIL_HINTS):
        return False
    if has_motion_tok:
        return True
    calls = [m.group(1) for m in _CALL_NAME_RE.finditer(code_nc)]
    return any(c not in _NON_MOTION_CALL_NAMES for c in calls)


def is_optimistic_transit_show_stage(code: str, label: str = "", *, primary_camera: str = "cam_head") -> bool:
    src = (code or "").strip()
    if not src:
        return False
    code_nc = _strip_python_comments(src).strip()
    if not code_nc or len(code_nc) > 900:
        return False
    low = code_nc.lower()
    show_matches = _SHOW_CALL_RE.findall(low)
    if not show_matches:
        return False
    prim_low = str(primary_camera or "cam_head").strip().lower()
    safe_args = set(_SAFE_HEAD_SHOW_ARGS) | {f'"{prim_low}"', f"'{prim_low}'", prim_low}
    for raw_arg in show_matches:
        parts = [re.sub(r"\s+", "", p.strip()) for p in raw_arg.split(",") if p.strip()]
        cam_tok = ""
        for p in parts:
            if p.startswith(("fresh=", "step=")):
                continue
            if p.startswith("camera="):
                cam_tok = p.split("=", 1)[1]
            elif not cam_tok:
                cam_tok = p
            else:
                return False
        if cam_tok not in safe_args:
            return False
    if any(tok in low for tok in _OPTIMISTIC_SHOW_FORBIDDEN_TOKENS):
        return False
    if "set_gripper" in low and (", 1)" in low or ",1)" in low or "close" in low):
        return False
    if any(bad in (label or "").lower() for bad in _OPTIMISTIC_SHOW_BAD_LABELS):
        return False
    return any(tok in low for tok in _LOOKAHEAD_MOTION_TOKENS)


def evict_tool_output_images_zero_thrash(active: list[dict[str, Any]], *, max_images: int = 36, evict_count: int = 18) -> int:
    """Zero-thrash batch image eviction preserving byte-exact append-only KV prefixes."""
    locations: list[tuple[list[dict[str, Any]], int, bool]] = []
    for item in active:
        if not isinstance(item, dict):
            continue
        for field_name in ("output", "content"):
            parts = item.get(field_name)
            if not isinstance(parts, list):
                continue
            img_names: list[str] = []
            if parts and isinstance(parts[0], dict) and parts[0].get("type") == "input_text":
                try:
                    meta = json.loads(str(parts[0].get("text") or ""))
                    if isinstance(meta, dict) and isinstance(meta.get("images"), list):
                        img_names = [str(n) for n in meta["images"]]
                except Exception:
                    img_names = []
            img_pos = 0
            for idx, part in enumerate(parts):
                if isinstance(part, dict) and part.get("type") == "input_image":
                    nm = img_names[img_pos] if img_pos < len(img_names) else ""
                    prev_txt = str(parts[idx - 1].get("text") or "") if (idx > 0 and isinstance(parts[idx - 1], dict)) else ""
                    is_display = nm.startswith(("display_", "start_vs_now", "zoom_start_vs_now")) or ("start_vs_now" in prev_txt)
                    locations.append((parts, idx, is_display))
                    img_pos += 1
    if len(locations) <= max_images:
        return 0
    target_total = max(evict_count, len(locations) - max_images)
    evicted = 0
    evicted_set: set[tuple[int, int]] = set()
    display_locs = [(p, i) for p, i, is_d in locations if is_d]
    for parts_list, idx in (display_locs[:-6] if len(display_locs) > 6 else [])[:target_total]:
        parts_list[idx] = {"type": "input_text", "text": "[earlier transient display/crop image evicted for context budget]"}
        evicted_set.add((id(parts_list), idx))
        evicted += 1
    if evicted >= target_total:
        return evicted
    remaining = [(p, i) for p, i, _ in locations if (id(p), i) not in evicted_set]
    keep_early = 2 if len(remaining) > 10 else 0
    keep_recent = max(6, min(12, max_images - evict_count - keep_early))
    evictable = remaining[keep_early : max(keep_early, len(remaining) - keep_recent)]
    if not evictable:
        evictable = remaining[: max(1, len(remaining) - max_images)]
    for parts_list, idx in evictable[: max(0, target_total - evicted)]:
        parts_list[idx] = {"type": "input_text", "text": "[middle-history live image evicted for context budget; text measurements retained]"}
        evicted += 1
    return evicted


def _compact_arms_str(arms: dict[str, Any]) -> str:
    parts: list[str] = []
    for k, info in sorted((arms or {}).items()):
        if isinstance(info, dict):
            p = info.get("xyz") or info.get("pos") or info.get("tcp_pos")
            g = info.get("gripper")
            p_s = [round(float(v), 3) for v in p[:3]] if isinstance(p, (list, tuple)) and len(p) >= 3 else p
            parts.append(f"{k}: xyz={p_s} grip={g}")
    return "; ".join(parts) or "unknown"


@dataclass
class _StageExecRec:
    epoch_id: int
    turn_idx: int
    call_id: str
    stage_index: int
    label: str
    code: str
    status: str  # ok | error | interrupted | invalidated
    stdout: str = ""
    value: Any = None
    error: str | None = None
    elapsed_s: float = 0.0
    steps_used: int = 0
    terminal: bool = False
    episode_finished: bool = False
    phys_fail: bool = False
    hard_fail: str | None = None
    images: list[tuple[str, str]] | None = None


class GalbotRUAEngine:
    """Unified Serial, Streaming+Guard, and Direct-EEF(B) runtime across all 6 sims and 2 real robots."""

    def __init__(
        self,
        session: SessionController,
        client: UnifiedVLMClient,
        config: RunConfig | None = None,
        *,
        on_turn_cb: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.engine = session
        self.client = client
        self.config = (config or RunConfig()).validate()
        self.client.kv_cache_mode = self.config.kv_cache_mode
        self.cap = self.engine.adapter.capability
        self.router = BrainRouter(self.config, self.cap, model_name=self.client.slow_model)
        self.on_turn_cb = on_turn_cb

        self.enable_streaming_chunking = self.config.streaming_chunking_enabled
        self.enable_speculative_overlap = self.config.speculative_overlap_enabled
        self.enable_code_as_guard = self.config.guard_enabled or self.config.aux_watcher_enabled

        _guard_audit = Path(self.engine.out_dir) / "guard_audit" if getattr(self.engine, "out_dir", None) else None
        if self.config.aux_watcher_enabled:
            self._guard: Any = AuxVLMWatcher(
                self.client,
                model=self.config.aux_model,
                min_remaining_s=self.config.guard_min_remaining_s,
            )
        else:
            self._guard = CodeAsGuardEngine(
                enabled=self.config.guard_enabled,
                guard_mode=self.config.guard_mode,
                min_remaining_s=self.config.guard_min_remaining_s,
                audit_dir=_guard_audit,
            )
            if self.config.guard_enabled and hasattr(self.engine.adapter, "bind_guard_api"):
                try:
                    self.engine.adapter.bind_guard_api(self._guard)
                except Exception:
                    pass

        self.max_turns = self.config.max_turns
        self.wall_budget_s = self.config.wall_budget_s
        self.cell_timeout_s = self.config.cell_timeout_s
        if self.config.cell_max_wall_s is not None:
            self.cell_max_wall_s = float(self.config.cell_max_wall_s)
        elif self.cell_timeout_s < 10.0:
            self.cell_max_wall_s = max(self.cell_timeout_s * 3.0, self.cell_timeout_s)
        else:
            self.cell_max_wall_s = max(self.cell_timeout_s * 2.5, 360.0)
        self.max_live_images = max(12, int(self.config.max_live_images))
        self.evict_live_images = max(4, int(self.config.evict_live_images))
        self.official_demo_root = Path(self.config.official_demo_root) if self.config.official_demo_root else None

        st = self.engine.state_dict()
        self.task_name = str(st.get("task") or "")
        self.instruction = str(st.get("instruction") or "")
        self.backend_name = str(st.get("backend") or self.cap.benchmark)

        if self.config.enable_first_finish_audit is None:
            adapter_audit = getattr(self.engine.adapter, "default_enable_first_finish_audit", None)
            self.enable_first_finish_audit = bool(adapter_audit) if adapter_audit is not None else (self.backend_name != "synthetic-preview")
        else:
            self.enable_first_finish_audit = bool(self.config.enable_first_finish_audit)

        self.epoch = EpochController(initial_directive=self.instruction)
        self.freshness = FrameFreshnessGate(static_l1_threshold=1.4)
        self._initial_head_b64: str | None = None
        self._demos_loaded_count = 0

        self._lock = threading.RLock()
        self._stop_ev = threading.Event()
        self._call_done_cond = threading.Condition(self._lock)
        self._stage_q: queue.Queue[tuple[int, int, str, CodeStage] | None] = queue.Queue()

        self._running = False
        self._started_at: float | None = None
        self._ended_at: float | None = None
        self._phase = "IDLE"
        self._last_turn_phys_fail = False
        self._last_turn_hard_fail = False
        self._last_error: str | None = None
        self._final_verdict: dict[str, Any] | None = None

        self._call_dispatched: dict[str, int] = {}
        self._call_completed: dict[str, int] = {}
        self._call_records: dict[str, list[_StageExecRec]] = {}
        self._call_last_stage: dict[str, CodeStage] = {}
        self._call_finished_at: dict[str, float] = {}
        self._spec_parent_call_id = ""
        self._active_wait_call_id = ""
        self._pre_end_signal: dict[str, Any] | None = None

        self._active_stage_epoch = 0
        self._active_stage_turn = -1
        self._active_stage_call_id = ""
        self._active_stage_label = ""
        self._active_stage_code = ""
        self._active_stage_started_at = 0.0
        self._active_stage_last_steps = 0
        self._active_stage_last_progress_at = 0.0
        self._active_stage_start_arms: dict[str, Any] = {}
        self._streaming_call_id = ""
        self._last_preempt_source = ""
        self._last_preempt_reason = ""

        # Telemetry
        self._slow_turns = 0
        self._stages_streamed = 0
        self._stages_executed = 0
        self._stages_invalidated = 0
        self._streamed_overlap_hits = 0
        self._spec_overlap_attempts = 0
        self._spec_overlap_hits = 0
        self._spec_overlap_aborts = 0
        self._spec_overlap_saved_s = 0.0
        self._cycle_detections = 0
        self._steers_applied = 0
        self._finish_guard_blocks = 0
        self._finish_verified = False
        self._evicted_images = 0
        self._stage_commits = 0
        self._preempts = 0
        self._cell_timeout_preempts = 0
        self._slow_tokens = 0
        self._input_tokens = 0
        self._cached_tokens = 0
        self._fresh_input_tokens = 0
        self._reasoning_tokens = 0
        self._t_physics_exec_s = 0.0
        self._slow_ttfts: list[float] = []
        self._effort_counts: dict[str, int] = {}
        self._threads: list[threading.Thread] = []
        self._trace_path = Path(self.engine.out_dir) / "galbot_rua_trace.jsonl" if getattr(self.engine, "out_dir", None) else None
        self.epoch.add_preempt_listener(self._on_epoch_preempt)

    def _trace(self, kind: str, payload: dict[str, Any]) -> None:
        rec = {
            "ts": round(time.time(), 3),
            "elapsed_s": round(time.monotonic() - self._started_at, 3) if self._started_at else 0.0,
            "epoch": self.epoch.epoch_id,
            "execution_mode": self.config.execution_mode,
            "kind": kind,
            **payload,
        }
        if self._trace_path is not None:
            try:
                self._trace_path.parent.mkdir(parents=True, exist_ok=True)
                with self._trace_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            except Exception:
                pass

    def _on_epoch_preempt(self, new_epoch: int, reason: str) -> None:
        dropped = 0
        while True:
            try:
                item = self._stage_q.get_nowait()
            except queue.Empty:
                break
            if item is None:
                continue
            stg_ep, stg_turn, cid, stg = item
            if stg_ep < new_epoch:
                dropped += 1
                with self._lock:
                    self._stages_invalidated += 1
                    self._call_records.setdefault(cid, []).append(
                        _StageExecRec(
                            epoch_id=stg_ep, turn_idx=stg_turn, call_id=cid, stage_index=stg.index,
                            label=stg.label, code=stg.code, status="invalidated", error=f"Dropped on preempt ({reason})",
                        )
                    )
                    self._call_completed[cid] = self._call_completed.get(cid, 0) + 1
                    self._call_done_cond.notify_all()
            else:
                self._stage_q.put(item)
                break
        with self._lock:
            self._call_done_cond.notify_all()
        self._trace("epoch_preempt", {"new_epoch": new_epoch, "reason": reason, "dropped_queued": dropped})

    def run_blocking(self) -> dict[str, Any]:
        """Run one full episode synchronously and return the final status & verdict dictionary."""
        if self.config.is_direct_eef:
            runner = DirectEEFRunner(self.engine.adapter, self.client, self.config, out_dir=self.engine.out_dir)
            res = runner.run()
            with self._lock:
                self._final_verdict = dict(res.get("verdict") or {})
                self._phase = "FINISHED"
            return res
        self.start()
        self.join()
        return self.status_dict()

    def start(self) -> dict[str, Any]:
        with self._lock:
            if self._running:
                return self.status_dict()
            self._running = True
            self._started_at = time.monotonic()
            self._ended_at = None
            self._phase = "PLANNING"
            self._stop_ev.clear()

        self._guard.on_episode_start(
            backend=self.backend_name,
            task_name=self.task_name,
            instruction=self.instruction,
        )
        self._trace("episode_start", {
            "task": self.task_name,
            "backend": self.backend_name,
            "capability": {
                "sensor_modality": self.cap.sensor_modality,
                "clock_mode": self.cap.clock_mode,
                "embodiment": self.cap.embodiment,
            },
            "config": self.config.to_dict(),
        })
        for nm, fn in (("rua-frame", self._frame_loop), ("rua-exec", self._exec_loop), ("rua-ctrl", self._control_loop)):
            th = threading.Thread(target=fn, name=f"{nm}-{self.engine.session_id}", daemon=True)
            self._threads.append(th)
            th.start()
        return self.status_dict()

    def stop(self, reason: str = "stopped_by_user") -> dict[str, Any]:
        self._stop_ev.set()
        self.epoch.preempt(reason)
        try:
            self.engine.halt()
        except Exception:
            pass
        try:
            self._stage_q.put_nowait(None)
        except Exception:
            pass
        with self._lock:
            self._call_done_cond.notify_all()
        cur = threading.current_thread()
        for th in list(self._threads):
            if th is not cur and th.is_alive():
                th.join(timeout=3.0)
        with self._lock:
            self._running = False
            if self._ended_at is None:
                self._ended_at = time.monotonic()
            if self._phase not in ("FINISHED", "ERROR"):
                self._phase = "STOPPED"
        return self.status_dict()

    def join(self, timeout: float | None = None) -> None:
        deadline = (time.monotonic() + timeout) if timeout is not None else None
        for th in list(self._threads):
            rem = None if deadline is None else max(0.0, deadline - time.monotonic())
            if th.is_alive():
                th.join(timeout=rem)

    def status_dict(self) -> dict[str, Any]:
        with self._lock:
            now = self._ended_at if self._ended_at is not None else time.monotonic()
            elapsed = round(now - self._started_at, 2) if self._started_at else 0.0
            avg_ttft = round(sum(self._slow_ttfts) / len(self._slow_ttfts), 2) if self._slow_ttfts else None
            cache_pct = round(100.0 * self._cached_tokens / self._input_tokens, 1) if self._input_tokens > 0 else 0.0
            return {
                "running": self._running,
                "execution_mode": self.config.execution_mode,
                "brain_mode": self.config.brain_mode,
                "kv_cache_mode": self.config.kv_cache_mode,
                "guard_mode": self.config.guard_mode,
                "sensor_modality": self.cap.sensor_modality,
                "embodiment": self.cap.embodiment,
                "phase": self._phase,
                "epoch": self.epoch.epoch_id,
                "elapsed_s": elapsed,
                "model": self.client.slow_model,
                "turns": self._slow_turns,
                "effort_counts": dict(self._effort_counts),
                "stages_streamed": self._stages_streamed,
                "stages_executed": self._stages_executed,
                "stages_invalidated": self._stages_invalidated,
                "streamed_overlap_hits": self._streamed_overlap_hits,
                "spec_overlap_attempts": self._spec_overlap_attempts,
                "spec_overlap_hits": self._spec_overlap_hits,
                "spec_overlap_aborts": self._spec_overlap_aborts,
                "spec_overlap_saved_s": round(self._spec_overlap_saved_s, 3),
                "cycle_detections": self._cycle_detections,
                "steers_applied": self._steers_applied,
                "finish_guard_blocks": self._finish_guard_blocks,
                "evicted_images": self._evicted_images,
                "compactions": self._stage_commits,
                "preempts": self._preempts,
                "cell_timeout_preempts": self._cell_timeout_preempts,
                "avg_ttft_s": avg_ttft,
                "total_tokens": self._slow_tokens,
                "input_tokens": self._input_tokens,
                "cached_tokens": self._cached_tokens,
                "fresh_input_tokens": self._fresh_input_tokens,
                "cache_hit_pct": cache_pct,
                "reasoning_tokens": self._reasoning_tokens,
                "physics_exec_s": round(self._t_physics_exec_s, 3),
                "guard_stats": self._guard.stats(),
                "sse_active_aborts": int(getattr(self.client, "sse_active_aborts", 0)),
                "verdict": self._final_verdict,
                "error": self._last_error,
            }

    def _primary_camera_and_frame(self) -> tuple[str, Any, Any]:
        prim_cam = str(self.cap.primary_camera or getattr(self.engine.adapter, "primary_camera", "cam_head"))
        head = None
        mask = None
        try:
            try:
                frames = self.engine.adapter.latest_frames(primary_only=True)
            except TypeError:
                frames = self.engine.adapter.latest_frames()
            head = frames.get(prim_cam)
            if head is None and frames:
                head = next(iter(frames.values()))
        except Exception:
            head = None
        if head is not None and hasattr(self.engine.adapter, "robot_mask"):
            try:
                mask = self.engine.adapter.robot_mask(prim_cam)
            except Exception:
                mask = None
        return prim_cam, head, mask

    def _abort_streams_timed(self) -> tuple[int, float]:
        t0 = time.perf_counter()
        try:
            n = int(self.client.abort_active_streams() or 0)
        except Exception:
            n = 0
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if n > 0 and self.enable_code_as_guard:
            self._guard.record_tcp_abort_ms(dt_ms)
        return n, dt_ms

    def _project_world_fn(self) -> Callable[[Sequence[float]], tuple[float, float] | None] | None:
        fn = getattr(self.engine.adapter, "project_world_to_pixel", None)
        return fn if callable(fn) else None

    # ------------------------------------------------------------------
    # Thread 1: 10 Hz Frame Sampler + Code-as-Guard / AuxVLMWatcher + Timeout Watchdog
    # ------------------------------------------------------------------

    def _frame_loop(self) -> None:
        while not self._stop_ev.is_set():
            _, head, head_mask = self._primary_camera_and_frame()
            try:
                self.freshness.observe_frame(head)
            except Exception:
                pass
            with self._lock:
                act_ep = self._active_stage_epoch
                act_t0 = self._active_stage_started_at
                act_prog_t0 = self._active_stage_last_progress_at or act_t0
                act_last_steps = self._active_stage_last_steps
                act_lbl = self._active_stage_label
                act_spec_pid = self._spec_parent_call_id
                phase_now = self._phase

            if act_ep > 0 and act_t0 > 0.0 and phase_now == "EXECUTING":
                now_m = time.monotonic()
                st_poll: dict[str, Any] = {}
                try:
                    st_poll = self.engine.state_dict()
                    cur_steps = int(st_poll.get("steps_used") or 0)
                    if cur_steps > act_last_steps:
                        with self._lock:
                            if self._active_stage_epoch == act_ep and cur_steps > self._active_stage_last_steps:
                                self._active_stage_last_steps = cur_steps
                                self._active_stage_last_progress_at = now_m
                        act_prog_t0 = now_m
                except Exception:
                    pass
                total_age = now_m - act_t0
                stall_age = now_m - act_prog_t0
                if (stall_age > self.cell_timeout_s or total_age > self.cell_max_wall_s) and self.epoch.permits(act_ep):
                    why = f"single-cell timeout (stall={stall_age:.1f}s, total={total_age:.1f}s) in '{act_lbl}'"
                    with self._lock:
                        self._cell_timeout_preempts += 1
                        self._preempts += 1
                        self._last_preempt_source = "cell_timeout"
                        self._last_preempt_reason = why
                    self.epoch.preempt(f"timeout: {why}")
                    self._abort_streams_timed()
                    try:
                        self.engine.halt()
                    except Exception:
                        pass
                elif self.enable_code_as_guard and self.epoch.permits(act_ep):
                    try:
                        active_moves = self.engine.adapter.active_moves()
                    except Exception:
                        active_moves = {}
                    anchor_reg = self.engine.adapter.anchor_registry() if hasattr(self.engine.adapter, "anchor_registry") else None
                    try:
                        gv = self._guard.tick_10hz(
                            stage_epoch=act_ep,
                            primary_rgb=head,
                            state=(st_poll or self.engine.state_dict()),
                            active_moves=active_moves,
                            robot_mask=head_mask,
                            anchor_registry=anchor_reg,
                            project_fn=self._project_world_fn(),
                            active_spec_parent_id=act_spec_pid,
                        )
                    except Exception:
                        gv = None
                    if gv is not None and gv.triggered and self.epoch.permits(act_ep):
                        if gv.action == "rebind" and gv.arm and gv.dxyz:
                            try:
                                s_res = self.engine.steer(gv.arm, gv.dxyz, reason=gv.reason)
                                if s_res.get("ok"):
                                    with self._lock:
                                        self._steers_applied += 1
                                    self._trace("guard_rebind", {"arm": gv.arm, "dxyz": gv.dxyz, "reason": gv.reason, "cpu_ms": gv.cpu_ms})
                            except Exception:
                                pass
                        elif gv.action == "abort" and self.epoch.permits(act_ep):
                            why = gv.reason or f"guard:{gv.layer}"
                            with self._lock:
                                self._preempts += 1
                                self._last_preempt_source = f"guard:{gv.layer}"
                                self._last_preempt_reason = why
                            self.epoch.preempt(f"guard[{gv.layer}]: {why}")
                            n_ab, ab_ms = self._abort_streams_timed()
                            self._trace("guard_abort", {"layer": gv.layer, "arm": gv.arm, "label": act_lbl, "reason": why, "cpu_ms": gv.cpu_ms, "tcp_abort_count": n_ab, "tcp_abort_ms": round(ab_ms, 2)})
                            try:
                                self.engine.halt()
                            except Exception:
                                pass
            self._stop_ev.wait(0.10)

    # ------------------------------------------------------------------
    # Thread 2: FIFO Stage Executor
    # ------------------------------------------------------------------

    def _exec_loop(self) -> None:
        while not self._stop_ev.is_set():
            try:
                item = self._stage_q.get(timeout=0.15)
            except queue.Empty:
                continue
            if item is None:
                break
            stage_epoch, turn_idx, call_id, stg = item
            if not self.epoch.permits(stage_epoch):
                with self._lock:
                    self._stages_invalidated += 1
                    self._call_records.setdefault(call_id, []).append(
                        _StageExecRec(
                            epoch_id=stage_epoch, turn_idx=turn_idx, call_id=call_id, stage_index=stg.index,
                            label=stg.label, code=stg.code, status="invalidated", error="Stale epoch before dispatch",
                        )
                    )
                    self._call_completed[call_id] = self._call_completed.get(call_id, 0) + 1
                    self._call_done_cond.notify_all()
                continue

            st_before = self.engine.state_dict()
            steps_before = int(st_before.get("steps_used") or 0)
            arms_before = dict(st_before.get("arms") or {})
            now_start = time.monotonic()
            with self._lock:
                self._active_stage_epoch = stage_epoch
                self._active_stage_turn = turn_idx
                self._active_stage_call_id = call_id
                self._active_stage_label = stg.label
                self._active_stage_code = stg.code
                self._active_stage_started_at = now_start
                self._active_stage_last_steps = steps_before
                self._active_stage_last_progress_at = now_start
                self._active_stage_start_arms = arms_before
                self._phase = "EXECUTING"

            pre_rgb_g = None
            if self.enable_code_as_guard:
                _, pre_rgb_g, pre_mask_g = self._primary_camera_and_frame()
                with self._lock:
                    is_spec_stg = (self._spec_parent_call_id == call_id)
                self._guard.on_stage_start(
                    stage_epoch=stage_epoch, stage_label=stg.label, stage_code=stg.code,
                    start_arms=arms_before, start_state=st_before, primary_rgb=pre_rgb_g,
                    robot_mask=pre_mask_g, is_speculative=is_spec_stg,
                )

            t0 = time.monotonic()
            res = self.engine.submit_code(stg.code, wait=True, preempt=False)
            dt = round(time.monotonic() - t0, 3)
            if self.enable_code_as_guard:
                self._guard.on_stage_end()
            self.freshness.mark_action_completed()

            stdout = str(res.get("stdout") or "")
            err = res.get("error")
            interrupted = bool(res.get("interrupted"))
            raw_imgs = list(res.get("images") or [])
            img_names = list(res.get("image_names") or [])
            stage_images: list[tuple[str, str]] = []
            for idx_i, b64_s in enumerate(raw_imgs):
                if isinstance(b64_s, (bytes, bytearray)) and b64_s:
                    b64_s = base64.b64encode(bytes(b64_s)).decode("ascii")
                if isinstance(b64_s, str) and b64_s:
                    stage_images.append((str(img_names[idx_i]) if idx_i < len(img_names) else f"show_{idx_i}.png", b64_s))

            status = "interrupted" if (interrupted or not self.epoch.permits(stage_epoch)) else ("error" if err else "ok")
            st_after = self.engine.state_dict()
            steps_after = int(st_after.get("steps_used") or steps_before)
            stage_steps = max(0, steps_after - steps_before)
            term_flag = ((bool(res.get("terminal")) or bool(res.get("episode_finished"))) and not interrupted) or bool(st_after.get("episode_over"))

            ep_finished_verdict: dict[str, Any] | None = None
            if term_flag:
                v_after = dict(st_after.get("verdict") or {})
                if "score" not in v_after and "success" not in v_after:
                    try:
                        v_after = dict(self.engine.finish() or {})
                    except Exception:
                        v_after = v_after or {"finished": True}
                ep_finished_verdict = v_after or {"finished": True}

            rec = _StageExecRec(
                epoch_id=stage_epoch, turn_idx=turn_idx, call_id=call_id, stage_index=stg.index,
                label=stg.label, code=stg.code, status=status, stdout=stdout, value=res.get("value"),
                error=str(err) if err else None, elapsed_s=dt, steps_used=stage_steps, terminal=term_flag,
                episode_finished=bool(res.get("episode_finished")) or bool(st_after.get("episode_over")),
                phys_fail=bool(res.get("phys_fail")),
                hard_fail=(str(res["hard_fail"]) if res.get("hard_fail") else None),
                images=stage_images or None,
            )

            should_preempt_err = False
            should_preempt_spec = False
            spec_abort_reason = ""
            stdout_phys_fail = _is_physical_failure_output({"ok": status == "ok", "stdout": stdout})
            # Iter 2: distinguish genuine hard/physical failures from incidental stdout strings on `status == "ok"` stages
            # so exploratory `track_velocity`/`locate` prints never trigger false `spec_abort` rollbacks!
            spec_hard_fail = (status != "ok") or rec.phys_fail or bool(rec.hard_fail) or term_flag
            rec_any_fail = spec_hard_fail or stdout_phys_fail

            with self._lock:
                self._stages_executed += 1
                self._t_physics_exec_s += dt
                self._active_stage_epoch = 0
                self._active_stage_call_id = ""
                self._active_stage_label = ""
                self._active_stage_code = ""
                self._active_stage_started_at = 0.0
                self._call_records.setdefault(call_id, []).append(rec)
                next_comp = self._call_completed.get(call_id, 0) + 1
                disp_for_call = self._call_dispatched.get(call_id, 0)
                if next_comp >= disp_for_call and self._streaming_call_id != call_id:
                    self._call_finished_at[call_id] = time.monotonic()
                has_more_for_call = (next_comp < disp_for_call) or (self._streaming_call_id == call_id)
                is_spec_parent = (self._spec_parent_call_id == call_id)
                if is_spec_parent and not has_more_for_call:
                    self._spec_parent_call_id = ""
                    if spec_hard_fail and self.epoch.permits(stage_epoch):
                        should_preempt_spec = True
                        spec_abort_reason = f"speculative stage failed in '{stg.label}' (status={status})"
                        self._last_preempt_source = "spec_abort"
                        self._last_preempt_reason = spec_abort_reason

                post_guard_verdict = None
                if (
                    self.config.guard_enabled
                    and not should_preempt_spec
                    and ep_finished_verdict is None
                    and status == "ok"
                    and not rec.hard_fail
                    and self.epoch.permits(stage_epoch)
                ):
                    _, post_rgb_g, _ = self._primary_camera_and_frame()
                    post_guard_verdict = self._guard.verify_post_stage(
                        stage_label=stg.label, stage_code=stg.code, start_arms=arms_before,
                        end_arms=dict(st_after.get("arms") or {}), stage_steps=stage_steps,
                        status=status, phys_fail=bool(rec.phys_fail or stdout_phys_fail),
                        terminal=term_flag, has_more_for_call=has_more_for_call,
                        is_spec_parent=is_spec_parent, pre_rgb=pre_rgb_g, post_rgb=post_rgb_g, end_state=st_after,
                    )
                if post_guard_verdict is not None and post_guard_verdict.triggered:
                    should_preempt_err = True
                    rec_any_fail = True
                    rec.hard_fail = post_guard_verdict.reason
                    rec.stdout = f"{rec.stdout.rstrip()}\n[Code-as-Guard Post-Grasp Prune] {post_guard_verdict.reason}\n"
                    self._preempts += 1
                    self._last_preempt_source = "guard:prop"
                    self._last_preempt_reason = post_guard_verdict.reason
                elif not should_preempt_spec and ep_finished_verdict is None and (status == "error" or bool(rec.hard_fail)) and has_more_for_call and self.epoch.permits(stage_epoch):
                    should_preempt_err = True
                    self._last_preempt_source = "local_watchdog"
                    self._last_preempt_reason = str(err or rec.hard_fail or "stage failed")[:160]

                if ep_finished_verdict is not None:
                    self._final_verdict = ep_finished_verdict
                    self._phase = "FINISHED"
                elif self._phase == "EXECUTING":
                    self._phase = "PLANNING"
                if not should_preempt_err and not should_preempt_spec:
                    self._call_completed[call_id] = next_comp
                    self._call_done_cond.notify_all()

            if self.enable_code_as_guard and (not rec_any_fail) and stage_steps > 0:
                self._guard.record_stage_progress_ok()
            if should_preempt_spec:
                if self.epoch.permits(stage_epoch):
                    self.epoch.preempt(f"spec_abort: {spec_abort_reason}")
                    self._abort_streams_timed()
                with self._lock:
                    self._call_completed[call_id] = self._call_completed.get(call_id, 0) + 1
                    self._call_done_cond.notify_all()
            elif should_preempt_err:
                if self.epoch.permits(stage_epoch):
                    self.epoch.preempt(f"watchdog: {self._last_preempt_reason}")
                    self._abort_streams_timed()
                with self._lock:
                    self._call_completed[call_id] = self._call_completed.get(call_id, 0) + 1
                    self._call_done_cond.notify_all()

    # ------------------------------------------------------------------
    # Pre-End / Pre-Approach Fresh-Frame Lookahead Hook
    # ------------------------------------------------------------------

    @staticmethod
    def _stage_has_motion_loop(code_src: str) -> bool:
        try:
            tree = ast.parse(code_src or "")
        except Exception:
            return False
        motion_names = {"pick_and_place", "intercept_and_pick", "press_button", "move_pose", "move_delta", "move_dual", "move_to", "move_both", "set_gripper", "release", "grasp_hand", "set_hand"}
        for node in ast.walk(tree):
            if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call):
                        fn = sub.func
                        nm = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
                        if nm in motion_names:
                            return True
        return False

    @staticmethod
    def _is_pure_pre_approach_stage(code_src: str) -> bool:
        code_nc = _strip_python_comments(code_src or "").strip()
        if not code_nc or len(code_nc) > 480:
            return False
        low = code_nc.lower()
        forbidden = (".show(", "set_gripper(", "release(", "wait(", "sleep(", "pick_and_place(", "pick_and_lift(", "place_and_retract(", "intercept_and_place(", "intercept_and_pick(", "dual_pick_and_place(", "stabilize_and_act(", "pour_until(", "titrate_pulse(", "press_button(", "clear_obstacle(", "robo.close", "grasp_hand('pinch'", 'grasp_hand("pinch"', "grasp_hand('power'", 'grasp_hand("power"', "grasp_hand('close'", 'grasp_hand("close"')
        if any(tok in low for tok in forbidden):
            return False
        try:
            tree = ast.parse(code_nc)
        except Exception:
            return False
        move_attrs = {"move_pose", "move_dual", "move_delta", "move_to", "move_both"}
        move_calls = 0
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.For, ast.AsyncFor, ast.While)):
                return False
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in move_attrs:
                move_calls += 1
        return move_calls == 1

    def _bind_pre_end_lookahead_hook(self) -> None:
        robo_obj = getattr(self.engine.adapter, "robo", None)
        if robo_obj is not None and hasattr(robo_obj, "_pre_end_cb"):
            robo_obj._pre_end_cb = self.signal_pre_end_lookahead
        if robo_obj is not None and hasattr(robo_obj, "_enable_pre_approach_lookahead"):
            robo_obj._enable_pre_approach_lookahead = bool(self.enable_speculative_overlap and self.cap.is_realtime)
        if robo_obj is not None and hasattr(robo_obj, "_fast_freespace_substeps"):
            robo_obj._fast_freespace_substeps = bool(self.config.is_streaming and self.cap.is_realtime)
        if robo_obj is not None and hasattr(robo_obj, "_v7_embodiment_contracts"):
            robo_obj._v7_embodiment_contracts = bool(self.cap.benchmark == "ruabench")

    def signal_pre_end_lookahead(
        self,
        *,
        rgb: Any = None,
        note: str = "",
        camera: str = "main",
        kind: str = "pre_end",
        target_xyz: Sequence[float] | None = None,
    ) -> bool:
        if not (self.enable_speculative_overlap and self.config.enable_pre_end_lookahead):
            return False
        kind_norm = str(kind or "pre_end").strip().lower()
        with self._lock:
            cid = self._active_wait_call_id
            if not cid or self._phase == "FINISHED" or self._stop_ev.is_set() or self._pre_end_signal is not None or self._spec_parent_call_id:
                return False
            disp = self._call_dispatched.get(cid, 0)
            comp = self._call_completed.get(cid, 0)
            if disp <= 0 or comp != disp - 1 or self._active_stage_call_id != cid:
                return False
            raw_code = self._active_stage_code or ""
            if self._stage_has_motion_loop(raw_code):
                return False
            if kind_norm == "pre_approach":
                if self._slow_turns > 1 and disp < 2:
                    return False
                if not self._is_pure_pre_approach_stage(raw_code):
                    return False
            live_stdout = self.engine.adapter.peek_live_stdout() if hasattr(self.engine.adapter, "peek_live_stdout") else ""
            self._pre_end_signal = {
                "call_id": cid, "rgb": rgb, "note": str(note or kind_norm), "camera": str(camera or self.cap.primary_camera),
                "kind": kind_norm, "target_xyz": list(target_xyz) if target_xyz is not None else None,
                "live_stdout": str(live_stdout or "").strip(), "ts": time.monotonic(),
            }
            self._call_done_cond.notify_all()
            return True

    # ------------------------------------------------------------------
    # Vision & Tool-Output Helpers
    # ------------------------------------------------------------------

    def _capture_live_views(
        self,
        *,
        primary_only: bool = False,
        max_edge: int | None = None,
        prefetched_frames: dict[str, Any] | None = None,
    ) -> tuple[dict[str, str], list[dict[str, Any]]]:
        if prefetched_frames is not None:
            frames = prefetched_frames
        elif primary_only:
            try:
                frames = self.engine.adapter.latest_frames(primary_only=True)
            except TypeError:
                frames = self.engine.adapter.latest_frames()
        else:
            frames = self.engine.adapter.latest_frames()
        views_b64: dict[str, str] = {}
        parts: list[dict[str, Any]] = []
        edge = int(max_edge) if max_edge is not None else DEFAULT_MAX_IMAGE_EDGE
        order = self.engine.adapter.audit_camera_order()
        if primary_only and order:
            order = order[:1]
        for cam_key, fname in order:
            rgb = frames.get(cam_key)
            if rgb is not None:
                jb64 = encode_rgb_jpeg_b64(rgb, max_edge=edge, quality=90)
                if jb64:
                    views_b64[fname] = jb64
                    parts.extend([
                        {"type": "input_text", "text": fname},
                        {"type": "input_image", "image_url": f"data:image/jpeg;base64,{jb64}"},
                    ])
        return views_b64, parts

    def _build_direct_demo_prefix_parts(self) -> list[dict[str, Any]]:
        if not self.cap.supports_demos or self.official_demo_root is None or not self.official_demo_root.is_dir():
            return []
        try:
            from ..demo.official_reader import OfficialDemoSession
        except Exception:
            return []
        _, head_rgb, _ = self._primary_camera_and_frame()
        try:
            demo_session = OfficialDemoSession(
                demo_root=self.official_demo_root, task_name=self.task_name or None,
                official_instruction=self.instruction, episode_started=True,
                storyboard_frames=12, grid_cols=3, grid_rows=2, tile_edge=224, endpoint_edge=448,
            )
            overview = demo_session.build_initial_overview(live_head_rgb=head_rgb)
        except Exception:
            return []
        if overview.get("status") != "ok" or not overview.get("images_b64"):
            return []
        n_demos = int(overview.get("demos_loaded") or len(overview.get("demos_loaded_ids") or []))
        self._demos_loaded_count = n_demos
        parts: list[dict[str, Any]] = [{
            "type": "input_text",
            "text": f"OFFICIAL DEMONSTRATION VISUAL REFERENCE ({n_demos} demos loaded; official instruction takes precedence):\n{overview.get('summary_text') or ''}",
        }]
        for idx_im, b64 in enumerate(list(overview.get("images_b64") or [])[:3]):
            parts.append({"type": "input_text", "text": f"official_demo_ref_{idx_im + 1}.jpg"})
            parts.append({"type": "input_image", "image_url": f"data:image/jpeg;base64,{b64}"})
        return parts

    def _build_verify_finish_output(self, *, lightweight_online: bool = False, sim_time_s: float | None = None, max_sim_time_s: float | None = None) -> tuple[dict[str, Any], list[str]]:
        if lightweight_online:
            prim_cam, head_rgb, _ = self._primary_camera_and_frame()
            img_names: list[str] = []
            img_vals: list[str] = []
            if head_rgb is not None:
                b64 = encode_rgb_jpeg_b64(head_rgb, max_edge=768, quality=88)
                if b64:
                    img_names.append(f"{prim_cam}.jpg")
                    img_vals.append(b64)
            rem_s = max(0.0, max_sim_time_s - sim_time_s) if (max_sim_time_s and sim_time_s is not None) else None
            clock_str = f" (sim_time={sim_time_s:.1f}s/{max_sim_time_s:.0f}s, {rem_s:.1f}s remaining)" if rem_s is not None else ""
            return {
                "status": "finish_verification_required",
                "images": img_names,
                "message": (
                    f"FINAL VISUAL CHECK{clock_str}: Inspect the live view against every requirement. "
                    "If ALL goal conditions are satisfied, immediately call `finish(status='success')` again; "
                    "only if a visible sub-goal is still incomplete, fix it with `python`."
                ),
            }, img_vals
        views_b64, _ = self._capture_live_views()
        img_names = list(views_b64.keys())
        img_vals = list(views_b64.values())
        _, head_rgb, _ = self._primary_camera_and_frame()
        if self._initial_head_b64 and head_rgb is not None:
            try:
                cur_b64 = encode_rgb_jpeg_b64(head_rgb, max_edge=1280, quality=92)
                if cur_b64:
                    for nm, url in zip(("start_vs_now.jpg", "zoom_start_vs_now.jpg"), _build_live_start_now_diff_urls(self._initial_head_b64, cur_b64, tile_edge=640)):
                        img_names.append(nm)
                        img_vals.append(url.split(",", 1)[1])
            except Exception:
                pass
        return {
            "status": "finish_verification_required",
            "images": img_names,
            "message": (
                "Audit every task requirement critically against the live views and start-vs-now diffs "
                "(object positions, 3D orientations, seating depth, stability, and required arm/gripper posture). "
                "Fix any defect before calling `finish` again."
            ),
        }, img_vals

    def _build_python_tool_output(
        self,
        *,
        call_id: str,
        recs: list[_StageExecRec],
        turn_epoch: int,
        stage_turns: int,
        active_img_count: int,
        consecutive_failures: int,
        consecutive_zero_steps: int,
        from_spec_rollback: bool = False,
    ) -> tuple[dict[str, Any], bool, int, int, int]:
        merged_stdout = "\n".join(r.stdout for r in recs if r.stdout)
        err_msgs = [r.error for r in recs if r.error and r.status == "error"]
        was_interrupted = any(r.status == "interrupted" for r in recs) or ((not from_spec_rollback) and not self.epoch.permits(turn_epoch))
        img_names: list[str] = []
        img_vals: list[str] = []
        for r in recs:
            for nm, b64_s in (r.images or []):
                img_names.append(nm)
                img_vals.append(b64_s)
        payload: dict[str, Any] = {"ok": (not err_msgs and not was_interrupted), "stdout": merged_stdout}
        if err_msgs:
            payload["exception"] = "\n".join(err_msgs)[:1600]
        if was_interrupted:
            with self._lock:
                payload["interrupted"] = True
                payload["live_interrupt"] = f"[{self._last_preempt_source or 'live'}] {self._last_preempt_reason or 'interrupted'}"
            vb64, _ = self._capture_live_views()
            for nm, jb64 in vb64.items():
                if nm not in img_names:
                    img_names.append(nm)
                    img_vals.append(jb64)
        if img_names:
            payload["images"] = img_names
        phys_fail = _is_physical_failure_output(payload) or any(r.phys_fail for r in recs)
        hard_fail = bool(was_interrupted or any(bool(r.hard_fail) for r in recs))
        self._last_turn_phys_fail = bool(phys_fail or was_interrupted)
        self._last_turn_hard_fail = hard_fail
        had_failure = bool(phys_fail or err_msgs or was_interrupted)
        new_consec = (consecutive_failures + 1) if had_failure else 0
        step_total = sum(int(r.steps_used or 0) for r in recs)
        new_zero_steps = (consecutive_zero_steps + 1) if step_total == 0 else 0
        _stage_notice(payload, stage_turns, active_img_count + len(img_vals), new_consec)
        return format_tool_output(call_id, payload, img_vals), had_failure, len(img_vals), new_consec, new_zero_steps

    # ------------------------------------------------------------------
    # Thread 3: Unified Serial & Streaming Control Loop
    # ------------------------------------------------------------------

    def _control_loop(self) -> None:
        self._bind_pre_end_lookahead_hook()
        tools = build_responses_tools(arm_tool_specs=None, tool_mode="lean")
        tip = build_streaming_tool_tip(self.cap, is_streaming=self.enable_streaming_chunking)
        if tip:
            for spec in tools:
                if spec.get("name") == "python":
                    spec["description"] = str(spec.get("description") or "").strip() + tip
        require_public(tools)

        manual_text = str(self.engine.adapter.tool_reference_markdown() or "").strip()
        if not manual_text:
            manual_text = (
                "You are controlling a robot via `python`, `commit_stage`, and `finish`. "
                "Use `robo.*` methods to perceive and act, and call `finish` after verifying goal satisfaction."
            )
        short_sys = "You are Galbot-RUA. Follow the manual, operating protocol, and task instruction in the first user message strictly."

        try:
            prim_cam_0, init_head_rgb, _ = self._primary_camera_and_frame()
            if init_head_rgb is not None:
                self._initial_head_b64 = encode_rgb_jpeg_b64(init_head_rgb, max_edge=1280, quality=92) or None

            # Iter 5 (1x hard real-time): reuse the single already-fetched primary frame (1 RPC instead of 6 at t=0!)
            # at native 640x480 resolution (cuts dual-arm t=0 startup from ~1.2s -> ~0.15s!).
            if self.cap.is_hard_realtime_1x:
                prefetched_0 = {prim_cam_0: init_head_rgb} if init_head_rgb is not None else None
                _, initial_live_parts = self._capture_live_views(primary_only=True, prefetched_frames=prefetched_0)
            else:
                _, initial_live_parts = self._capture_live_views()
            demo_parts = self._build_direct_demo_prefix_parts()

            prefix_content: list[dict[str, Any]] = [{"type": "input_text", "text": manual_text}]
            _init_max_sim_t = float(getattr(self.engine.adapter, "max_sim_time_s", 0.0) or 0.0)
            for blk in build_runtime_protocol(self.config, self.cap, self.instruction, max_sim_time_s=_init_max_sim_t):
                prefix_content.append({"type": "input_text", "text": blk})
            prefix_content.append({"type": "input_text", "text": f"OFFICIAL DETAILED TASK INSTRUCTION\n{self.instruction.strip()}"})
            if demo_parts:
                prefix_content.extend(demo_parts)

            if initial_live_parts:
                hdr_lines = ["LIVE INITIAL SCENE (t=0)"]
                if hasattr(self.engine.adapter, "initial_state_summary"):
                    try:
                        s0 = str(self.engine.adapter.initial_state_summary() or "").strip()
                        if s0:
                            hdr_lines.append(s0)
                    except Exception:
                        pass
                # Hard Modality Boundary: RGB-D `t=0 LOCAL 3D SCENE` runs ONLY on `rgbd` adapters!
                if self.config.enable_t0_local_3d and self.cap.is_rgbd and hasattr(self.engine.adapter, "pre_locate_scene_3d"):
                    try:
                        pre3d = str(self.engine.adapter.pre_locate_scene_3d() or "").strip()
                    except Exception:
                        pre3d = ""
                    self._trace("t0_local_scene_3d", {"chars": len(pre3d), "ok": bool(pre3d)})
                    if pre3d:
                        hdr_lines.append(pre3d)
                prefix_content.append({"type": "input_text", "text": "\n".join(hdr_lines)})
                prefix_content.extend(initial_live_parts)

            prefix: dict[str, Any] = {"role": "user", "content": prefix_content}
            milestones: list[dict[str, Any]] = []
            active: list[dict[str, Any]] = []
            helpers: dict[str, str] = {}
            stage_turns = 0
            consecutive_failures = 0
            consecutive_zero_steps = 0
            consecutive_zero_image_turns = 0
            last_turn_had_images = True
            last_turn_image_count = len(initial_live_parts) // 2
            last_turn_had_failure = False
            last_turn_committed_stage = False
            pending_spec: dict[str, Any] | None = None
            cycle_history: list[tuple[tuple[float, float, float] | None, bool, int]] = []
            last_turn_cycle_detected = False
            last_cycle_turn_idx = -99

            def _extract_eef_and_hold(st_s: dict[str, Any]) -> tuple[tuple[float, float, float] | None, bool]:
                arms = st_s.get("arms") if isinstance(st_s, dict) else None
                pos_out: tuple[float, float, float] | None = None
                hold_out = False
                if isinstance(arms, dict):
                    for info in arms.values():
                        if isinstance(info, dict):
                            if info.get("holding"):
                                hold_out = True
                            if pos_out is None:
                                p = info.get("xyz") or info.get("pos") or info.get("tcp_pos")
                                if isinstance(p, (list, tuple)) and len(p) >= 3:
                                    pos_out = (float(p[0]), float(p[1]), float(p[2]))
                return pos_out, hold_out

            def _detect_cycle(hist: list[tuple[tuple[float, float, float] | None, bool, int]]) -> str | None:
                if len(hist) < 2:
                    return None
                p_cur, h_cur, stp_cur = hist[-1]
                p_prev, h_prev, stp_prev = hist[-2]
                if stp_cur == 0 and stp_prev == 0:
                    return "2 consecutive 0-step turns without robot motion"
                if p_cur is not None and p_prev is not None and h_cur == h_prev and stp_cur <= 2:
                    if math.dist(p_cur, p_prev) < 0.030:
                        return "period-1 stall (<30mm EEF movement)"
                if len(hist) >= 3:
                    p_2, h_2, _ = hist[-3]
                    if p_cur is not None and p_2 is not None and h_cur == h_2 == h_prev and math.dist(p_cur, p_2) < 0.030:
                        return "period-2 oscillation A->B->A"
                return None

            turn_iter = itertools.count(0) if self.max_turns <= 0 else range(self.max_turns)
            for turn_idx in turn_iter:
                if self._stop_ev.is_set():
                    break
                if self.wall_budget_s > 0.0 and self._started_at and (time.monotonic() - self._started_at) >= self.wall_budget_s:
                    self._trace("wall_budget_reached", {"turn": turn_idx})
                    break
                st_now = self.engine.state_dict()
                if st_now.get("episode_over"):
                    with self._lock:
                        self._final_verdict = dict(st_now.get("verdict") or {"finished": True})
                        self._phase = "FINISHED"
                    break

                if pending_spec is None:
                    n_ev = evict_tool_output_images_zero_thrash(active, max_images=self.max_live_images, evict_count=self.evict_live_images)
                    if n_ev > 0:
                        with self._lock:
                            self._evicted_images += n_ev

                in_cooldown = self._guard.consume_turn_cooldown() if self.enable_code_as_guard else False
                sim_rem_raw = st_now.get("sim_rem_s")
                sim_rem_s = float(sim_rem_raw) if sim_rem_raw is not None else None
                max_sim_t = float(getattr(self.engine.adapter, "max_sim_time_s", 0.0) or 0.0)
                effort = self.router.select_effort(
                    turn_idx=turn_idx,
                    instruction=self.instruction,
                    last_turn_had_failure=last_turn_had_failure,
                    last_turn_phys_fail=self._last_turn_phys_fail,
                    last_turn_hard_fail=self._last_turn_hard_fail,
                    consecutive_failures=consecutive_failures,
                    last_turn_committed_stage=last_turn_committed_stage,
                    last_turn_cycle_detected=last_turn_cycle_detected,
                    last_turn_had_images=last_turn_had_images,
                    last_turn_image_count=last_turn_image_count,
                    consecutive_zero_image_turns=consecutive_zero_image_turns,
                    pending_spec=(pending_spec is not None),
                    sim_rem_s=sim_rem_s,
                    max_sim_time_s=max_sim_t,
                    in_guard_cooldown=in_cooldown,
                    suite_hint=str(getattr(self.engine.adapter, "suite", "") or ""),
                )
                last_turn_committed_stage = False
                turn_epoch = int(pending_spec["parent_epoch"]) if pending_spec is not None else self.epoch.epoch_id
                with self._lock:
                    if self._phase == "FINISHED":
                        break
                    if self._phase != "EXECUTING":
                        self._phase = "PLANNING"
                    self._slow_turns += 1
                    self._effort_counts[effort] = self._effort_counts.get(effort, 0) + 1

                stream_state: dict[str, Any] = {"call_id": "", "extractor": None, "chunker": None, "dispatched_mid_stream": 0}

                def _dispatch_stage_list(cid: str, stages: list[CodeStage], *, mid_stream: bool) -> None:
                    for stg in stages:
                        if not self.epoch.permits(turn_epoch) or self._stop_ev.is_set():
                            return
                        with self._lock:
                            self._stages_streamed += 1
                            self._call_dispatched[cid] = self._call_dispatched.get(cid, 0) + 1
                            self._call_last_stage[cid] = stg
                            if mid_stream:
                                self._streamed_overlap_hits += 1
                            if self._phase == "PLANNING":
                                self._phase = "STREAMING"
                        if mid_stream:
                            stream_state["dispatched_mid_stream"] += 1
                        self._stage_q.put((turn_epoch, turn_idx, cid, stg))

                def _on_tool_start(name: str, call_id: str) -> None:
                    if not self.enable_streaming_chunking:
                        return
                    if name == "python" and call_id:
                        stream_state["call_id"] = call_id
                        stream_state["extractor"] = StreamingJsonCodeExtractor(target_key="code")
                        stream_state["chunker"] = StreamingPythonChunker(expect_fenced=False, auto_split_without_markers=False)
                        with self._lock:
                            self._streaming_call_id = call_id
                            self._call_dispatched.setdefault(call_id, 0)
                            self._call_completed.setdefault(call_id, 0)
                            self._call_records.setdefault(call_id, [])

                def _on_tool_arg_delta(name: str, call_id: str, delta: str) -> None:
                    if name != "python" or not self.enable_streaming_chunking:
                        return
                    if not stream_state["call_id"] and call_id:
                        _on_tool_start(name, call_id)
                    ext = stream_state["extractor"]
                    chk = stream_state["chunker"]
                    cid = stream_state["call_id"] or call_id
                    if ext is None or chk is None or not cid:
                        return
                    chars = ext.feed(delta)
                    if chars:
                        stgs = chk.feed(chars)
                        if stgs:
                            _dispatch_stage_list(cid, stgs, mid_stream=True)

                try:
                    stream_res: SlowStreamResult = self.client.stream_native_tools(
                        instructions=short_sys,
                        history=[prefix, *milestones, *active],
                        tools=tools,
                        on_tool_call_start=_on_tool_start,
                        on_tool_arg_delta=_on_tool_arg_delta,
                        cancel_check=lambda ep=turn_epoch: self._stop_ev.is_set() or not self.epoch.permits(ep),
                        effort=effort,
                        prompt_cache_key=f"galbot-rua-{self.engine.session_id}",
                        include_reasoning=(effort != "none"),
                    )
                finally:
                    with self._lock:
                        self._streaming_call_id = ""

                ust = usage_cache_stats(stream_res.usage)
                with self._lock:
                    self._slow_tokens += ust["total_tokens"]
                    self._input_tokens += ust["input_tokens"]
                    self._cached_tokens += ust["cached_tokens"]
                    self._fresh_input_tokens += ust["fresh_input_tokens"]
                    self._reasoning_tokens += ust["reasoning_tokens"]
                    if stream_res.ttft_s is not None:
                        self._slow_ttfts.append(stream_res.ttft_s)
                self._trace("turn_end", {
                    "turn": turn_idx, "effort": effort, "ttft_s": stream_res.ttft_s, "total_s": stream_res.total_s,
                    "aborted": stream_res.aborted, "tokens": ust["total_tokens"], "cached_tokens": ust["cached_tokens"],
                    "mid_stream_stages": stream_state["dispatched_mid_stream"], "error": stream_res.error,
                })
                if self.on_turn_cb is not None:
                    try:
                        self.on_turn_cb(self.status_dict())
                    except Exception:
                        pass

                # Speculative Cross-Turn Commit Barrier
                if pending_spec is not None:
                    p_cid = str(pending_spec["parent_call_id"])
                    p_ep = int(pending_spec["parent_epoch"])
                    with self._lock:
                        while not self._stop_ev.is_set() and self._phase != "FINISHED":
                            if self._call_completed.get(p_cid, 0) >= self._call_dispatched.get(p_cid, 0):
                                break
                            self._call_done_cond.wait(timeout=0.10)
                        if self._spec_parent_call_id == p_cid:
                            self._spec_parent_call_id = ""
                        p_recs = list(self._call_records.get(p_cid, []))
                        p_done_at = float(self._call_finished_at.get(p_cid) or time.monotonic())
                    is_opt_show = bool(pending_spec.get("optimistic_show"))
                    is_pre_end = bool(pending_spec.get("pre_end_fresh"))
                    spec_called_finish = any(
                        isinstance(it, dict) and it.get("type") == "function_call" and it.get("name") == "finish"
                        for it in (stream_res.output_items or [])
                    )
                    blind_finish_rb = bool(spec_called_finish and (is_pre_end or (is_opt_show and (self._finish_verified or not self.enable_first_finish_audit))))
                    p_failed = any(r.terminal or r.status != "ok" or r.phys_fail or bool(r.hard_fail) for r in p_recs)
                    guard_rb_why = ""
                    if self.config.guard_enabled and not p_failed and not blind_finish_rb:
                        try:
                            _, cur_rgb_cb, cur_mask_cb = self._primary_camera_and_frame()
                            g_cb = self._guard.verify_speculative_commit(
                                parent_call_id=p_cid, cur_rgb=cur_rgb_cb, cur_state=self.engine.state_dict(), cur_robot_mask=cur_mask_cb,
                            )
                            if g_cb.triggered:
                                guard_rb_why = g_cb.reason
                        except Exception:
                            pass
                    if p_failed or blind_finish_rb or bool(guard_rb_why):
                        if self.epoch.permits(p_ep):
                            self.epoch.preempt(guard_rb_why or "spec_abort: parent failed")
                            self._abort_streams_timed()
                        with self._lock:
                            self._spec_overlap_aborts += 1
                        if self._stop_ev.is_set() or self._phase == "FINISHED" or any(r.terminal for r in p_recs):
                            pending_spec = None
                            break
                        active = active[: int(pending_spec["spec_active_idx"])]
                        real_out, _, real_n_img, consecutive_failures, consecutive_zero_steps = self._build_python_tool_output(
                            call_id=p_cid, recs=p_recs, turn_epoch=p_ep, stage_turns=stage_turns,
                            active_img_count=_count_images_in_items(active), consecutive_failures=consecutive_failures,
                            consecutive_zero_steps=consecutive_zero_steps, from_spec_rollback=True,
                        )
                        active.append(real_out)
                        last_turn_had_failure = True
                        last_turn_had_images = real_n_img > 0
                        last_turn_image_count = real_n_img
                        pending_spec = None
                        continue
                    saved_s = max(0.0, min(float(stream_res.total_s or 0.0), p_done_at - float(pending_spec["started_at"])))
                    with self._lock:
                        self._spec_overlap_hits += 1
                        self._spec_overlap_saved_s += saved_s
                    pending_spec = None

                if stream_res.aborted:
                    ab_cid = stream_state["call_id"]
                    recs_ab: list[_StageExecRec] = []
                    if ab_cid:
                        with self._lock:
                            while not self._stop_ev.is_set() and self._phase != "FINISHED":
                                if self._call_completed.get(ab_cid, 0) >= self._call_dispatched.get(ab_cid, 0):
                                    break
                                self._call_done_cond.wait(timeout=0.15)
                            recs_ab = list(self._call_records.get(ab_cid, []))
                    if self._stop_ev.is_set() or self._phase == "FINISHED" or any(r.terminal for r in recs_ab):
                        break
                    _, fresh_parts = self._capture_live_views()
                    with self._lock:
                        p_msg = f"[LIVE INTERRUPT ({self._last_preempt_source})]: {self._last_preempt_reason}"
                    active.append({"role": "user", "content": [{"type": "input_text", "text": p_msg + "\nInspect fresh views and recover."}, *fresh_parts]})
                    last_turn_had_failure = True
                    last_turn_had_images = bool(fresh_parts)
                    last_turn_image_count = len(fresh_parts) // 2
                    continue

                if stream_res.error and not stream_res.output_items:
                    last_turn_had_failure = True
                    self._stop_ev.wait(0.8)
                    continue

                out_items = [dict(it) for it in (stream_res.output_items or []) if isinstance(it, dict)]
                stage_turns += 1
                active.extend(out_items)
                calls = [it for it in out_items if it.get("type") == "function_call"]
                if not calls:
                    active.append({"role": "user", "content": [{"type": "input_text", "text": "Continue by calling `python`, `commit_stage`, or `finish`."}]})
                    last_turn_had_failure = True
                    continue

                last_turn_had_images = False
                last_turn_image_count = 0
                last_turn_had_failure = False
                episode_done = False

                for call in calls:
                    name = str(call.get("name") or "")
                    call_id = str(call.get("call_id") or "")
                    try:
                        args = json.loads(call.get("arguments") or "{}")
                        if not isinstance(args, dict):
                            raise TypeError("expected JSON object")
                    except Exception as exc:
                        active.append(format_tool_output(call_id, {"error": f"invalid JSON arguments: {exc}"}))
                        last_turn_had_failure = True
                        continue

                    if name == "commit_stage":
                        img_cnt = _count_images_in_items(active)
                        if not _stage_ready(args, stage_turns, img_cnt):
                            active.append(format_tool_output(call_id, {"status": "commit_stage_rejected", "message": "Continue this stage."}))
                            continue
                        vb64, vparts = self._capture_live_views()
                        if vb64:
                            with self._lock:
                                self._stage_commits += 1
                            milestones.append({"role": "user", "content": [{"type": "input_text", "text": _format_stage_commit_text(self._stage_commits, args)}]})
                            ctx = [f"New stage. Live arm state: {_compact_arms_str(self.engine.state_dict().get('arms') or {})}"]
                            if helpers:
                                ctx.append("Helpers:\n" + "\n".join(list(helpers.values())[-30:]))
                            active = [{"role": "user", "content": [{"type": "input_text", "text": "\n".join(ctx)}, *vparts]}]
                            stage_turns = 0
                            consecutive_failures = 0
                            last_turn_had_images = True
                            last_turn_image_count = len(vb64)
                            last_turn_committed_stage = True
                        else:
                            active.append(format_tool_output(call_id, {"status": "commit_stage_deferred"}))
                        continue

                    if name == "finish":
                        early_ok, _ = self.engine.adapter.is_done_early()
                        need_audit = self.enable_first_finish_audit and not self._finish_verified and not early_ok
                        need_online_audit = False
                        online_sim_t = None
                        if self.cap.is_realtime and not self._finish_verified and not early_ok and self._finish_guard_blocks < 1 and (self.max_turns <= 0 or (turn_idx + 2) < self.max_turns):
                            st_f = self.engine.state_dict()
                            online_sim_t = st_f.get("sim_time_s")
                            rem_f = st_f.get("sim_rem_s")
                            if rem_f is None or float(rem_f) >= 18.0:
                                need_online_audit = True
                        if need_audit or need_online_audit:
                            with self._lock:
                                self._finish_verified = True
                                self._finish_guard_blocks += 1
                            pv, iv = self._build_verify_finish_output(
                                lightweight_online=(need_online_audit and not need_audit),
                                sim_time_s=float(online_sim_t) if online_sim_t is not None else None,
                                max_sim_time_s=max_sim_t,
                            )
                            active.append(format_tool_output(call_id, pv, iv))
                            last_turn_had_images = True
                            last_turn_image_count = len(iv)
                            last_turn_had_failure = True
                            continue
                        verdict = self.engine.finish()
                        with self._lock:
                            self._final_verdict = verdict
                            self._phase = "FINISHED"
                        active.append(format_tool_output(call_id, {"status": "finished", "verdict": verdict}))
                        episode_done = True
                        break

                    if name == "python":
                        code_full = str(args.get("code") or "")
                        _extract_python_defs(code_full, helpers)
                        if stream_state["call_id"] == call_id and stream_state["chunker"] is not None:
                            if not stream_res.aborted and self.epoch.permits(turn_epoch):
                                tail = stream_state["chunker"].finish()
                                if tail:
                                    _dispatch_stage_list(call_id, tail, mid_stream=False)
                            with self._lock:
                                disp_now = self._call_dispatched.get(call_id, 0)
                            if disp_now == 0 and code_full.strip():
                                _dispatch_stage_list(call_id, [CodeStage(index=1, label="cell", code=code_full.strip(), is_final_flush=True)], mid_stream=False)
                        else:
                            with self._lock:
                                self._call_dispatched.setdefault(call_id, 0)
                                self._call_completed.setdefault(call_id, 0)
                                self._call_records.setdefault(call_id, [])
                            if code_full.strip():
                                _dispatch_stage_list(call_id, [CodeStage(index=1, label="cell", code=code_full.strip(), is_final_flush=True)], mid_stream=False)

                        # Cross-Turn Speculative Lookahead on clean trailing retract/transit
                        with self._lock:
                            disp_total = self._call_dispatched.get(call_id, 0)
                            last_stg = self._call_last_stage.get(call_id)
                        spec_eligible = False
                        spec_opt_show = False
                        if self.enable_speculative_overlap and not in_cooldown and disp_total >= 1 and last_stg is not None and (self.max_turns <= 0 or (turn_idx + 1) < self.max_turns) and not stream_res.aborted and self.epoch.permits(turn_epoch):
                            if is_speculative_retract_stage(last_stg.code, last_stg.label, multi_stage=(disp_total >= 2), allow_free_space=True):
                                spec_eligible = True
                            elif is_optimistic_transit_show_stage(last_stg.code, last_stg.label, primary_camera=self.cap.primary_camera):
                                spec_eligible = True
                                spec_opt_show = True
                        if spec_eligible:
                            with self._lock:
                                while not self._stop_ev.is_set() and self._phase != "FINISHED":
                                    if self._call_completed.get(call_id, 0) >= max(0, self._call_dispatched.get(call_id, 0) - 1):
                                        break
                                    self._call_done_cond.wait(timeout=0.10)
                                prefix_recs = list(self._call_records.get(call_id, []))
                                launch_spec = (
                                    self._call_completed.get(call_id, 0) < self._call_dispatched.get(call_id, 0)
                                    and self._phase != "FINISHED"
                                    and self.epoch.permits(turn_epoch)
                                    and not any(r.terminal or r.status != "ok" or r.phys_fail or bool(r.hard_fail) for r in prefix_recs)
                                )
                                if launch_spec:
                                    self._spec_parent_call_id = call_id
                                    self._spec_overlap_attempts += 1
                            if launch_spec:
                                s_outs = [r.stdout for r in prefix_recs if r.stdout] + [f"[lookahead: final stage '{last_stg.label}' running in parallel]"]
                                s_names, s_vals = [], []
                                for r in prefix_recs:
                                    for nm, b64_s in (r.images or []):
                                        s_names.append(nm)
                                        s_vals.append(b64_s)
                                spec_idx = len(active)
                                active.append(format_tool_output(call_id, {"ok": True, "stdout": "\n".join(s_outs), **({"images": s_names} if s_names else {})}, s_vals))
                                if self.config.guard_enabled:
                                    _, sr_rgb, sr_mask = self._primary_camera_and_frame()
                                    self._guard.begin_speculative_window(parent_call_id=call_id, ref_rgb=sr_rgb, ref_state=self.engine.state_dict(), ref_robot_mask=sr_mask, kind=("opt_show" if spec_opt_show else "retract"))
                                pending_spec = {"parent_call_id": call_id, "parent_epoch": turn_epoch, "spec_active_idx": spec_idx, "started_at": time.monotonic(), "optimistic_show": spec_opt_show}
                                last_turn_had_images = bool(s_vals)
                                last_turn_image_count = len(s_vals)
                                continue

                        # Synchronous wait with Pre-End / Pre-Approach fresh-frame lookahead support
                        pre_end_sig: dict[str, Any] | None = None
                        pre_end_recs: list[_StageExecRec] = []
                        can_pre_end = bool(self.enable_speculative_overlap and self.config.enable_pre_end_lookahead and not in_cooldown and (self.max_turns <= 0 or (turn_idx + 1) < self.max_turns) and not stream_res.aborted and self.epoch.permits(turn_epoch))
                        with self._lock:
                            self._active_wait_call_id = call_id
                            self._pre_end_signal = None
                            try:
                                while not self._stop_ev.is_set() and self._phase != "FINISHED":
                                    if self._call_completed.get(call_id, 0) >= self._call_dispatched.get(call_id, 0):
                                        break
                                    if can_pre_end and self._pre_end_signal is not None and self._pre_end_signal.get("call_id") == call_id and self.epoch.permits(turn_epoch):
                                        cand = list(self._call_records.get(call_id, []))
                                        if not any(r.terminal or r.status != "ok" or r.phys_fail or bool(r.hard_fail) for r in cand):
                                            pre_end_sig = self._pre_end_signal
                                            self._pre_end_signal = None
                                            pre_end_recs = cand
                                            self._spec_parent_call_id = call_id
                                            self._spec_overlap_attempts += 1
                                            break
                                        self._pre_end_signal = None
                                    self._call_done_cond.wait(timeout=0.05)
                                recs = list(self._call_records.get(call_id, []))
                            finally:
                                if self._active_wait_call_id == call_id:
                                    self._active_wait_call_id = ""
                                self._pre_end_signal = None

                        if pre_end_sig is not None:
                            pe_outs = [r.stdout for r in pre_end_recs if r.stdout]
                            if pre_end_sig.get("live_stdout"):
                                pe_outs.append(str(pre_end_sig["live_stdout"]))
                            pe_outs.append(f"[in-flight lookahead ({pre_end_sig['kind']}): {pre_end_sig['note']} running in parallel]")
                            pe_names, pe_vals = [], []
                            if pre_end_sig.get("rgb") is not None:
                                pb64 = encode_rgb_jpeg_b64(pre_end_sig["rgb"], max_edge=640, quality=88)
                                if pb64:
                                    pe_names.append(f"{pre_end_sig['camera']}_inflight.jpg")
                                    pe_vals.append(pb64)
                            spec_idx = len(active)
                            active.append(format_tool_output(call_id, {"ok": True, "stdout": "\n".join(pe_outs), **({"images": pe_names} if pe_names else {})}, pe_vals))
                            pending_spec = {"parent_call_id": call_id, "parent_epoch": turn_epoch, "spec_active_idx": spec_idx, "started_at": time.monotonic(), "pre_end_fresh": True}
                            last_turn_had_images = bool(pe_vals)
                            last_turn_image_count = len(pe_vals)
                            continue

                        if self._stop_ev.is_set() or self._phase == "FINISHED" or any(r.terminal for r in recs):
                            episode_done = True
                            break
                        early_ok, _ = self.engine.adapter.is_done_early()
                        if early_ok:
                            verdict = self.engine.finish()
                            with self._lock:
                                self._final_verdict = verdict
                                self._phase = "FINISHED"
                            episode_done = True
                            break

                        tool_out_item, had_fail, n_imgs, consecutive_failures, consecutive_zero_steps = self._build_python_tool_output(
                            call_id=call_id, recs=recs, turn_epoch=turn_epoch, stage_turns=stage_turns,
                            active_img_count=_count_images_in_items(active), consecutive_failures=consecutive_failures,
                            consecutive_zero_steps=consecutive_zero_steps,
                        )
                        # Auto-attach 1 fresh primary frame on real-time 0-image turns so next turn never flies blind
                        if self.cap.is_realtime and n_imgs == 0:
                            _, frgb, _ = self._primary_camera_and_frame()
                            if frgb is not None:
                                fb64 = encode_rgb_jpeg_b64(frgb, max_edge=640, quality=88)
                                out_parts = tool_out_item.get("output") if isinstance(tool_out_item, dict) else None
                                if fb64 and isinstance(out_parts, str):
                                    out_parts = [{"type": "input_text", "text": out_parts}]
                                    tool_out_item["output"] = out_parts
                                if fb64 and isinstance(out_parts, list):
                                    out_parts.append({"type": "input_text", "text": "[auto post-turn primary frame]"})
                                    out_parts.append({"type": "input_image", "image_url": f"data:image/jpeg;base64,{fb64}"})
                                    n_imgs = 1

                        last_turn_cycle_detected = False
                        if self.config.enable_cycle_breaker and self.cap.is_realtime and turn_idx >= 1:
                            st_p = self.engine.state_dict()
                            eef_p, hold_b = _extract_eef_and_hold(st_p)
                            cycle_history.append((eef_p, hold_b, sum(int(r.steps_used or 0) for r in recs)))
                            cycle_history = cycle_history[-6:]
                            cyc_why = _detect_cycle(cycle_history)
                            if cyc_why and (turn_idx - last_cycle_turn_idx) >= 3:
                                last_turn_cycle_detected = True
                                last_cycle_turn_idx = turn_idx
                                self._cycle_detections += 1
                                out_parts = tool_out_item.get("output")
                                if isinstance(out_parts, list):
                                    out_parts.append({"type": "input_text", "text": f"[CYCLE_DETECTED: {cyc_why}. Commit a decisive full action now.]"})

                        last_turn_had_failure = had_fail
                        if n_imgs > 0:
                            last_turn_had_images = True
                            last_turn_image_count = n_imgs
                            consecutive_zero_image_turns = 0
                        else:
                            consecutive_zero_image_turns += 1
                        active.append(tool_out_item)
                        continue

                    active.append(format_tool_output(call_id, {"error": f"Unknown tool {name!r}"}))
                    last_turn_had_failure = True

                if episode_done or self._stop_ev.is_set() or self._phase == "FINISHED":
                    break

            # Guarantee an official verdict on any exit (ZERO score:null!)
            if not self._stop_ev.is_set() and self._phase != "ERROR" and (self._final_verdict is None or ("score" not in self._final_verdict and "success" not in self._final_verdict)):
                try:
                    st_end = self.engine.state_dict()
                    st_v = dict(st_end.get("verdict") or {})
                    verdict = st_v if (st_end.get("episode_over") and ("score" in st_v or "success" in st_v)) else dict(self.engine.finish() or {})
                    with self._lock:
                        self._final_verdict = verdict
                        self._phase = "FINISHED"
                except Exception:
                    pass
            with self._lock:
                if self._phase not in ("FINISHED", "ERROR", "STOPPED"):
                    self._phase = "FINISHED"
        except Exception as exc:
            with self._lock:
                self._last_error = f"{type(exc).__name__}: {exc}"
                self._phase = "ERROR"
            self._trace("runtime_error", {"error": self._last_error})
        finally:
            self._stop_ev.set()
            try:
                self._stage_q.put_nowait(None)
            except Exception:
                pass
            with self._lock:
                self._running = False
                if self._ended_at is None:
                    self._ended_at = time.monotonic()
            self._trace("episode_done", self.status_dict())


__all__ = [
    "GalbotRUAEngine",
    "evict_tool_output_images_zero_thrash",
    "is_optimistic_transit_show_stage",
    "is_safe_retract_stage",
    "is_speculative_retract_stage",
]
