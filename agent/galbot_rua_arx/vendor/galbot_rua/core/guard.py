"""Code-as-Guard: Zero-VLM, <4 ms (10-25 Hz) Unified 3-Layer Asynchronous Runtime Guard.

Unifies Speculative Execution + Misprediction Recovery across all 5 robot simulators
(RoboDojo, LIBERO-PRO, RoboTwin 2.0, RoboCasa365, RUABench) with ZERO overhead-camera
assumption, ZERO simulator ground-truth oracle, and ZERO extra small-VLM inference:

  Layer 0 — Stage-Semantic Auto-Binder (`classify_stage_guard`):
      Parses each `# @stage` block (and optional `# @guard ...` annotations) into a
      declarative guard contract. Automatically silences visual Scene-Diff on mobile-base
      motion (`move_base` / `base_pos` drift) and intentional scene-mutation primitives
      (`push`, `sweep`, `pour`, `open_drawer`, `fold`) to guarantee <2% static FPR.

  Layer 1 — Proprioceptive Invariant Guard (`ProprioceptiveGuard`, G_prop):
      - `hold_guard`: 2-tick mid-flight slip/drop detector during transport stages.
      - `progress_guard`: detects sustained jammed/wedged motion (steps advancing with
        <2.5 mm EEF displacement and static gripper on active non-wait stages).

  Layer 2 — Shadow-Normalized Arm-Masked Workspace Scene-Diff (`ShadowNormalizedSceneDiff`, G_diff):
      Runs at the Speculative Commit-Barrier (and live during Retract/Opt-Show/Pre-End)
      using illumination-invariant normalized chromaticity + local-luminance-normalized
      gradient & contrast, excluding dilated robot arm masks (FK mask when available, plus
      camera-agnostic border-connected arm silhouette exclusion) and intentional release zones.
      Catches silent knock-overs (Regime C) even when the robot controller returns `status=="ok"`.

  Layer 3 — Auto-Bound 10 Hz Pure-RGB Target-Patch NCC Guard (`CrossSimTargetPatchGuard`, G_ncc):
      Monitors approach/grasp targets at 10 Hz (<1.5 ms/frame) using shadow-invariant
      `TM_CCOEFF_NORMED` with automatic arm-occlusion freeze (FK mask or gripper-pixel proximity).
      - Minor shift (6..55 mm on calibrated 3D adapters): Silent JIT Re-Binding / mid-flight steer.
      - Major shift (>55 mm / >=22 px) or unobstructed target vanishing (2 consecutive ticks):
        Immediate Eq. (5) Epoch Preempt + millisecond TCP SSE `abort()` + dirty-stage pruning.

  Anti-Thrashing Safety Invariant:
      >=2 consecutive guard rollbacks without forward progress (or >=3 visual aborts on the same
      phase) automatically engages 1-turn Cooldown Safe Mode (disabling visual guard + speculation
      and escalating to clean Serial verification), bounding worst-case overhead.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Sequence

import numpy as np

try:
    import cv2 as _cv2

    try:
        # Prevent OpenCV multi-thread pool contention across concurrent simulator workers
        _cv2.setNumThreads(1)
    except Exception:
        pass
except Exception:  # pragma: no cover - numpy fallback
    _cv2 = None


_STAGE_MUTATION_KEYWORDS = (
    "push(",
    "guarded_push(",
    "sweep",
    "slide",
    "wipe",
    "pour",
    "shake",
    "throw",
    "drop(",
    "fold",
    "flip",
    "open_drawer",
    "close_drawer",
    "open_door",
    "close_door",
    "turn_stove",
    "press_button",
    "press(",
    "screw",
    "fasten",
    "insert",
    "plug",
    "strike",
    "xylophone",
)

_MOBILE_BASE_KEYWORDS = (
    "move_base",
    "navigate",
    "turn_base",
    "drive_base",
    "base_move",
    "rotate_base",
)

_APPROACH_KEYWORDS = (
    "pick_and_lift",
    "pick_and_place",
    "pick(",
    "grasp(",
    "approach",
    "descend",
    "intercept",
    "move_to(",
    "move_pose(",
    "move_both(",
)

_RELEASE_KEYWORDS = (
    "open",
    "release",
    "place",
    "set_gripper",
    "open_gripper",
    "pour",
    "drop",
)

_WAIT_OR_HOLD_KEYWORDS = (
    "sleep(",
    "wait(",
    "hold(",
    "settle",
    "pour",
    "show(",
    "locate(",
    "views(",
    "preview",
)

_DYNAMIC_BG_TASK_TOKENS = (
    "conveyor",
    "belt",
    "turntable",
    "spinning",
    "rolling",
    "carton",
    "launcher",
    "railroad",
    "train",
    "ball",
    "wind",
    "moving",
    "swing",
    "pendulum",
    "fridge",
    "refrigerator",
    "cabinet",
    "drawer",
    "door",
    "cold-retrieve",
    "cold_retrieve",
)

_GUARD_COMMENT_RE = re.compile(r"#\s*@guard\s+([^\n]+)", re.IGNORECASE)


def _strip_comments_for_code_scan(code: str) -> str:
    lines = []
    for ln in (code or "").splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        lines.append(s)
    return "\n".join(lines).lower()


def _parse_explicit_guards(code: str) -> tuple[set[str], dict[str, Any]]:
    """Parse `# @guard ...` directives including parameterized `hold(left|right)` & `progress(steps=20,mm=5)`."""
    tokens: set[str] = set()
    params: dict[str, Any] = {}
    for m in _GUARD_COMMENT_RE.finditer(code or ""):
        raw = m.group(1).strip().lower()
        # Extract parameterized forms like hold(left) or progress(steps=20, mm=5)
        for pm in re.finditer(r"([a-z_]+)\s*\(([^)]*)\)", raw):
            k = pm.group(1).strip()
            inner = pm.group(2).strip()
            tokens.add(k)
            if k in ("hold", "expect_hold"):
                arm_tok = inner.strip().strip("'\"")
                if arm_tok in ("left", "right", "any", "auto"):
                    params["expect_hold_arm"] = "any" if arm_tok == "auto" else arm_tok
                else:
                    params.setdefault("expect_hold_arm", "any")
            elif k in ("progress", "stall"):
                for kv in re.split(r"[\s,]+", inner):
                    if "=" in kv:
                        kk, vv = kv.split("=", 1)
                        try:
                            fv = float(vv.strip())
                            if kk.strip() in ("steps", "min_steps", "window", "window_steps"):
                                params["stall_min_steps"] = max(12, min(80, int(round(fv))))
                            elif kk.strip() in ("mm", "min_mm", "disp_mm"):
                                params["stall_max_disp_m"] = max(0.001, min(0.015, fv / 1000.0))
                        except ValueError:
                            pass
                    elif kv.isdigit():
                        params["stall_min_steps"] = max(12, min(80, int(kv)))
        # Remove parenthesized blocks before splitting bare tokens
        bare = re.sub(r"[a-z_]+\s*\([^)]*\)", " ", raw)
        for tok in re.split(r"[\s,;]+", bare):
            t = tok.strip()
            if not t:
                continue
            tokens.add(t)
            if t in ("hold", "expect_hold") and "expect_hold_arm" not in params:
                params["expect_hold_arm"] = "any"
    return tokens, params


def _backend_supports_contact_width(backend: str, arms: dict[str, Any] | None = None) -> bool:
    bk = (backend or "").strip().lower()
    if bk == "robotwin":
        return False
    if bk in ("ruabench", "robocoliseum") and isinstance(arms, dict):
        for info in arms.values():
            if isinstance(info, dict) and info.get("is_dexterous"):
                return False
    return bk in ("robodojo", "synthetic-preview", "libero", "libero_pro", "robocasa", "ruabench", "robocoliseum", "real_g1_84", "real_g3_163", "")


def _arm_holding_from_info(info: dict[str, Any], backend: str) -> bool:
    if not isinstance(info, dict):
        return False
    if info.get("is_dexterous"):
        return False
    if "holding" in info and info["holding"] is not None:
        return bool(info["holding"])
    g = info.get("gripper")
    if g is None:
        return False
    try:
        gv = float(g)
    except (TypeError, ValueError):
        return False
    bk = (backend or "").strip().lower()
    if bk == "robotwin":
        # RoboTwin reports commanded gripper position (0.0 closed, 1.0 open), NOT contact finger width!
        return False
    if bk in ("libero", "libero_pro"):
        # Panda gripper_opening (metres): ~0.08 open, <=0.0025 closed on air, 0.0030..0.068 holding (thin bowl rims are 3.5-7.1mm!)
        return 0.0030 <= gv <= 0.068
    if bk in ("robocasa", "ruabench"):
        # Panda / ARX5 finger_gap (metres): ~0.08 open, <=0.0025 closed on air, 0.0030..0.068 holding
        return 0.0030 <= gv <= 0.068
    # RoboDojo normalized opening [0.0, 1.0] (1.0=0.088m open, 0.0114=1.0mm empty; objects span 0.020..0.85)
    return 0.020 <= gv <= 0.85


def _arm_open_from_info(info: dict[str, Any], backend: str) -> bool:
    if not isinstance(info, dict) or info.get("is_dexterous"):
        return False
    g = info.get("gripper")
    if g is None:
        return False
    try:
        gv = float(g)
    except (TypeError, ValueError):
        return False
    bk = (backend or "").strip().lower()
    if bk == "robotwin":
        return gv >= 0.70
    if bk in ("libero", "libero_pro", "robocasa", "ruabench"):
        return gv >= 0.045
    # RoboDojo normalized [0.0, 1.0]
    return gv >= 0.50


def _arm_collapsed_empty(info: dict[str, Any], backend: str, *, strict: bool = False) -> tuple[bool, float]:
    if not isinstance(info, dict) or info.get("is_dexterous"):
        return False, -1.0
    g = info.get("gripper")
    if g is None:
        return False, -1.0
    try:
        gv = float(g)
    except (TypeError, ValueError):
        return False, -1.0
    bk = (backend or "").strip().lower()
    if bk == "robotwin":
        # Never claim contact-width empty collapse on command-only RoboTwin!
        return False, gv
    if bk in ("libero", "libero_pro", "robocasa", "ruabench"):
        # Empty closed Panda/ARX5 on air is <=0.0020m; thin bowl rims measure 0.0035-0.0071m -> require <=0.0025m!
        thr = 0.0025
        return (gv <= thr), gv
    # RoboDojo normalized [0.0, 1.0]: 0.011 * 0.088m = 0.97mm (< GRIP_MIN_GAP_M = 1.0mm)
    return (gv <= 0.011), gv


def _is_pure_grasp_stage_ending_closed(code_low: str, lbl_low: str) -> bool:
    """Return True iff stage executes a grasp/close action with NO subsequent open/release/place."""
    if not code_low:
        return False
    # Never trigger on explicit non-grasp interactions (door/drawer/knob/button/poke/push/press/nudge/seat/plug/approach)
    if any(
        w in lbl_low
        for w in (
            "push", "press", "poke", "nudge", "seat", "tap", "button", "pedal", "drawer", "door",
            "knob", "stove", "sweep", "scrape", "wipe", "slide", "flip", "fist", "tuck",
            "approach", "pre_approach", "plug", "seal", "block", "clear", "shield", "cap", "lid",
            "closed_gripper", "close_gripper", "bring_closed", "close_door", "open_door", "close_lid", "open_lid",
        )
    ):
        return False
    explicit_grasp_pats = (
        r"pick_and_lift\s*\(",
        r"grasp\s*\(",
        r"close_gripper\s*\(",
        r"set_gripper\s*\([^)]*(?:close|1\b)",
        r"grip\s*\([^)]*(?:close|1\b)",
    )
    close_pats = explicit_grasp_pats + (
        r"\b[a-z_][a-z0-9_]*\s*\([^)]*robo\.close\b",
    )
    release_pats = (
        r"place_and_retract\s*\(",
        r"pick_and_place\s*\(",
        r"intercept_and_place\s*\(",
        r"\.place\s*\(",
        r"\.release\s*\(",
        r"open_gripper\s*\(",
        r"set_gripper\s*\([^)]*(?:open|-1\b)",
        r"grip\s*\([^)]*(?:open|-1\b)",
        r"\b[a-z_][a-z0-9_]*\s*\([^)]*robo\.open\b",
    )
    has_explicit_grasp = any(re.search(pat, code_low) is not None for pat in explicit_grasp_pats)
    has_open = re.search(r"robo\.open\b|open_gripper\s*\(", code_low) is not None
    last_close = -1
    for pat in close_pats:
        for m in re.finditer(pat, code_low):
            if m.end() > last_close:
                last_close = m.end()
    if last_close < 0:
        return False
    # Iter 3: a closed-fist move_pose(..., gripper=robo.CLOSE) with NO explicit grasp call and NO prior OPEN
    # is a closed-fist approach/plug/push rather than a grasp stage!
    if (not has_explicit_grasp) and (not has_open):
        return False
    last_release = -1
    for pat in release_pats:
        for m in re.finditer(pat, code_low):
            if m.end() > last_release:
                last_release = m.end()
    return last_close > last_release


def _ori_delta_deg(ori_a: Any, ori_b: Any) -> float:
    """Orientation change in degrees from either `(pitch, yaw, roll)` or quaternion `[w,x,y,z]`/`[x,y,z,w]`."""
    if ori_a is None or ori_b is None:
        return 0.0
    try:
        a = [float(v) for v in ori_a]
        b = [float(v) for v in ori_b]
    except (TypeError, ValueError):
        return 0.0
    if len(a) == 3 and len(b) == 3:
        # Euler degrees (pitch, yaw, roll) with wrap-around
        diffs = [abs(((x - y) + 180.0) % 360.0 - 180.0) for x, y in zip(a, b)]
        return max(diffs)
    if len(a) == 4 and len(b) == 4:
        na = math.sqrt(sum(v * v for v in a))
        nb = math.sqrt(sum(v * v for v in b))
        if na < 1e-6 or nb < 1e-6:
            return 0.0
        dot = abs(sum((x / na) * (y / nb) for x, y in zip(a, b)))
        dot = max(0.0, min(1.0, dot))
        return math.degrees(2.0 * math.acos(dot))
    return 0.0


def _extract_arm_ori(info: dict[str, Any]) -> tuple[float, ...] | None:
    q = info.get("quat") or info.get("eef_quat") or info.get("tcp_quat")
    if isinstance(q, (list, tuple)) and len(q) == 4:
        try:
            vals = tuple(float(v) for v in q)
            if all(math.isfinite(v) for v in vals):
                return vals
        except (TypeError, ValueError):
            pass
    if all(k in info and info[k] is not None for k in ("pitch", "yaw", "roll")):
        try:
            vals = (float(info["pitch"]), float(info["yaw"]), float(info["roll"]))
            if all(math.isfinite(v) for v in vals):
                return vals
        except (TypeError, ValueError):
            pass
    return None


@dataclass
class StageGuardSpec:
    stage_class: str  # "retract_speculative" | "approach_grasp" | "transport_place" | "push_slide_mobile" | "inspect_or_other"
    enable_prop_drop: bool = False
    enable_prop_stall: bool = False
    enable_scene_diff: bool = False
    enable_target_ncc: bool = False
    is_mobile_base_stage: bool = False
    is_intentional_mutation: bool = False
    explicit_guards: set[str] = field(default_factory=set)
    expect_hold_arm: str | None = None
    stall_min_steps_override: int | None = None
    stall_max_disp_m_override: float | None = None


@dataclass
class GuardVerdict:
    triggered: bool = False
    layer: str = ""  # "prop" | "diff" | "ncc" | ""
    action: str = "pass"  # "pass" | "rebind" | "abort"
    reason: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)
    dxyz: list[float] | None = None
    arm: str | None = None
    cpu_ms: float = 0.0


def classify_stage_guard(
    *,
    stage_code: str,
    stage_label: str = "",
    start_arms: dict[str, Any] | None = None,
    is_speculative: bool = False,
    backend: str = "",
    task_name: str = "",
) -> StageGuardSpec:
    """Layer 0: Stage-Semantic Auto-Binder (<0.1 ms)."""
    code_low = _strip_comments_for_code_scan(stage_code)
    lbl_low = (stage_label or "").strip().lower()
    explicit, explicit_params = _parse_explicit_guards(stage_code)
    task_low = (task_name or "").strip().lower()

    is_mobile = any(k in code_low for k in _MOBILE_BASE_KEYWORDS) or ("base" in lbl_low and "move" in lbl_low)
    is_mutation = any(k in code_low for k in _STAGE_MUTATION_KEYWORDS)
    has_release = any(k in code_low for k in _RELEASE_KEYWORDS) or any(
        w in lbl_low for w in ("release", "place", "open", "drop", "pour")
    )
    has_wait = any(k in code_low for k in _WAIT_OR_HOLD_KEYWORDS)
    has_motion = any(
        k in code_low
        for k in (
            "move_",
            "pick",
            "place",
            "grasp",
            "push",
            "home(",
            "retract",
            "lift",
            "descend",
            "approach",
            "intercept",
        )
    )
    is_dynamic_bg_task = any(tok in task_low for tok in _DYNAMIC_BG_TASK_TOKENS)

    any_holding = any(
        _arm_holding_from_info(info, backend)
        for info in (start_arms or {}).values()
        if isinstance(info, dict)
    )

    if is_speculative:
        spec = StageGuardSpec(
            stage_class="retract_speculative",
            enable_prop_drop=bool(any_holding and not has_release),
            enable_prop_stall=False,
            enable_scene_diff=(not is_mobile and not is_mutation),
            enable_target_ncc=(not is_mobile and not is_mutation and not is_dynamic_bg_task),
            is_mobile_base_stage=is_mobile,
            is_intentional_mutation=is_mutation,
            explicit_guards=explicit,
        )
    elif is_mobile or is_mutation:
        spec = StageGuardSpec(
            stage_class="push_slide_mobile",
            enable_prop_drop=bool(any_holding and not has_release),
            enable_prop_stall=bool(has_motion and not has_wait and not is_mobile),
            enable_scene_diff=False,
            enable_target_ncc=False,
            is_mobile_base_stage=is_mobile,
            is_intentional_mutation=is_mutation,
            explicit_guards=explicit,
        )
    elif any_holding and not has_release and has_motion:
        spec = StageGuardSpec(
            stage_class="transport_place",
            enable_prop_drop=True,
            enable_prop_stall=bool(not has_wait),
            enable_scene_diff=False,
            enable_target_ncc=False,
            explicit_guards=explicit,
        )
    elif any(k in code_low for k in _APPROACH_KEYWORDS) or any(
        w in lbl_low for w in ("approach", "pick", "grasp", "pregrasp", "descend")
    ):
        spec = StageGuardSpec(
            stage_class="approach_grasp",
            enable_prop_drop=bool(any_holding and not has_release),
            enable_prop_stall=bool(has_motion and not has_wait),
            enable_scene_diff=False,
            enable_target_ncc=(not is_mobile and not is_dynamic_bg_task),
            explicit_guards=explicit,
        )
    else:
        spec = StageGuardSpec(
            stage_class="inspect_or_other",
            enable_prop_drop=bool(any_holding and not has_release and has_motion),
            enable_prop_stall=False,
            enable_scene_diff=False,
            enable_target_ncc=False,
            explicit_guards=explicit,
        )

    # Honor explicit `# @guard` overrides if model emits them
    if "no_scene_diff" in explicit or "disable_diff" in explicit:
        spec.enable_scene_diff = False
    if "no_ncc" in explicit or "disable_ncc" in explicit:
        spec.enable_target_ncc = False
    if "no_visual" in explicit:
        spec.enable_scene_diff = False
        spec.enable_target_ncc = False
    if "hold" in explicit or "expect_hold" in explicit:
        spec.enable_prop_drop = True
        spec.expect_hold_arm = str(explicit_params.get("expect_hold_arm") or "any")
    if "progress" in explicit or "stall" in explicit:
        spec.enable_prop_stall = True
        if "stall_min_steps" in explicit_params:
            spec.stall_min_steps_override = int(explicit_params["stall_min_steps"])
        if "stall_max_disp_m" in explicit_params:
            spec.stall_max_disp_m_override = float(explicit_params["stall_max_disp_m"])
    if "scene_diff" in explicit and not is_mobile:
        spec.enable_scene_diff = True
    if "target_static" in explicit and not is_mobile:
        spec.enable_target_ncc = True

    return spec


# ---------------------------------------------------------------------------
# Layer 1: Proprioceptive Invariant Guard (hold_guard + progress_guard)
# ---------------------------------------------------------------------------


class ProprioceptiveGuard:
    """Zero-vision <0.05 ms proprioceptive watchdog (mid-flight drop + orientation-aware jammed-motion stall)."""

    def __init__(
        self,
        *,
        drop_confirm_ticks: int = 2,
        stall_min_steps: int = 28,
        stall_max_disp_m: float = 0.0020,
        stall_min_ori_deg: float = 2.5,
        stall_confirm_ticks: int = 3,
    ) -> None:
        self.drop_confirm_ticks = max(2, int(drop_confirm_ticks))
        self.stall_min_steps = max(15, int(stall_min_steps))
        self.stall_max_disp_m = float(stall_max_disp_m)
        self.stall_min_ori_deg = float(stall_min_ori_deg)
        self.stall_confirm_ticks = max(2, int(stall_confirm_ticks))
        self._drop_streaks: dict[str, int] = {}
        self._stall_anchor_steps: int | None = None
        self._stall_anchor_arms: dict[str, tuple[tuple[float, float, float], float, tuple[float, ...] | None]] = {}
        self._stall_anchor_aux: tuple[tuple[float, ...], tuple[float, ...]] | None = None
        self._stall_streak: int = 0

    def reset(self) -> None:
        self._drop_streaks.clear()
        self._stall_anchor_steps = None
        self._stall_anchor_arms.clear()
        self._stall_anchor_aux = None
        self._stall_streak = 0

    def check(
        self,
        *,
        spec: StageGuardSpec,
        start_arms: dict[str, Any],
        cur_arms: dict[str, Any],
        steps_used: int,
        backend: str,
        active_moves: dict[str, Any] | None = None,
        state: dict[str, Any] | None = None,
    ) -> GuardVerdict:
        # 1a. hold_guard: arm started holding & collapsed empty mid-transport
        if spec.enable_prop_drop and cur_arms and _backend_supports_contact_width(backend, cur_arms):
            for arm, cur_info in cur_arms.items():
                if not isinstance(cur_info, dict):
                    continue
                # Iter 6: on bimanual tasks, when `active_moves` identifies the moving arm(s),
                # NEVER fire `prop_hold_guard` on a stationary bracing/supporting arm that is NOT in flight!
                if active_moves and arm not in active_moves:
                    self._drop_streaks[arm] = 0
                    continue
                st_info = (start_arms or {}).get(arm)
                started_holding = _arm_holding_from_info(st_info, backend) if isinstance(st_info, dict) else False
                mv = (active_moves or {}).get(arm)
                mv_holding = bool(mv.get("was_holding")) if isinstance(mv, dict) else False
                if not (started_holding or mv_holding):
                    self._drop_streaks[arm] = 0
                    continue
                collapsed, gv = _arm_collapsed_empty(cur_info, backend)
                if collapsed:
                    self._drop_streaks[arm] = self._drop_streaks.get(arm, 0) + 1
                    if self._drop_streaks[arm] >= self.drop_confirm_ticks:
                        return GuardVerdict(
                            triggered=True,
                            layer="prop",
                            action="abort",
                            arm=arm,
                            reason=f"prop_hold_guard: {arm} arm dropped held object mid-flight (gripper={gv:.4f})",
                            metrics={"sublayer": "hold_guard", "arm": arm, "gripper": round(gv, 4)},
                        )
                else:
                    self._drop_streaks[arm] = 0

        # 1b. progress_guard: steps actively advancing while ALL arms are simultaneously frozen
        # (never false-trigger on a parked idle arm while the active arm moves on dual-arm robots!)
        if spec.enable_prop_stall and cur_arms and steps_used > 0:
            eff_min_steps = (
                int(spec.stall_min_steps_override)
                if spec.stall_min_steps_override is not None
                else self.stall_min_steps
            )
            eff_max_disp = (
                float(spec.stall_max_disp_m_override)
                if spec.stall_max_disp_m_override is not None
                else self.stall_max_disp_m
            )
            cur_parsed: dict[str, tuple[tuple[float, float, float], float, tuple[float, ...] | None]] = {}
            for arm, cur_info in cur_arms.items():
                if not isinstance(cur_info, dict):
                    continue
                xyz_raw = cur_info.get("xyz")
                if not (isinstance(xyz_raw, (list, tuple)) and len(xyz_raw) >= 3):
                    continue
                xyz = (float(xyz_raw[0]), float(xyz_raw[1]), float(xyz_raw[2]))
                if not all(math.isfinite(v) for v in xyz):
                    continue
                gv = float(cur_info.get("gripper") or 0.0)
                ori = _extract_arm_ori(cur_info)
                cur_parsed[str(arm)] = (xyz, gv, ori)

            if cur_parsed:
                # Extract non-arm body degrees of freedom (waist/head/mobile base) so WBC base driving or torso/head moves
                # never trigger false arm-stall aborts when arms remain parked in base_link!
                st_d = state if isinstance(state, dict) else {}
                cur_waist = tuple(float(v) for v in (st_d.get("waist") or []) if isinstance(v, (int, float)))
                cur_head = tuple(float(v) for v in (st_d.get("head") or []) if isinstance(v, (int, float)))
                cur_aux = (cur_waist, cur_head)
                chassis_moving = False
                cd = st_d.get("chassis_delta")
                if isinstance(cd, (list, tuple)) and any(isinstance(v, (int, float)) and abs(float(v)) >= 0.004 for v in cd):
                    chassis_moving = True
                if isinstance(active_moves, dict) and ("wheels" in active_moves or "base" in active_moves):
                    chassis_moving = True

                if self._stall_anchor_steps is None or not self._stall_anchor_arms:
                    self._stall_anchor_steps = int(steps_used)
                    self._stall_anchor_arms = dict(cur_parsed)
                    self._stall_anchor_aux = cur_aux
                    self._stall_streak = 0
                else:
                    max_disp = 0.0
                    max_dg = 0.0
                    max_dori = 0.0
                    any_progress = chassis_moving
                    if not any_progress and self._stall_anchor_aux is not None:
                        anc_w, anc_h = self._stall_anchor_aux
                        if len(cur_waist) == len(anc_w) and any(abs(a - b) >= 0.01 for a, b in zip(cur_waist, anc_w)):
                            any_progress = True
                        elif len(cur_head) == len(anc_h) and any(abs(a - b) >= 0.01 for a, b in zip(cur_head, anc_h)):
                            any_progress = True
                    for arm, (xyz, gv, ori) in cur_parsed.items():
                        if any_progress:
                            break
                        anc = self._stall_anchor_arms.get(arm)
                        if anc is None:
                            any_progress = True
                            break
                        (ax, ay, az), agv, aori = anc
                        disp = math.sqrt((xyz[0] - ax) ** 2 + (xyz[1] - ay) ** 2 + (xyz[2] - az) ** 2)
                        dg = abs(gv - agv)
                        d_ori = _ori_delta_deg(aori, ori)
                        max_disp = max(max_disp, disp)
                        max_dg = max(max_dg, dg)
                        max_dori = max(max_dori, d_ori)
                        if disp >= eff_max_disp or dg >= 0.005 or d_ori >= self.stall_min_ori_deg:
                            any_progress = True
                            break
                    if any_progress:
                        # At least one arm, torso/head, or mobile base made progress — refresh anchor!
                        self._stall_anchor_steps = int(steps_used)
                        self._stall_anchor_arms = dict(cur_parsed)
                        self._stall_anchor_aux = cur_aux
                        self._stall_streak = 0
                    else:
                        d_steps = int(steps_used) - self._stall_anchor_steps
                        if d_steps >= eff_min_steps:
                            self._stall_streak += 1
                            if self._stall_streak >= self.stall_confirm_ticks:
                                arm_lbl = next(iter(cur_parsed)) if len(cur_parsed) == 1 else "both"
                                return GuardVerdict(
                                    triggered=True,
                                    layer="prop",
                                    action="abort",
                                    arm=arm_lbl,
                                    reason=(
                                        f"prop_progress_guard: {arm_lbl} arm(s) stalled "
                                        f"(max_disp={max_disp * 1000.0:.1f}mm, d_ori={max_dori:.1f}deg over {d_steps} steps)"
                                    ),
                                    metrics={
                                        "sublayer": "progress_guard",
                                        "arm": arm_lbl,
                                        "disp_mm": round(max_disp * 1000.0, 2),
                                        "d_ori_deg": round(max_dori, 2),
                                        "d_steps": d_steps,
                                    },
                                )

        return GuardVerdict(triggered=False)


# ---------------------------------------------------------------------------
# Layer 2: Shadow-Normalized Arm-Masked Workspace Scene-Diff (G_diff)
# ---------------------------------------------------------------------------


def _resize_to_max_w(img: np.ndarray, max_w: int = 320) -> tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    if w <= max_w:
        return img, 1.0
    scale = float(max_w) / float(w)
    nh = max(16, int(round(h * scale)))
    if _cv2 is not None:
        interp = _cv2.INTER_AREA if img.ndim == 3 else _cv2.INTER_NEAREST
        out = _cv2.resize(img, (max_w, nh), interpolation=interp)
    else:  # pragma: no cover
        ys = np.linspace(0, h - 1, nh).astype(np.int32)
        xs = np.linspace(0, w - 1, max_w).astype(np.int32)
        out = img[np.ix_(ys, xs)]
    return out, scale


def _shadow_invariant_features(rgb_small: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract shadow-invariant (unit_chroma, norm_grad, norm_lum, raw_gray) in <0.7 ms at 240x180."""
    arr = np.asarray(rgb_small[:, :, :3], dtype=np.float32)
    # 1. L2 unit-vector RGB chromaticity (near-exact invariance to multiplicative shadow scaling I -> a*I!)
    norm_rgb = np.sqrt(arr[:, :, 0] * arr[:, :, 0] + arr[:, :, 1] * arr[:, :, 1] + arr[:, :, 2] * arr[:, :, 2]) + np.float32(6.0)
    chroma = arr / norm_rgb[:, :, None]

    # 2. Raw grayscale + local-illumination-normalized luminance & Sobel gradient (catches white/black objects too!)
    if _cv2 is not None:
        gray_u8 = _cv2.cvtColor(rgb_small[:, :, :3], _cv2.COLOR_RGB2GRAY)
        raw_gray = gray_u8.astype(np.float32) * np.float32(1.0 / 255.0)
        gray_blur = _cv2.boxFilter(raw_gray, _cv2.CV_32F, (3, 3), normalize=True)
        local_mean = _cv2.boxFilter(gray_blur, _cv2.CV_32F, (19, 19), normalize=True)
        norm_lum = gray_blur / (local_mean + np.float32(0.08))
        gx = _cv2.Sobel(norm_lum, _cv2.CV_32F, 1, 0, ksize=3)
        gy = _cv2.Sobel(norm_lum, _cv2.CV_32F, 0, 1, ksize=3)
        grad = _cv2.magnitude(gx, gy)
    else:  # pragma: no cover
        raw_gray = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]) / 255.0
        norm_lum = raw_gray / (float(raw_gray.mean()) + 0.08)
        gx = np.zeros_like(norm_lum)
        gy = np.zeros_like(norm_lum)
        gx[:, 1:-1] = (norm_lum[:, 2:] - norm_lum[:, :-2]) * 0.5
        gy[1:-1, :] = (norm_lum[2:, :] - norm_lum[:-2, :]) * 0.5
        grad = np.hypot(gx, gy)
    return chroma, grad, norm_lum, raw_gray


class ShadowNormalizedSceneDiff:
    """Fast (<1.6 ms) shadow-invariant arm-masked workspace change detector."""

    MAX_WIDTH: int = 240
    PIXEL_THRESH: float = 0.24          # Combined shadow-invariant change threshold per pixel
    MIN_BLOB_AREA_FRAC: float = 0.0038  # >= 0.38% of frame (~165 px at 240x180 ≈ 2.8x2.8 cm object)
    MIN_BLOB_MEAN_SCORE: float = 0.32   # Strong structural change inside the detected blob
    ARM_DILATE_PX: int = 16             # Dilate FK arm mask at 240w (~42 px at 640w) to cover curved ARX5 elbow shroud + 1-step lag
    BORDER_MARGIN_PX: int = 4           # Components touching frame border (without FK mask) = robot arm

    def __init__(
        self,
        *,
        pixel_thresh: float | None = None,
        min_blob_area_frac: float | None = None,
        min_blob_mean_score: float | None = None,
    ) -> None:
        self.pixel_thresh = float(pixel_thresh if pixel_thresh is not None else self.PIXEL_THRESH)
        self.min_blob_area_frac = float(
            min_blob_area_frac if min_blob_area_frac is not None else self.MIN_BLOB_AREA_FRAC
        )
        self.min_blob_mean_score = float(
            min_blob_mean_score if min_blob_mean_score is not None else self.MIN_BLOB_MEAN_SCORE
        )

    def prepare_reference(
        self,
        ref_rgb: np.ndarray,
        ref_robot_mask: np.ndarray | None = None,
    ) -> dict[str, Any] | None:
        """Precompute shadow-invariant reference features once per speculative window (2x speedup at 10 Hz!)."""
        if ref_rgb is None:
            return None
        a = np.asarray(ref_rgb, dtype=np.uint8)
        if a.ndim != 3:
            return None
        a_s, scale = _resize_to_max_w(a, self.MAX_WIDTH)
        c0, g0, y0, rg0 = _shadow_invariant_features(a_s)
        rm_s = None
        if ref_robot_mask is not None and getattr(ref_robot_mask, "shape", None) == a.shape[:2]:
            rm_raw, _ = _resize_to_max_w(np.asarray(ref_robot_mask, dtype=np.uint8), self.MAX_WIDTH)
            rm_s = (rm_raw > 0).astype(np.uint8)
        return {
            "shape_full": a.shape[:2],
            "shape_small": a_s.shape[:2],
            "scale": scale,
            "c0": c0,
            "g0": g0,
            "y0": y0,
            "rg0": rg0,
            "rm_s": rm_s,
        }

    def compare(
        self,
        ref_rgb: np.ndarray | None,
        cur_rgb: np.ndarray,
        *,
        ref_cache: dict[str, Any] | None = None,
        ref_robot_mask: np.ndarray | None = None,
        cur_robot_mask: np.ndarray | None = None,
        exclude_rc_radius: tuple[float, float, float] | None = None,
        dynamic_bg_mask: np.ndarray | None = None,
        exclude_border_components: bool = False,
    ) -> dict[str, Any]:
        """Compare two primary-camera RGB frames, returning structured change metrics + trigger flag."""
        t0 = time.perf_counter()
        if (ref_rgb is None and ref_cache is None) or cur_rgb is None:
            return {"triggered": False, "reason": "missing_frame", "cpu_ms": 0.0}
        b = np.asarray(cur_rgb, dtype=np.uint8)
        if b.ndim != 3:
            return {"triggered": False, "reason": "shape_mismatch", "cpu_ms": 0.0}

        if ref_cache is None:
            ref_cache = self.prepare_reference(ref_rgb, ref_robot_mask)
            if ref_cache is None:
                return {"triggered": False, "reason": "invalid_ref", "cpu_ms": 0.0}
        if ref_cache["shape_full"] != b.shape[:2]:
            return {"triggered": False, "reason": "shape_mismatch", "cpu_ms": 0.0}

        scale = float(ref_cache["scale"])
        hs, ws = ref_cache["shape_small"]
        c0, g0, y0, rg0 = ref_cache["c0"], ref_cache["g0"], ref_cache["y0"], ref_cache["rg0"]
        b_s, _ = _resize_to_max_w(b, self.MAX_WIDTH)
        c1, g1, y1, rg1 = _shadow_invariant_features(b_s)

        d_chroma = np.abs(c1 - c0).sum(axis=-1)
        d_grad = np.abs(g1 - g0)
        d_lum = np.abs(y1 - y0)

        # Combine shadow-invariant cues: unit-RGB chromatic shift excels on colored objects;
        # normalized luminance+gradient excels on white/black/gray objects while rejecting cast shadows!
        score = np.maximum(d_chroma * np.float32(1.4), np.float32(0.50) * d_grad + np.float32(0.50) * d_lum)

        # Build exclusion mask (1 = exclude)
        excl = np.zeros((hs, ws), dtype=np.uint8)
        has_fk_mask = False
        if ref_cache["rm_s"] is not None:
            has_fk_mask = True
            excl |= ref_cache["rm_s"]
        if cur_robot_mask is not None and getattr(cur_robot_mask, "shape", None) == b.shape[:2]:
            has_fk_mask = True
            rm_s, _ = _resize_to_max_w(np.asarray(cur_robot_mask, dtype=np.uint8), self.MAX_WIDTH)
            excl |= (rm_s > 0).astype(np.uint8)
        if has_fk_mask and _cv2 is not None:
            k_sz = 2 * self.ARM_DILATE_PX + 1
            kernel = _cv2.getStructuringElement(_cv2.MORPH_ELLIPSE, (k_sz, k_sz))
            excl = _cv2.dilate(excl, kernel)

        if dynamic_bg_mask is not None and getattr(dynamic_bg_mask, "shape", None) == b.shape[:2]:
            dm_s, _ = _resize_to_max_w(np.asarray(dynamic_bg_mask, dtype=np.uint8), self.MAX_WIDTH)
            excl |= (dm_s > 0).astype(np.uint8)

        if exclude_rc_radius is not None:
            er, ec, erad = exclude_rc_radius
            sr = int(round(float(er) * scale))
            sc = int(round(float(ec) * scale))
            srad = max(6, int(round(float(erad) * scale)))
            if _cv2 is not None:
                _cv2.circle(excl, (sc, sr), srad, 1, thickness=-1)
            else:
                yy, xx = np.ogrid[:hs, :ws]
                excl[((yy - sr) ** 2 + (xx - sc) ** 2) <= srad * srad] = 1

        valid_mask = excl == 0
        valid_frac = float(valid_mask.mean())
        if valid_frac < 0.15:
            return {
                "triggered": False,
                "reason": "mostly_occluded",
                "valid_frac": round(valid_frac, 3),
                "cpu_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

        score_masked = np.where(valid_mask, score, 0.0)
        binary = (score_masked >= self.pixel_thresh).astype(np.uint8)

        # Morphological opening to eliminate single-pixel sensor/antialiasing speckle
        if _cv2 is not None:
            k3 = _cv2.getStructuringElement(_cv2.MORPH_ELLIPSE, (3, 3))
            binary = _cv2.morphologyEx(binary, _cv2.MORPH_OPEN, k3)

        min_blob_px = max(45, int(round(self.min_blob_area_frac * float(hs * ws))))
        use_border_filter = bool(exclude_border_components or not has_fk_mask)

        best_area = 0
        best_mean = 0.0
        best_centroid = (0.0, 0.0)
        total_valid_fg = 0
        border_rejected_px = 0
        shadow_rejected_blobs = 0

        if _cv2 is not None:
            n_lbl, labels, stats, centroids = _cv2.connectedComponentsWithStats(binary, connectivity=8)
            bm = self.BORDER_MARGIN_PX
            for idx in range(1, n_lbl):
                area = int(stats[idx, _cv2.CC_STAT_AREA])
                if area < 18:
                    continue
                x = int(stats[idx, _cv2.CC_STAT_LEFT])
                y = int(stats[idx, _cv2.CC_STAT_TOP])
                w = int(stats[idx, _cv2.CC_STAT_WIDTH])
                h = int(stats[idx, _cv2.CC_STAT_HEIGHT])
                cx_s, cy_s = float(centroids[idx][0]), float(centroids[idx][1])
                touches_border = (x <= bm) or (y <= bm) or (x + w >= ws - bm) or (y + h >= hs - bm)
                # Exclude robot shoulder/side-arm mount margins (upper-left/upper-right arm bases and
                # extreme left/right dual-arm tabletop elbow/jaw edges in top-mount & head cams)
                in_shoulder_margin = (
                    (cy_s < hs * 0.38 and (cx_s < ws * 0.11 or cx_s > ws * 0.89))
                    or (use_border_filter and cy_s < hs * 0.16)
                    or (use_border_filter and (x <= bm * 2 or x + w >= ws - bm * 2) and (cx_s < ws * 0.12 or cx_s > ws * 0.88))
                )
                if (use_border_filter and touches_border) or in_shoulder_margin:
                    border_rejected_px += area
                    continue
                comp_mask = labels == idx
                comp_mean = float(score_masked[comp_mask].mean())
                comp_chroma = float(d_chroma[comp_mask].mean())
                # Affine-illumination & 1D-edge shadow rejection:
                # 1. Pure shadow/antialiasing step boundaries form thin 1D strips (min(w, h) < 7 px at 240w)
                #    or hollow rings (fill_ratio < 0.28) with near-zero unit-RGB chromatic shift.
                # 2. Pure cast shadows over textured objects scale raw luminance multiplicatively,
                #    keeping raw-grayscale zero-mean patch NCC high (~0.80-0.99) on a padded window,
                #    whereas a displaced/toppled physical object breaks local structural correlation!
                if area >= min_blob_px and comp_mean >= self.min_blob_mean_score and comp_chroma < 0.095:
                    fill_ratio = float(area) / float(max(1, w * h))
                    min_dim = min(w, h)
                    aspect = float(max(w, h)) / float(max(1, min_dim))
                    if min_dim < 7 or (aspect >= 4.2 and comp_chroma < 0.045) or (fill_ratio < 0.32 and comp_chroma < 0.045):
                        shadow_rejected_blobs += 1
                        continue
                    pad = max(8, min_dim // 2)
                    by0, by1 = max(0, y - pad), min(hs, y + h + pad)
                    bx0, bx1 = max(0, x - pad), min(ws, x + w + pad)
                    raw_ncc = _ncc_zero_mean(rg0[by0:by1, bx0:bx1], rg1[by0:by1, bx0:bx1])
                    if raw_ncc >= 0.75 or (fill_ratio < 0.38 and raw_ncc >= 0.55):
                        shadow_rejected_blobs += 1
                        continue
                total_valid_fg += area
                if area > best_area and comp_mean >= self.min_blob_mean_score:
                    best_area = area
                    best_mean = comp_mean
                    cx, cy = float(centroids[idx][0]), float(centroids[idx][1])
                    best_centroid = (round(cy / max(scale, 1e-6), 1), round(cx / max(scale, 1e-6), 1))
        else:  # pragma: no cover
            total_valid_fg = int(binary.sum())
            best_area = total_valid_fg
            best_mean = float(score_masked[binary > 0].mean()) if total_valid_fg > 0 else 0.0

        triggered = bool(best_area >= min_blob_px and best_mean >= self.min_blob_mean_score)
        cpu_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "triggered": triggered,
            "best_blob_px": int(best_area),
            "min_blob_px": int(min_blob_px),
            "best_blob_frac": round(float(best_area) / float(hs * ws), 5),
            "best_blob_mean": round(float(best_mean), 3),
            "total_fg_px": int(total_valid_fg),
            "border_rejected_px": int(border_rejected_px),
            "centroid_rc": list(best_centroid),
            "has_fk_mask": has_fk_mask,
            "valid_frac": round(valid_frac, 3),
            "cpu_ms": cpu_ms,
        }


# ---------------------------------------------------------------------------
# Layer 3: Cross-Simulator Auto-Bound 10 Hz Pure-RGB Target-Patch NCC Guard
# ---------------------------------------------------------------------------


def _ncc_extract_patch_feats(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arr = np.asarray(rgb[:, :, :3], dtype=np.float32)
    denom = arr.sum(axis=-1, keepdims=True) + 16.0
    chroma = arr / denom
    gray = arr.mean(axis=-1) / 255.0
    if _cv2 is not None:
        gx = _cv2.Sobel(gray, _cv2.CV_32F, 1, 0, ksize=3)
        gy = _cv2.Sobel(gray, _cv2.CV_32F, 0, 1, ksize=3)
        grad = np.hypot(gx, gy)
    else:  # pragma: no cover
        gx = np.zeros_like(gray)
        gy = np.zeros_like(gray)
        gx[:, 1:-1] = (gray[:, 2:] - gray[:, :-2]) * 0.5
        gy[1:-1, :] = (gray[2:, :] - gray[:-2, :]) * 0.5
        grad = np.hypot(gx, gy)
    return gray, chroma, grad


def _ncc_zero_mean(a: np.ndarray, b: np.ndarray) -> float:
    af = a.reshape(-1)
    bf = b.reshape(-1)
    am = af - float(af.mean())
    bm = bf - float(bf.mean())
    den = float(np.linalg.norm(am) * np.linalg.norm(bm))
    if den < 1e-7:
        return 0.0
    return float(np.dot(am, bm) / den)


@dataclass
class _AutoTargetPatch:
    target_id: str
    arm: str
    target_xyz: tuple[float, float, float]
    base_rc: tuple[float, float]
    live_rc: tuple[float, float]
    tpl_gray: np.ndarray
    tpl_chroma: np.ndarray
    tpl_grad: np.ndarray
    tpl_rad: int
    search_rad: int
    scale: float
    abort_streak: int = 0
    last_score: float = 1.0
    last_shift_px: float = 0.0


class CrossSimTargetPatchGuard:
    """Camera-agnostic 10 Hz (<1.2 ms) pure-RGB NCC target guard for ANY robot simulator.

    - Uses gripper-pixel proximity freeze (`eef_dist_px < FREEZE_EEF_PX`) AND optional FK mask
      so approaching grippers NEVER trigger self-occlusion false positives.
    - Detects both major target shifts (`>= MAJOR_SHIFT_PX`) and unobstructed vanishing
      (`base_ncc < VANISH_BASE_CONF and best_ncc < VANISH_BEST_CONF`) with 2-tick confirmation.
    """

    MAX_WIDTH: int = 480
    TPL_RAD_PX: int = 13
    SEARCH_RAD_PX: int = 54
    MAJOR_SHIFT_PX: float = 20.0      # ~6-8 cm at 480w tabletop scale
    FREEZE_EEF_PX: float = 42.0       # Freeze tracking once gripper enters 42 px radius of target
    FREEZE_EEF_3D_M: float = 0.16     # 3D EEF-to-target self-occlusion cone freeze (works without FK/world_map!)
    FREEZE_EEF_XY_M: float = 0.11     # Planar XY self-occlusion cone freeze above target
    MIN_ACTION_CONF: float = 0.68
    MIN_PEAK_MARGIN: float = 0.05
    STATIC_STAY_CONF: float = 0.74
    VANISH_BASE_CONF: float = 0.25
    VANISH_BEST_CONF: float = 0.38
    CONFIRM_TICKS: int = 3

    def __init__(self) -> None:
        self._patches: dict[str, _AutoTargetPatch] = {}

    def reset(self) -> None:
        self._patches.clear()

    def bind_target(
        self,
        *,
        target_id: str,
        arm: str,
        target_xyz: Sequence[float],
        base_rc_full: tuple[float, float],
        ref_rgb: np.ndarray,
        robot_mask: np.ndarray | None = None,
    ) -> bool:
        if ref_rgb is None or ref_rgb.ndim != 3:
            return False
        img_s, scale = _resize_to_max_w(np.asarray(ref_rgb, dtype=np.uint8), self.MAX_WIDTH)
        hs, ws = img_s.shape[:2]
        r0 = int(round(float(base_rc_full[0]) * scale))
        c0 = int(round(float(base_rc_full[1]) * scale))
        rad = min(
            self.TPL_RAD_PX,
            r0 - 1,
            hs - 2 - r0,
            c0 - 1,
            ws - 2 - c0,
        )
        if rad < 8:
            return False
        y0, y1 = r0 - rad, r0 + rad + 1
        x0, x1 = c0 - rad, c0 + rad + 1
        if robot_mask is not None and getattr(robot_mask, "shape", None) == ref_rgb.shape[:2]:
            rm_s, _ = _resize_to_max_w(np.asarray(robot_mask, dtype=np.uint8), self.MAX_WIDTH)
            if float((rm_s[y0:y1, x0:x1] > 0).mean()) > 0.30:
                return False
        g, c, gr = _ncc_extract_patch_feats(img_s[y0 - 1 : y1 + 1, x0 - 1 : x1 + 1])
        tpl_gray = np.ascontiguousarray(g[1:-1, 1:-1])
        tpl_chroma = np.ascontiguousarray(c[1:-1, 1:-1])
        tpl_grad = np.ascontiguousarray(gr[1:-1, 1:-1])
        # Reject completely featureless uniform table patches
        if float(tpl_gray.std()) < 0.012 and float(tpl_chroma.std()) < 0.010:
            return False
        self._patches[target_id] = _AutoTargetPatch(
            target_id=target_id,
            arm=str(arm),
            target_xyz=(float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])),
            base_rc=(float(r0), float(c0)),
            live_rc=(float(r0), float(c0)),
            tpl_gray=tpl_gray,
            tpl_chroma=tpl_chroma,
            tpl_grad=tpl_grad,
            tpl_rad=rad,
            search_rad=self.SEARCH_RAD_PX,
            scale=scale,
        )
        return True

    def check_frame(
        self,
        cur_rgb: np.ndarray,
        *,
        robot_mask: np.ndarray | None = None,
        eef_rcs_full: Sequence[tuple[float, float]] | None = None,
        cur_eef_xyzs: Sequence[Sequence[float]] | None = None,
        min_confirm_ticks: int | None = None,
    ) -> GuardVerdict:
        if not self._patches or cur_rgb is None or cur_rgb.ndim != 3:
            return GuardVerdict(triggered=False)
        t0 = time.perf_counter()
        img_s, scale = _resize_to_max_w(np.asarray(cur_rgb, dtype=np.uint8), self.MAX_WIDTH)
        hs, ws = img_s.shape[:2]
        rm_s = None
        if robot_mask is not None and getattr(robot_mask, "shape", None) == cur_rgb.shape[:2]:
            rm_s, _ = _resize_to_max_w(np.asarray(robot_mask, dtype=np.uint8), self.MAX_WIDTH)
            rm_s = rm_s > 0

        eef_pts = [
            (float(r) * scale, float(c) * scale)
            for (r, c) in (eef_rcs_full or [])
            if math.isfinite(float(r)) and math.isfinite(float(c))
        ]
        eef_3d = [
            (float(p[0]), float(p[1]), float(p[2]))
            for p in (cur_eef_xyzs or [])
            if isinstance(p, (list, tuple)) and len(p) >= 3 and all(math.isfinite(float(v)) for v in p[:3])
        ]

        for p in list(self._patches.values()):
            rad = p.tpl_rad
            br, bc = int(round(p.base_rc[0])), int(round(p.base_rc[1]))
            # Freeze if any gripper enters the 3D/XY self-occlusion cone OR 2D pixel radius around target!
            occluded_3d = False
            min_eef_3d = 9.9
            for ex, ey, ez in eef_3d:
                dxy = math.hypot(ex - p.target_xyz[0], ey - p.target_xyz[1])
                d3 = math.sqrt((ex - p.target_xyz[0]) ** 2 + (ey - p.target_xyz[1]) ** 2 + (ez - p.target_xyz[2]) ** 2)
                if d3 < min_eef_3d:
                    min_eef_3d = d3
                if d3 < self.FREEZE_EEF_3D_M or dxy < self.FREEZE_EEF_XY_M:
                    occluded_3d = True
                    break
            if occluded_3d or any(math.hypot(er - br, ec - bc) < self.FREEZE_EEF_PX for (er, ec) in eef_pts):
                p.abort_streak = 0
                continue
            y0, y1 = br - rad, br + rad + 1
            x0, x1 = bc - rad, bc + rad + 1
            if y0 < 0 or y1 > hs or x0 < 0 or x1 > ws:
                continue
            if rm_s is not None and float(rm_s[y0:y1, x0:x1].mean()) > 0.30:
                p.abort_streak = 0
                continue

            srad = p.search_rad
            sy0, sy1 = max(0, br - srad), min(hs, br + srad + 1)
            sx0, sx1 = max(0, bc - srad), min(ws, bc + srad + 1)
            if (sy1 - sy0) < (2 * rad + 1) or (sx1 - sx0) < (2 * rad + 1):
                continue

            sg, sc, sgr = _ncc_extract_patch_feats(img_s[sy0:sy1, sx0:sx1])
            # Evaluate base patch directly first (fast path!)
            by0, bx0 = y0 - sy0, x0 - sx0
            th, tw = p.tpl_gray.shape[:2]
            base_g = _ncc_zero_mean(sg[by0 : by0 + th, bx0 : bx0 + tw], p.tpl_gray)
            base_c = _ncc_zero_mean(sc[by0 : by0 + th, bx0 : bx0 + tw], p.tpl_chroma)
            base_score = 0.5 * base_g + 0.5 * base_c
            if base_score >= self.STATIC_STAY_CONF:
                p.last_score = base_score
                p.last_shift_px = 0.0
                p.abort_streak = 0
                continue

            # Full local NCC search
            if _cv2 is not None:
                m_g = _cv2.matchTemplate(sg, p.tpl_gray, _cv2.TM_CCOEFF_NORMED)
                m_gr = _cv2.matchTemplate(sgr, p.tpl_grad, _cv2.TM_CCOEFF_NORMED)
                m_c = np.zeros_like(m_g)
                for ch in range(3):
                    m_c += _cv2.matchTemplate(
                        np.ascontiguousarray(sc[:, :, ch]),
                        np.ascontiguousarray(p.tpl_chroma[:, :, ch]),
                        _cv2.TM_CCOEFF_NORMED,
                    )
                m_c /= 3.0
                smap = np.nan_to_num(0.40 * m_g + 0.40 * m_c + 0.20 * m_gr, nan=-1.0)
                if rm_s is not None:
                    rbox = _cv2.boxFilter(rm_s[sy0:sy1, sx0:sx1].astype(np.float32), _cv2.CV_32F, (tw, th), normalize=True)
                    hr, hc = th // 2, tw // 2
                    occ = rbox[hr : hr + smap.shape[0], hc : hc + smap.shape[1]]
                    if occ.shape == smap.shape:
                        smap = np.where(occ > 0.30, -1.0, smap)
                flat = int(np.argmax(smap))
                mr, mc = divmod(flat, smap.shape[1])
                best_score = float(smap[mr, mc])
                # Peak margin outside 8px exclusion radius
                mh, mw = smap.shape
                side = smap.copy()
                side[max(0, mr - 8) : min(mh, mr + 9), max(0, mc - 8) : min(mw, mc + 9)] = -1.0
                sidelobe = float(np.max(side))
                peak_margin = max(0.0, best_score - max(-1.0, sidelobe)) if sidelobe > -0.99 else 1.0
                cand_r = sy0 + mr + th * 0.5
                cand_c = sx0 + mc + tw * 0.5
            else:  # pragma: no cover
                best_score = base_score
                peak_margin = 0.0
                cand_r, cand_c = float(br), float(bc)

            shift_px = math.hypot(cand_r - p.base_rc[0], cand_c - p.base_rc[1])
            p.last_score = best_score
            p.last_shift_px = shift_px

            vanished = base_score < self.VANISH_BASE_CONF and best_score < self.VANISH_BEST_CONF
            shifted_major = (
                shift_px >= self.MAJOR_SHIFT_PX
                and best_score >= self.MIN_ACTION_CONF
                and peak_margin >= self.MIN_PEAK_MARGIN
                and base_score < self.STATIC_STAY_CONF
            )

            if vanished or shifted_major:
                p.abort_streak += 1
                need_ticks = self.CONFIRM_TICKS if min_confirm_ticks is None else max(1, int(min_confirm_ticks))
                if p.abort_streak >= need_ticks:
                    cpu_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                    why = (
                        f"ncc_target_vanished: target '{p.target_id}' disappeared at base_rc "
                        f"(base={base_score:.2f}, best={best_score:.2f})"
                        if vanished
                        else f"ncc_target_shift: target '{p.target_id}' shifted {shift_px:.1f}px "
                        f"(best={best_score:.2f}, margin={peak_margin:.2f})"
                    )
                    return GuardVerdict(
                        triggered=True,
                        layer="ncc",
                        action="abort",
                        arm=p.arm,
                        reason=why,
                        metrics={
                            "sublayer": "vanished" if vanished else "major_shift",
                            "target_id": p.target_id,
                            "shift_px": round(shift_px, 1),
                            "base_score": round(base_score, 3),
                            "best_score": round(best_score, 3),
                            "peak_margin": round(peak_margin, 3),
                            "min_eef_3d_m": round(min_eef_3d, 3) if min_eef_3d < 9.0 else None,
                            "base_rc_full": [round(p.base_rc[0] / max(1e-6, p.scale), 1), round(p.base_rc[1] / max(1e-6, p.scale), 1)],
                            "cand_rc_full": [round(cand_r / max(1e-6, p.scale), 1), round(cand_c / max(1e-6, p.scale), 1)],
                        },
                        cpu_ms=cpu_ms,
                    )
            else:
                p.abort_streak = 0

        return GuardVerdict(triggered=False, cpu_ms=round((time.perf_counter() - t0) * 1000.0, 3))


# ---------------------------------------------------------------------------
# Unified Orchestrator-Facing CodeAsGuardEngine
# ---------------------------------------------------------------------------


class CodeAsGuardEngine:
    """Thread-safe unified 3-layer Code-as-Guard engine with Anti-Thrashing Cooldown & Table 11a telemetry."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        guard_mode: str = "full_l0_l3",
        enable_visual_guards: bool = True,
        enable_jit_rebind: bool = True,
        max_consecutive_aborts: int = 2,
        max_phase_visual_aborts: int = 3,
        min_remaining_s: float = 0.0,
        audit_dir: str | Path | None = None,
    ) -> None:
        gm = str(guard_mode or "full_l0_l3").strip().lower()
        self.guard_mode = gm
        self.enabled = bool(enabled) and (gm != "off")
        self.enable_scene_diff_layer = self.enabled and bool(enable_visual_guards) and (gm in ("full_l0_l3", "l1_l2"))
        self.enable_ncc_layer = self.enabled and bool(enable_visual_guards) and (gm == "full_l0_l3")
        self.enable_visual_guards = self.enable_scene_diff_layer or self.enable_ncc_layer
        self.enable_jit_rebind = bool(enable_jit_rebind) and self.enable_ncc_layer
        self.max_consecutive_aborts = max(1, int(max_consecutive_aborts))
        self.max_phase_visual_aborts = max(2, int(max_phase_visual_aborts))
        env_min_rem = str(os.environ.get("GALBOT_GUARD_MIN_REMAINING_S") or "").strip()
        eff_min_rem = float(min_remaining_s or 0.0)
        if eff_min_rem <= 0.0 and env_min_rem:
            try:
                eff_min_rem = max(0.0, float(env_min_rem))
            except ValueError:
                eff_min_rem = 0.0
        self.min_remaining_s = max(0.0, eff_min_rem)
        env_audit = str(os.environ.get("GALBOT_GUARD_AUDIT_DIR") or "").strip()
        self._audit_dir: Path | None = Path(audit_dir) if audit_dir else (Path(env_audit) if env_audit else None)
        self._audit_seq: int = 0

        self._lock = threading.RLock()
        self._prop = ProprioceptiveGuard()
        self._diff = ShadowNormalizedSceneDiff()
        self._ncc = CrossSimTargetPatchGuard()

        self._backend = ""
        self._task_name = ""
        self._instruction_low = ""
        self._dynamic_bg_mask: np.ndarray | None = None

        # Active stage context
        self._active_spec: StageGuardSpec | None = None
        self._active_epoch: int = 0
        self._active_label: str = ""
        self._active_start_arms: dict[str, Any] = {}
        self._active_start_base_pos: tuple[float, ...] | None = None
        self._active_pre_rgb: np.ndarray | None = None
        self._active_pre_mask: np.ndarray | None = None
        self._auto_bound_move_ids: set[tuple[str, int]] = set()
        self._auto_anchor_by_move: dict[tuple[str, int], str] = {}

        # Speculative window context
        self._spec_windows: dict[str, dict[str, Any]] = {}
        self._live_diff_streak: int = 0

        # Anti-thrashing state
        self._consecutive_guard_aborts: int = 0
        self._phase_visual_aborts: dict[str, int] = {}
        self._cooldown_turns_remaining: int = 0
        self._cooldown_fallbacks: int = 0

        # Full Table 11a telemetry
        self._frames_total: int = 0
        self._cpu_ms_samples: list[float] = []
        self._aborts_prop: int = 0
        self._aborts_diff: int = 0
        self._aborts_ncc: int = 0
        self._post_grasp_prunes: int = 0
        self._runtime_api_events: dict[str, int] = {}
        self._spec_checks: int = 0
        self._spec_rollbacks: int = 0
        self._jit_rebind_attempts: int = 0
        self._jit_rebind_hits: int = 0
        self._jit_drift_mm_sum: float = 0.0
        self._tcp_abort_ms_samples: list[float] = []
        self._time_budget_suppressed: int = 0
        self._events: list[dict[str, Any]] = []

    def _suppress_for_time_budget(
        self,
        state: dict[str, Any] | None,
        *,
        layer: str,
        reason: str,
        cpu_ms: float = 0.0,
    ) -> GuardVerdict | None:
        """Time-Budgeted Rollback Criterion: suppress cloud-TTFT rollback/abort if T_rem < min_remaining_s."""
        if self.min_remaining_s <= 0.0 or not isinstance(state, dict):
            return None
        rem_raw = state.get("sim_rem_s")
        if rem_raw is None:
            return None
        try:
            rem_s = float(rem_raw)
        except (TypeError, ValueError):
            return None
        if (not math.isfinite(rem_s)) or rem_s >= self.min_remaining_s:
            return None
        with self._lock:
            self._time_budget_suppressed += 1
            self._record_cpu_locked(cpu_ms)
            self._log_event_locked("guard_time_budget_suppressed", {
                "layer": layer,
                "sim_rem_s": round(rem_s, 2),
                "min_remaining_s": round(self.min_remaining_s, 2),
                "reason": str(reason)[:160],
            })
        return GuardVerdict(
            triggered=False,
            layer=layer,
            action="none",
            reason=f"time_budget_suppressed(rem={rem_s:.1f}s<{self.min_remaining_s:.1f}s): {reason}",
            metrics={"sim_rem_s": round(rem_s, 2), "min_remaining_s": round(self.min_remaining_s, 2)},
            cpu_ms=cpu_ms,
        )

    def _log_event_locked(self, kind: str, data: dict[str, Any]) -> None:
        ev = {"ts": round(time.time(), 3), "kind": kind, **data}
        self._events.append(ev)
        if len(self._events) > 40:
            self._events = self._events[-40:]

    def _record_cpu_locked(self, ms: float) -> None:
        if math.isfinite(ms) and ms >= 0.0:
            self._cpu_ms_samples.append(float(ms))
            if len(self._cpu_ms_samples) > 4000:
                self._cpu_ms_samples = self._cpu_ms_samples[-2000:]

    @staticmethod
    def _extract_base_pos(state: dict[str, Any] | None) -> tuple[float, ...] | None:
        if not isinstance(state, dict):
            return None
        bp = state.get("base_pos")
        if isinstance(bp, (list, tuple)) and len(bp) >= 2:
            try:
                vals = tuple(float(v) for v in bp[:3])
                if all(math.isfinite(v) for v in vals):
                    return vals
            except (TypeError, ValueError):
                return None
        return None

    @staticmethod
    def _base_moved(p0: tuple[float, ...] | None, p1: tuple[float, ...] | None, tol_m: float = 0.015) -> bool:
        if p0 is None or p1 is None or len(p0) < 2 or len(p1) < 2:
            return False
        return math.hypot(p1[0] - p0[0], p1[1] - p0[1]) > tol_m

    def on_episode_start(
        self,
        *,
        backend: str,
        task_name: str,
        instruction: str = "",
        init_rgb: np.ndarray | None = None,
    ) -> None:
        with self._lock:
            self._backend = str(backend or "")
            self._task_name = str(task_name or "")
            self._instruction_low = str(instruction or "").strip().lower()
            self._dynamic_bg_mask = None
            self._spec_windows.clear()
            self._prop.reset()
            self._ncc.reset()

    def observe_idle_bg(self, frame_a: np.ndarray, frame_b: np.ndarray) -> None:
        """Optional t=0 idle-frame comparison to auto-mask continuous background motion (conveyors/trains)."""
        if frame_a is None or frame_b is None:
            return
        a = np.asarray(frame_a, dtype=np.uint8)
        b = np.asarray(frame_b, dtype=np.uint8)
        if a.ndim != 3 or b.ndim != 3 or a.shape[:2] != b.shape[:2]:
            return
        diff = np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=-1)
        mov = (diff > 18).astype(np.uint8)
        if int(mov.sum()) >= 40:
            if _cv2 is not None:
                k = _cv2.getStructuringElement(_cv2.MORPH_ELLIPSE, (15, 15))
                mov = _cv2.dilate(mov, k)
            with self._lock:
                self._dynamic_bg_mask = mov if self._dynamic_bg_mask is None else (self._dynamic_bg_mask | mov)

    def in_cooldown(self) -> bool:
        with self._lock:
            return self._cooldown_turns_remaining > 0

    def consume_turn_cooldown(self) -> bool:
        """Called at the start of each Slow Brain turn; returns True if this turn runs in Cooldown Safe Mode."""
        with self._lock:
            if self._cooldown_turns_remaining > 0:
                self._cooldown_turns_remaining -= 1
                return True
            return False

    def record_stage_progress_ok(self) -> None:
        """Reset consecutive guard-abort streak after a clean stage completes forward progress."""
        with self._lock:
            self._consecutive_guard_aborts = 0

    def record_tcp_abort_ms(self, ms: float) -> None:
        if math.isfinite(ms) and ms >= 0.0:
            with self._lock:
                self._tcp_abort_ms_samples.append(float(ms))

    def record_runtime_api_event(self, kind: str, payload: dict[str, Any] | None = None) -> None:
        """Record events emitted by sandbox `guard.*` primitives (`assert_holding`, `wait_event`, `check_target`)."""
        k = str(kind or "").strip().lower()
        if not k:
            return
        with self._lock:
            self._runtime_api_events[k] = self._runtime_api_events.get(k, 0) + 1
            if k == "assert_hold_prune":
                self._post_grasp_prunes += 1
                self._register_abort_locked("prop", "prop:assert_holding", str((payload or {}).get("reason") or k), dict(payload or {}))
            else:
                self._log_event_locked(f"guard_api_{k}", dict(payload or {}))

    def verify_post_stage(
        self,
        *,
        stage_label: str,
        stage_code: str,
        start_arms: dict[str, Any] | None,
        end_arms: dict[str, Any] | None,
        stage_steps: int,
        status: str,
        phys_fail: bool = False,
        terminal: bool = False,
        has_more_for_call: bool = False,
        is_spec_parent: bool = False,
        pre_rgb: np.ndarray | None = None,
        post_rgb: np.ndarray | None = None,
        end_state: dict[str, Any] | None = None,
    ) -> GuardVerdict:
        """Layer 1+ Post-Grasp Empty-Gripper Early Pruning (<0.05 ms).

        Fires ONLY when pruning actually eliminates blind downstream work (`has_more_for_call` or
        `is_spec_parent`) OR when the VLM explicitly annotated `# @guard hold`. Guarantees 0% FP
        on non-grasp interactions (push/press/drawer/door/knob), full pick+place stages, thin
        objects, and command-only/dexterous grippers (RoboTwin, RUABench Sharpa).
        """
        if not self.enabled or status != "ok" or terminal or int(stage_steps) <= 0:
            return GuardVerdict(triggered=False)
        t0 = time.perf_counter()
        with self._lock:
            backend = self._backend
            task_name = self._task_name
            in_cd = self._cooldown_turns_remaining > 0
        if in_cd:
            return GuardVerdict(triggered=False)

        spec = classify_stage_guard(
            stage_code=stage_code,
            stage_label=stage_label,
            start_arms=start_arms,
            is_speculative=is_spec_parent,
            backend=backend,
            task_name=task_name,
        )
        if spec.is_mobile_base_stage or spec.is_intentional_mutation:
            return GuardVerdict(triggered=False)

        code_low = _strip_comments_for_code_scan(stage_code)
        lbl_low = (stage_label or "").strip().lower()
        end_a = end_arms if isinstance(end_arms, dict) else {}
        start_a = start_arms if isinstance(start_arms, dict) else {}
        has_downstream = bool(has_more_for_call or is_spec_parent)
        contact_ok = _backend_supports_contact_width(backend, end_a or start_a)
        pure_grasp = _is_pure_grasp_stage_ending_closed(code_low, lbl_low)

        hit_reason = ""
        hit_arm: str | None = None
        hit_metrics: dict[str, Any] = {"sublayer": "post_grasp_prune"}

        # Rule A: Explicit `# @guard hold` / `# @guard hold(left|right)` annotated by VLM
        if spec.expect_hold_arm is not None and contact_ok and end_a:
            req = spec.expect_hold_arm
            if req in ("left", "right") and req in end_a:
                if not _arm_holding_from_info(end_a[req], backend):
                    hit_arm = req
                    gv = end_a[req].get("gripper")
                    hit_reason = (
                        f"post_grasp_prune(explicit_hold): {req} arm not holding after '{stage_label}' "
                        f"(gripper={gv})"
                    )
                    hit_metrics.update({"mode": "explicit_hold", "arm": req, "gripper": gv})
            elif not any(_arm_holding_from_info(info, backend) for info in end_a.values() if isinstance(info, dict)):
                hit_arm = "any"
                gaps = {k: v.get("gripper") for k, v in end_a.items() if isinstance(v, dict)}
                hit_reason = (
                    f"post_grasp_prune(explicit_hold): no arm holding after '{stage_label}' (gaps={gaps})"
                )
                hit_metrics.update({"mode": "explicit_hold", "gaps": gaps})

        # Rule B: Adapter-confirmed `phys_fail` on pure grasp stage with downstream stages/speculation queued
        # On contact-width backends (LIBERO/RoboCasa/RoboDojo), ALSO require true empty collapse (<=2.5mm on Panda,
        # <=0.011 on RoboDojo) so thin 3.5-7.1mm bowl rims lifted cleanly NEVER false-prune!
        if not hit_reason and has_downstream and phys_fail and pure_grasp:
            confirmed_empty = True
            if contact_ok and end_a:
                any_hold = any(_arm_holding_from_info(info, backend) for info in end_a.values() if isinstance(info, dict))
                any_empty = any(_arm_collapsed_empty(info, backend, strict=True)[0] for info in end_a.values() if isinstance(info, dict))
                confirmed_empty = (not any_hold) and any_empty
            if confirmed_empty:
                gaps = {k: v.get("gripper") for k, v in end_a.items() if isinstance(v, dict)}
                hit_arm = next(iter(end_a), "right") if end_a else "right"
                hit_reason = (
                    f"post_grasp_prune(phys_fail): grasp missed in '{stage_label}' (gaps={gaps}); "
                    f"pruning downstream blind transport/place stages"
                )
                hit_metrics.update({"mode": "phys_fail_grasp", "gaps": gaps})

        # Rule C: Automatic open -> strictly-collapsed-empty transition proof on pure grasp stage with downstream work
        if not hit_reason and has_downstream and contact_ok and pure_grasp and end_a:
            any_holding_now = any(
                _arm_holding_from_info(info, backend) for info in end_a.values() if isinstance(info, dict)
            )
            is_pick_and_lift = "pick_and_lift(" in code_low
            if not any_holding_now:
                for arm_k, end_info in end_a.items():
                    if not isinstance(end_info, dict):
                        continue
                    st_info = start_a.get(arm_k) if isinstance(start_a, dict) else None
                    started_open = _arm_open_from_info(st_info, backend) if isinstance(st_info, dict) else False
                    collapsed, gv = _arm_collapsed_empty(end_info, backend, strict=True)
                    if (started_open or is_pick_and_lift) and collapsed:
                        # For dual-arm `pick_and_lift(arm="right", ...)`, only fire if the closing arm matches or single-arm
                        if is_pick_and_lift and not started_open and len(end_a) > 1:
                            # Skip an untouched idle arm that was already closed before the stage unless named in code
                            if f'"{arm_k}"' not in code_low and f"'{arm_k}'" not in code_low:
                                continue
                        hit_arm = str(arm_k)
                        start_g_val = st_info.get("gripper") if isinstance(st_info, dict) else None
                        hit_reason = (
                            f"post_grasp_prune(empty_collapse): {arm_k} gripper ended empty "
                            f"({start_g_val}->{gv:.4f}) in '{stage_label}'; pruning blind downstream stages"
                        )
                        hit_metrics.update({
                            "mode": "open_to_empty",
                            "arm": str(arm_k),
                            "start_gripper": start_g_val,
                            "end_gripper": round(gv, 4),
                        })
                        break

        if not hit_reason:
            return GuardVerdict(triggered=False)

        cpu_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        suppressed = self._suppress_for_time_budget(
            end_state, layer="prop_post_grasp", reason=hit_reason, cpu_ms=cpu_ms
        )
        if suppressed is not None:
            return suppressed
        snap = self._save_audit_snapshot(
            layer="prop_post_grasp",
            reason=hit_reason,
            ref_rgb=pre_rgb,
            cur_rgb=post_rgb,
            metrics=hit_metrics,
        )
        if snap:
            hit_metrics["audit_png"] = snap
        with self._lock:
            self._post_grasp_prunes += 1
            self._record_cpu_locked(cpu_ms)
            self._register_abort_locked("prop", f"prop_post_grasp:{stage_label}", hit_reason, hit_metrics)
        return GuardVerdict(
            triggered=True,
            layer="prop",
            action="abort",
            arm=hit_arm,
            reason=hit_reason,
            metrics=hit_metrics,
            cpu_ms=cpu_ms,
        )

    def _register_abort_locked(self, layer: str, phase_key: str, reason: str, metrics: dict[str, Any]) -> None:
        if layer == "prop":
            self._aborts_prop += 1
        elif layer == "diff":
            self._aborts_diff += 1
        elif layer == "ncc":
            self._aborts_ncc += 1

        self._consecutive_guard_aborts += 1
        if layer in ("diff", "ncc"):
            self._phase_visual_aborts[phase_key] = self._phase_visual_aborts.get(phase_key, 0) + 1

        if (
            self._consecutive_guard_aborts >= self.max_consecutive_aborts
            or self._phase_visual_aborts.get(phase_key, 0) >= self.max_phase_visual_aborts
        ):
            if self._cooldown_turns_remaining <= 0:
                self._cooldown_fallbacks += 1
                self._log_event_locked("cooldown_engaged", {
                    "phase": phase_key,
                    "consec": self._consecutive_guard_aborts,
                    "phase_vis_aborts": self._phase_visual_aborts.get(phase_key, 0),
                })
            self._cooldown_turns_remaining = max(self._cooldown_turns_remaining, 1)

        self._log_event_locked(f"guard_abort_{layer}", {"reason": reason[:200], **metrics})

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
    ) -> StageGuardSpec:
        with self._lock:
            spec = classify_stage_guard(
                stage_code=stage_code,
                stage_label=stage_label,
                start_arms=start_arms,
                is_speculative=is_speculative,
                backend=self._backend,
                task_name=f"{self._task_name} {self._instruction_low}".strip(),
            )
            if not self.enable_scene_diff_layer or self._cooldown_turns_remaining > 0:
                spec.enable_scene_diff = False
            if not self.enable_ncc_layer or self._cooldown_turns_remaining > 0:
                spec.enable_target_ncc = False
            self._active_spec = spec
            self._active_epoch = int(stage_epoch)
            self._active_label = str(stage_label or "")
            self._active_start_arms = dict(start_arms or {})
            self._active_start_base_pos = self._extract_base_pos(start_state)
            self._active_pre_rgb = np.asarray(primary_rgb, dtype=np.uint8).copy() if primary_rgb is not None else None
            self._active_pre_mask = (
                np.asarray(robot_mask, dtype=bool).copy() if robot_mask is not None else None
            )
            self._live_diff_streak = 0
            self._auto_bound_move_ids.clear()
            self._auto_anchor_by_move.clear()
            self._prop.reset()
            self._ncc.reset()
            return spec

    def on_stage_end(self) -> None:
        with self._lock:
            self._active_spec = None
            self._active_epoch = 0
            self._live_diff_streak = 0
            self._prop.reset()
            self._ncc.reset()

    def _save_audit_snapshot(
        self,
        *,
        layer: str,
        reason: str,
        ref_rgb: np.ndarray | None,
        cur_rgb: np.ndarray | None,
        metrics: dict[str, Any] | None = None,
    ) -> str | None:
        """Save side-by-side REF vs CUR annotated JPEG for 100% visual TP/FP auditing."""
        if self._audit_dir is None or _cv2 is None or cur_rgb is None:
            return None
        try:
            self._audit_dir.mkdir(parents=True, exist_ok=True)
            with self._lock:
                self._audit_seq += 1
                seq = self._audit_seq
            cur = np.asarray(cur_rgb, dtype=np.uint8)
            if cur.ndim != 3 or cur.shape[2] < 3:
                return None
            cur_bgr = _cv2.cvtColor(cur[:, :, :3], _cv2.COLOR_RGB2BGR)
            if ref_rgb is not None and getattr(ref_rgb, "ndim", 0) == 3:
                ref_bgr = _cv2.cvtColor(np.asarray(ref_rgb, dtype=np.uint8)[:, :, :3], _cv2.COLOR_RGB2BGR)
                if ref_bgr.shape[:2] != cur_bgr.shape[:2]:
                    ref_bgr = _cv2.resize(ref_bgr, (cur_bgr.shape[1], cur_bgr.shape[0]))
            else:
                ref_bgr = np.zeros_like(cur_bgr)

            m = metrics or {}
            # Annotate diff centroid or NCC target/candidate boxes
            crc = m.get("centroid_rc")
            if isinstance(crc, (list, tuple)) and len(crc) >= 2:
                cr, cc = int(round(float(crc[0]))), int(round(float(crc[1])))
                _cv2.circle(cur_bgr, (cc, cr), 22, (0, 0, 255), 3)
                _cv2.circle(ref_bgr, (cc, cr), 22, (0, 255, 0), 2)
            brc = m.get("base_rc_full")
            if isinstance(brc, (list, tuple)) and len(brc) >= 2:
                br, bc = int(round(float(brc[0]))), int(round(float(brc[1])))
                _cv2.rectangle(ref_bgr, (bc - 24, br - 24), (bc + 24, br + 24), (0, 255, 0), 2)
                _cv2.rectangle(cur_bgr, (bc - 24, br - 24), (bc + 24, br + 24), (0, 255, 255), 2)
            krc = m.get("cand_rc_full")
            if isinstance(krc, (list, tuple)) and len(krc) >= 2:
                kr, kc = int(round(float(krc[0]))), int(round(float(krc[1])))
                _cv2.rectangle(cur_bgr, (kc - 24, kr - 24), (kc + 24, kr + 24), (0, 0, 255), 2)

            # Resize side-by-side to clean max height 360px
            h, w = cur_bgr.shape[:2]
            if h > 360:
                sc = 360.0 / float(h)
                nw = max(64, int(round(w * sc)))
                ref_bgr = _cv2.resize(ref_bgr, (nw, 360))
                cur_bgr = _cv2.resize(cur_bgr, (nw, 360))
            panel = np.concatenate([ref_bgr, cur_bgr], axis=1)
            bar = np.zeros((34, panel.shape[1], 3), dtype=np.uint8)
            txt = f"[{seq:03d} {layer.upper()}] {str(reason)[:115]}"
            _cv2.putText(bar, txt, (8, 23), _cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1, _cv2.LINE_AA)
            out_img = np.concatenate([bar, panel], axis=0)
            fname = f"ev_{seq:03d}_{layer}.jpg"
            out_path = self._audit_dir / fname
            _cv2.imwrite(str(out_path), out_img, [int(_cv2.IMWRITE_JPEG_QUALITY), 88])
            return str(out_path)
        except Exception:
            return None

    @staticmethod
    def _any_arm_holding(state: dict[str, Any] | None, backend: str) -> bool:
        if not isinstance(state, dict):
            return False
        arms = state.get("arms")
        if not isinstance(arms, dict):
            return False
        if str(backend or "").lower() == "robotwin":
            # RoboTwin gripper is command-only (0.0=closed, 1.0=open)
            return any(
                isinstance(info, dict) and info.get("gripper") is not None and float(info["gripper"]) < 0.45
                for info in arms.values()
            )
        return any(
            _arm_holding_from_info(info, backend)
            for info in arms.values()
            if isinstance(info, dict)
        )

    @staticmethod
    def _max_arm_disp_m(arms_a: dict[str, Any] | None, arms_b: dict[str, Any] | None) -> float:
        if not isinstance(arms_a, dict) or not isinstance(arms_b, dict):
            return 0.0
        mx = 0.0
        for k, a in arms_a.items():
            b = arms_b.get(k)
            if not isinstance(a, dict) or not isinstance(b, dict):
                continue
            pa = a.get("xyz") or a.get("tcp_pos") or a.get("eef_pos")
            pb = b.get("xyz") or b.get("tcp_pos") or b.get("eef_pos")
            if isinstance(pa, (list, tuple)) and isinstance(pb, (list, tuple)) and len(pa) >= 3 and len(pb) >= 3:
                try:
                    d = math.sqrt(sum((float(pa[i]) - float(pb[i])) ** 2 for i in range(3)))
                    if math.isfinite(d) and d > mx:
                        mx = d
                except (TypeError, ValueError):
                    pass
        return mx

    def begin_speculative_window(
        self,
        *,
        parent_call_id: str,
        ref_rgb: np.ndarray | None,
        ref_state: dict[str, Any] | None = None,
        ref_robot_mask: np.ndarray | None = None,
        kind: str = "retract",
        release_rc: tuple[float, float] | None = None,
    ) -> None:
        if not self.enabled or not self.enable_visual_guards:
            return
        # Scene-Diff is ONLY valid during empty-hand pure `retract`!
        # `opt_show` / `pre_end` run while the arm + held object are intentionally moving -> NEVER diff them!
        kind_norm = str(kind or "retract").strip().lower()
        if kind_norm != "retract":
            return
        with self._lock:
            backend = self._backend
            if self._cooldown_turns_remaining > 0:
                return
        if self._any_arm_holding(ref_state, backend):
            return
        ref_cache = self._diff.prepare_reference(ref_rgb, ref_robot_mask) if ref_rgb is not None else None
        ref_arms = (ref_state.get("arms") if isinstance(ref_state, dict) and isinstance(ref_state.get("arms"), dict) else {})
        with self._lock:
            if self._cooldown_turns_remaining > 0:
                return
            self._spec_windows[str(parent_call_id)] = {
                "kind": kind_norm,
                "ref_rgb": np.asarray(ref_rgb, dtype=np.uint8).copy() if ref_rgb is not None else None,
                "ref_cache": ref_cache,
                "ref_base_pos": self._extract_base_pos(ref_state),
                "ref_arms": {k: dict(v) for k, v in ref_arms.items() if isinstance(v, dict)},
                "ref_robot_mask": (
                    np.asarray(ref_robot_mask, dtype=bool).copy() if ref_robot_mask is not None else None
                ),
                "release_rc": release_rc,
                "started_at": time.monotonic(),
            }
            self._live_diff_streak = 0

    def verify_speculative_commit(
        self,
        *,
        parent_call_id: str,
        cur_rgb: np.ndarray | None,
        cur_state: dict[str, Any] | None = None,
        cur_robot_mask: np.ndarray | None = None,
        anchor_registry: Any = None,
    ) -> GuardVerdict:
        """Run Layer 2 Scene-Diff (+ Layer 3 anchor sanity) at the Speculative Commit-Barrier."""
        if not self.enabled or not self.enable_scene_diff_layer:
            return GuardVerdict(triggered=False)
        with self._lock:
            win = self._spec_windows.pop(str(parent_call_id), None)
            if win is None or self._cooldown_turns_remaining > 0:
                return GuardVerdict(triggered=False)
            ref_rgb = win.get("ref_rgb")
            ref_mask = win.get("ref_robot_mask")
            ref_bp = win.get("ref_base_pos")
            ref_arms = win.get("ref_arms") or {}
            rel_rc = win.get("release_rc")
            kind = str(win.get("kind") or "retract")
            dyn_bg = self._dynamic_bg_mask
            backend = self._backend
            task_low = f"{self._task_name} {self._instruction_low}".lower()

        if ref_rgb is None or cur_rgb is None or kind != "retract":
            return GuardVerdict(triggered=False)

        # Mobile base moved -> silence visual Scene-Diff!
        cur_bp = self._extract_base_pos(cur_state)
        if self._base_moved(ref_bp, cur_bp):
            return GuardVerdict(triggered=False, reason="mobile_base_silenced")

        # Non-FK / uncalibrated RGB-only simulators (robot_mask=None): subtracting an unmasked moving
        # arm/hand/deformable from ref_rgb hallucinates the arm silhouette as a diff blob!
        cur_arms = cur_state.get("arms") if isinstance(cur_state, dict) and isinstance(cur_state.get("arms"), dict) else {}
        if ref_mask is None or cur_robot_mask is None:
            if backend == "robocoliseum":
                return GuardVerdict(triggered=False, reason="uncalibrated_robocoliseum_silenced")
            if self._max_arm_disp_m(ref_arms, cur_arms) >= 0.012:
                return GuardVerdict(triggered=False, reason="non_fk_arm_moved_silenced")

        # Continuous-motion background task without learned mask -> stay conservative
        if any(tok in task_low for tok in _DYNAMIC_BG_TASK_TOKENS) and dyn_bg is None:
            return GuardVerdict(triggered=False, reason="dynamic_bg_silenced")

        excl_rc = (rel_rc[0], rel_rc[1], 36.0) if (rel_rc is not None and kind == "pre_end") else None
        res = self._diff.compare(
            ref_rgb,
            cur_rgb,
            ref_cache=win.get("ref_cache"),
            ref_robot_mask=ref_mask,
            cur_robot_mask=cur_robot_mask,
            exclude_rc_radius=excl_rc,
            dynamic_bg_mask=dyn_bg,
            exclude_border_components=(backend != "robodojo"),
        )
        cpu_ms = float(res.get("cpu_ms") or 0.0)
        if res.get("triggered"):
            why = (
                f"spec_commit_scene_diff({kind}): workspace mutated unexpectedly "
                f"(blob={res.get('best_blob_px')}px >= {res.get('min_blob_px')}px, "
                f"score={res.get('best_blob_mean')}, at={res.get('centroid_rc')})"
            )
            suppressed = self._suppress_for_time_budget(
                cur_state, layer="diff_commit", reason=why, cpu_ms=cpu_ms
            )
            if suppressed is not None:
                with self._lock:
                    self._frames_total += 1
                    self._spec_checks += 1
                return suppressed
            snap = self._save_audit_snapshot(layer="diff_commit", reason=why, ref_rgb=ref_rgb, cur_rgb=cur_rgb, metrics=res)
            if snap:
                res["audit_png"] = snap
            with self._lock:
                self._frames_total += 1
                self._spec_checks += 1
                self._record_cpu_locked(cpu_ms)
                self._spec_rollbacks += 1
                self._register_abort_locked("diff", f"spec:{kind}", why, res)
            return GuardVerdict(
                triggered=True,
                layer="diff",
                action="abort",
                reason=why,
                metrics=res,
                cpu_ms=cpu_ms,
            )
        with self._lock:
            self._frames_total += 1
            self._spec_checks += 1
            self._record_cpu_locked(cpu_ms)
        return GuardVerdict(triggered=False, metrics=res, cpu_ms=cpu_ms)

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
    ) -> GuardVerdict:
        """Execute one 10 Hz (<4 ms) asynchronous guard tick covering Layers 1, 2, and 3."""
        if not self.enabled:
            return GuardVerdict(triggered=False)
        t0 = time.perf_counter()
        with self._lock:
            if self._active_spec is None or int(stage_epoch) != self._active_epoch:
                return GuardVerdict(triggered=False)
            spec = self._active_spec
            start_arms = self._active_start_arms
            start_bp = self._active_start_base_pos
            pre_rgb = self._active_pre_rgb
            pre_mask = self._active_pre_mask
            backend = self._backend
            label = self._active_label
            in_cd = self._cooldown_turns_remaining > 0
            dyn_bg = self._dynamic_bg_mask
            spec_win = self._spec_windows.get(active_spec_parent_id) if active_spec_parent_id else None

        st = state or {}
        cur_arms = st.get("arms") if isinstance(st.get("arms"), dict) else {}
        steps_used = int(st.get("steps_used") or 0)

        # ---- Layer 1: Proprioceptive Invariant Guard (G_prop) ----
        v_prop = self._prop.check(
            spec=spec,
            start_arms=start_arms,
            cur_arms=cur_arms,
            steps_used=steps_used,
            backend=backend,
            active_moves=active_moves,
            state=st,
        )
        if v_prop.triggered:
            cpu_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            v_prop.cpu_ms = cpu_ms
            suppressed = self._suppress_for_time_budget(st, layer="prop", reason=v_prop.reason, cpu_ms=cpu_ms)
            if suppressed is not None:
                with self._lock:
                    self._frames_total += 1
                return suppressed
            snap = self._save_audit_snapshot(
                layer="prop", reason=v_prop.reason, ref_rgb=pre_rgb, cur_rgb=primary_rgb, metrics=v_prop.metrics
            )
            if snap:
                v_prop.metrics["audit_png"] = snap
            with self._lock:
                self._frames_total += 1
                self._record_cpu_locked(cpu_ms)
                self._register_abort_locked("prop", f"prop:{label}", v_prop.reason, v_prop.metrics)
            return v_prop

        # Auto-silence visual layers if mobile base moved OR live /odom velocity > 2 mm/s OR cooldown active
        cur_bp = self._extract_base_pos(st)
        base_vel_moving = False
        try:
            bv = st.get("base_vel_mps")
            if bv is not None and abs(float(bv)) > 0.002:
                base_vel_moving = True
        except (TypeError, ValueError):
            base_vel_moving = False
        visual_ok = (
            self.enable_visual_guards
            and not in_cd
            and primary_rgb is not None
            and not base_vel_moving
            and not self._base_moved(start_bp, cur_bp)
        )

        if not visual_ok:
            cpu_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            with self._lock:
                self._frames_total += 1
                self._record_cpu_locked(cpu_ms)
            return GuardVerdict(triggered=False, cpu_ms=cpu_ms)

        # ---- Layer 2 (Live): Mid-Retract Speculative Scene-Diff Early Preempt (2-tick confirmed, FK-masked only;
        # non-FK simulators verify Scene-Diff cleanly at Commit-Barrier once the retracting elbow clears!) ----
        if (
            self.enable_scene_diff_layer
            and spec_win is not None
            and spec_win.get("ref_rgb") is not None
            and robot_mask is not None
            and not self._base_moved(spec_win.get("ref_base_pos"), cur_bp)
        ):
            rel_rc = spec_win.get("release_rc")
            kind = str(spec_win.get("kind") or "retract")
            excl_rc = (rel_rc[0], rel_rc[1], 36.0) if (rel_rc is not None and kind == "pre_end") else None
            dres = self._diff.compare(
                spec_win["ref_rgb"],
                primary_rgb,
                ref_cache=spec_win.get("ref_cache"),
                ref_robot_mask=spec_win.get("ref_robot_mask"),
                cur_robot_mask=robot_mask,
                exclude_rc_radius=excl_rc,
                dynamic_bg_mask=dyn_bg,
                exclude_border_components=(backend != "robodojo"),
            )
            with self._lock:
                if dres.get("triggered"):
                    self._live_diff_streak += 1
                    if self._live_diff_streak >= 2:
                        cpu_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                        why = (
                            f"live_spec_scene_diff({kind}): workspace changed mid-retract "
                            f"(blob={dres.get('best_blob_px')}px, score={dres.get('best_blob_mean')})"
                        )
                        suppressed_live = self._suppress_for_time_budget(st, layer="diff_live", reason=why, cpu_ms=cpu_ms)
                        if suppressed_live is not None:
                            self._frames_total += 1
                            hit_live_diff = ("__SUPPRESSED__", suppressed_live)
                        else:
                            self._spec_rollbacks += 1
                            self._frames_total += 1
                            self._record_cpu_locked(cpu_ms)
                            self._register_abort_locked("diff", f"spec:{kind}", why, dres)
                            hit_live_diff = (why, cpu_ms)
                    else:
                        hit_live_diff = None
                else:
                    self._live_diff_streak = 0
                    hit_live_diff = None
            if hit_live_diff is not None:
                if hit_live_diff[0] == "__SUPPRESSED__":
                    return hit_live_diff[1]
                why, cpu_ms = hit_live_diff
                snap = self._save_audit_snapshot(
                    layer="diff_live", reason=why, ref_rgb=spec_win.get("ref_rgb"), cur_rgb=primary_rgb, metrics=dres
                )
                if snap:
                    dres["audit_png"] = snap
                    with self._lock:
                        if self._events and self._events[-1].get("kind") == "guard_abort_diff":
                            self._events[-1]["audit_png"] = snap
                return GuardVerdict(
                    triggered=True,
                    layer="diff",
                    action="abort",
                    reason=why,
                    metrics=dres,
                    cpu_ms=cpu_ms,
                )

        # ---- Layer 3: Auto-Bound 10 Hz Pure-RGB Target-Patch NCC Guard (G_ncc) ----
        if self.enable_ncc_layer and spec.enable_target_ncc and active_moves:
            # 3a. Calibrated 3D LiveAnchorRegistry path (RoboDojo: supports BOTH Silent JIT Re-Bind AND Major Abort!)
            if anchor_registry is not None:
                # Auto-bind open-gripper approach moves even if the VLM didn't explicitly call `robo.anchor()`!
                for a_arm, amv in active_moves.items():
                    if a_arm in ("wheels", "base") or not isinstance(amv, dict):
                        continue
                    mid = int(amv.get("move_id") or 0)
                    aid = amv.get("anchor_id")
                    tgt = amv.get("target_xyz")
                    if (
                        not aid
                        and mid > 0
                        and not amv.get("was_holding")
                        and isinstance(tgt, (list, tuple))
                        and len(tgt) == 3
                        and float(tgt[2]) <= 0.89
                    ):
                        mkey = (str(a_arm), mid)
                        with self._lock:
                            already = mkey in self._auto_bound_move_ids
                        if not already:
                            with self._lock:
                                self._auto_bound_move_ids.add(mkey)
                            bind_rgb = pre_rgb if pre_rgb is not None else primary_rgb
                            try:
                                bres = anchor_registry.bind(
                                    label=f"auto_{a_arm}_{mid}",
                                    hint_xyz=tgt,
                                    role="movable",
                                    head_rgb=bind_rgb,
                                    state=None,
                                )
                                if isinstance(bres, dict) and bres.get("anchor_id"):
                                    with self._lock:
                                        self._auto_anchor_by_move[mkey] = str(bres["anchor_id"])
                            except Exception:
                                pass

                try:
                    anchor_registry.update_frame(primary_rgb, robot_mask=robot_mask)
                except Exception:
                    pass

                for a_arm, amv in active_moves.items():
                    if a_arm in ("wheels", "base") or not isinstance(amv, dict):
                        continue
                    mid = int(amv.get("move_id") or 0)
                    aid = amv.get("anchor_id")
                    if not aid and mid > 0:
                        with self._lock:
                            aid = self._auto_anchor_by_move.get((str(a_arm), mid))
                    if not aid:
                        continue
                    try:
                        act_res = anchor_registry.check_midflight_steer(aid)
                    except Exception:
                        act_res = None
                    if not act_res:
                        continue
                    if act_res.get("action") == "steer" and self.enable_jit_rebind:
                        cpu_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                        with self._lock:
                            self._frames_total += 1
                            self._record_cpu_locked(cpu_ms)
                            self._jit_rebind_attempts += 1
                            self._jit_rebind_hits += 1
                            self._jit_drift_mm_sum += float(act_res.get("total_drift_mm") or act_res.get("step_mm") or 0.0)
                            self._log_event_locked("guard_jit_rebind", {"arm": a_arm, **act_res})
                        self._save_audit_snapshot(
                            layer="rebind",
                            reason=f"ncc_jit_rebind: {a_arm} shifted {act_res.get('total_drift_mm', 0.0)}mm",
                            ref_rgb=pre_rgb,
                            cur_rgb=primary_rgb,
                            metrics=act_res,
                        )
                        return GuardVerdict(
                            triggered=True,
                            layer="ncc",
                            action="rebind",
                            arm=str(a_arm),
                            dxyz=list(act_res.get("dxyz") or [0.0, 0.0, 0.0]),
                            reason=f"ncc_jit_rebind: {a_arm} shifted {act_res.get('total_drift_mm', 0.0)}mm",
                            metrics=act_res,
                            cpu_ms=cpu_ms,
                        )
                    if act_res.get("action") == "abort":
                        cpu_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                        why = str(act_res.get("reason") or "ncc_anchor_abort")
                        suppressed = self._suppress_for_time_budget(st, layer="ncc_anchor", reason=why, cpu_ms=cpu_ms)
                        if suppressed is not None:
                            with self._lock:
                                self._frames_total += 1
                            return suppressed
                        with self._lock:
                            self._frames_total += 1
                            self._record_cpu_locked(cpu_ms)
                            self._register_abort_locked("ncc", f"ncc:{label}", why, act_res)
                        self._save_audit_snapshot(
                            layer="ncc_anchor", reason=why, ref_rgb=pre_rgb, cur_rgb=primary_rgb, metrics=act_res
                        )
                        return GuardVerdict(
                            triggered=True,
                            layer="ncc",
                            action="abort",
                            arm=str(a_arm),
                            reason=why,
                            metrics=act_res,
                            cpu_ms=cpu_ms,
                        )

            # 3b. Camera-agnostic CrossSimTargetPatchGuard path (RoboTwin / LIBERO / RoboCasa / RUABench)
            elif project_fn is not None:
                for a_arm, amv in active_moves.items():
                    if a_arm in ("wheels", "base") or not isinstance(amv, dict) or amv.get("was_holding"):
                        continue
                    mid = int(amv.get("move_id") or 0)
                    tgt = amv.get("target_xyz")
                    if mid <= 0 or not (isinstance(tgt, (list, tuple)) and len(tgt) == 3):
                        continue
                    mkey = (str(a_arm), mid)
                    with self._lock:
                        already = mkey in self._auto_bound_move_ids
                    if not already:
                        with self._lock:
                            self._auto_bound_move_ids.add(mkey)
                        rc_proj = None
                        try:
                            rc_proj = project_fn(tgt)
                        except Exception:
                            rc_proj = None
                        if rc_proj is not None:
                            self._ncc.bind_target(
                                target_id=f"{a_arm}_{mid}",
                                arm=str(a_arm),
                                target_xyz=tgt,
                                base_rc_full=rc_proj,
                                ref_rgb=pre_rgb if pre_rgb is not None else primary_rgb,
                                robot_mask=pre_mask if pre_rgb is not None else robot_mask,
                            )

                eef_rcs: list[tuple[float, float]] = []
                eef_xyzs: list[Sequence[float]] = []
                for arm_info in cur_arms.values():
                    if isinstance(arm_info, dict):
                        ep = arm_info.get("xyz") or arm_info.get("tcp_pos") or arm_info.get("eef_pos")
                        if isinstance(ep, (list, tuple)) and len(ep) >= 3:
                            eef_xyzs.append(ep)
                            try:
                                erc = project_fn(ep)
                                if erc is not None:
                                    eef_rcs.append(erc)
                            except Exception:
                                pass
                # On blocking-RPC simulators (RoboTwin/LIBERO/RoboCasa) each midpoint yields 1 crisp stationary frame;
                # continuous 25 Hz streams (RoboDojo) keep 3-tick confirmation.
                need_ncc_ticks = 1 if backend in ("robotwin", "libero_pro", "robocasa") else None
                v_ncc = self._ncc.check_frame(
                    primary_rgb,
                    robot_mask=robot_mask,
                    eef_rcs_full=eef_rcs,
                    cur_eef_xyzs=eef_xyzs,
                    min_confirm_ticks=need_ncc_ticks,
                )
                if v_ncc.triggered:
                    cpu_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                    v_ncc.cpu_ms = cpu_ms
                    suppressed = self._suppress_for_time_budget(st, layer="ncc", reason=v_ncc.reason, cpu_ms=cpu_ms)
                    if suppressed is not None:
                        with self._lock:
                            self._frames_total += 1
                        return suppressed
                    snap = self._save_audit_snapshot(
                        layer="ncc", reason=v_ncc.reason, ref_rgb=pre_rgb, cur_rgb=primary_rgb, metrics=v_ncc.metrics
                    )
                    if snap:
                        v_ncc.metrics["audit_png"] = snap
                    with self._lock:
                        self._frames_total += 1
                        self._record_cpu_locked(cpu_ms)
                        self._register_abort_locked("ncc", f"ncc:{label}", v_ncc.reason, v_ncc.metrics)
                    return v_ncc

        cpu_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        with self._lock:
            self._frames_total += 1
            self._record_cpu_locked(cpu_ms)
        return GuardVerdict(triggered=False, cpu_ms=cpu_ms)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            cpu_arr = np.asarray(self._cpu_ms_samples, dtype=np.float64) if self._cpu_ms_samples else None
            tcp_arr = np.asarray(self._tcp_abort_ms_samples, dtype=np.float64) if self._tcp_abort_ms_samples else None
            return {
                "guard_enabled": self.enabled,
                "guard_visual_enabled": self.enable_visual_guards,
                "guard_frames_total": self._frames_total,
                "guard_cpu_ms_med": round(float(np.median(cpu_arr)), 3) if cpu_arr is not None else 0.0,
                "guard_cpu_ms_p95": round(float(np.percentile(cpu_arr, 95)), 3) if cpu_arr is not None else 0.0,
                "guard_cpu_ms_p99": round(float(np.percentile(cpu_arr, 99)), 3) if cpu_arr is not None else 0.0,
                "guard_aborts_total": self._aborts_prop + self._aborts_diff + self._aborts_ncc,
                "guard_aborts_prop": self._aborts_prop,
                "guard_aborts_diff": self._aborts_diff,
                "guard_aborts_ncc": self._aborts_ncc,
                "guard_post_grasp_prunes": self._post_grasp_prunes,
                "guard_runtime_api_events": dict(self._runtime_api_events),
                "guard_spec_checks": self._spec_checks,
                "guard_spec_rollbacks": self._spec_rollbacks,
                "jit_rebind_attempts": self._jit_rebind_attempts,
                "jit_rebind_hits": self._jit_rebind_hits,
                "jit_rebind_avg_mm": (
                    round(self._jit_drift_mm_sum / self._jit_rebind_hits, 1) if self._jit_rebind_hits else 0.0
                ),
                "tcp_abort_ms_med": round(float(np.median(tcp_arr)), 2) if tcp_arr is not None else 0.0,
                "tcp_abort_ms_p95": round(float(np.percentile(tcp_arr, 95)), 2) if tcp_arr is not None else 0.0,
                "guard_cooldown_fallbacks": self._cooldown_fallbacks,
                "guard_min_remaining_s": round(self.min_remaining_s, 2),
                "guard_time_budget_suppressed": self._time_budget_suppressed,
                "guard_events": list(self._events[-20:]),
            }


__all__ = [
    "CodeAsGuardEngine",
    "CrossSimTargetPatchGuard",
    "GuardVerdict",
    "ProprioceptiveGuard",
    "ShadowNormalizedSceneDiff",
    "StageGuardSpec",
    "classify_stage_guard",
]
