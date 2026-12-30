"""Three-Tier Brain Router & Streaming Protocol Builder (Paper Section 3 & Fig. 1a).

Unifies L1 Fast Reflex (`none`/`low`, ~2.4 s TTFT) and L2 Deliberate Slow Planning
(`medium`/`high`/`max`) over a single shared-KV model, replacing 36 legacy `skydive_v*`
policy strings with clean hardware/clock/urgency-driven routing rules.
"""
from __future__ import annotations

import re
from typing import Any

from ..config import RunConfig
from ..substrate.capabilities import CapabilitySpec


# True imminent-hazard keywords requiring instant Turn-0 `none` reflex (sub-15s physical hazard / irreversible damage).
IMMINENT_HAZARD_RE = re.compile(
    r"\b(leak|leaking|spill|spilling|flood|drip|dripping|agar|gel|gelation|solidif\w*|"
    r"train|locomotive|oncoming|derail|railroad|falling|turntable)\b"
    r"|\brolling\s+balls?\b"
    r"|\btrack\b.*\b(cart|train|obstacle|carton)\b",
    re.IGNORECASE,
)

# Universal physical-countdown & moving-window keywords requiring direct Turn-0 action protocol (no 2-turn survey tax).
URGENT_COUNTDOWN_RE = re.compile(
    r"\b(leak|leaking|spill|spilling|flood|drip|dripping|agar|gel|gelation|solidif\w*|"
    r"train|locomotive|oncoming|derail|railroad|falling|conveyor|belt|egg|turntable|"
    r"moving|passing|passes|traveling|exits|exiting|rail|spinning|launcher|sweeping|diverter|rotat\w*|window)\b"
    r"|\brolling\s+balls?\b"
    r"|\btrack\b.*\b(cart|train|obstacle|carton)\b",
    re.IGNORECASE,
)

DYNAMIC_MOVING_RE = re.compile(
    r"\b(conveyor|belt|turntable|moving|passing|spinning|wind|fan|gust|shipping|carton|route|diverter|pendulum)\b",
    re.IGNORECASE,
)


def fast_effort_for_model(model_name: str) -> str:
    """Select the fastest zero-reasoning effort tier supported cleanly by `model_name`."""
    m_low = str(model_name or "").strip().lower()
    if any(k in m_low for k in ("gpt-6-sol", "gpt-6-luna", "gpt-6.1-sol", "gpt-6-astra")):
        return "low"
    return "none"


def is_urgent_countdown(instruction: str, *, max_sim_time_s: float = 0.0) -> bool:
    if max_sim_time_s > 0.0 and max_sim_time_s <= 65.0:
        return True
    return bool(URGENT_COUNTDOWN_RE.search(str(instruction or "")))


class BrainRouter:
    """Maps `(config, capability, turn_context)` -> reasoning effort tier (`none|low|medium|high|max`)."""

    def __init__(self, config: RunConfig, capability: CapabilitySpec, *, model_name: str = "") -> None:
        self.config = config
        self.cap = capability
        self.model_name = str(model_name or config.model or "")
        self.fast_eff = fast_effort_for_model(self.model_name)

    def select_effort(
        self,
        *,
        turn_idx: int,
        instruction: str,
        last_turn_had_failure: bool = False,
        last_turn_phys_fail: bool = False,
        last_turn_hard_fail: bool = False,
        consecutive_failures: int = 0,
        last_turn_committed_stage: bool = False,
        last_turn_cycle_detected: bool = False,
        last_turn_had_images: bool = True,
        last_turn_image_count: int = 1,
        consecutive_zero_image_turns: int = 0,
        pending_spec: bool = False,
        sim_rem_s: float | None = None,
        max_sim_time_s: float = 0.0,
        in_guard_cooldown: bool = False,
        suite_hint: str = "",
    ) -> str:
        bm = self.config.brain_mode
        if bm == "fixed":
            eff = self.config.fixed_effort
        elif bm == "l1_only":
            eff = self.fast_eff
        elif bm == "l2_only":
            if turn_idx == 0 or last_turn_hard_fail or consecutive_failures >= 2:
                eff = "max"
            elif last_turn_had_failure or last_turn_phys_fail or last_turn_committed_stage or last_turn_image_count >= 3:
                eff = "high"
            else:
                eff = "medium"
        else:
            eff = self._route_tri_speed(
                turn_idx=turn_idx,
                instruction=instruction,
                last_turn_had_failure=last_turn_had_failure,
                last_turn_phys_fail=last_turn_phys_fail,
                last_turn_hard_fail=last_turn_hard_fail,
                consecutive_failures=consecutive_failures,
                last_turn_committed_stage=last_turn_committed_stage,
                last_turn_cycle_detected=last_turn_cycle_detected,
                last_turn_had_images=last_turn_had_images,
                last_turn_image_count=last_turn_image_count,
                consecutive_zero_image_turns=consecutive_zero_image_turns,
                pending_spec=pending_spec,
                sim_rem_s=sim_rem_s,
                max_sim_time_s=max_sim_time_s,
                suite_hint=suite_hint,
            )

        if in_guard_cooldown and bm != "l1_only" and eff in ("none", "low"):
            eff = "medium" if self.cap.is_hard_realtime_1x else "high"
        return eff

    def _route_tri_speed(
        self,
        *,
        turn_idx: int,
        instruction: str,
        last_turn_had_failure: bool,
        last_turn_phys_fail: bool,
        last_turn_hard_fail: bool,
        consecutive_failures: int,
        last_turn_committed_stage: bool,
        last_turn_cycle_detected: bool,
        last_turn_had_images: bool,
        last_turn_image_count: int,
        consecutive_zero_image_turns: int,
        pending_spec: bool,
        sim_rem_s: float | None,
        max_sim_time_s: float,
        suite_hint: str,
    ) -> str:
        bk = self.cap.benchmark
        instr_low = str(instruction or "").lower()

        # --- Path 1A: Hard 1x Real-Time & Real Hardware (RUABench online-real-time 1x, Real G1-84, Real G3-163) ---
        if self.cap.is_hard_realtime_1x:
            is_dex = self.cap.is_dexterous
            is_dual_or_dex = self.cap.is_bimanual or is_dex
            is_ultra_tight = (max_sim_time_s > 0.0 and max_sim_time_s <= 55.0)
            is_imminent_hazard = bool(IMMINENT_HAZARD_RE.search(instr_low))
            is_urgent = is_urgent_countdown(instruction, max_sim_time_s=max_sim_time_s)
            is_dynamic = is_urgent or bool(DYNAMIC_MOVING_RE.search(instr_low))
            is_static_precision = (not is_dynamic) and (max_sim_time_s == 0.0 or max_sim_time_s >= 75.0)

            if turn_idx == 0:
                # Iter 4 (proven via Iter 1/2 vs Iter 3c A/B across all 4 embodiments):
                # Use `none` ONLY on true sub-55s tight countdowns or imminent physical hazards (train/leak/agar/rolling balls).
                # Dual-arm/dexterous/moving-belt tasks need `low` CoT on Turn 0 (~5.0s wall, same speed as `none` but clean kinematics!).
                return self.fast_eff if (is_ultra_tight or is_imminent_hazard) else "low"
            if sim_rem_s is not None and sim_rem_s <= 22.0:
                if (last_turn_hard_fail or consecutive_failures >= 2) and sim_rem_s > 12.0:
                    return "low"
                return self.fast_eff
            if turn_idx == 1:
                if is_ultra_tight or (sim_rem_s is not None and sim_rem_s <= 25.0):
                    return self.fast_eff
                # Iter 4: NEVER jump Turn 1 to slow `medium` (8-14s tax killed COLD-RETRIEVE-DEX & W-U15-DEX!).
                return "low"
            if last_turn_hard_fail or consecutive_failures >= 2:
                if is_ultra_tight:
                    return "low"
                if consecutive_failures >= 3 and (sim_rem_s is None or sim_rem_s > 75.0):
                    return "high"
                if sim_rem_s is None or sim_rem_s > 40.0:
                    return "medium"
                return "low"
            if last_turn_cycle_detected:
                if is_ultra_tight or (sim_rem_s is not None and sim_rem_s <= 40.0):
                    return "low"
                return "medium"
            if pending_spec:
                return "low" if ((is_static_precision or is_dual_or_dex) and not is_ultra_tight) else self.fast_eff
            if is_ultra_tight:
                return "low" if (last_turn_had_failure or last_turn_phys_fail or is_dual_or_dex) else self.fast_eff
            # Iter 4: single minor failure / plan_failed stays on fast `low` on 1x (eliminates 10-13s medium stalls!).
            if is_static_precision or is_dual_or_dex or last_turn_had_failure or last_turn_phys_fail or last_turn_image_count >= 1:
                return "low"
            return self.fast_eff

        # --- Path 1B: Online-Paced Real-Time (RUABench online-slow 1/8x & online-medium 1/4x) ---
        # 4x-8x more wall-clock slack than 1x: preserve deliberate 3D accuracy while keeping Lookahead streaming!
        if self.cap.clock_mode == "online_paced":
            is_dex = self.cap.is_dexterous
            is_dual_or_dex = self.cap.is_bimanual or is_dex
            is_slow = (self.cap.timing_mode in ("online-slow", "slow")) or (
                self.cap.time_scale is not None and self.cap.time_scale <= 0.15
            )
            if last_turn_hard_fail or consecutive_failures >= 2:
                return "high" if (is_dex or is_slow) else "medium"
            if turn_idx == 0:
                return "high" if (is_slow and is_dex) else "medium"
            if last_turn_had_failure or last_turn_phys_fail or last_turn_cycle_detected:
                return "medium" if is_dual_or_dex else "low"
            if pending_spec or not last_turn_had_images:
                return "low" if is_dual_or_dex else self.fast_eff
            if is_dex:
                return "medium"
            return "medium" if (is_slow and last_turn_image_count >= 2) else "low"

        # --- Path 2: LIBERO-PRO Champion Parity (Iter L5, 97.5-100%) ---
        if bk in ("libero", "libero_pro"):
            is_multi = (
                ("libero_10" in suite_hint.lower())
                or ("both" in instr_low)
                or any(k in instr_low for k in ("microwave", "drawer", "cabinet", "stove"))
            )
            if last_turn_hard_fail or consecutive_failures >= 4:
                return "max"
            if consecutive_failures >= 2 or last_turn_phys_fail or last_turn_had_failure or last_turn_committed_stage:
                return "high"
            if turn_idx == 0:
                return "high" if is_multi else "low"
            if pending_spec:
                return "low" if (is_multi or turn_idx >= 6) else self.fast_eff
            if is_multi:
                return "medium" if (turn_idx >= 4 or last_turn_had_images) else "low"
            if turn_idx >= 10:
                return "medium" if last_turn_had_images else "low"
            if turn_idx >= 6:
                return "low"
            return self.fast_eff

        # --- Path 3: RoboTwin 2.0 Champion Parity (Iter T5, 94.0%) ---
        if bk == "robotwin":
            is_complex = any(
                kw in instr_low
                for kw in ("cabinet", "drawer", "dump", "three", "scanner", "scan ", "hanging", "hang ", "shoes", "both bottles", "three bowls")
            )
            if last_turn_hard_fail or consecutive_failures >= 4:
                return "max"
            if consecutive_failures >= 2 or last_turn_phys_fail or last_turn_had_failure or last_turn_committed_stage:
                return "high"
            if turn_idx == 0:
                return "medium" if is_complex else "low"
            if pending_spec:
                return "low" if (is_complex or turn_idx >= 7) else self.fast_eff
            if is_complex or turn_idx >= 7:
                return "medium" if last_turn_had_images else "low"
            return self.fast_eff

        # --- Path 4: RoboCasa365 / RoboDojo / RoboColiseum / RUABench Offline & Slow ---
        if turn_idx == 0 or last_turn_hard_fail or consecutive_failures >= 2:
            return "max"
        if (
            turn_idx == 1
            or last_turn_phys_fail
            or last_turn_had_failure
            or last_turn_committed_stage
            or last_turn_image_count >= 3
        ):
            return "high"
        if (pending_spec or not last_turn_had_images) and consecutive_zero_image_turns < 2:
            return "low"
        return "medium"


_STREAMING_PYTHON_TIP_STANDARD = (
    "\n\nStreaming Guarded Execution (`# @stage` overlapped dispatch + Cross-Turn Lookahead):\n"
    "- Eliminate 0-step churn: on Turn 0, combine target localization + your first pre-grasp/approach "
    "inside ONE `python` call using 2-4 top-level `# @stage <label>` headers (indent 0, never inside `def`/`if`/`for`/`try`).\n"
    "- Batch thick 3-4 `# @stage` blocks (pick + hold check + transport + place) into ONE turn; the moment "
    "you stream `# @stage 2`, `# @stage 1` begins executing on the robot in parallel.\n"
    "- Zero-loss Cross-Turn Lookahead: put `robo.show()` at the END of `# @stage N-1` (right after pick/place) "
    "and put pure free-space retract / `robo.home()` / next-object transit as `# @stage N` WITH NO `robo.show()` "
    "so Turn t+1 runs in parallel with robot motion."
)

_STREAMING_PYTHON_TIP_REALTIME = (
    "\n\nReal-Time Tri-Speed Streaming Protocol (Fast Pre-Approach + In-Flight Lookahead + Embodiment Contracts):\n"
    "- WORLD CLOCK IS TICKING! Target 2-5 thick turns per episode (NEVER 0-motion inspection turns!).\n"
    "- Slice each `python` call into 2-3 meaningful `# @stage <label>` blocks (indent 0).\n"
    "- On urgent/dynamic countdown tasks (leaks/trains/conveyors/turntables), emit DIRECT guarded multi-stage "
    "(`# @stage 1_approach` + `# @stage 2_act`) on Turn 0 with ZERO 2-turn survey tax.\n"
    "- On static precision / dexterous tasks, emit ONE compact `# @stage 1_pre_approach` block (<=10 lines, "
    "open gripper / `pinch_pregrasp`, NO `robo.show()`) so Turn 1 overlaps IN-FLIGHT with deeper 3D reasoning.\n"
    "- Never spend a 0-motion turn only calling `robo.show()` — the runtime auto-attaches a fresh post-turn frame when a turn emits 0 images."
)

_CODE_AS_GUARD_PROMPT_TIP = (
    "CODE-AS-GUARD RUNTIME (0-LLM <4 ms local CPU guard — active automatically):\n"
    "- Background L0-L3 guard auto-prunes missed grasps (empty gripper before transport/place), mid-flight drops, "
    "jammed stalls, and unexpected target shifts with ZERO extra `robo.show()` calls.\n"
    "- Optional stage directives: `# @guard hold`, `# @guard progress(steps=20)`.\n"
    "- Sandbox `guard` helpers: `guard.assert_holding(arm='auto')` after raw close+lift; "
    "`guard.wait_event(kind='roi_change'|'color_shift'|'motion_stop', roi=(r0,r1,c0,c1), timeout_s=5.0)` "
    "ONLY on real-time dynamic events (conveyor/light/titration)."
)


def build_streaming_tool_tip(cap: CapabilitySpec, *, is_streaming: bool) -> str:
    if not is_streaming:
        return ""
    if cap.is_realtime:
        return _STREAMING_PYTHON_TIP_REALTIME
    return _STREAMING_PYTHON_TIP_STANDARD


def build_runtime_protocol(
    config: RunConfig,
    cap: CapabilitySpec,
    instruction: str,
    *,
    max_sim_time_s: float = 0.0,
) -> list[str]:
    """Build concise, modality-honest protocol blocks injected into immutable `input[0]`."""
    blocks: list[str] = []
    if config.is_streaming and cap.is_hard_realtime_1x:
        urgent = is_urgent_countdown(instruction, max_sim_time_s=max_sim_time_s)
        if urgent:
            blocks.append(
                "REAL-TIME TRI-SPEED URGENT STREAMING PROTOCOL (1x LOCKSTEP):\n"
                "1. TURN 0 = DIRECT GUARDED MULTI-STAGE ACTION (ZERO 2-TURN SURVEY TAX): "
                "Refine exact target coordinates immediately and execute `# @stage 1_approach` + `# @stage 2_act` in Turn 0.\n"
                "2. On oncoming hazards (train/rolling balls), clear the obstacle FIRST; on leaks/spills, plug or catch immediately; "
                "on moving belts/rails/turntables with a short reachable window, measure velocity and execute the first pick/intercept immediately.\n"
                "3. Keep turns thick (2-5 turns total), never waste a 0-motion turn calling only `robo.show()`, and NEVER call `finish()` while required items/sub-goals remain incomplete."
            )
        else:
            blocks.append(
                "REAL-TIME TRI-SPEED STREAMING PROTOCOL (1x LOCKSTEP):\n"
                "1. TURN 0 = INSTANT VERIFY + SAFE PRE-APPROACH (<=10 lines, open gripper in-flight via `gripper=robo.OPEN` / `pinch_pregrasp`, NO `robo.show()`): "
                "Print exact 3D target & goal coords and immediately fly to safe hover (+0.14-0.16 m) so Turn 1 overlaps IN-FLIGHT with deeper reasoning.\n"
                "2. TURN 1+ = THICK CYCLES (2-5 turns total): Batch full pick->lift->transport->place (or local `for` loop for multi-item sets) "
                "sliced into 2-3 `# @stage` blocks; place `robo.show()` ONLY at the end of `# @stage 2` and pure retract in `# @stage 3`.\n"
                "3. NEVER call `finish()` early while time remains and required items/sub-goals are still incomplete!"
            )
    elif config.is_streaming and cap.clock_mode == "online_paced":
        scale_label = f"{cap.time_scale:g}x" if cap.time_scale else cap.timing_mode
        blocks.append(
            f"ONLINE-PACED STREAMING PROTOCOL ({cap.timing_mode}, {scale_label} sim clock):\n"
            "1. The world advances at reduced wall-clock pace (4x-8x deliberation slack vs 1x). Prioritize 3D grasp accuracy "
            "and clean collision-free geometry while keeping `# @stage` pipelining active.\n"
            "2. Combine target localization + first approach in Turn 0 (2-3 `# @stage` blocks), use `robo.show()` at the end of "
            "post-contact verification stages, and keep pure retract/transit in the final stage for cross-turn Lookahead."
        )
    if config.guard_enabled:
        blocks.append(_CODE_AS_GUARD_PROMPT_TIP)
    return blocks


__all__ = [
    "BrainRouter",
    "DYNAMIC_MOVING_RE",
    "IMMINENT_HAZARD_RE",
    "URGENT_COUNTDOWN_RE",
    "build_runtime_protocol",
    "build_streaming_tool_tip",
    "fast_effort_for_model",
    "is_urgent_countdown",
]
