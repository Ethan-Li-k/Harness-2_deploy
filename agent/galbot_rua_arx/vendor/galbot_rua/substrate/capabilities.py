"""Strict per-benchmark modality, clock, embodiment, and tool capability contracts.

Enforces hard scientific boundaries at runtime:
  - RGB-only benchmarks (`robodojo`, `robocoliseum` Newton/libuipc, `real_g3_163`) and
    ALL `direct_eef` runs are physically blocked from calling depth / world_map / RGB-D
    `t=0 LOCAL 3D SCENE` primitives.
  - Contact-width holding checks are strictly disabled on grippers lacking physical
    finger-width telemetry (`robotwin` commanded-only, dexterous Sharpa/Inspire hands).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

SensorModality = Literal["rgbd", "rgb_only"]
ClockMode = Literal["soft_continuous", "online_paced", "hard_realtime", "discrete_paused", "real_hardware"]
HandType = Literal["parallel_gripper", "dexterous_hand"]


class SensorModalityBoundaryError(PermissionError):
    """Raised when an `rgb_only` benchmark or `direct_eef` run attempts to access RGB-D depth APIs."""


@dataclass(frozen=True)
class CapabilitySpec:
    benchmark: str
    sensor_modality: SensorModality
    clock_mode: ClockMode
    embodiment: str
    n_arms: int
    arm_names: tuple[str, ...]
    hand_type: HandType = "parallel_gripper"
    has_mobile_base: bool = False
    has_contact_width: bool = True
    primary_camera: str = "cam_head"
    cameras: tuple[str, ...] = ("cam_head",)
    allowed_tools: tuple[str, ...] = ("python", "commit_stage", "finish")
    supports_fk_mask: bool = False
    supports_steer: bool = False
    supports_demos: bool = False
    direct_eef_max_pos_step_m: float = 0.05
    direct_eef_max_rot_step_rad: float = 0.35
    timing_mode: str = ""
    time_scale: float | None = None

    @property
    def is_rgbd(self) -> bool:
        return self.sensor_modality == "rgbd"

    @property
    def is_rgb_only(self) -> bool:
        return self.sensor_modality == "rgb_only"

    @property
    def is_bimanual(self) -> bool:
        return self.n_arms >= 2

    @property
    def is_dexterous(self) -> bool:
        return self.hand_type == "dexterous_hand"

    @property
    def is_realtime(self) -> bool:
        """True whenever world/sim wall-clock ticks during VLM thinking (1/8x, 1/4x, 1x, real hardware)."""
        return self.clock_mode in ("online_paced", "hard_realtime", "real_hardware")

    @property
    def is_hard_realtime_1x(self) -> bool:
        """True ONLY under 1x hard real-time lockstep or physical real-robot wall clock."""
        return self.clock_mode in ("hard_realtime", "real_hardware")

    def as_direct_eef(self) -> "CapabilitySpec":
        """Return a derived capability spec enforcing strict RGB-only Direct-EEF boundaries."""
        tools = ["analyze_python", "read_notes", "write_notes"]
        tools.append("act_eef_dual" if self.is_bimanual else "act_eef")
        if self.has_mobile_base:
            tools.append("move_base")
        if self.is_dexterous:
            tools.append("set_hand")
        tools.append("finish")
        return replace(
            self,
            sensor_modality="rgb_only",
            allowed_tools=tuple(tools),
            supports_demos=False,
        )


def enforce_rgbd_allowed(cap: CapabilitySpec | None, operation: str = "depth_access") -> None:
    """Hard runtime guard: raises `SensorModalityBoundaryError` on any `rgb_only` platform."""
    if cap is not None and cap.is_rgb_only:
        raise SensorModalityBoundaryError(
            f"Modality boundary violation: {operation!r} is forbidden on rgb_only platform "
            f"{cap.benchmark!r} (embodiment={cap.embodiment!r})."
        )


def is_rgbd_allowed(cap: CapabilitySpec | None) -> bool:
    return bool(cap is not None and cap.is_rgbd)


# Canonical benchmark factory presets (adapters may refine per-task, e.g. RoboColiseum has_depth)
def robodojo_capability() -> CapabilitySpec:
    return CapabilitySpec(
        benchmark="robodojo",
        sensor_modality="rgb_only",
        clock_mode="soft_continuous",
        embodiment="dual_arx_x5",
        n_arms=2,
        arm_names=("left", "right"),
        hand_type="parallel_gripper",
        has_mobile_base=False,
        has_contact_width=True,
        primary_camera="cam_head",
        cameras=("cam_head", "cam_left_wrist", "cam_right_wrist"),
        supports_fk_mask=True,
        supports_steer=True,
        supports_demos=True,
        direct_eef_max_pos_step_m=0.05,
        direct_eef_max_rot_step_rad=0.35,
    )


def libero_capability() -> CapabilitySpec:
    return CapabilitySpec(
        benchmark="libero_pro",
        sensor_modality="rgbd",
        clock_mode="soft_continuous",
        embodiment="panda_gripper",
        n_arms=1,
        arm_names=("right",),
        hand_type="parallel_gripper",
        has_mobile_base=False,
        has_contact_width=True,
        primary_camera="agentview",
        cameras=("agentview", "eye_in_hand"),
    )


def robotwin_capability() -> CapabilitySpec:
    return CapabilitySpec(
        benchmark="robotwin",
        sensor_modality="rgbd",
        clock_mode="soft_continuous",
        embodiment="dual_agilex",
        n_arms=2,
        arm_names=("left", "right"),
        hand_type="parallel_gripper",
        has_mobile_base=False,
        has_contact_width=False,  # RoboTwin reports commanded gripper position only!
        primary_camera="head_camera",
        cameras=("head_camera", "left_camera", "right_camera"),
    )


def robocasa_capability() -> CapabilitySpec:
    return CapabilitySpec(
        benchmark="robocasa",
        sensor_modality="rgbd",
        clock_mode="soft_continuous",
        embodiment="mobile_panda",
        n_arms=1,
        arm_names=("right",),
        hand_type="parallel_gripper",
        has_mobile_base=True,
        has_contact_width=True,
        primary_camera="robot0_agentview_left",
        cameras=("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"),
    )


def ruabench_capability(
    embodiment: str,
    *,
    timing_mode: str | None = None,
    is_online: bool | None = None,
    cameras: tuple[str, ...] = ("main",),
    primary_camera: str = "main",
) -> CapabilitySpec:
    emb_low = str(embodiment or "panda_gripper").strip().lower()
    is_dual = "dual" in emb_low
    is_dex = "sharpa" in emb_low or "dex" in emb_low

    if timing_mode is None:
        tm = "offline" if (is_online is False) else "online-real-time"
    else:
        tm = str(timing_mode).strip().lower()

    if tm in ("offline", "sync", "pause", "paused"):
        clock_mode: ClockMode = "soft_continuous"
        norm_tm = "offline"
        t_scale: float | None = None
    elif tm in ("online-slow", "slow", "1/8x", "0.125"):
        clock_mode = "online_paced"
        norm_tm = "online-slow"
        t_scale = 0.125
    elif tm in ("online-medium", "medium", "1/4x", "0.25"):
        clock_mode = "online_paced"
        norm_tm = "online-medium"
        t_scale = 0.25
    elif tm in ("online-real-time", "online-realtime", "realtime", "1x", "1.0"):
        clock_mode = "hard_realtime"
        norm_tm = "online-real-time"
        t_scale = 1.0
    else:
        # Handle optional custom positive scale like "0.5" or "1/2x"
        try:
            s_val = tm.rstrip("x")
            if "/" in s_val:
                num, den = s_val.split("/", 1)
                parsed_scale = float(num) / float(den)
            else:
                parsed_scale = float(s_val)
            clock_mode = "hard_realtime" if parsed_scale >= 0.75 else "online_paced"
            norm_tm = tm
            t_scale = parsed_scale
        except Exception:
            clock_mode = "hard_realtime"
            norm_tm = "online-real-time"
            t_scale = 1.0

    return CapabilitySpec(
        benchmark="ruabench",
        sensor_modality="rgbd",
        clock_mode=clock_mode,
        embodiment=emb_low,
        n_arms=2 if is_dual else 1,
        arm_names=("left", "right") if is_dual else ("right",),
        hand_type="dexterous_hand" if is_dex else "parallel_gripper",
        has_mobile_base=False,
        has_contact_width=not is_dex,
        primary_camera=primary_camera,
        cameras=tuple(cameras) if cameras else (primary_camera,),
        timing_mode=norm_tm,
        time_scale=t_scale,
    )


def robocoliseum_capability(
    *,
    robot_type: str,
    has_depth: bool,
    is_dexterous: bool,
    has_chassis: bool,
    n_arms: int = 2,
    cameras: tuple[str, ...] = ("head",),
    primary_camera: str = "head",
) -> CapabilitySpec:
    return CapabilitySpec(
        benchmark="robocoliseum",
        sensor_modality="rgbd" if has_depth else "rgb_only",
        clock_mode="discrete_paused",
        embodiment=str(robot_type or "galbot_g1").strip().lower(),
        n_arms=max(1, int(n_arms)),
        arm_names=("left", "right") if int(n_arms) >= 2 else ("right",),
        hand_type="dexterous_hand" if is_dexterous else "parallel_gripper",
        has_mobile_base=bool(has_chassis),
        has_contact_width=False,  # Genie Sim 4.0 grippers report normalized [0,1] state (0.92-0.995 on wide objects causes false GuardPruneError)
        primary_camera=primary_camera,
        cameras=tuple(cameras) if cameras else (primary_camera,),
    )


def real_galbot_capability(
    platform: str,
    *,
    has_depth: bool | None = None,
    has_mobile_base: bool | None = None,
    cameras: tuple[str, ...] = ("head_front", "left_wrist", "right_wrist"),
) -> CapabilitySpec:
    p = str(platform or "g3_163").strip().lower()
    is_g1 = ("g1" in p) or ("84" in p)
    rgbd = (is_g1 if has_depth is None else bool(has_depth))
    mobile = ((not is_g1) if has_mobile_base is None else bool(has_mobile_base))
    return CapabilitySpec(
        benchmark="real_g1_84" if is_g1 else "real_g3_163",
        sensor_modality="rgbd" if rgbd else "rgb_only",
        clock_mode="real_hardware",
        embodiment="galbot_g1_84" if is_g1 else "galbot_g3_163",
        n_arms=2,
        arm_names=("left", "right"),
        hand_type="parallel_gripper",
        has_mobile_base=mobile,
        has_contact_width=True,
        primary_camera=cameras[0] if cameras else "head_front",
        cameras=tuple(cameras),
        supports_fk_mask=False,
        supports_steer=False,
        supports_demos=False,
        direct_eef_max_pos_step_m=0.05,
        direct_eef_max_rot_step_rad=0.35,
    )


__all__ = [
    "CapabilitySpec",
    "ClockMode",
    "HandType",
    "SensorModality",
    "SensorModalityBoundaryError",
    "enforce_rgbd_allowed",
    "is_rgbd_allowed",
    "libero_capability",
    "real_galbot_capability",
    "robocasa_capability",
    "robocoliseum_capability",
    "robodojo_capability",
    "robotwin_capability",
    "ruabench_capability",
]
