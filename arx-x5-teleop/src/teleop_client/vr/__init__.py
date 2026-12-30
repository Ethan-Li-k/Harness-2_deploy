"""VR implementation of the generic teleop client contract."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy as np

from teleop_client.base import TeleopClient, ToolFloor
from teleop_client.vr.client import HEADING_MODES, VrTeleopClient
from teleop_client.vr.retarget import ROTATION_MODES, WORKSPACE_MODES, OneEuroConfig


@dataclasses.dataclass(frozen=True)
class _VrClientConfig:
    endpoint: str
    ack_endpoint: str
    input_timeout_s: float
    heartbeat_timeout_s: float
    arms: tuple[dict[str, object], ...]
    heading: dict[str, object] = dataclasses.field(default_factory=dict)


def _mapping(value: object, field: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be an object")
    return cast(Mapping[str, object], value)


def _finite(value: object, field: str) -> float:
    try:
        parsed = float(cast(Any, value))
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field} must be numeric") from error
    if not np.isfinite(parsed):
        raise ValueError(f"{field} must be finite")
    return parsed


def _positive(value: object, field: str) -> float:
    parsed = _finite(value, field)
    if parsed <= 0.0:
        raise ValueError(f"{field} must be positive")
    return parsed


def _tool_floor(value: object, field: str) -> dict[str, object] | None:
    floor = ToolFloor.from_config(value, field)
    return None if floor is None else dataclasses.asdict(floor)


def _filter_alpha(value: object, field: str) -> float:
    parsed = _finite(value, field)
    if not 0.0 < parsed <= 1.0:
        raise ValueError(f"{field} must be in (0, 1]")
    return parsed


def _one_euro(value: object, field: str) -> dict[str, float] | None:
    if value is None or (isinstance(value, Mapping) and not value):
        return None
    raw = _mapping(value, field)
    known = {"min_cutoff_hz", "beta", "rotation_min_cutoff_hz", "rotation_beta", "d_cutoff_hz"}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"{field} has unknown keys {sorted(unknown)}")
    parsed = {str(key): _finite(item, f"{field}.{key}") for key, item in raw.items()}
    OneEuroConfig(**parsed)  # range checks
    return parsed


def _rotation_scale(value: object, field: str) -> float:
    parsed = _finite(value, field)
    if not 0.0 <= parsed <= 2.0:
        raise ValueError(f"{field} must be in [0, 2]")
    return parsed


def _swing_clamp(value: object, field: str) -> float:
    parsed = _finite(value, field)
    if not (parsed == 0.0 or 30.0 <= parsed <= 175.0):
        raise ValueError(f"{field} must be 0 (off) or within [30, 175]")
    return parsed


def _pivot(value: object, field: str) -> list[float] | None:
    if value is None:
        return None
    try:
        vector = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field} must be a 3D vector") from error
    if vector.shape != (3,) or not np.all(np.isfinite(vector)) or np.linalg.norm(vector) > 0.5:
        raise ValueError(f"{field} must be a finite 3D vector shorter than 0.5 m")
    return vector.tolist()


def _bounded(value: object, field: str, low: float, high: float) -> float:
    parsed = _finite(value, field)
    if not low <= parsed <= high:
        raise ValueError(f"{field} must be in [{low}, {high}]")
    return parsed


def _rotation_mode(value: object, field: str) -> str:
    mode = str(value)
    if mode not in ROTATION_MODES:
        raise ValueError(f"{field} must be one of {list(ROTATION_MODES)}, got {mode!r}")
    return mode


def _axis(value: object, field: str) -> list[float] | None:
    if value is None:
        return None
    try:
        vector = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field} must be a 3D vector") from error
    if vector.shape != (3,) or not np.all(np.isfinite(vector)) or np.linalg.norm(vector) < 1e-6:
        raise ValueError(f"{field} must be a finite non-zero 3D vector")
    return vector.tolist()


def _roll_sign(value: object, field: str) -> float:
    parsed = _finite(value, field)
    if parsed not in (1.0, -1.0):
        raise ValueError(f"{field} must be +1 or -1")
    return parsed


def _heading(value: object, field: str) -> dict[str, object]:
    if value is None:
        return {}
    raw = _mapping(value, field)
    mode = str(raw.get("mode", "session"))
    if mode not in HEADING_MODES:
        raise ValueError(f"{field}.mode must be one of {list(HEADING_MODES)}")
    average = _positive(raw.get("average_s", 1.0), f"{field}.average_s")
    if average > 10.0:
        raise ValueError(f"{field}.average_s must be <= 10")
    return {
        "mode": mode,
        "offset_deg": _finite(raw.get("offset_deg", 0.0), f"{field}.offset_deg"),
        "average_s": average,
    }


def _rotation(value: object, field: str) -> np.ndarray:
    try:
        rotation = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field} must be a proper 3x3 rotation") from error
    if (
        rotation.shape != (3, 3)
        or not np.all(np.isfinite(rotation))
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
        or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-6)
    ):
        raise ValueError(f"{field} must be a proper 3x3 rotation")
    return rotation


def _gripper(value: object, field: str) -> dict[str, object]:
    raw = _mapping(value, field)
    mode = str(raw.get("mode", ""))
    if mode not in {"binary", "analog", "linear", "toggle"}:
        raise ValueError(f"{field}.mode is invalid")
    threshold = _finite(raw.get("threshold", 0.5), f"{field}.threshold")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"{field}.threshold must be in [0, 1]")
    return {
        "mode": mode,
        "threshold": threshold,
        "open_value": _finite(raw.get("open_value"), f"{field}.open_value"),
        "close_value": _finite(raw.get("close_value"), f"{field}.close_value"),
    }


def _workspace(value: object, field: str) -> dict[str, object] | None:
    if value is None or (isinstance(value, Mapping) and not value):
        return None
    raw = _mapping(value, field)
    try:
        minimum = np.asarray(raw.get("min"), dtype=np.float64)
        maximum = np.asarray(raw.get("max"), dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field} bounds are invalid") from error
    if (
        minimum.shape != (3,)
        or maximum.shape != (3,)
        or not np.all(np.isfinite(minimum))
        or not np.all(np.isfinite(maximum))
        or np.any(minimum >= maximum)
    ):
        raise ValueError(f"{field} bounds are invalid")
    return {"min": minimum, "max": maximum}


def _non_negative(value: object, field: str) -> float:
    parsed = _finite(value, field)
    if parsed < 0.0:
        raise ValueError(f"{field} must be non-negative")
    return parsed


def _workspace_mode(value: object, field: str) -> str:
    mode = str(value)
    if mode not in WORKSPACE_MODES:
        raise ValueError(f"{field} must be one of {list(WORKSPACE_MODES)}, got {mode!r}")
    return mode


def _parse_client_config(
    config: Mapping[str, object],
    *,
    arm_group_names: Sequence[str],
) -> _VrClientConfig:
    endpoint = str(config.get("endpoint", ""))
    ack_endpoint = str(config.get("ack_endpoint", ""))
    if not endpoint.startswith("tcp://") or not ack_endpoint.startswith("tcp://"):
        raise ValueError("VR client endpoint and ack_endpoint must use tcp://")
    if endpoint == ack_endpoint:
        raise ValueError("VR client endpoint and ack_endpoint must differ")

    shared_rotation = _rotation(
        config.get("base_from_xr_rotation"),
        "collection.teleop.client.base_from_xr_rotation",
    )
    shared_position_scale = _positive(
        config.get("position_scale"),
        "collection.teleop.client.position_scale",
    )
    shared_filter_alpha = _filter_alpha(
        config.get("eef_filter_alpha", 1.0),
        "collection.teleop.client.eef_filter_alpha",
    )
    shared_gripper = _gripper(
        config.get("gripper") or {},
        "collection.teleop.client.gripper",
    )
    shared_workspace_mode = config.get("workspace_mode", "reject")
    # clamp mode: how far outside the box an engagement may anchor (then starts on it).
    shared_anchor_tolerance = config.get("workspace_anchor_tolerance_m", 0.0)
    shared_tool_floor = config.get("tool_floor")
    shared_one_euro = config.get("one_euro")
    shared_rotation_scale = config.get("rotation_scale", 1.0)
    shared_pivot = config.get("pivot_offset_m")
    shared_rotation_mode = config.get("rotation_mode", "full")
    shared_roll_controller_axis = config.get("roll_controller_axis")
    shared_roll_tool_axis = config.get("roll_tool_axis")
    shared_roll_sign = config.get("roll_sign", 1.0)
    shared_pitch_axis = config.get("pitch_controller_axis")
    shared_pitch_sign = config.get("pitch_sign", 1.0)
    shared_pitch_scale = config.get("pitch_scale", 1.0)
    shared_yaw_axis = config.get("yaw_controller_axis")
    shared_yaw_sign = config.get("yaw_sign", 1.0)
    shared_yaw_scale = config.get("yaw_scale", 1.0)
    shared_deadband = config.get("coupling_deadband_deg", 0.0)
    shared_roll_coupling = config.get("roll_coupling", 0.0)
    shared_hand_pivot = config.get("hand_pivot_offset_m")
    shared_yaw_pivot = config.get("yaw_pivot_offset_m")
    shared_swing_clamp = config.get("swing_clamp_deg", 0.0)
    shared_vlock = config.get("vertical_lock_deg", 0.0)
    shared_vblend = config.get("vertical_blend_deg", 10.0)

    arms_raw = _mapping(config.get("arms") or {}, "collection.teleop.client.arms")
    if not arms_raw:
        raise ValueError("collection.teleop.client.arms must not be empty")
    arms_by_name = {str(name): value for name, value in arms_raw.items()}
    configured_names = tuple(arms_by_name)
    expected_names = tuple(str(name) for name in arm_group_names)
    if len(set(expected_names)) != len(expected_names):
        raise ValueError("teleop arm group names must be unique")
    if expected_names and set(configured_names) != set(expected_names):
        raise ValueError(
            "collection.teleop.client.arms must match expected arm groups: "
            f"expected {sorted(expected_names)}, got {sorted(configured_names)}"
        )

    ordered_names = expected_names or configured_names
    hands: list[str] = []
    arms: list[dict[str, object]] = []
    for group_name in ordered_names:
        field = f"collection.teleop.client.arms.{group_name}"
        raw = _mapping(arms_by_name[group_name], field)
        hand = str(raw.get("controller", ""))
        if hand not in {"left", "right"}:
            raise ValueError(f"{field}.controller must be 'left' or 'right'")
        hands.append(hand)
        arm_gripper = _mapping(raw.get("gripper") or {}, f"{field}.gripper")
        arms.append(
            {
                "group_name": group_name,
                "controller": hand,
                "workspace": _workspace(raw.get("workspace"), f"{field}.workspace"),
                "workspace_mode": _workspace_mode(
                    raw.get("workspace_mode", shared_workspace_mode), f"{field}.workspace_mode"
                ),
                "tool_floor": _tool_floor(
                    raw.get("tool_floor", shared_tool_floor), f"{field}.tool_floor"
                ),
                "workspace_anchor_tolerance_m": _non_negative(
                    raw.get("workspace_anchor_tolerance_m", shared_anchor_tolerance),
                    f"{field}.workspace_anchor_tolerance_m",
                ),
                "base_from_xr_rotation": _rotation(
                    raw.get("base_from_xr_rotation", shared_rotation),
                    f"{field}.base_from_xr_rotation",
                ),
                "position_scale": _positive(
                    raw.get("position_scale", shared_position_scale),
                    f"{field}.position_scale",
                ),
                "eef_filter_alpha": _filter_alpha(
                    raw.get("eef_filter_alpha", shared_filter_alpha),
                    f"{field}.eef_filter_alpha",
                ),
                "one_euro": _one_euro(raw.get("one_euro", shared_one_euro), f"{field}.one_euro"),
                "rotation_scale": _rotation_scale(
                    raw.get("rotation_scale", shared_rotation_scale), f"{field}.rotation_scale"
                ),
                "pivot_offset_m": _pivot(
                    raw.get("pivot_offset_m", shared_pivot), f"{field}.pivot_offset_m"
                ),
                "rotation_mode": _rotation_mode(
                    raw.get("rotation_mode", shared_rotation_mode), f"{field}.rotation_mode"
                ),
                "roll_controller_axis": _axis(
                    raw.get("roll_controller_axis", shared_roll_controller_axis),
                    f"{field}.roll_controller_axis",
                ),
                "roll_tool_axis": _axis(
                    raw.get("roll_tool_axis", shared_roll_tool_axis), f"{field}.roll_tool_axis"
                ),
                "roll_sign": _roll_sign(raw.get("roll_sign", shared_roll_sign), f"{field}.roll_sign"),
                "pitch_controller_axis": _axis(
                    raw.get("pitch_controller_axis", shared_pitch_axis),
                    f"{field}.pitch_controller_axis",
                ),
                "pitch_sign": _roll_sign(raw.get("pitch_sign", shared_pitch_sign), f"{field}.pitch_sign"),
                "yaw_controller_axis": _axis(
                    raw.get("yaw_controller_axis", shared_yaw_axis), f"{field}.yaw_controller_axis"
                ),
                "yaw_sign": _roll_sign(raw.get("yaw_sign", shared_yaw_sign), f"{field}.yaw_sign"),
                "yaw_scale": _rotation_scale(raw.get("yaw_scale", shared_yaw_scale), f"{field}.yaw_scale"),
                "coupling_deadband_deg": _bounded(
                    raw.get("coupling_deadband_deg", shared_deadband), f"{field}.coupling_deadband_deg", 0.0, 30.0
                ),
                "roll_coupling": _bounded(raw.get("roll_coupling", shared_roll_coupling), f"{field}.roll_coupling", 0.0, 1.0),
                "hand_pivot_offset_m": _pivot(
                    raw.get("hand_pivot_offset_m", shared_hand_pivot), f"{field}.hand_pivot_offset_m"
                ),
                "swing_clamp_deg": _swing_clamp(
                    raw.get("swing_clamp_deg", shared_swing_clamp), f"{field}.swing_clamp_deg"
                ),
                "vertical_lock_deg": _bounded(
                    raw.get("vertical_lock_deg", shared_vlock), f"{field}.vertical_lock_deg", 0.0, 45.0
                ),
                "vertical_blend_deg": _bounded(
                    raw.get("vertical_blend_deg", shared_vblend), f"{field}.vertical_blend_deg", 1.0, 45.0
                ),
                "yaw_pivot_offset_m": _pivot(
                    raw.get("yaw_pivot_offset_m", shared_yaw_pivot), f"{field}.yaw_pivot_offset_m"
                ),
                "pitch_scale": _rotation_scale(
                    raw.get("pitch_scale", shared_pitch_scale), f"{field}.pitch_scale"
                ),
                "gripper": _gripper(
                    {**shared_gripper, **arm_gripper},
                    f"{field}.gripper",
                ),
            }
        )
    if len(set(hands)) != len(hands):
        raise ValueError("VR arm controller bindings must be unique")

    return _VrClientConfig(
        endpoint=endpoint,
        ack_endpoint=ack_endpoint,
        input_timeout_s=_positive(
            config.get("input_timeout_s"),
            "collection.teleop.client.input_timeout_s",
        ),
        heartbeat_timeout_s=_positive(
            config.get("heartbeat_timeout_s", 2.0),
            "collection.teleop.client.heartbeat_timeout_s",
        ),
        arms=tuple(arms),
        heading=_heading(config.get("heading"), "collection.teleop.client.heading"),
    )


def validate_client_config(
    config: Mapping[str, object],
    *,
    arm_group_names: Sequence[str],
) -> None:
    """Validate and normalize all VR-owned configuration fields."""
    _parse_client_config(config, arm_group_names=arm_group_names)


def build_client(
    config: Mapping[str, object],
    *,
    arm_group_names: Sequence[str],
) -> TeleopClient:
    """Build a VR client from the same parser used during config validation."""
    parsed = _parse_client_config(config, arm_group_names=arm_group_names)
    return VrTeleopClient(
        endpoint=parsed.endpoint,
        ack_endpoint=parsed.ack_endpoint,
        input_timeout_s=parsed.input_timeout_s,
        heartbeat_timeout_s=parsed.heartbeat_timeout_s,
        arms=parsed.arms,
        heading=parsed.heading,
    )


__all__ = ["VrTeleopClient", "build_client", "validate_client_config"]
