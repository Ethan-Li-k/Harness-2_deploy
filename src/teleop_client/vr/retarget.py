"""Relative retargeting from normalized VR controllers to canonical EEF poses."""

from __future__ import annotations

import dataclasses
import logging

import numpy as np
from scipy.spatial.transform import Rotation

from teleop_client.base import ToolFloor
from teleop_client.vr.diag_log import PoseLog

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class VrPose:
    """An absolute controller pose expressed in the XR reference space."""

    position: np.ndarray
    orientation_xyzw: np.ndarray


@dataclasses.dataclass(frozen=True)
class VrControllerState:
    hand: str
    valid: bool
    grip_engaged: bool
    pose: VrPose | None
    trigger: float = 0.0
    profiles: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class WorkspaceBounds:
    minimum: np.ndarray
    maximum: np.ndarray

    def __post_init__(self) -> None:
        minimum = np.asarray(self.minimum, dtype=np.float64)
        maximum = np.asarray(self.maximum, dtype=np.float64)
        if minimum.shape != (3,) or maximum.shape != (3,):
            raise ValueError("workspace bounds must be 3D vectors")
        if not np.all(np.isfinite(minimum)) or not np.all(np.isfinite(maximum)):
            raise ValueError("workspace bounds must be finite")
        if np.any(minimum >= maximum):
            raise ValueError("workspace minimum must be below maximum")
        object.__setattr__(self, "minimum", minimum)
        object.__setattr__(self, "maximum", maximum)

    def contains(self, position: np.ndarray) -> bool:
        value = np.asarray(position, dtype=np.float64)
        return bool(np.all(value >= self.minimum) and np.all(value <= self.maximum))

    def clip(self, position: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(position, dtype=np.float64), self.minimum, self.maximum)


WORKSPACE_MODES = ("reject", "clamp")
# "full": the gripper turns with the whole hand rotation. "roll_only": only the hand's
# roll about the controller's pointing axis turns the gripper about its own tool axis
# (on the X5: link6 +x = the J6 axis, so a pure roll is J6 alone); the hand's pitch and
# yaw are ignored, and the gripper keeps the orientation it had at the engagement while
# the position (J1-J5) follows the hand.
# "roll_pitch": roll_only plus the hand's pitch (about the controller's +X, the
# pointing axis tilting up or down): the gripper's tool axis tilts by the same angle
# about a horizontal axis fixed at the engagement (tool axis x up, in the arm base). On
# the X5 with J5 near 0 that axis is parallel to J4's, so the IK does the pitch mainly
# with J4 while J1-J3 keep the J6 origin in place; J6 still carries the roll alone.
# "roll_pitch_yaw": roll_pitch plus the hand's yaw (about the controller's +Y, turning
# the pointing axis left/right): the tool axis turns by the same angle about the axis
# fixed at the engagement that is perpendicular to both the tool axis and the pitch axis
# (vertical for a level gripper) - on the X5 that is J5's axis, so J5 does the yaw.
# Composition follows the chain (J4 before J5): pitch(outer) . yaw . home . roll(J6).
ROTATION_MODES = ("full", "roll_only", "roll_pitch", "roll_pitch_yaw")
_ROLL_MODES = ("roll_only", "roll_pitch", "roll_pitch_yaw")
_PITCH_MODES = ("roll_pitch", "roll_pitch_yaw")
# Roll modes: J1-J5 do not turn the frame exactly as the minimal swing estimate below,
# so the executed fingers can sit a fraction of a mm off it; this keeps the target that
# far above the floor instead of being held at the clearance line tick after tick.
_ROLL_FLOOR_MARGIN_M = 0.002


def _soft_deadband(angle: float, deadband: float) -> float:
    """0 inside +-deadband, then continuous (angle minus the deadband)."""
    return float(np.sign(angle) * max(0.0, abs(angle) - deadband))


def twist_angle(rotation: np.ndarray, axis: np.ndarray) -> float:
    """Signed angle (rad, in (-pi, pi]) of the twist of ``rotation`` about unit ``axis``
    (swing-twist decomposition)."""
    x, y, z, w = Rotation.from_matrix(rotation).as_quat()
    projection = float(np.dot([x, y, z], axis))
    angle = 2.0 * np.arctan2(projection, w)
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


@dataclasses.dataclass(frozen=True)
class GripperMapping:
    mode: str = "binary"
    threshold: float = 0.5
    open_value: float = 1.0
    close_value: float = 0.0

    def __post_init__(self) -> None:
        values = (self.threshold, self.open_value, self.close_value)
        if not all(np.isfinite(value) for value in values):
            raise ValueError("gripper mapping values must be finite")
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("gripper threshold must be in [0, 1]")
        if self.mode not in {"binary", "analog", "linear", "toggle"}:
            raise ValueError(f"unsupported VR gripper mode: {self.mode!r}")

    def map(self, trigger: float) -> float:
        if self.mode == "binary":
            return self.close_value if trigger >= self.threshold else self.open_value
        if self.mode in {"analog", "linear"}:
            return self.open_value + trigger * (self.close_value - self.open_value)
        raise ValueError("toggle gripper mapping requires retargeter state")


@dataclasses.dataclass(frozen=True)
class ArmRetargetStatus:
    target_eef: np.ndarray
    latched: bool
    active: bool
    # roll_only mode: the (filtered) tool roll since the engagement, rad.
    tool_roll: float | None = None


class EefLowPassFilter:
    """Low-pass an EEF pose while keeping gripper commands responsive.

    ``alpha`` is the fraction of the new target applied per update.  A value of
    ``1`` disables smoothing; smaller values remove high-frequency controller
    jitter at the cost of a little more response latency.
    """

    def __init__(self, alpha: float = 1.0) -> None:
        if not np.isfinite(alpha) or not 0.0 < alpha <= 1.0:
            raise ValueError("EEF filter alpha must be finite and in (0, 1]")
        self._alpha = float(alpha)
        self._previous: np.ndarray | None = None

    def reset(self) -> None:
        self._previous = None

    def apply(self, target: np.ndarray, dt: float | None = None) -> np.ndarray:
        """``dt`` is accepted for the common filter interface; the EMA is per update."""
        value = np.asarray(target, dtype=np.float64)
        if value.shape != (8,) or not np.all(np.isfinite(value)):
            raise ValueError(f"EEF filter target must be finite shape (8,), got {value.shape}")
        if self._previous is None or self._alpha >= 1.0:
            filtered = value.copy()
        else:
            previous = self._previous
            filtered = previous.copy()
            filtered[:3] = previous[:3] + self._alpha * (value[:3] - previous[:3])
            quaternion = value[3:7].copy()
            if float(np.dot(quaternion, previous[3:7])) < 0.0:
                quaternion *= -1.0
            blended = (1.0 - self._alpha) * previous[3:7] + self._alpha * quaternion
            norm = float(np.linalg.norm(blended))
            filtered[3:7] = previous[3:7] if norm <= 1e-8 else blended / norm
            # Gripper transitions should not be delayed by pose smoothing.
            filtered[7] = value[7]
        self._previous = filtered.copy()
        return filtered.astype(np.float32)

    def replace(self, value: np.ndarray) -> None:
        """Make ``value`` the filter state (after the caller corrected its output)."""
        self._previous = np.asarray(value, dtype=np.float64).copy()


def _one_euro_alpha(cutoff_hz: float, dt: float) -> float:
    tau = 1.0 / (2.0 * np.pi * cutoff_hz)
    return float(1.0 / (1.0 + tau / dt))


@dataclasses.dataclass(frozen=True)
class OneEuroConfig:
    """One Euro filter (Casiez et al. 2012): heavy smoothing while the hand is slow or
    still (jitter gone), light smoothing while it moves fast (little lag).

    ``min_cutoff_hz``: cutoff at rest; lower = steadier, more lag at slow speeds.
    ``beta``: how fast the cutoff rises with speed (per m/s for position, per rad/s for
    rotation); higher = less lag in fast motions, a little more jitter.
    ``d_cutoff_hz``: smoothing of the speed estimate itself.
    """

    min_cutoff_hz: float = 1.0
    beta: float = 4.0
    rotation_min_cutoff_hz: float = 1.0
    rotation_beta: float = 1.0
    d_cutoff_hz: float = 2.0

    def __post_init__(self) -> None:
        for name in ("min_cutoff_hz", "beta", "rotation_min_cutoff_hz", "rotation_beta", "d_cutoff_hz"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0 or (name.endswith("hz") and value <= 0.0):
                raise ValueError(f"one_euro.{name} must be finite and positive")


class OneEuroEefFilter:
    """One Euro filter for an EEF pose [x, y, z, qw, qx, qy, qz, gripper]; the gripper
    passes through unfiltered. ``apply(target, dt)``; ``dt`` is the time since the last
    update (s)."""

    def __init__(self, config: OneEuroConfig) -> None:
        self._config = config
        self._previous: np.ndarray | None = None
        self._velocity = np.zeros(3)
        self._angular_speed = 0.0

    def reset(self) -> None:
        self._previous = None
        self._velocity = np.zeros(3)
        self._angular_speed = 0.0

    def apply(self, target: np.ndarray, dt: float | None = None) -> np.ndarray:
        value = np.asarray(target, dtype=np.float64)
        if value.shape != (8,) or not np.all(np.isfinite(value)):
            raise ValueError(f"EEF filter target must be finite shape (8,), got {value.shape}")
        if self._previous is None:
            self._previous = value.copy()
            return value.astype(np.float32)
        step = 1.0 / 30.0 if dt is None or not np.isfinite(dt) or dt <= 1e-4 else min(float(dt), 0.2)
        cfg = self._config
        previous = self._previous
        filtered = previous.copy()
        # Position: per-axis speed estimate, one cutoff from the speed magnitude.
        raw_velocity = (value[:3] - previous[:3]) / step
        a_d = _one_euro_alpha(cfg.d_cutoff_hz, step)
        self._velocity = self._velocity + a_d * (raw_velocity - self._velocity)
        cutoff = cfg.min_cutoff_hz + cfg.beta * float(np.linalg.norm(self._velocity))
        a = _one_euro_alpha(cutoff, step)
        filtered[:3] = previous[:3] + a * (value[:3] - previous[:3])
        # Orientation: slerp toward the target with a cutoff from the angular speed.
        quaternion = value[3:7].copy()
        if float(np.dot(quaternion, previous[3:7])) < 0.0:
            quaternion *= -1.0
        prev_rot = Rotation.from_quat([previous[4], previous[5], previous[6], previous[3]])
        new_rot = Rotation.from_quat([quaternion[1], quaternion[2], quaternion[3], quaternion[0]])
        delta = (new_rot * prev_rot.inv()).as_rotvec()
        angle = float(np.linalg.norm(delta))
        self._angular_speed += a_d * (angle / step - self._angular_speed)
        rot_cutoff = cfg.rotation_min_cutoff_hz + cfg.rotation_beta * self._angular_speed
        a_r = _one_euro_alpha(rot_cutoff, step)
        blended = Rotation.from_rotvec(a_r * delta) * prev_rot
        qx, qy, qz, qw = blended.as_quat()
        out = np.asarray([qw, qx, qy, qz])
        if float(np.dot(out, previous[3:7])) < 0.0:
            out = -out
        filtered[3:7] = out
        filtered[7] = value[7]
        self._previous = filtered.copy()
        return filtered.astype(np.float32)

    def replace(self, value: np.ndarray) -> None:
        self._previous = np.asarray(value, dtype=np.float64).copy()


class ArmRetargeter:
    """Turn grip-gated XR controller motion into an EEF target.

    Every grip engagement anchors at the arm's measured pose: the target starts where
    the arm is, then follows the controller's motion since the engagement (relative,
    scaled, rotated into the arm base). Releasing the grip holds the last target. A
    ``rebase`` re-anchors an engaged arm the same way; the application asks for it
    when the target went out of reach, so the excess is dropped instead of having to
    be retraced by the hand. A ``tool_floor`` keeps the target high enough that the
    gripper, at the target orientation, stays above the table; it acts like a box
    face (the hand motion beyond it is dropped).
    """

    def __init__(
        self,
        *,
        base_from_xr_rotation: np.ndarray,
        position_scale: float,
        gripper: GripperMapping,
        workspace: WorkspaceBounds | None = None,
        workspace_mode: str = "reject",
        anchor_tolerance_m: float = 0.0,
        eef_filter_alpha: float = 1.0,
        tool_floor: ToolFloor | None = None,
        one_euro: OneEuroConfig | None = None,
        rotation_scale: float = 1.0,
        pivot_offset: np.ndarray | None = None,
        rotation_mode: str = "full",
        roll_controller_axis: np.ndarray | None = None,
        roll_tool_axis: np.ndarray | None = None,
        roll_sign: float = 1.0,
        pitch_controller_axis: np.ndarray | None = None,
        pitch_sign: float = 1.0,
        pitch_scale: float = 1.0,
        yaw_controller_axis: np.ndarray | None = None,
        yaw_sign: float = 1.0,
        yaw_scale: float = 1.0,
        coupling_deadband_deg: float = 0.0,
        roll_coupling: float = 0.0,
        hand_pivot_offset_m: np.ndarray | None = None,
        yaw_pivot_offset_m: np.ndarray | None = None,
        swing_clamp_deg: float = 0.0,
        vertical_lock_deg: float = 0.0,
        vertical_blend_deg: float = 10.0,
        label: str = "",
    ) -> None:
        rotation = np.asarray(base_from_xr_rotation, dtype=np.float64)
        if rotation.shape != (3, 3):
            raise ValueError(f"base_from_xr_rotation must be 3x3, got {rotation.shape}")
        if not np.all(np.isfinite(rotation)):
            raise ValueError("base_from_xr_rotation must be finite")
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6):
            raise ValueError("base_from_xr_rotation must be orthonormal")
        if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-6):
            raise ValueError("base_from_xr_rotation must be a proper rotation")
        if not np.isfinite(position_scale) or position_scale <= 0.0:
            raise ValueError("position_scale must be positive and finite")
        self._base_from_xr = rotation
        self._position_scale = float(position_scale)
        self._gripper = gripper
        if workspace_mode not in WORKSPACE_MODES:
            raise ValueError(f"workspace_mode must be one of {WORKSPACE_MODES}, got {workspace_mode!r}")
        if not np.isfinite(anchor_tolerance_m) or anchor_tolerance_m < 0.0:
            raise ValueError("anchor_tolerance_m must be finite and non-negative")
        self._workspace = workspace
        self._workspace_mode = workspace_mode
        self._anchor_tolerance_m = float(anchor_tolerance_m)
        self._tool_floor = tool_floor
        # Smoothing runs on the pivot pose (see pivot_offset) so a filtered rotation
        # does not swing the pivot. One Euro when configured, else the EMA.
        self._eef_filter: EefLowPassFilter | OneEuroEefFilter = (
            OneEuroEefFilter(one_euro) if one_euro is not None else EefLowPassFilter(eef_filter_alpha)
        )
        if not np.isfinite(rotation_scale) or not 0.0 <= rotation_scale <= 2.0:
            raise ValueError("rotation_scale must be in [0, 2]")
        self._rotation_scale = float(rotation_scale)
        # Rotations of the hand turn the gripper about this point (in the EEF link
        # frame), e.g. the fingertips 0.13 m along link6 +x, instead of about the link6
        # origin, which swung the fingertips 13 cm x angle sideways when the wrist turned.
        offset = np.zeros(3) if pivot_offset is None else np.asarray(pivot_offset, dtype=np.float64)
        if offset.shape != (3,) or not np.all(np.isfinite(offset)) or np.linalg.norm(offset) > 0.5:
            raise ValueError("pivot_offset must be a finite 3D vector shorter than 0.5 m")
        self._pivot = offset
        self._last_update_at: float | None = None
        if rotation_mode not in ROTATION_MODES:
            raise ValueError(f"rotation_mode must be one of {ROTATION_MODES}, got {rotation_mode!r}")
        self._rotation_mode = rotation_mode

        def unit(value, default):
            vector = np.asarray(default if value is None else value, dtype=np.float64)
            norm = float(np.linalg.norm(vector)) if vector.shape == (3,) else 0.0
            if not np.all(np.isfinite(vector)) or norm < 1e-6:
                raise ValueError("roll axes must be finite non-zero 3D vectors")
            return vector / norm

        # WebXR grip space: -Z points the way the held controller points.
        self._roll_controller_axis = unit(roll_controller_axis, [0.0, 0.0, -1.0])
        self._roll_tool_axis = unit(roll_tool_axis, [1.0, 0.0, 0.0])
        if roll_sign not in (1.0, -1.0):
            raise ValueError("roll_sign must be +1 or -1")
        self._roll_sign = float(roll_sign)
        # WebXR grip space: +X; a positive angle about it tilts the pointing axis up.
        self._pitch_controller_axis = unit(pitch_controller_axis, [1.0, 0.0, 0.0])
        if pitch_sign not in (1.0, -1.0):
            raise ValueError("pitch_sign must be +1 or -1")
        if not np.isfinite(pitch_scale) or not 0.0 <= pitch_scale <= 2.0:
            raise ValueError("pitch_scale must be in [0, 2]")
        self._pitch_sign, self._pitch_scale = float(pitch_sign), float(pitch_scale)
        # WebXR grip space: +Y (up); a positive angle about it turns the pointing axis left.
        self._yaw_controller_axis = unit(yaw_controller_axis, [0.0, 1.0, 0.0])
        if yaw_sign not in (1.0, -1.0):
            raise ValueError("yaw_sign must be +1 or -1")
        if not np.isfinite(yaw_scale) or not 0.0 <= yaw_scale <= 2.0:
            raise ValueError("yaw_scale must be in [0, 2]")
        self._yaw_sign, self._yaw_scale = float(yaw_sign), float(yaw_scale)
        self._yaw_axis: np.ndarray | None = None  # in the arm base, fixed per engagement
        # swing_clamp_deg > 0 (opt-in): the pitch / yaw of the hand swing are unwrapped like the roll
        # and limited to +-swing_clamp_deg. Without it twist_angle() wraps at +-180 deg, so a hand
        # swinging through a half turn flips the gripper's pitch / yaw the other way, and near that
        # point the decomposition amplifies the controller's noise (offline: x7 at 170 deg).
        if not np.isfinite(swing_clamp_deg) or not (swing_clamp_deg == 0.0 or 30.0 <= swing_clamp_deg <= 175.0):
            raise ValueError("swing_clamp_deg must be 0 (off) or within [30, 175]")
        self._swing_clamp = float(np.radians(swing_clamp_deg))
        # vertical_lock_deg > 0 (opt-in): while the commanded tool axis is within this angle of the
        # table normal (80-100 deg elevation for 10), only its tilt is locked to exactly vertical;
        # the azimuth and the roll about the tool axis pass through. Past the band the tilt blends
        # back to the hand's value over vertical_blend_deg (smoothstep), so there is no jump.
        if not (np.isfinite(vertical_lock_deg) and 0.0 <= vertical_lock_deg <= 45.0):
            raise ValueError("vertical_lock_deg must be within [0, 45]")
        if not (np.isfinite(vertical_blend_deg) and 1.0 <= vertical_blend_deg <= 45.0):
            raise ValueError("vertical_blend_deg must be within [1, 45]")
        self._vertical_lock = float(np.radians(vertical_lock_deg))
        self._vertical_blend = float(np.radians(vertical_blend_deg))
        self._swing_prev = np.zeros(2)  # last wrapped raw (pitch, yaw)
        self._swing_unwrapped = np.zeros(2)
        # Roll leaking into pitch/yaw (2026-11-06: a hand roll also turned J5): the real
        # wrist roll axis is not exactly the grip -Z, so a roll decomposes partly into
        # pitch/yaw. Pitch and yaw pass through a soft deadband of
        # coupling_deadband_deg + roll_coupling x |roll| (a pure pitch/yaw only sees the
        # small fixed part).
        if not (np.isfinite(coupling_deadband_deg) and 0.0 <= coupling_deadband_deg <= 30.0):
            raise ValueError("coupling_deadband_deg must be in [0, 30]")
        if not (np.isfinite(roll_coupling) and 0.0 <= roll_coupling <= 1.0):
            raise ValueError("roll_coupling must be in [0, 1]")
        self._coupling_deadband = float(np.radians(coupling_deadband_deg))
        self._roll_coupling = float(roll_coupling)
        # The point of the hand (controller frame, m) whose motion is the position input:
        # e.g. the wrist, so turning the hand about the wrist does not also move the arm
        # (2026-11-06: a hand yaw dragged J1 along). [0, 0, 0] = the grip origin.
        hand = np.zeros(3) if hand_pivot_offset_m is None else np.asarray(hand_pivot_offset_m, dtype=np.float64)
        if hand.shape != (3,) or not np.all(np.isfinite(hand)) or np.linalg.norm(hand) > 0.3:
            raise ValueError("hand_pivot_offset_m must be a finite 3D vector shorter than 0.3 m")
        self._hand_pivot = hand
        # roll_pitch_yaw: the point (link6 frame) the yaw turns about; None = pivot_offset.
        # The X5's J5 axis is ~16 cm from the fingertip, so a yaw about the fingertip needs
        # the wrist swung on that radius by J1 (0.4 rad yaw: J5 37 deg, J1 16 deg); about
        # the J6 origin it is J5 (26 deg) with J1 3 deg, the fingertip swinging like a hand.
        if yaw_pivot_offset_m is None:
            self._yaw_pivot = None
        else:
            yaw_pivot = np.asarray(yaw_pivot_offset_m, dtype=np.float64)
            if yaw_pivot.shape != (3,) or not np.all(np.isfinite(yaw_pivot)) or np.linalg.norm(yaw_pivot) > 0.5:
                raise ValueError("yaw_pivot_offset_m must be a finite 3D vector shorter than 0.5 m")
            self._yaw_pivot = yaw_pivot
        self._label = label or "arm"
        self._pose_log = PoseLog.from_env(self._label)  # None unless VR_POSE_LOG_DIR is set
        self._diag_values: tuple[float, float, float, float] | None = None
        self._last_diag_at: float | None = None
        self._diag = ""
        self._engaged_rotation: np.ndarray | None = None
        self._roll = 0.0
        self._pitch_axis: np.ndarray | None = None  # in the arm base, fixed per engagement
        self._home_eef: np.ndarray | None = None
        self._last_target: np.ndarray | None = None
        self._grip_engaged = False
        self._trigger_initialized = False
        self._trigger_pressed = False
        self._gripper_closed: bool | None = None
        self._gripper_target: float | None = None
        self._reference_position: np.ndarray | None = None
        self._reference_rotation: np.ndarray | None = None
        self._accumulated_position = np.zeros(3, dtype=np.float64)
        self._accumulated_rotation = np.eye(3, dtype=np.float64)

    def reset(self) -> None:
        self._home_eef = None
        self._last_target = None
        self._grip_engaged = False
        self._trigger_initialized = False
        self._trigger_pressed = False
        self._gripper_closed = None
        self._gripper_target = None
        self._reference_position = None
        self._reference_rotation = None
        self._accumulated_position = np.zeros(3, dtype=np.float64)
        self._accumulated_rotation = np.eye(3, dtype=np.float64)
        self._eef_filter.reset()
        self._last_update_at = None
        self._engaged_rotation = None
        self._roll = 0.0
        self._pitch_axis = None
        self._yaw_axis = None
        self._swing_prev = np.zeros(2)
        self._swing_unwrapped = np.zeros(2)

    @staticmethod
    def _measured(value: np.ndarray) -> np.ndarray:
        measured = np.asarray(value, dtype=np.float64)
        if measured.shape != (8,) or not np.all(np.isfinite(measured)):
            raise ValueError(f"measured_eef must be finite shape (8,), got {measured.shape}")
        return measured

    def _gripper_command(self, controller: VrControllerState, measured: float) -> float:
        if self._gripper.mode != "toggle":
            if controller.valid:
                return self._gripper.map(controller.trigger)
            if self._last_target is not None:
                return float(self._last_target[7])
            return measured
        if self._gripper_target is None:
            self._gripper_closed = abs(measured - self._gripper.close_value) < abs(
                measured - self._gripper.open_value
            )
            self._gripper_target = measured
        pressed = controller.trigger >= self._gripper.threshold
        rising = self._trigger_initialized and pressed and not self._trigger_pressed
        self._trigger_initialized = True
        self._trigger_pressed = pressed
        if controller.valid and rising:
            self._gripper_closed = not bool(self._gripper_closed)
            self._gripper_target = (
                self._gripper.close_value if self._gripper_closed else self._gripper.open_value
            )
        return self._gripper_target

    def update(
        self,
        controller: VrControllerState,
        measured_eef: np.ndarray,
        *,
        rebase: bool = False,
        now: float | None = None,
    ) -> ArmRetargetStatus:
        """Advance one tick; ``rebase`` re-anchors an engaged arm at ``measured_eef``.
        ``now`` (monotonic s) times the One Euro filter; without it 1/30 s is assumed."""
        measured = self._measured(measured_eef)
        dt = None
        if now is not None:
            if self._last_update_at is not None:
                dt = float(now) - self._last_update_at
            self._last_update_at = float(now)
        gripper = self._gripper_command(controller, float(measured[7]))
        if not controller.grip_engaged:
            self._grip_engaged = False
            self._reference_position = None
            self._reference_rotation = None
            # Released: hold the last target (the filter output, so no further easing).
            target = measured.copy() if self._last_target is None else self._last_target.copy()
            target[7] = gripper
            self._last_target = target.copy()
            return ArmRetargetStatus(target.astype(np.float32), latched=False, active=False)
        if not controller.valid or controller.pose is None:
            raise ValueError(f"VR {controller.hand} controller is not tracked")
        status = self._retarget(controller, measured, gripper, rebase=rebase, dt=dt)
        if self._pose_log is not None:
            self._pose_log.write(
                now, status.latched,
                np.asarray(controller.pose.position, dtype=np.float64),
                np.asarray(controller.pose.orientation_xyzw, dtype=np.float64),
                measured, np.asarray(status.target_eef, dtype=np.float64),
                self._diag_values, self._roll, status.tool_roll,
            )
        if self._diag and now is not None and (self._last_diag_at is None or now - self._last_diag_at >= 1.0):
            # Calibration aid: how the hand rotation decomposes (eva.log).
            logger.info("VR %s %s", self._label, self._diag)
            self._last_diag_at = float(now)
        return status

    def _floor_z(self, rotation: np.ndarray, measured: np.ndarray) -> float:
        """Lowest link6 origin height for ``rotation``. Roll modes: EVA sets J6 itself, so
        the fingers end up where the arm holds them now (measured), only swung onto the
        target tool axis, not at the target's world roll; take the higher floor of both
        (2026-11-06: grippers pitched down into the table were held over and over by
        finger edges 0.2-0.4 mm under the clearance)."""
        assert self._tool_floor is not None
        floor = self._tool_floor.min_origin_z(rotation)
        if self._rotation_mode not in _ROLL_MODES:
            return floor
        now = self._matrix(measured[3:7])
        axis_now, axis_target = now @ self._roll_tool_axis, rotation @ self._roll_tool_axis
        swing, _ = Rotation.align_vectors([axis_target], [axis_now])
        executed = self._tool_floor.min_origin_z(swing.as_matrix() @ now)
        return max(floor, executed) + _ROLL_FLOOR_MARGIN_M

    def _swing_input(self, channel: int, raw: float) -> float:
        """The pitch (0) / yaw (1) that is applied: ``raw`` itself, or with swing_clamp_deg the
        unwrapped angle limited to +-swing_clamp_deg."""
        if self._swing_clamp <= 0.0:
            return raw
        step = (raw - self._swing_prev[channel] + np.pi) % (2.0 * np.pi) - np.pi
        self._swing_prev[channel] = raw
        self._swing_unwrapped[channel] += step
        return float(np.clip(self._swing_unwrapped[channel], -self._swing_clamp, self._swing_clamp))

    def _tool_pitch_axis(self, home_rotation: np.ndarray) -> np.ndarray:
        """The base-frame axis a positive pitch turns the tool axis about: horizontal,
        perpendicular to the tool axis, so that the tool axis tilts up. A gripper within
        ~12 deg of vertical has no such axis: its link6 y axis is used instead."""
        tool = home_rotation @ self._roll_tool_axis
        axis = np.cross(tool, [0.0, 0.0, 1.0])
        norm = float(np.linalg.norm(axis))
        if norm < 0.2:
            axis = home_rotation @ np.asarray([0.0, 1.0, 0.0])
            norm = float(np.linalg.norm(axis))
        return axis / norm

    def _tool_yaw_axis(self, home_rotation: np.ndarray, pitch_axis: np.ndarray) -> np.ndarray:
        """The base-frame axis a positive yaw turns the tool axis about: perpendicular to
        the tool axis and the pitch axis, pointing up (vertical for a level gripper; on
        the X5 J5's axis), so that a positive yaw turns the tool axis left seen from above."""
        tool = home_rotation @ self._roll_tool_axis
        axis = np.cross(pitch_axis, tool)
        axis /= float(np.linalg.norm(axis))
        if axis[2] < 0.0:
            axis = -axis
        return axis

    def _lock_vertical(self, rotation: np.ndarray) -> np.ndarray:
        """Hold the tool axis exactly vertical while the hand keeps it within the lock band.

        Only the tilt from the table normal is changed (a minimal swing about the horizontal axis
        perpendicular to the tool axis), so the heading about the vertical and the roll about the
        tool axis are the hand's. Inside the band the tilt is 0; over ``vertical_blend`` beyond it
        the tilt rises smoothly (smoothstep) to the hand's tilt, from where it is untouched."""
        tool = rotation @ self._roll_tool_axis
        sign = 1.0 if tool[2] >= 0.0 else -1.0
        vertical = np.array([0.0, 0.0, sign])
        tilt = float(np.arccos(np.clip(abs(tool[2]), -1.0, 1.0)))
        if tilt >= self._vertical_lock + self._vertical_blend:
            return rotation
        if tilt <= self._vertical_lock:
            new_tilt = 0.0
        else:
            x = (tilt - self._vertical_lock) / self._vertical_blend
            new_tilt = tilt * (x * x * (3.0 - 2.0 * x))
        axis = np.cross(tool, vertical)
        norm = float(np.linalg.norm(axis))
        if norm < 1e-9:
            return rotation  # already vertical (or the opposite pole is excluded by `sign`)
        axis /= norm
        return Rotation.from_rotvec((tilt - new_tilt) * axis).as_matrix() @ rotation

    @staticmethod
    def _matrix(wxyz: np.ndarray) -> np.ndarray:
        return Rotation.from_quat([wxyz[1], wxyz[2], wxyz[3], wxyz[0]]).as_matrix()

    def _anchor(self, measured: np.ndarray) -> np.ndarray:
        """Return the anchor pose for a new engagement at ``measured``."""
        anchor = measured.copy()
        if self._workspace is None or self._workspace.contains(anchor[:3]):
            return anchor
        inside = self._workspace.clip(anchor[:3])
        distance = float(np.linalg.norm(anchor[:3] - inside))
        if self._workspace_mode != "clamp" or distance > self._anchor_tolerance_m:
            raise ValueError(
                f"VR anchor outside workspace by {distance:.3f} m: {anchor[:3].tolist()}"
            )
        # The arm may sit just outside the box (IK pose error is allowed up to the
        # safety limit): start the target on the nearest box point instead.
        anchor[:3] = inside
        return anchor

    def _retarget(
        self,
        controller: VrControllerState,
        measured: np.ndarray,
        gripper: float,
        *,
        rebase: bool,
        dt: float | None = None,
    ) -> ArmRetargetStatus:
        assert controller.pose is not None
        rotation_xr = Rotation.from_quat(controller.pose.orientation_xyzw).as_matrix()
        position_xr = np.asarray(controller.pose.position, dtype=np.float64) + rotation_xr @ self._hand_pivot
        latched = not self._grip_engaged or rebase or self._home_eef is None
        if latched:
            # A failed anchor raises before any state changes: the next tick retries.
            self._home_eef = self._anchor(measured)
            self._reference_position = position_xr.copy()
            self._reference_rotation = rotation_xr.copy()
            self._accumulated_position = np.zeros(3, dtype=np.float64)
            self._accumulated_rotation = np.eye(3, dtype=np.float64)
            self._eef_filter.reset()
            self._engaged_rotation = rotation_xr.copy()
            self._roll = 0.0
            self._pitch_axis = None
            self._yaw_axis = None
            self._swing_prev = np.zeros(2)
            self._swing_unwrapped = np.zeros(2)
        else:
            assert self._reference_position is not None and self._reference_rotation is not None
            incremental_position = position_xr - self._reference_position
            incremental_rotation = rotation_xr @ self._reference_rotation.T
            self._accumulated_position += incremental_position
            self._accumulated_rotation = incremental_rotation @ self._accumulated_rotation
            self._reference_position = position_xr.copy()
            self._reference_rotation = rotation_xr.copy()
        self._grip_engaged = True
        base_from_xr, scale, pivot = self._base_from_xr, self._position_scale, self._pivot
        home_rotation = self._matrix(self._home_eef[3:7])
        yaw_noyaw: np.ndarray | None = None
        if self._rotation_mode in _ROLL_MODES:
            assert self._engaged_rotation is not None
            # The hand rotation since the engagement in the controller's own frame; its
            # twist about the pointing axis, unwrapped so a roll past 180 deg does not jump.
            local = self._engaged_rotation.T @ rotation_xr
            twist = twist_angle(local, self._roll_controller_axis)
            step = (twist - self._roll + np.pi) % (2.0 * np.pi) - np.pi
            self._roll += step
            roll = self._roll_sign * self._rotation_scale * self._roll
            target_rotation = home_rotation @ Rotation.from_rotvec(roll * self._roll_tool_axis).as_matrix()
            if self._rotation_mode in _PITCH_MODES:
                # The rest of the hand rotation (swing) after the roll; its part about the
                # controller's +X is the pitch; roll_pitch_yaw: what then remains about
                # the controller's +Y is the yaw (ignored in roll_pitch).
                swing = local @ Rotation.from_rotvec(twist * self._roll_controller_axis).as_matrix().T
                raw_pitch = twist_angle(swing, self._pitch_controller_axis)
                deadband = self._coupling_deadband + self._roll_coupling * min(abs(self._roll), np.pi)
                pitch = self._pitch_sign * self._pitch_scale * _soft_deadband(self._swing_input(0, raw_pitch), deadband)
                if self._pitch_axis is None:
                    self._pitch_axis = self._tool_pitch_axis(home_rotation)
                raw_yaw = yaw = 0.0
                noyaw_rotation = None
                if self._rotation_mode == "roll_pitch_yaw":
                    rest = swing @ Rotation.from_rotvec(raw_pitch * self._pitch_controller_axis).as_matrix().T
                    raw_yaw = twist_angle(rest, self._yaw_controller_axis)
                    yaw = self._yaw_sign * self._yaw_scale * _soft_deadband(self._swing_input(1, raw_yaw), deadband)
                    if self._yaw_axis is None:
                        self._yaw_axis = self._tool_yaw_axis(home_rotation, self._pitch_axis)
                    noyaw_rotation = Rotation.from_rotvec(pitch * self._pitch_axis).as_matrix() @ target_rotation
                    target_rotation = Rotation.from_rotvec(yaw * self._yaw_axis).as_matrix() @ target_rotation
                target_rotation = Rotation.from_rotvec(pitch * self._pitch_axis).as_matrix() @ target_rotation
                yaw_noyaw = noyaw_rotation
                self._diag_values = (raw_pitch, pitch, raw_yaw, yaw)
                moved = 1000.0 * float(np.linalg.norm(self._accumulated_position))
                self._diag = (
                    f"hand since grip: roll {np.degrees(self._roll):+.1f} pitch {np.degrees(raw_pitch):+.1f} "
                    f"yaw {np.degrees(raw_yaw):+.1f} deg (applied pitch {np.degrees(pitch):+.1f} "
                    f"yaw {np.degrees(yaw):+.1f}), moved {moved:.0f} mm"
                )
        else:
            hand_rotation = self._accumulated_rotation
            if self._rotation_scale != 1.0:
                rotvec = Rotation.from_matrix(hand_rotation).as_rotvec()
                hand_rotation = Rotation.from_rotvec(self._rotation_scale * rotvec).as_matrix()
            # The hand's rotation since the engagement, about world (XR) axes, mapped
            # into the arm base: the gripper keeps the pose offset it had to the controller.
            target_rotation = base_from_xr @ hand_rotation @ base_from_xr.T @ home_rotation
        if self._vertical_lock > 0.0:
            target_rotation = self._lock_vertical(target_rotation)
            if yaw_noyaw is not None:
                yaw_noyaw = self._lock_vertical(yaw_noyaw)
        home_pivot = self._home_eef[:3] + home_rotation @ pivot
        pivot_target = home_pivot + scale * (base_from_xr @ self._accumulated_position)
        target_position = pivot_target - target_rotation @ pivot
        if yaw_noyaw is not None and self._yaw_pivot is not None:
            # The yaw turns about yaw_pivot instead of the pivot: place link6 as if the
            # gripper first took its no-yaw pose about the pivot, then yawed about that point.
            target_position = (
                pivot_target - yaw_noyaw @ pivot + yaw_noyaw @ self._yaw_pivot
                - target_rotation @ self._yaw_pivot
            )

        def drop_excess(link_position: np.ndarray) -> None:
            # Stop on a box face / the floor and drop the hand motion beyond it, so
            # reversing moves the arm back at once instead of first retracing the excess.
            if yaw_noyaw is not None and self._yaw_pivot is not None:
                reached = link_position + yaw_noyaw @ pivot - yaw_noyaw @ self._yaw_pivot + target_rotation @ self._yaw_pivot
            else:
                reached = link_position + target_rotation @ pivot
            self._accumulated_position = base_from_xr.T @ ((reached - home_pivot) / scale)

        if self._workspace is not None and not self._workspace.contains(target_position):
            if self._workspace_mode != "clamp":
                raise ValueError(f"VR target outside workspace: {target_position.tolist()}")
            target_position = self._workspace.clip(target_position)
            drop_excess(target_position)
        if self._tool_floor is not None:
            floor_z = self._floor_z(target_rotation, measured)
            if target_position[2] < floor_z:
                target_position = target_position.copy()
                target_position[2] = floor_z
                drop_excess(target_position)
        qx, qy, qz, qw = Rotation.from_matrix(target_rotation).as_quat()
        target_quaternion = np.asarray([qw, qx, qy, qz], dtype=np.float64)
        if self._last_target is not None and np.dot(target_quaternion, self._last_target[3:7]) < 0:
            target_quaternion = -target_quaternion
        # Smooth the pivot pose, then place link6 behind the smoothed pivot.
        pivot_pose = np.concatenate(
            [target_position + target_rotation @ pivot, target_quaternion, [gripper]]
        )
        smoothed = np.asarray(self._eef_filter.apply(pivot_pose, dt), dtype=np.float64)
        smoothed_rotation = self._matrix(smoothed[3:7])
        filtered = smoothed.copy()
        filtered[:3] = smoothed[:3] - smoothed_rotation @ pivot
        if self._tool_floor is not None:
            # Blending positions and orientations can dip below the floor of the blended
            # orientation (rotating a gripper down at the table): clamp the output too.
            floor_z = self._floor_z(smoothed_rotation, measured)
            if filtered[2] < floor_z:
                filtered[2] = floor_z
                corrected = filtered.copy()
                corrected[:3] = filtered[:3] + smoothed_rotation @ pivot
                self._eef_filter.replace(corrected)
        self._last_target = filtered.copy()
        tool_roll = None
        if self._rotation_mode in _ROLL_MODES:
            # The roll of the smoothed orientation, unwrapped around the raw roll.
            reference = self._roll_sign * self._rotation_scale * self._roll
            twist = twist_angle(home_rotation.T @ smoothed_rotation, self._roll_tool_axis)
            tool_roll = reference + (twist - reference + np.pi) % (2.0 * np.pi) - np.pi
        return ArmRetargetStatus(filtered.astype(np.float32), latched, active=True, tool_roll=tool_roll)


__all__ = [
    "ROTATION_MODES",
    "twist_angle",
    "ArmRetargetStatus",
    "ArmRetargeter",
    "EefLowPassFilter",
    "OneEuroConfig",
    "OneEuroEefFilter",
    "GripperMapping",
    "VrControllerState",
    "VrPose",
    "WorkspaceBounds",
]
