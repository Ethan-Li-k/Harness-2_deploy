"""ARX X5 dual-arm adapter backed by the native ARX X5 motor interface.

Only the upstream motor binding is loaded here. FK, IK, and VR retargeting use
the repository's shared PyRoki solver with the X5A URDF.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from robots.zoo.arx_x5 import station

if TYPE_CHECKING:
    from transport.zmq import WireAction

logger = logging.getLogger(__name__)

GROUP_NAMES: tuple[str, str] = ("left_arm", "right_arm")
GROUP_DOF = 7  # six arm joints plus one normalized gripper scalar
ARM_DOF = 6
GRIPPER_INDEX = 6
TOTAL_DOF = len(GROUP_NAMES) * GROUP_DOF

DEFAULT_LEFT_CAN_PORT = station.CAN_PORTS["left_arm"]
DEFAULT_RIGHT_CAN_PORT = station.CAN_PORTS["right_arm"]
# Robodojo has X5 2023 arms only (SDK type 0). Type 2 (X5 2025) loads the wrong URDF
# and gripper range, so the adapter refuses anything else.
DEFAULT_ARX_X5_TYPE = station.ARM_TYPE
DEFAULT_ARM_TYPE = DEFAULT_ARX_X5_TYPE
SUPPORTED_ARX_X5_TYPES: tuple[int, ...] = (station.ARM_TYPE,)

# The normalized EVA convention is 0.0 = closed and 1.0 = open. On the Robodojo X5
# 2023 grippers the SDK position grows toward open (0 closed .. 5 max); 4.0 is the
# "open" value physrsi_real validated on these arms.
ARX_X5_2023_GRIPPER_OPEN_POS = station.GRIPPER_OPEN_POS
ARX_X5_2023_GRIPPER_CLOSE_POS = station.GRIPPER_CLOSE_POS
DEFAULT_GRIPPER_OPEN_POS = ARX_X5_2023_GRIPPER_OPEN_POS
DEFAULT_GRIPPER_CLOSE_POS = ARX_X5_2023_GRIPPER_CLOSE_POS
ARX_X5_GRIPPER_COMMAND_DELTA = 0.02
ARX_X5_RETRY_INTERVAL_SEC = 5.0
# Robodojo software zero per arm (J1 = +/-90 deg); see station.HOME_Q_DEG.
ARX_X5_HOME_QPOS: dict[str, np.ndarray] = {
    group_name: station.home_qpos(group_name) for group_name in GROUP_NAMES
}
ARX_X5_HOME_TOLERANCE_RAD = float(np.deg2rad(station.HOME_TOLERANCE_DEG))
# First position command after connecting re-issues the live joints. Never duration=0.
ARX_X5_HOLD_DURATION_S = 1.0
ARX_X5_SAFETY_WARNING_INTERVAL_SEC = 2.0
# Startup auto-HOME (2026-11-05: J1 and J6 rest wherever they were left when folded, so
# a 3 deg gate alone refused most starts). Same speed as EVA RESET/HOME, a smooth
# (cosine) profile whose peak joint speed is AUTO_HOME_MAX_VELOCITY, never under the
# 3 s first-move minimum of CLAUDE.md. A joint that trails its command by more than
# AUTO_HOME_MAX_LAG is blocked (or sagging): the arms hold where they are and the
# operator takes over. That lag stays well under the SDK stall torque (J1 ~12 Nm).
ARX_X5_AUTO_HOME_MAX_VELOCITY_RAD_S = 0.15
ARX_X5_AUTO_HOME_MIN_DURATION_S = 3.0
ARX_X5_AUTO_HOME_MAX_LAG_RAD = 0.10
ARX_X5_AUTO_HOME_SETTLE_S = 2.0
# Live joints may read this far outside the documented limits (encoder error; HOME's
# J2/J3 rest on their 0 stop and read slightly negative), as scripts/arx_readonly_check.py.
# Farther out the arm is beyond its limits: no automatic motion, the operator handles it.
ARX_X5_LIMIT_READ_TOLERANCE_RAD = float(np.deg2rad(3.0))
# Stall yield (2026-11-05: the right J1 was blocked twice and the SDK's stall protection,
# torque >= ~85% of its limit with ~0 velocity for 0.5 s, locked the arm until the node
# restarted; the second time at 23.76 Nm with 0.16 rad of command lead). A joint whose
# command leads it by >= STALL_LEAD while it moves < STALL_MOTION for STALL_WINDOW is
# blocked: its command is held STALL_HOLD_LEAD ahead (J1 ~7 Nm) until it moves again.
ARX_X5_STALL_WINDOW_S = 0.25
ARX_X5_STALL_LEAD_RAD = 0.04
ARX_X5_STALL_MOTION_RAD = 0.03
ARX_X5_STALL_HOLD_LEAD_RAD = 0.05

# ARX X5 SDK-V2 physical limits, converted from the documented degree ranges.
ARX_X5_ARM_JOINT_LIMITS = np.asarray(
    [
        [np.deg2rad(-150.0), np.deg2rad(180.0)],
        [np.deg2rad(0.0), np.deg2rad(210.0)],
        [np.deg2rad(0.0), np.deg2rad(180.0)],
        [np.deg2rad(-90.0), np.deg2rad(90.0)],
        [np.deg2rad(-90.0), np.deg2rad(90.0)],
        [np.deg2rad(-120.0), np.deg2rad(120.0)],
    ],
    dtype=np.float64,
)


class ManualInterventionRequired(RuntimeError):
    """The arms cannot be brought to HOME automatically; a person must handle them.

    ``holding``: the arms were left under position control at their live joints. The
    node then keeps them there until Ctrl+C, because closing the SDK puts them in
    PROTECT/damping, which does not resist gravity (CLAUDE.md): the operator must
    support the arms before stopping. False: no position command was ever sent, the
    arms are in damping already (since connect) and may be sinking.
    """

    def __init__(self, message: str, *, holding: bool = False) -> None:
        super().__init__(message)
        self.holding = holding


class ArxX5ArmConfig(Protocol):
    can_ports: dict[str, str]
    arm_type: int
    gripper_open_pos: float | None
    gripper_close_pos: float | None
    initial_gripper_scalar: float | None
    start_at_zero: bool
    disabled_groups: tuple[str, ...]
    publish_rate_hz: float


def initial_qpos(
    initial_gripper_scalar: float | None = None,
    arm_qpos: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """14D cache seed: per-arm six joints (default: Robodojo HOME) plus gripper scalars."""
    targets = ARX_X5_HOME_QPOS if arm_qpos is None else arm_qpos
    qpos = np.zeros(TOTAL_DOF, dtype=np.float32)
    for index, group_name in enumerate(GROUP_NAMES):
        arm_target = np.asarray(targets[group_name], dtype=np.float64)
        if arm_target.shape != (ARM_DOF,) or not np.all(np.isfinite(arm_target)):
            raise ValueError(
                f"Expected finite ARX X5 arm qpos shaped ({ARM_DOF},), got {arm_target}"
            )
        offset = index * GROUP_DOF
        qpos[offset : offset + ARM_DOF] = arm_target.astype(np.float32)
    if initial_gripper_scalar is not None:
        qpos[GRIPPER_INDEX::GROUP_DOF] = float(np.clip(initial_gripper_scalar, 0.0, 1.0))
    return qpos


def clip_group_action(action: np.ndarray) -> np.ndarray:
    """Clip one ARX X5 7D command to the normalized gripper range."""
    vector = np.asarray(action, dtype=np.float32)
    if vector.shape[0] < GROUP_DOF:
        raise ValueError(
            f"Expected ARX X5 action with at least {GROUP_DOF} values, got {vector.shape}"
        )
    clipped = vector[:GROUP_DOF].copy()
    if not np.all(np.isfinite(clipped)):
        raise ValueError("ARX X5 group action contains NaN or infinity")
    clipped[GRIPPER_INDEX] = float(np.clip(clipped[GRIPPER_INDEX], 0.0, 1.0))
    return clipped


def split_dual_action(action: np.ndarray) -> dict[str, np.ndarray]:
    """Split EVA's 14D command into left and right 7D ARX X5 commands."""
    vector = np.asarray(action, dtype=np.float32)
    parts = (vector[:GROUP_DOF], vector[GROUP_DOF:TOTAL_DOF])
    return {
        group_name: clip_group_action(part)
        for group_name, part in zip(GROUP_NAMES, parts, strict=True)
    }


def limit_arm_command(target_qpos: np.ndarray) -> tuple[np.ndarray, bool]:
    """Validate and clip one six-joint command to the official ARX X5 software limits."""
    target = np.asarray(target_qpos, dtype=np.float64)
    if target.shape != (ARM_DOF,):
        raise ValueError(f"Expected ARX X5 arm qpos shaped ({ARM_DOF},), got {target.shape}")
    if not np.all(np.isfinite(target)):
        raise ValueError("ARX X5 arm qpos contains NaN or infinity")
    limited = np.clip(
        target,
        ARX_X5_ARM_JOINT_LIMITS[:, 0],
        ARX_X5_ARM_JOINT_LIMITS[:, 1],
    )
    return limited, not np.array_equal(limited, target)


def normalize_group_name(group_name: str) -> str:
    name = group_name.strip()
    aliases = {"left": "left_arm", "right": "right_arm"}
    normalized = aliases.get(name, name)
    if normalized not in GROUP_NAMES:
        raise ValueError(f"Unknown ARX X5 arm {group_name!r}; expected one of {GROUP_NAMES}")
    return normalized


def parse_disabled_groups(group_names: list[str]) -> tuple[str, ...]:
    groups: list[str] = []
    for group_name in group_names:
        for item in group_name.split(","):
            if not item.strip():
                continue
            normalized = normalize_group_name(item)
            if normalized not in groups:
                groups.append(normalized)
    return tuple(groups)


class StallYield:
    """Per-arm stall yield: see ARX_X5_STALL_*. Pure (no SDK), one per arm."""

    def __init__(
        self,
        dof: int = ARM_DOF,
        *,
        window_s: float = ARX_X5_STALL_WINDOW_S,
        lead_rad: float = ARX_X5_STALL_LEAD_RAD,
        motion_rad: float = ARX_X5_STALL_MOTION_RAD,
        hold_lead_rad: float = ARX_X5_STALL_HOLD_LEAD_RAD,
    ) -> None:
        if not (0 < lead_rad <= hold_lead_rad and motion_rad > 0 and window_s > 0):
            raise ValueError("stall yield needs 0 < lead <= hold lead, motion > 0, window > 0")
        self.window_s, self.lead_rad = float(window_s), float(lead_rad)
        self.motion_rad, self.hold_lead_rad = float(motion_rad), float(hold_lead_rad)
        self._since = np.zeros(dof)
        self._q0 = np.zeros(dof)
        self._sign = np.zeros(dof)

    def filter(self, now: float, measured: np.ndarray, command: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (command to send, which joints are held back as blocked)."""
        q = np.asarray(measured, dtype=np.float64)
        cmd = np.asarray(command, dtype=np.float64).copy()
        lead = cmd - q
        sign = np.where(np.abs(lead) >= self.lead_rad, np.sign(lead), 0.0)
        restart = (sign != self._sign) | (np.abs(q - self._q0) >= self.motion_rad)
        self._since = np.where(restart, now, self._since)
        self._q0 = np.where(restart, q, self._q0)
        self._sign = sign
        blocked = (sign != 0) & (now - self._since >= self.window_s)
        cmd[blocked] = q[blocked] + sign[blocked] * self.hold_lead_rad
        return cmd, blocked


class ArxX5DualArm:
    """Dual ARX X5 state reader and command publisher backed by two SingleArm objects."""

    def __init__(self, config: ArxX5ArmConfig) -> None:
        self._config = config
        self._lock = threading.RLock()
        self._arms: dict[str, Any] = {}
        self._offline_until: dict[str, float] = {}
        self._last_gripper_command: dict[str, float] = {}
        self._last_safety_warning_time: dict[str, float] = {}
        self._last_joint_currents: dict[str, np.ndarray] = {}
        # Raw readings of the last read_state() only (a failed read leaves its key out
        # rather than repeating an old value): see extra_state().
        self._frame_extra: dict[str, np.ndarray] = {}
        self._measured_arm_q: dict[str, np.ndarray] = {}
        self._stall_yield = {group_name: StallYield() for group_name in GROUP_NAMES}
        publish_rate_hz = float(getattr(config, "publish_rate_hz", 30.0))
        if not np.isfinite(publish_rate_hz) or publish_rate_hz <= 0:
            raise ValueError(f"Invalid ARX X5 publish rate: {publish_rate_hz}")
        self._action_duration_s = 1.0 / publish_rate_hz

        configured_type = getattr(config, "arm_type", None)
        if configured_type is None:
            configured_type = getattr(config, "arx_x5_type", DEFAULT_ARX_X5_TYPE)
        self._arx_x5_type = int(configured_type)
        if self._arx_x5_type not in SUPPORTED_ARX_X5_TYPES:
            raise ValueError(
                f"Robodojo has ARX X5 2023 arms (SDK type {station.ARM_TYPE}); "
                f"refusing type {self._arx_x5_type}"
            )
        default_open_pos = ARX_X5_2023_GRIPPER_OPEN_POS
        default_close_pos = ARX_X5_2023_GRIPPER_CLOSE_POS
        configured_open_pos = getattr(config, "gripper_open_pos", None)
        configured_close_pos = getattr(config, "gripper_close_pos", None)
        self._gripper_open_pos = float(
            default_open_pos if configured_open_pos is None else configured_open_pos
        )
        self._gripper_close_pos = float(
            default_close_pos if configured_close_pos is None else configured_close_pos
        )

        initial_gripper_scalar = getattr(config, "initial_gripper_scalar", None)
        self._initial_gripper_scalar = (
            None
            if initial_gripper_scalar is None
            else float(np.clip(initial_gripper_scalar, 0.0, 1.0))
        )
        if bool(getattr(config, "start_at_zero", False)):
            raise ValueError(
                "start_at_zero is disabled on Robodojo: all-zero joints swing J1 about 90 deg "
                "and point the arms at each other"
            )
        self._qpos = initial_qpos(self._initial_gripper_scalar)
        self._disabled_groups = set(getattr(config, "disabled_groups", ()))
        if self._disabled_groups:
            logger.info("Disabled ARX X5 arms: %s", sorted(self._disabled_groups))

    def _connect(self, group_name: str, *, hold: bool = True) -> Any | None:
        """Connect one arm (SDK enables it in PROTECT/damping mode).

        ``hold`` re-issues the live joints so later commands run in position control
        without a jump. ``verify_home`` connects with ``hold=False`` and holds only
        after both arms are confirmed at HOME.
        """
        if group_name in self._disabled_groups:
            return None
        if group_name in self._arms:
            return self._arms[group_name]

        now = time.monotonic()
        retry_at = self._offline_until[group_name] if group_name in self._offline_until else 0.0
        if now < retry_at:
            return None

        can_port = self._config.can_ports[group_name]
        try:
            # Keep the native SDK import inside the retry boundary so an unbuilt
            # SDK is recoverable. EVA kinematics remain in robots.kinematics.pyroki.
            from examples.hardware.arx_x5.sdk import SingleArm

            arm = SingleArm(
                {
                    "can_port": can_port,
                    "type": self._arx_x5_type,
                }
            )
        except Exception as exc:
            self._mark_offline(group_name, exc)
            return None

        try:
            if hold:
                self._hold_live_joints(arm)
            if self._initial_gripper_scalar is not None:
                gripper_pos = self._scalar_to_gripper_pos(self._initial_gripper_scalar)
                arm.set_gripper_pos(gripper_pos)
                self._last_gripper_command[group_name] = self._initial_gripper_scalar
                self._set_cached_gripper_scalar(group_name, self._initial_gripper_scalar)
            else:
                try:
                    gripper_pos = float(arm.get_gripper_pos())
                except Exception as exc:
                    logger.debug(
                        "Failed to read initial ARX X5 %s gripper position: %s", group_name, exc
                    )
                else:
                    gripper_scalar = self._gripper_pos_to_scalar(gripper_pos)
                    self._last_gripper_command[group_name] = gripper_scalar
                    self._set_cached_gripper_scalar(group_name, gripper_scalar)
        except Exception as exc:
            self._mark_offline(group_name, exc)
            return None

        self._arms[group_name] = arm
        logger.info(
            "Connected and enabled %s through official ARX X5 SDK-V2: can_port=%s type=%d",
            group_name,
            can_port,
            self._arx_x5_type,
        )
        return arm

    def _mark_offline(self, group_name: str, exc: Exception) -> None:
        self._offline_until[group_name] = time.monotonic() + ARX_X5_RETRY_INTERVAL_SEC
        arm = self._arms.pop(group_name, None)
        if arm is not None:
            try:
                arm.close()
            except Exception:
                pass
        logger.warning(
            "ARX X5 %s offline; using cached qpos for %.1f s: %s",
            group_name,
            ARX_X5_RETRY_INTERVAL_SEC,
            exc,
        )

    def _offset(self, group_name: str) -> int:
        return GROUP_NAMES.index(group_name) * GROUP_DOF

    def _cached_group_qpos(self, group_name: str) -> np.ndarray:
        offset = self._offset(group_name)
        with self._lock:
            return self._qpos[offset : offset + GROUP_DOF].copy()

    def _set_cached_gripper_scalar(self, group_name: str, gripper_scalar: float) -> None:
        offset = self._offset(group_name)
        with self._lock:
            self._qpos[offset + GRIPPER_INDEX] = float(np.clip(gripper_scalar, 0.0, 1.0))

    def _scalar_to_gripper_pos(self, gripper_scalar: float) -> float:
        scalar = float(np.clip(gripper_scalar, 0.0, 1.0))
        return self._gripper_close_pos + scalar * (self._gripper_open_pos - self._gripper_close_pos)

    def _gripper_pos_to_scalar(self, gripper_pos: float) -> float:
        span = self._gripper_open_pos - self._gripper_close_pos
        if span == 0.0:
            return 0.0
        return float(np.clip((gripper_pos - self._gripper_close_pos) / span, 0.0, 1.0))

    def _read_group_qpos(self, group_name: str) -> np.ndarray:
        cached = self._cached_group_qpos(group_name)
        if group_name in self._disabled_groups:
            return cached
        arm = self._connect(group_name)
        if arm is None:
            return cached
        try:
            positions = np.asarray(arm.get_joint_positions(), dtype=np.float32)
        except Exception as exc:
            self._mark_offline(group_name, exc)
            return cached

        arm_qpos = positions[:ARM_DOF]
        if arm_qpos.shape != (ARM_DOF,) or not np.all(np.isfinite(arm_qpos)):
            self._warn_safety(group_name, f"invalid feedback qpos ignored: {arm_qpos}")
            return cached
        with self._lock:
            self._measured_arm_q[group_name] = arm_qpos.astype(np.float64)
        # get_joint_positions() returns 7 values; the 7th is the measured gripper (SDK units).
        if positions.shape[0] > ARM_DOF and np.isfinite(positions[ARM_DOF]):
            self._frame_extra[f"{group_name}.gripper_pos_sdk"] = positions[ARM_DOF : ARM_DOF + 1].astype(
                np.float32
            )
        self._read_group_currents(group_name, arm)
        # The seventh EVA state dimension is the normalized gripper position.
        cached = self._cached_group_qpos(group_name)
        return np.concatenate([arm_qpos, [cached[GRIPPER_INDEX]]], axis=0).astype(np.float32)

    def _read_group_currents(self, group_name: str, arm: Any) -> None:
        try:
            currents = np.asarray(arm.get_joint_currents(), dtype=np.float64)[:ARM_DOF]
        except Exception as exc:
            logger.debug("Failed to read ARX X5 %s joint currents: %s", group_name, exc)
            return
        if currents.shape != (ARM_DOF,) or not np.all(np.isfinite(currents)):
            self._warn_safety(group_name, f"invalid joint-current feedback ignored: {currents}")
            return
        self._last_joint_currents[group_name] = currents.copy()
        self._frame_extra[f"{group_name}.joint_current"] = currents.astype(np.float32)

    def measured_joints_text(self) -> str:
        """Last measured arm joints in degrees, for the status log (diagnosis: which
        joint stalled where, a J2/J3 reading under its 0 stop)."""
        with self._lock:
            measured = dict(self._measured_arm_q)
        return " ".join(
            f"{name}=({','.join(f'{v:.1f}' for v in np.rad2deg(measured[name]))})"
            for name in GROUP_NAMES
            if name in measured
        ) or "none"

    def extra_state(self) -> dict[str, np.ndarray]:
        """Raw readings of the last read_state(): per arm ``joint_current`` (6, A, from
        get_joint_currents) and ``gripper_pos_sdk`` (1, the measured gripper position,
        SDK units; 0 closed). Not part of the policy state; collection saves them."""
        return {key: value.copy() for key, value in self._frame_extra.items()}

    def read_state(self) -> dict[str, np.ndarray]:
        self._frame_extra = {}
        qpos = self._qpos.copy()
        for group_name in GROUP_NAMES:
            offset = self._offset(group_name)
            qpos[offset : offset + GROUP_DOF] = self._read_group_qpos(group_name)
        with self._lock:
            self._qpos = qpos.copy()
        return {
            "left_arm": qpos[:GROUP_DOF].copy(),
            "right_arm": qpos[GROUP_DOF:TOTAL_DOF].copy(),
        }

    def _hold_live_joints(self, arm: Any) -> np.ndarray:
        """Re-issue the live joints (position hold) with a non-zero interpolation time."""
        positions = np.asarray(arm.get_joint_positions(), dtype=np.float64)[:ARM_DOF]
        if positions.shape != (ARM_DOF,) or not np.all(np.isfinite(positions)):
            raise RuntimeError(f"Invalid live ARX X5 qpos: {positions}")
        if not arm.set_joint_positions(positions.tolist(), duration=ARX_X5_HOLD_DURATION_S):
            raise RuntimeError("official SDK rejected the position-hold command")
        return positions

    def ensure_home(
        self,
        should_stop: Any | None = None,
        check_path: Any | None = None,
    ) -> bool:
        """Startup: bring both enabled arms to the Robodojo HOME, then hold there.

        Replaces upstream ``slow_home`` (a fixed 5 s SDK move to all-zero joints, which
        here would swing J1 about 90 deg). Steps:

        1. connect (SDK PROTECT/damping) and check health; a fault or an offline joint
           raises ``ManualInterventionRequired`` before any position command;
        2. read the live joints; any joint beyond the documented limits (more than
           ``ARX_X5_LIMIT_READ_TOLERANCE_RAD``) raises ``ManualInterventionRequired``,
           again before any position command;
        3. hold the live joints (position control: an arm away from HOME stops sinking);
        4. arms already within ``ARX_X5_HOME_TOLERANCE_RAD`` of HOME stay where they are;
           otherwise ``check_path(start, goal)`` (dict arm -> 6 joints, rad; returns a
           reason string or None) must pass, and the arms move together to HOME at
           ``ARX_X5_AUTO_HOME_MAX_VELOCITY_RAD_S``. A failed check, a blocked joint, an
           SDK fault or a miss of HOME after settling holds the arms where they are and
           raises ``ManualInterventionRequired``. Without ``check_path`` nothing moves.

        Returns False when ``should_stop`` fires (the arms then hold where they are).
        The caller closes the arms on any exit (PROTECT/damping, as after connect).
        """
        arms: dict[str, Any] = {}
        start: dict[str, np.ndarray] = {}
        problems: list[str] = []
        for group_name in GROUP_NAMES:
            if group_name in self._disabled_groups:
                continue
            if should_stop is not None and should_stop():
                return False
            arm = self._connect(group_name, hold=False)
            if arm is None:
                raise ManualInterventionRequired(f"Cannot start with offline ARX X5 arm: {group_name}")
            self._raise_if_unhealthy(group_name, arm, "Refusing to start unhealthy ARX X5 arm")
            positions = self._live_arm_q(group_name, arm)
            error = positions - ARX_X5_HOME_QPOS[group_name]
            worst = int(np.argmax(np.abs(error)))
            logger.info(
                "%s live joints (deg) %s; max HOME error %.2f deg at J%d",
                group_name,
                np.round(np.rad2deg(positions), 1).tolist(),
                float(np.rad2deg(abs(error[worst]))),
                worst + 1,
            )
            low = ARX_X5_ARM_JOINT_LIMITS[:, 0] - ARX_X5_LIMIT_READ_TOLERANCE_RAD
            high = ARX_X5_ARM_JOINT_LIMITS[:, 1] + ARX_X5_LIMIT_READ_TOLERANCE_RAD
            for joint in np.flatnonzero((positions < low) | (positions > high)):
                lo, hi = np.rad2deg(ARX_X5_ARM_JOINT_LIMITS[joint])
                problems.append(
                    f"{group_name} J{joint + 1} = {np.rad2deg(positions[joint]):.1f} deg is beyond "
                    f"its limits [{lo:.0f}, {hi:.0f}]"
                )
            arms[group_name] = arm
            start[group_name] = positions
        if problems:
            raise ManualInterventionRequired(
                "Arm beyond its joint limits, no automatic HOME: support the arm, move it back "
                "by hand (or with the SDK at the bench) and restart. " + "; ".join(problems)
            )

        # Position hold first: from here on an arm away from HOME no longer sinks.
        for group_name, arm in arms.items():
            start[group_name] = self._hold_live_joints(arm)
            self._store_arm_q(group_name, start[group_name])

        away = {
            group_name: q
            for group_name, q in start.items()
            if np.max(np.abs(q - ARX_X5_HOME_QPOS[group_name])) > ARX_X5_HOME_TOLERANCE_RAD
        }
        if away:
            if check_path is None:
                raise ManualInterventionRequired(
                    "Arms are not at HOME and no path check is available for an automatic HOME: "
                    + ", ".join(sorted(away)),
                    holding=True,
                )
            goal = {
                group_name: (ARX_X5_HOME_QPOS[group_name] if group_name in away else q).copy()
                for group_name, q in start.items()
            }
            reason = check_path(
                {name: q.copy() for name, q in start.items()},
                {name: q.copy() for name, q in goal.items()},
            )
            if reason:
                raise ManualInterventionRequired(
                    f"Automatic HOME refused, the arms hold where they are: {reason}",
                    holding=True,
                )
            if not self._move_to(arms, start, goal, should_stop):
                return False
        logger.info("ARX X5 arms verified at HOME and holding position: %s", sorted(arms))
        return True

    def _raise_if_unhealthy(self, group_name: str, arm: Any, prefix: str) -> None:
        fault = getattr(arm, "fault", None)
        offline_joints = tuple(getattr(arm, "offline_joints", ()))
        if fault is None and not offline_joints:
            return
        details = []
        if offline_joints:
            details.append(f"offline_joints={self._format_joint_names(offline_joints)}")
        if fault is not None:
            details.append(f"fault={fault}")
        raise ManualInterventionRequired(f"{prefix} {group_name}: {', '.join(details)}")

    @staticmethod
    def _live_arm_q(group_name: str, arm: Any) -> np.ndarray:
        positions = np.asarray(arm.get_joint_positions(), dtype=np.float64)[:ARM_DOF]
        if positions.shape != (ARM_DOF,) or not np.all(np.isfinite(positions)):
            raise ManualInterventionRequired(f"Invalid live ARX X5 qpos for {group_name}: {positions}")
        return positions

    def _store_arm_q(self, group_name: str, positions: np.ndarray) -> None:
        offset = self._offset(group_name)
        with self._lock:
            self._qpos[offset : offset + ARM_DOF] = np.asarray(positions, dtype=np.float32)
            self._measured_arm_q[group_name] = np.asarray(positions, dtype=np.float64).copy()

    def _hold_all(self, arms: dict[str, Any]) -> None:
        """Best effort: every arm holds its live joints (used when stopping a move)."""
        for group_name, arm in arms.items():
            try:
                self._store_arm_q(group_name, self._hold_live_joints(arm))
            except Exception as exc:
                logger.error("ARX X5 %s could not hold its live joints: %s", group_name, exc)

    def _move_to(
        self,
        arms: dict[str, Any],
        start: dict[str, np.ndarray],
        goal: dict[str, np.ndarray],
        should_stop: Any | None,
    ) -> bool:
        """Move all ``arms`` together from ``start`` to ``goal`` (joint-space line)."""
        distance = max(float(np.max(np.abs(goal[name] - start[name]))) for name in arms)
        # Cosine profile: peak speed = pi / 2 * distance / duration.
        duration = max(
            ARX_X5_AUTO_HOME_MIN_DURATION_S,
            0.5 * np.pi * distance / ARX_X5_AUTO_HOME_MAX_VELOCITY_RAD_S,
        )
        tick = self._action_duration_s
        logger.warning(
            "ARX X5 auto HOME: moving %s to HOME over %.1f s (largest joint change %.1f deg); "
            "Ctrl+C holds the arms where they are",
            sorted(name for name in arms if not np.array_equal(goal[name], start[name])),
            duration,
            float(np.rad2deg(distance)),
        )
        t0 = time.monotonic()
        while True:
            elapsed = time.monotonic() - t0
            done = elapsed >= duration
            fraction = 1.0 if done else 0.5 - 0.5 * np.cos(np.pi * elapsed / duration)
            for group_name, arm in arms.items():
                command = start[group_name] + fraction * (goal[group_name] - start[group_name])
                problem = self._auto_home_problem(group_name, arm)
                if problem:
                    self._hold_all(arms)
                    raise ManualInterventionRequired(
                        f"Automatic HOME stopped, the arms hold where they are: {problem}",
                        holding=True,
                    )
                if not arm.set_joint_positions(command.tolist(), duration=tick):
                    self._hold_all(arms)
                    raise ManualInterventionRequired(
                        f"Automatic HOME stopped: the SDK rejected the {group_name} target",
                        holding=True,
                    )
                self._store_arm_q(group_name, command)
            if should_stop is not None and should_stop():
                self._hold_all(arms)
                logger.warning("ARX X5 auto HOME interrupted; the arms hold where they are")
                return False
            if done:
                break
            time.sleep(tick)

        # Settle: wait until every arm reads within the HOME tolerance.
        deadline = time.monotonic() + ARX_X5_AUTO_HOME_SETTLE_S
        while True:
            errors = {
                name: self._live_arm_q(name, arm) - goal[name] for name, arm in arms.items()
            }
            worst = max(errors, key=lambda name: float(np.max(np.abs(errors[name]))))
            if float(np.max(np.abs(errors[worst]))) <= ARX_X5_HOME_TOLERANCE_RAD:
                break
            if time.monotonic() >= deadline:
                joint = int(np.argmax(np.abs(errors[worst])))
                self._hold_all(arms)
                raise ManualInterventionRequired(
                    f"Automatic HOME ended {np.rad2deg(errors[worst][joint]):+.1f} deg off at "
                    f"{worst} J{joint + 1}; the arms hold where they are",
                    holding=True,
                )
            if should_stop is not None and should_stop():
                self._hold_all(arms)
                return False
            time.sleep(tick)
        for group_name, arm in arms.items():
            try:
                self._raise_if_unhealthy(
                    group_name, arm, "Automatic HOME ended with an unhealthy arm"
                )
            except ManualInterventionRequired as exc:
                self._hold_all(arms)
                raise ManualInterventionRequired(str(exc), holding=True) from exc
            with self._lock:
                self._measured_arm_q[group_name] = self._live_arm_q(group_name, arm)
        logger.info("ARX X5 auto HOME reached in %.1f s", time.monotonic() - t0)
        return True

    def _auto_home_problem(self, group_name: str, arm: Any) -> str:
        """Why the auto HOME must stop now for this arm, or ''. Lag is measured against
        the last target sent (kept in ``_qpos``)."""
        fault = getattr(arm, "fault", None)
        offline_joints = tuple(getattr(arm, "offline_joints", ()))
        if fault is not None or offline_joints:
            return (
                f"{group_name} SDK reports fault={fault} "
                f"offline_joints={self._format_joint_names(offline_joints)}"
            )
        measured = self._live_arm_q(group_name, arm)
        with self._lock:
            self._measured_arm_q[group_name] = measured.copy()
            offset = self._offset(group_name)
            last_command = self._qpos[offset : offset + ARM_DOF].astype(np.float64)
        lag = np.abs(last_command - measured)
        joint = int(np.argmax(lag))
        if lag[joint] > ARX_X5_AUTO_HOME_MAX_LAG_RAD:
            return (
                f"{group_name} J{joint + 1} trails its command by {np.rad2deg(lag[joint]):.1f} deg "
                "(blocked or sagging: check what is in the way)"
            )
        return ""

    def apply_action(self, wire_action: WireAction) -> None:
        try:
            parts = split_dual_action(wire_action.action)
            limited_parts: dict[str, np.ndarray] = {}
            for group_name, part in parts.items():
                arm_command, was_limited = limit_arm_command(part[:ARM_DOF])
                limited_part = part.copy()
                limited_part[:ARM_DOF] = arm_command.astype(np.float32)
                limited_parts[group_name] = limited_part
                if was_limited:
                    self._warn_safety(
                        group_name,
                        f"target clipped to official software joint limits: {part[:ARM_DOF]}",
                    )
            parts = limited_parts
        except ValueError as exc:
            self._warn_safety("dual_arm", f"unsafe command ignored: {exc}")
            return
        if wire_action.target != "real":
            qpos = self._qpos.copy()
            for group_name in GROUP_NAMES:
                if group_name in self._disabled_groups:
                    continue
                offset = self._offset(group_name)
                qpos[offset : offset + GROUP_DOF] = parts[group_name]
            with self._lock:
                self._qpos = qpos.astype(np.float32)
            return

        qpos = self._qpos.copy()
        for group_name in GROUP_NAMES:
            if group_name in self._disabled_groups:
                continue
            arm = self._connect(group_name)
            if arm is None:
                continue
            part = self._yield_blocked_joints(group_name, parts[group_name])
            try:
                accepted = arm.set_joint_positions(
                    part[:ARM_DOF].astype(np.float64).tolist(),
                    duration=self._action_duration_s,
                )
            except Exception as exc:
                self._mark_offline(group_name, exc)
                continue
            if not accepted:
                self._warn_safety(group_name, "official SDK rejected joint target")
                continue

            offset = self._offset(group_name)
            qpos[offset : offset + GROUP_DOF] = part
            self._publish_gripper_if_needed(group_name, float(part[GRIPPER_INDEX]))

        with self._lock:
            self._qpos = qpos.copy()

    def _yield_blocked_joints(self, group_name: str, part: np.ndarray) -> np.ndarray:
        """Hold a blocked joint's command just ahead of it (StallYield)."""
        with self._lock:
            measured = self._measured_arm_q.get(group_name)
        if measured is None:
            return part
        command, blocked = self._stall_yield[group_name].filter(
            time.monotonic(), measured, part[:ARM_DOF]
        )
        if not np.any(blocked):
            return part
        held, _ = limit_arm_command(command)  # between the joint and its command: in limits
        out = part.copy()
        out[:ARM_DOF] = held.astype(np.float32)
        joints = ", ".join(
            f"J{i + 1} lead {part[i] - measured[i]:+.3f} rad" for i in np.flatnonzero(blocked)
        )
        self._warn_safety(
            group_name,
            f"blocked joint ({joints}, no motion for {ARX_X5_STALL_WINDOW_S:.2f} s): command held "
            f"{ARX_X5_STALL_HOLD_LEAD_RAD:.2f} rad ahead so the SDK stall lock does not trip; "
            "check what is pushing against the arm",
        )
        return out

    def _warn_safety(self, group_name: str, message: str) -> None:
        now = time.monotonic()
        if (
            now - self._last_safety_warning_time.get(group_name, 0.0)
            < ARX_X5_SAFETY_WARNING_INTERVAL_SEC
        ):
            return
        self._last_safety_warning_time[group_name] = now
        logger.warning("ARX X5 %s safety limiter: %s", group_name, message)

    def _publish_gripper_if_needed(self, group_name: str, gripper_scalar: float) -> bool:
        if group_name in self._last_gripper_command:
            delta = abs(gripper_scalar - self._last_gripper_command[group_name])
            if delta < ARX_X5_GRIPPER_COMMAND_DELTA:
                return True

        arm = self._connect(group_name)
        if arm is None:
            return False
        gripper_error = int(getattr(arm, "gripper_error", 0))
        if gripper_error:
            error_name = str(getattr(arm, "gripper_error_name", "unknown"))
            self._warn_safety(
                group_name,
                f"gripper fault error={gripper_error} ({error_name})",
            )
            return False
        try:
            accepted = arm.set_gripper_pos(self._scalar_to_gripper_pos(gripper_scalar))
        except Exception as exc:
            self._mark_offline(group_name, exc)
            return False
        if not accepted:
            self._warn_safety(group_name, "official SDK rejected gripper target")
            return False
        self._last_gripper_command[group_name] = float(np.clip(gripper_scalar, 0.0, 1.0))
        return True

    def go_home(self) -> dict[str, bool]:
        """Disabled: the upstream 2 s adapter move is far above the 0.15 rad/s HOME limit."""
        raise RuntimeError(
            "Adapter go_home is disabled on Robodojo; use EVA RESET/HOME (bounded 0.15 rad/s)"
        )

    def hardware_status(self) -> dict[str, str]:
        now = time.monotonic()
        status: dict[str, str] = {}
        for group_name in GROUP_NAMES:
            if group_name in self._disabled_groups:
                status[group_name] = "disabled"
            elif group_name in self._arms:
                arm = self._arms[group_name]
                fault = getattr(arm, "fault", None)
                offline_joints = tuple(getattr(arm, "offline_joints", ()))
                gripper_error = int(getattr(arm, "gripper_error", 0))
                if fault is not None:
                    status[group_name] = f"fault({fault})"
                    continue
                if offline_joints:
                    status[group_name] = f"offline({self._format_joint_names(offline_joints)})"
                    continue
                if gripper_error:
                    error_name = str(getattr(arm, "gripper_error_name", "unknown"))
                    status[group_name] = f"gripper_fault({gripper_error}:{error_name})"
                    continue
                currents = self._last_joint_currents.get(group_name)
                if currents is None:
                    status[group_name] = "online"
                else:
                    peak_index = int(np.argmax(np.abs(currents)))
                    gripper = self._frame_extra.get(f"{group_name}.gripper_pos_sdk")
                    gripper_text = "" if gripper is None else f" gripper_sdk={float(gripper[0]):.2f}"
                    status[group_name] = (
                        f"online(current_max={abs(currents[peak_index]):.2f}@J{peak_index + 1}"
                        f"{gripper_text})"
                    )
            elif group_name in self._offline_until and self._offline_until[group_name] > now:
                remaining_s = self._offline_until[group_name] - now
                status[group_name] = f"retrying({remaining_s:.1f}s)"
            else:
                status[group_name] = "connecting"
        return status

    @staticmethod
    def _format_joint_names(joints: tuple[Any, ...]) -> str:
        names = []
        for joint in joints:
            text = str(joint)
            if text.isdigit():
                index = int(text)
                text = f"J{index + 1}" if 0 <= index < ARM_DOF else f"J{index}"
            names.append(text)
        return ",".join(names)

    def close(self) -> None:
        """Put every connected arm into protect mode and stop its SDK worker."""
        for group_name, arm in list(self._arms.items()):
            try:
                arm.protect_mode()
            except Exception as exc:
                logger.debug("Failed to stop ARX X5 %s cleanly: %s", group_name, exc)
            finally:
                try:
                    arm.close()
                except Exception as exc:
                    logger.debug("Failed to close ARX X5 %s SDK worker: %s", group_name, exc)
        self._arms.clear()


__all__ = [
    "ARM_DOF",
    "StallYield",
    "DEFAULT_ARM_TYPE",
    "DEFAULT_GRIPPER_CLOSE_POS",
    "DEFAULT_GRIPPER_OPEN_POS",
    "DEFAULT_LEFT_CAN_PORT",
    "DEFAULT_RIGHT_CAN_PORT",
    "DEFAULT_ARX_X5_TYPE",
    "GROUP_DOF",
    "GROUP_NAMES",
    "GRIPPER_INDEX",
    "TOTAL_DOF",
    "ARX_X5_2023_GRIPPER_CLOSE_POS",
    "ARX_X5_2023_GRIPPER_OPEN_POS",
    "ARX_X5_ARM_JOINT_LIMITS",
    "ARX_X5_HOLD_DURATION_S",
    "ARX_X5_HOME_QPOS",
    "ARX_X5_HOME_TOLERANCE_RAD",
    "SUPPORTED_ARX_X5_TYPES",
    "ArxX5ArmConfig",
    "ArxX5DualArm",
    "ManualInterventionRequired",
    "clip_group_action",
    "initial_qpos",
    "limit_arm_command",
    "normalize_group_name",
    "parse_disabled_groups",
    "split_dual_action",
]
