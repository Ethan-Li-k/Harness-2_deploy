"""Application orchestration for client-driven teleoperation."""

from __future__ import annotations

import dataclasses
import enum
import logging
import re
import time
from collections.abc import Callable, Sequence

import numpy as np

from core.app.collection_capture import stop_collection_capture
from core.app.state import OutputTarget, RuntimeState, SessionMode, SessionState, SessionStatus
from core.config import ConfigDict
from robots.safety import (clip_within_tolerance, validate_joint_positions, bounded_feedback, project_teleop_command,
                           limit_toward_measured, clip_to_limits,
    DEFAULT_TELEOP_MAX_QPOS_STEP, DEFAULT_FEEDBACK_TOLERANCE_RAD)
from teleop_client import build_client
from robots.smoothing import JointSmoother, JointSmoothingConfig
from teleop_client.diag import ArmLog, log_dir
from teleop_client.base import (
    CanonicalEefCommand,
    QposCommand,
    TeleopClient,
    TeleopClientError,
    TeleopContext,
    TeleopOperatorEvent,
    TeleopResultKind,
)

from core.app.handlers.clearance import StationClearance

logger = logging.getLogger(__name__)

# Teleop faults can repeat at the control rate: log each kind of fault at most once
# per interval. The kind is the message with its numeric values (decimal, exponent,
# hex addresses) masked and whitespace dropped (numpy array padding), plus the
# exception types, so a changing IK error value is one kind; digits inside names such
# as joint5 are kept. Whatever still varies per tick is capped by a budget of
# warnings per interval across all kinds: faults over budget are aggregated and
# logged as one summary line (every kind with its count) once the interval ends.
_FAULT_LOG_INTERVAL_S = 1.0
_FAULT_LOG_BUDGET = 5
_FAULT_KINDS_MAX = 64
_FAULT_NUMBER = re.compile(
    r"(?<![A-Za-z_\d])[-+]?(?:0[xX][0-9a-fA-F]+|\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)"
)
_WHITESPACE = re.compile(r"\s+")

TELEOP_CONTROL_SOURCE_TRANSPORT = "transport"
TELEOP_CONTROL_SOURCE_CLIENT = "client"


class TeleopExecutionError(RuntimeError):
    """Raised for one invalid client-driven control tick."""


class TeleopExecutionCondition(str, enum.Enum):
    """Stable application-level condition for client-driven teleoperation."""

    IDLE = "idle"
    COMMANDING = "commanding"
    REJECTED = "rejected"


@dataclasses.dataclass
class TeleopExecutionState:
    control_source: str = TELEOP_CONTROL_SOURCE_TRANSPORT
    client_type: str = ""
    active: bool = False
    condition: TeleopExecutionCondition = TeleopExecutionCondition.IDLE
    motion_started: bool = False
    published_actions: int = 0
    ik_prewarmed: bool = False
    last_safe_qpos: np.ndarray | None = None
    last_fault: str = ""
    max_qpos_step: float = DEFAULT_TELEOP_MAX_QPOS_STEP
    feedback_tolerance_rad: float = DEFAULT_FEEDBACK_TOLERANCE_RAD
    feedback_correction_rad: float = 0.0
    ik_limit_tolerance_rad: float = 0.0
    command_limit_margin_rad: float = 0.0
    max_position_error_m: float = 0.08
    max_orientation_error_rad: float = 0.35
    # Independent of the client: table height and arm-to-arm distance of every command.
    clearance: StationClearance | None = None
    # How far a joint command may run ahead of the measured joint (0 = unbounded): an
    # arm that trails (or is blocked) does not build up a growing command error. One
    # value for every arm joint, or one per joint of an arm (J1..Jn, same for each arm).
    max_command_lead_rad: float | tuple[float, ...] = 0.0
    # Opt-in joint-space smoothing of the solved command (safety.command_smoothing), see
    # robots/smoothing.py; None = off.
    smoother: JointSmoother | None = None
    # VR_POSE_LOG_DIR: per-arm log of the IK stages (teleop_client/diag.py), created lazily.
    arm_logs: dict[int, ArmLog | None] = dataclasses.field(default_factory=dict)
    # Once-per-second follow summary in the log: is the arm limited by the step cap,
    # the lead cap, or its own lag? (See _note_follow.)
    follow_window_start: float = float("-inf")
    follow_ticks: int = 0
    follow_step_capped: int = 0
    follow_lead_capped: int = 0
    follow_max_lead_rad: float = 0.0
    follow_max_lead_joint: int = 0
    follow_max_tick_ms: float = 0.0
    follow_tick_step_capped: bool = False
    follow_tick_lead_capped: bool = False
    # Per arm: stopped at its measured pose; takes no new command until the operator
    # engages it again. Set only once the stop is published (``_publish_action``).
    halted: list[bool] = dataclasses.field(default_factory=list)
    # When each stop was first seen published; a stopped arm that has come to rest on
    # its stop resumes by itself after _HALT_RESUME_S (see _resume_settled_arms).
    halted_at: list[float | None] = dataclasses.field(default_factory=list)
    # Per arm: the last gate held its new command on the station clearance. Such an arm
    # is re-anchored at its kept command, not at its measured pose (2026-11-06: an arm
    # resting a few mm deeper in the band than its command was re-anchored there every
    # tick, so every new target started deeper than the command and was refused, 74 s).
    gate_clearance_held: list[bool] = dataclasses.field(default_factory=list)
    # roll_only rotation (CanonicalEefCommand.tool_roll): per arm, the last arm joint's
    # value at the client's anchor, and the qpos whose FK was given to the client as the
    # anchor pose this tick (measured, or the kept command of an arm held on the clearance).
    tool_joint_anchor: list[float | None] = dataclasses.field(default_factory=list)
    anchor_qpos: np.ndarray | None = None
    arm_engaged: list[bool] = dataclasses.field(default_factory=list)
    # Why every arm was stopped: nothing is published until ARM goes off and on.
    halted_all: str = ""
    # A hardware fault was reported in this activation: like ``halted_all``, but only
    # activation/deactivation clear it (``_sync_stop_state`` does not), so a stop that
    # published nothing still holds after the fault clears.
    fault_latched: str = ""
    # The fault stop has not been published yet (no feedback, a publish error): retried.
    fault_stop_pending: bool = False
    # What the last ``_gate_command`` asks for, if its vector gets published.
    gate_halts: list[bool] = dataclasses.field(default_factory=list)
    gate_halted_all: str = ""
    gripper_min: float = 0.0
    gripper_max: float = 1.0
    # Arms held last tick because their target was out of reach; the next poll asks
    # the client to re-anchor them (TeleopContext.rebase_arms).
    rebase_arms: tuple[bool, ...] = ()
    fault_logged_at: dict[str, float] = dataclasses.field(default_factory=dict)
    fault_window_start: float = float("-inf")
    fault_window_logged: int = 0
    # Over-budget faults of the current window: kind -> (latest text, count).
    faults_pending: dict[str, tuple[str, int]] = dataclasses.field(default_factory=dict)
    faults_pending_dropped: int = 0


@dataclasses.dataclass(frozen=True)
class PublishedTeleopAction:
    """The exact qpos successfully handed to the execution transport."""

    qpos: np.ndarray
    timestamp: float = dataclasses.field(default_factory=time.monotonic)

    def __post_init__(self) -> None:
        value = np.asarray(self.qpos, dtype=np.float32).reshape(-1)
        if value.size == 0 or not np.all(np.isfinite(value)):
            raise ValueError("published teleop action must be finite and non-empty")
        timestamp = float(self.timestamp)
        if not np.isfinite(timestamp) or timestamp < 0.0:
            raise ValueError("published teleop action timestamp must be finite and non-negative")
        object.__setattr__(self, "qpos", value.copy())
        object.__setattr__(self, "timestamp", timestamp)


def teleop_control_source(config: ConfigDict) -> str:
    cfg = (config.get("collection") or {}).get("teleop") or {}
    return str(cfg.get("control_source", TELEOP_CONTROL_SOURCE_TRANSPORT))


def _execution(runtime: RuntimeState) -> TeleopExecutionState:
    state = getattr(runtime, "teleop_execution", None)
    if not isinstance(state, TeleopExecutionState):
        state = TeleopExecutionState()
        runtime.teleop_execution = state
    return state


def setup_teleop(config: ConfigDict, runtime: RuntimeState) -> None:
    """Configure the selected input source without starting runtime resources."""
    source = teleop_control_source(config)
    teleop_cfg = config.collection.teleop
    safety = teleop_cfg.get("safety") or {}
    state = TeleopExecutionState(
        control_source=source,
        max_qpos_step=float(safety.get("max_qpos_step", DEFAULT_TELEOP_MAX_QPOS_STEP)),
        feedback_tolerance_rad=float(safety.get("feedback_tolerance_rad", DEFAULT_FEEDBACK_TOLERANCE_RAD)),
        ik_limit_tolerance_rad=float(safety.get("ik_limit_tolerance_rad", 0.0)),
        command_limit_margin_rad=float(safety.get("command_limit_margin_rad", 0.0)),
        max_position_error_m=float(safety.get("max_position_error_m", 0.08)),
        max_orientation_error_rad=float(safety.get("max_orientation_error_rad", 0.35)),
        clearance=StationClearance.from_config(
            safety.get("clearance"), tuple(group.name for group in runtime.robot.arm_groups)
        ),
        max_command_lead_rad=_lead_setting(safety.get("max_command_lead_rad", 0.0)),
    )
    smoothing = JointSmoothingConfig.from_config(safety.get("command_smoothing"))
    state.smoother = None if smoothing is None else JointSmoother(smoothing)
    for name in ("max_qpos_step", "max_position_error_m", "max_orientation_error_rad"):
        value = getattr(state, name)
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"teleop safety {name} must be finite and positive")
    if not np.isfinite(state.feedback_tolerance_rad) or not 0 <= state.feedback_tolerance_rad <= 0.02:
        raise ValueError("feedback_tolerance_rad must be within [0, 0.02]")
    if not np.isfinite(state.ik_limit_tolerance_rad) or not 0 <= state.ik_limit_tolerance_rad <= np.pi:
        raise ValueError("ik_limit_tolerance_rad must be within [0, pi]")
    if not np.isfinite(state.command_limit_margin_rad) or not 0 <= state.command_limit_margin_rad <= 0.5:
        raise ValueError("command_limit_margin_rad must be within [0, 0.5]")
    runtime.teleop_execution = state
    runtime.teleop_client = None
    if source == TELEOP_CONTROL_SOURCE_TRANSPORT:
        return
    client_cfg = teleop_cfg.client
    state.client_type = str(client_cfg.type)
    gripper_values = [
        float(config.robot.gripper_open),
        float(config.robot.gripper_close),
    ]
    state.gripper_min = min(gripper_values)
    state.gripper_max = max(gripper_values)
    client = build_client(
        client_cfg,
        arm_group_names=tuple(group.name for group in runtime.robot.arm_groups),
    )
    runtime.teleop_client = client


def _ensure_teleop_setup(config: ConfigDict, runtime: RuntimeState) -> None:
    """Build the configured client once, immediately before collection activation."""
    source = teleop_control_source(config)
    state = getattr(runtime, "teleop_execution", None)
    client = getattr(runtime, "teleop_client", None)
    configured = bool(
        isinstance(state, TeleopExecutionState)
        and state.control_source == source
        and (source == TELEOP_CONTROL_SOURCE_TRANSPORT or client is not None)
    )
    if not configured:
        setup_teleop(config, runtime)


def start_teleop_input(config: ConfigDict, runtime: RuntimeState) -> None:
    """Start the configured input listener independently of ARM state."""
    _ensure_teleop_setup(config, runtime)
    state = _execution(runtime)
    client = getattr(runtime, "teleop_client", None)
    if state.control_source == TELEOP_CONTROL_SOURCE_CLIENT:
        if client is None:
            raise TeleopExecutionError("Configured teleop client is unavailable")
        client.start()


def _current_qpos(runtime: RuntimeState) -> np.ndarray:
    qpos = runtime.transport.get_latest_qpos()
    if qpos is None:
        raise TeleopExecutionError("teleop requires current robot qpos feedback")
    value = np.asarray(qpos, dtype=np.float32).reshape(-1)
    expected = runtime.robot.total_action_dim
    if value.shape != (expected,) or not np.all(np.isfinite(value)):
        raise TeleopExecutionError(
            f"teleop qpos must be finite shape ({expected},), got {value.shape}"
        )
    return value


def _set_hil_relay_enabled(runtime: RuntimeState, enabled: bool) -> None:
    setter = getattr(runtime.transport, "set_hil_relay_enabled", None)
    if callable(setter):
        setter(enabled)


def forward_canonical_eef(
    config: ConfigDict,
    runtime: RuntimeState,
    qpos: np.ndarray,
) -> np.ndarray:
    from core.app.handlers.io import ensure_ik_solver

    solver = ensure_ik_solver(config, runtime)
    return np.asarray(solver.fk_chunk(np.asarray(qpos).reshape(1, -1))[0], dtype=np.float32)


def solve_canonical_eef(
    config: ConfigDict,
    runtime: RuntimeState,
    target_eef: np.ndarray,
    *,
    seed_qpos: np.ndarray,
) -> np.ndarray:
    from core.app.handlers.io import ensure_ik_solver

    solver = ensure_ik_solver(config, runtime)
    solved = solver.solve_chunk(np.asarray(target_eef).reshape(1, -1), seed_qpos=seed_qpos)
    return np.asarray(solved[0], dtype=np.float32)


def prewarm_teleop_ik(config: ConfigDict, runtime: RuntimeState) -> bool:
    """Compile the client-teleop FK/IK path without publishing a robot action."""
    try:
        _ensure_teleop_setup(config, runtime)
        state = _execution(runtime)
        if state.control_source != TELEOP_CONTROL_SOURCE_CLIENT:
            return False
        if state.ik_prewarmed and runtime.ik_solver is not None:
            return True

        started = time.monotonic()
        seed_qpos = np.asarray(runtime.robot.initial_qpos, dtype=np.float32).reshape(-1)
        if seed_qpos.shape != (runtime.robot.total_action_dim,) or not np.all(
            np.isfinite(seed_qpos)
        ):
            raise TeleopExecutionError("teleop IK prewarm requires finite robot initial qpos")
        expected_eef = 8 * len(runtime.robot.arm_groups)
        target_eef = forward_canonical_eef(config, runtime, seed_qpos).reshape(-1)[:expected_eef]
        solved_qpos = solve_canonical_eef(
            config,
            runtime,
            target_eef,
            seed_qpos=seed_qpos,
        )
        tracked_eef = forward_canonical_eef(config, runtime, solved_qpos).reshape(-1)[:expected_eef]
        if tracked_eef.shape != (expected_eef,) or not np.all(np.isfinite(tracked_eef)):
            raise TeleopExecutionError("teleop IK prewarm returned invalid FK")
        if state.clearance is not None:  # its batched FK compiles once too
            from core.app.handlers.io import ensure_ik_solver

            state.clearance.violations(
                ensure_ik_solver(config, runtime),
                seed_qpos,
                seed_qpos,
                _arm_joint_indices(runtime),
                previous=seed_qpos,
            )
    except Exception as error:
        logger.warning("Teleop IK prewarm deferred: %s", error)
        return False

    state.ik_prewarmed = True
    logger.info(
        "Teleop IK prewarm complete: arms=%d elapsed_ms=%.1f",
        len(runtime.robot.arm_groups),
        (time.monotonic() - started) * 1000.0,
    )
    return True


def activate_teleop(config: ConfigDict, runtime: RuntimeState, session: SessionState) -> bool:
    """Enter the selected collection control lifecycle without opening an episode."""
    if not runtime.collection_teleop_armed:
        session.last_error = "Collection teleop requires COLLECT activation"
        return False
    state = _execution(runtime)
    client = getattr(runtime, "teleop_client", None)
    if runtime.collection_teleop_active:
        session.mode = SessionMode.COLLECT
        if session.status is not SessionStatus.RUNNING:
            session.status = SessionStatus.READY
        return True
    if not runtime.transport.supports_collection():
        session.last_error = "Transport does not support collection frames"
        return False
    try:
        _ensure_teleop_setup(config, runtime)
    except Exception as error:
        session.last_error = f"Cannot configure teleop: {error}"
        logger.exception("Teleop setup failed during collection activation")
        return False
    state = _execution(runtime)
    client = getattr(runtime, "teleop_client", None)
    collection_start_attempted = False
    try:
        if state.control_source == TELEOP_CONTROL_SOURCE_CLIENT:
            if client is None:
                raise TeleopExecutionError("Configured teleop client is unavailable")
            client.start()
            # Collection ARM is an explicit operator gate. Do not make the gate
            # depend on the transient neutral snapshot; the per-arm grip latch
            # remains the source of which arm is allowed to follow.
            client.reset(require_neutral=False)
        runtime.transport.reset_hil_control()
        _set_hil_relay_enabled(
            runtime,
            state.control_source == TELEOP_CONTROL_SOURCE_TRANSPORT,
        )
        collection_start_attempted = True
        runtime.transport.start_collection()
    except Exception as error:
        cleanup_error = _cleanup_teleop(
            runtime,
            stop_transport=collection_start_attempted
            or state.active
            or runtime.collection_teleop_active,
            raise_error=False,
            close_client=False,
        )
        message = f"Cannot activate teleop: {error}"
        if cleanup_error is not None:
            message += f"; cleanup failed: {cleanup_error}"
        session.last_error = message
        logger.exception("Teleop activation failed")
        return False
    state.active = True
    state.condition = TeleopExecutionCondition.IDLE
    state.motion_started = False
    state.last_safe_qpos = None
    state.fault_latched = ""
    state.fault_stop_pending = False
    state.rebase_arms = ()
    state.last_fault = ""
    runtime.collection_teleop_active = True
    runtime.last_collection_timestamp = None
    session.mode = SessionMode.COLLECT
    if session.status is not SessionStatus.RUNNING:
        session.status = SessionStatus.READY
    session.last_error = ""
    logger.info("Collection teleop activated: source=%s", state.control_source)
    return True


def reset_teleop(runtime: RuntimeState, *, require_neutral: bool = False) -> None:
    """Drop application execution state and client anchors; safe to call repeatedly."""
    state = _execution(runtime)
    state.condition = TeleopExecutionCondition.IDLE
    state.motion_started = False
    state.last_safe_qpos = None
    state.fault_latched = ""
    state.fault_stop_pending = False
    state.rebase_arms = ()
    state.last_fault = ""
    client = getattr(runtime, "teleop_client", None)
    if client is not None:
        client.reset(require_neutral=require_neutral)


def _cleanup_teleop(
    runtime: RuntimeState,
    *,
    stop_transport: bool,
    raise_error: bool,
    close_client: bool = False,
) -> Exception | None:
    """Best-effort shutdown that makes publishing impossible before cleanup starts."""
    state = _execution(runtime)
    state.active = False
    runtime.collection_teleop_active = False
    runtime.last_collection_timestamp = None
    state.condition = TeleopExecutionCondition.IDLE
    state.motion_started = False
    state.last_safe_qpos = None
    state.fault_latched = ""
    state.fault_stop_pending = False
    state.rebase_arms = ()
    client = getattr(runtime, "teleop_client", None)
    errors: list[Exception] = []

    def attempt(label: str, callback) -> None:
        try:
            callback()
        except Exception as error:
            errors.append(error)
            logger.error("Teleop cleanup step failed (%s): %s", label, error, exc_info=True)

    attempt("collection capture stop", lambda: stop_collection_capture(runtime))
    if client is not None:
        attempt("client reset", client.reset)
    attempt("HIL relay disable", lambda: _set_hil_relay_enabled(runtime, False))
    if stop_transport:
        attempt("transport collection stop", runtime.transport.stop_collection)
    if client is not None and close_client:
        # Retain the client object after a successful close so the next activation can
        # call start() again. A failed close is also retained for explicit diagnostics.
        attempt("client close", client.close)

    if errors:
        first = errors[0]
        state.condition = TeleopExecutionCondition.REJECTED
        state.last_fault = f"teleop cleanup failed: {first}"
        if raise_error:
            raise first
        return first
    state.condition = TeleopExecutionCondition.IDLE
    state.last_fault = ""
    return None


def deactivate_teleop(
    config: ConfigDict,
    runtime: RuntimeState,
    session: SessionState,
) -> None:
    """Stop capture and leave collection control in a safe, reset state."""
    state = _execution(runtime)
    should_stop_transport = runtime.collection_teleop_active or state.active
    try:
        _cleanup_teleop(
            runtime,
            stop_transport=should_stop_transport,
            raise_error=True,
            close_client=False,
        )
    except Exception as error:
        session.last_error = f"Teleop cleanup failed: {error}"
        raise
    finally:
        if session.mode is SessionMode.COLLECT and session.status is not SessionStatus.RUNNING:
            session.status = SessionStatus.UNSET
        logger.info("Collection teleop deactivated")
        _ = config


def close_teleop(runtime: RuntimeState) -> None:
    """Best-effort final shutdown of every teleop-owned resource.

    This path is deliberately non-raising because it runs from the application's
    outer ``finally`` block. Every individual cleanup step is attempted before the
    error is recorded, so a failed client close cannot prevent relay/transport and
    later logger cleanup. A successfully closed client is discarded; a failed one is
    retained for diagnostics and a later explicit retry.
    """
    state = _execution(runtime)
    client = getattr(runtime, "teleop_client", None)
    should_stop_transport = bool(state.active or runtime.collection_teleop_active)
    cleanup_error = _cleanup_teleop(
        runtime,
        stop_transport=should_stop_transport,
        raise_error=False,
        close_client=False,
    )
    errors: list[Exception] = []
    if cleanup_error is not None:
        errors.append(cleanup_error)
    client_close_error: Exception | None = None
    if client is not None:
        try:
            client.close()
        except Exception as error:
            client_close_error = error
            errors.append(error)
            logger.error("Teleop client shutdown failed: %s", error, exc_info=True)
        else:
            runtime.teleop_client = None
    if errors:
        details = "; ".join(str(error) for error in errors)
        state.condition = TeleopExecutionCondition.REJECTED
        state.last_fault = f"Cannot close teleop: {details}"
        if client_close_error is not None:
            logger.error("Teleop client remains available for shutdown retry")
        return
    state.condition = TeleopExecutionCondition.IDLE
    state.last_fault = ""


def _quaternion_error(first: np.ndarray, second: np.ndarray) -> float:
    first_norm = float(np.linalg.norm(first))
    second_norm = float(np.linalg.norm(second))
    if first_norm <= 1e-8 or second_norm <= 1e-8:
        return float("inf")
    cosine = float(np.clip(abs(np.dot(first / first_norm, second / second_norm)), 0.0, 1.0))
    return float(2.0 * np.arccos(cosine))


def _limit_qpos(
    runtime: RuntimeState,
    state: TeleopExecutionState,
    action: np.ndarray,
    previous: np.ndarray,
) -> np.ndarray:
    value = np.asarray(action, dtype=np.float64).reshape(-1).copy()
    if value.shape != previous.shape or not np.all(np.isfinite(value)):
        raise TeleopExecutionError("teleop command has invalid qpos shape or values")
    tolerance = state.feedback_tolerance_rad
    previous = clip_within_tolerance(runtime.robot, previous, tolerance, what="last command")
    validate_joint_positions(runtime.robot, value)  # what the client / IK asked: strict
    grippers = set(runtime.robot.gripper_indices)
    for index in range(value.size):
        if index in grippers:
            value[index] = np.clip(value[index], state.gripper_min, state.gripper_max)
        else:
            delta = value[index] - previous[index]
            value[index] = previous[index] + np.clip(
                delta, -state.max_qpos_step, state.max_qpos_step
            )
    return value.astype(np.float32)


def _apply_grippers(
    runtime: RuntimeState,
    state: TeleopExecutionState,
    action: np.ndarray,
    target_eef: np.ndarray,
) -> np.ndarray:
    result = np.asarray(action, dtype=np.float32).copy()
    indices = runtime.robot.gripper_indices
    if len(indices) * 8 != target_eef.size:
        raise TeleopExecutionError("teleop gripper and EEF arm counts differ")
    for arm_index, qpos_index in enumerate(indices):
        result[qpos_index] = np.clip(
            target_eef[arm_index * 8 + 7], state.gripper_min, state.gripper_max
        )
    return result


_FOLLOW_CAPPED_RAD = 1e-4
# A stopped arm resumes by itself once it has rested this long within _HALT_SETTLE_RAD
# of its stop command (2026-11-06: an arm stopped near the other arm stayed stopped for
# 87 s because the operator did not do the two 1 s grip long-presses).
_HALT_RESUME_S = 0.5
_HALT_SETTLE_RAD = 0.02
_FOLLOW_LOG_INTERVAL_S = 1.0
# Encoder noise: a re-checked hold moving a target by less than this is not published.
_HOLD_DEADBAND_RAD = 0.005
# An arm decelerating at the lead may read a little past it without being blocked.
_HOLD_LEAD_SLACK_RAD = 0.02


def _lead_setting(value: object) -> float | tuple[float, ...]:
    """``max_command_lead_rad``: a number, or one number per arm joint."""
    if isinstance(value, (list, tuple)):
        leads = tuple(float(item) for item in value)
        if not leads:
            raise ValueError("max_command_lead_rad list must not be empty")
    else:
        leads = (float(value),)  # type: ignore[arg-type]
    if not all(np.isfinite(item) and item >= 0 for item in leads):
        raise ValueError("max_command_lead_rad must be finite and non-negative")
    if len(set(leads)) > 1 and 0.0 in leads:
        raise ValueError("max_command_lead_rad cannot leave single joints unbounded")
    return leads[0] if len(leads) == 1 else leads


def _lead_vector(runtime: RuntimeState, state: TeleopExecutionState) -> np.ndarray:
    """Per qpos entry: the command lead of that joint (grippers 0, never limited)."""
    size = sum(int(group.dof) for group in runtime.robot.actuator_groups)
    arms = _arm_joint_indices(runtime)
    lead = np.zeros(size, dtype=np.float64)
    setting = state.max_command_lead_rad
    for joints in arms:
        joints = np.asarray(joints, dtype=np.int64)
        if isinstance(setting, tuple):
            if len(setting) != len(joints):
                raise TeleopExecutionError(
                    f"max_command_lead_rad has {len(setting)} values for {len(joints)} arm joints"
                )
            lead[joints] = setting
        else:
            lead[joints] = float(setting)
    return lead


def _freeze_inactive_arm_joints(
    runtime: RuntimeState,
    action: np.ndarray,
    previous: np.ndarray,
    active_arms: tuple[bool, ...],
) -> np.ndarray:
    """Restore inactive arm joints while preserving their independent gripper target."""
    result = np.asarray(action, dtype=np.float32).copy()
    reference = np.asarray(previous, dtype=np.float32).reshape(-1)
    arm_index = 0
    offset = 0
    for group in runtime.robot.actuator_groups:
        end = offset + group.dof
        if group.gripper_index is not None:
            if not active_arms[arm_index]:
                gripper_index = offset + group.gripper_index
                gripper_target = result[gripper_index]
                result[offset:end] = reference[offset:end]
                result[gripper_index] = gripper_target
            arm_index += 1
        offset = end
    return result


def _arm_names(runtime: RuntimeState) -> tuple[str, ...]:
    return tuple(group.name for group in runtime.robot.arm_groups)


def _error_types(error: BaseException) -> str:
    """Name the exception and its causes, e.g. TeleopExecutionError<-ValueError.

    Follows ``__cause__``, or the implicit ``__context__`` unless suppressed."""
    names: list[str] = []
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen and len(names) < 4:
        seen.add(id(current))
        names.append(type(current).__name__)
        if current.__cause__ is not None:
            current = current.__cause__
        else:
            current = None if current.__suppress_context__ else current.__context__
    return "<-".join(names)


def _describe_error(error: BaseException) -> str:
    """Text for a fault; never raises (a broken __str__ must not stop the loop)."""
    for describe in (str, repr):
        try:
            text = describe(error)
        except Exception:
            continue
        if text:
            return text
    return f"<unprintable {type(error).__name__}>"


def _flush_fault_window(state: TeleopExecutionState, now: float) -> None:
    """Start a new log window once the interval has passed, first logging one summary
    of the faults aggregated over budget in the old window. Called every active tick."""
    if now - state.fault_window_start < _FAULT_LOG_INTERVAL_S:
        return
    pending, dropped = state.faults_pending, state.faults_pending_dropped
    # Advance the window first: a failing logger must not stall the control loop.
    state.faults_pending = {}
    state.faults_pending_dropped = 0
    state.fault_window_start = now
    state.fault_window_logged = 0
    if not pending and not dropped:
        return
    for kind in pending:
        _mark_fault_logged(state, kind, now)
    summary = "; ".join(f"{text} (x{count})" for text, count in pending.values())
    if dropped:
        summary += f"; {dropped} more of other kinds"
    try:
        logger.warning("Teleop faults over the log budget: %s", summary)
    except Exception:
        pass


def _mark_fault_logged(state: TeleopExecutionState, kind: str, now: float) -> None:
    logged = state.fault_logged_at
    if kind not in logged and len(logged) >= _FAULT_KINDS_MAX:
        # Evict expired kinds only, so a recent kind keeps its throttle; if all are
        # recent, the oldest goes.
        for stale in [k for k, t in logged.items() if now - t >= _FAULT_LOG_INTERVAL_S]:
            del logged[stale]
        if len(logged) >= _FAULT_KINDS_MAX:
            del logged[min(logged, key=logged.__getitem__)]
    logged[kind] = now


def _report_fault(
    state: TeleopExecutionState,
    message: str,
    now: float,
    *,
    label: str = "Teleop",
    error_type: str = "",
) -> None:
    """Record a teleop fault for the status API and log it, rate-limited per kind."""
    state.last_fault = message
    _flush_fault_window(state, now)
    if not message:
        return
    masked = _WHITESPACE.sub("", _FAULT_NUMBER.sub("#", message))
    kind = f"{label} [{error_type}]: {masked}"
    logged_at = state.fault_logged_at.get(kind)
    if logged_at is not None and now - logged_at < _FAULT_LOG_INTERVAL_S:
        return
    if state.fault_window_logged >= _FAULT_LOG_BUDGET:
        pending = state.faults_pending
        if kind in pending:
            pending[kind] = (f"{label}: {message}", pending[kind][1] + 1)
        elif len(pending) < _FAULT_KINDS_MAX:
            pending[kind] = (f"{label}: {message}", 1)
        else:
            state.faults_pending_dropped += 1
        return
    _mark_fault_logged(state, kind, now)
    state.fault_window_logged += 1
    try:
        logger.warning("%s: %s", label, message)
    except Exception:
        pass  # a broken log handler must never cost a published action


def _solve_eef_command(
    config: ConfigDict,
    runtime: RuntimeState,
    state: TeleopExecutionState,
    command: CanonicalEefCommand,
    current_qpos: np.ndarray,
    raw_qpos: np.ndarray | None = None,
    now: float | None = None,
) -> tuple[np.ndarray | None, str]:
    """Return (qpos to publish or None, why some active arm is held).

    Each arm is checked on its own: an arm whose IK solution is out of reach (joint
    overshoot past the tolerance, or a projected pose too far from the target) keeps
    its last command while the other arm still moves. Held arms are flagged in
    ``state.rebase_arms`` so the client re-anchors them on the next tick. The final
    vector, held arms included, then goes through ``_gate_command``.
    """
    raw_qpos = current_qpos if raw_qpos is None else raw_qpos
    target = np.asarray(command.value, dtype=np.float32).reshape(-1)
    names = _arm_names(runtime)
    expected = 8 * len(names)
    if target.shape != (expected,) or not np.all(np.isfinite(target)):
        raise TeleopExecutionError(
            f"teleop EEF command must be finite shape ({expected},), got {target.shape}"
        )
    if command.active_arms and len(command.active_arms) != len(names):
        raise TeleopExecutionError("teleop active-arm mask has invalid length")
    engaged = tuple(bool(on) for on in (command.active_arms or tuple(True for _ in names)))
    _sync_stop_state(state, len(names))
    for index, on in enumerate(engaged):
        if on and not state.arm_engaged[index]:
            state.halted[index] = False  # the operator engaged it again
            state.halted_at[index] = None
    state.arm_engaged = list(engaged)
    resumed = _resume_settled_arms(
        runtime, state, raw_qpos, time.monotonic() if now is None else float(now)
    )
    # Held arms get re-anchored, so a stopped arm does not jump when it resumes.
    active = tuple(on and not state.halted[i] for i, on in enumerate(engaged))
    previous = current_qpos if state.last_safe_qpos is None else state.last_safe_qpos
    if not any(active):
        idle = _apply_grippers(runtime, state, previous, target)
        action, _, notes, _ = _gate_command(
            config, runtime, state, idle, previous, raw_qpos, current_qpos, [False] * len(names)
        )
        state.rebase_arms = engaged if any(engaged) else ()
        return action, "; ".join([*resumed, *notes])
    try:
        solved = solve_canonical_eef(config, runtime, target, seed_qpos=current_qpos)
    except Exception as error:
        raise TeleopExecutionError(f"teleop IK failed: {error}") from error
    # roll_only: the last arm joint (J6, the tool axis) is the anchor value + the hand's
    # roll; J1-J5 from the IK place the position and the tool axis. The link6 origin is
    # on the J6 axis, so this changes neither (the orientation check below then compares
    # tool axes only).
    roll_free = [False] * len(names)
    anchor_qpos = raw_qpos if state.anchor_qpos is None else state.anchor_qpos
    for arm_index, joints in enumerate(_arm_joint_indices(runtime)):
        if arm_index < len(command.latched_arms) and command.latched_arms[arm_index]:
            state.tool_joint_anchor[arm_index] = float(anchor_qpos[joints[-1]])
        roll = command.tool_roll[arm_index] if arm_index < len(command.tool_roll) else None
        anchor = state.tool_joint_anchor[arm_index]
        if roll is not None and anchor is not None and active[arm_index]:
            solved = np.asarray(solved, dtype=np.float32).copy()
            solved[joints[-1]] = anchor + float(roll)
            roll_free[arm_index] = True
    # Arms not engaged keep their last command, so their IK roundoff can never veto
    # the moving arm. Each moving arm is then clipped into its command range
    # (soft-limit overshoot, 5 deg margin) or held if it overshoots past tolerance.
    solved = _freeze_inactive_arm_joints(runtime, solved, previous, active)
    moving = list(active)
    holds: list[str] = []
    stages: dict[str, np.ndarray] = {"ik": np.asarray(solved, dtype=np.float64).copy()}  # raw IK + J6 roll
    for arm_index, name in enumerate(names):
        if not moving[arm_index]:
            continue
        try:
            solved = project_teleop_command(
                runtime.robot,
                solved,
                solver_tolerance=state.ik_limit_tolerance_rad,
                margin=state.command_limit_margin_rad,
                groups=(name,),
                reference=previous,
                measured=raw_qpos,
            ).astype(np.float32)
        except ValueError as error:
            moving[arm_index] = False
            holds.append(f"{name} held: {error}")
    solved = _freeze_inactive_arm_joints(runtime, solved, previous, tuple(moving))
    stages["proj"] = np.asarray(solved, dtype=np.float64).copy()  # inside the command range
    if any(moving):
        try:
            tracked = forward_canonical_eef(config, runtime, solved).reshape(-1)[:expected]
        except Exception as error:
            raise TeleopExecutionError(f"teleop FK validation failed: {error}") from error
        if tracked.shape != target.shape or not np.all(np.isfinite(tracked)):
            raise TeleopExecutionError("teleop FK validation returned invalid EEF")
        for arm_index, name in enumerate(names):
            if not moving[arm_index]:
                continue
            offset = arm_index * 8
            position_error = float(
                np.linalg.norm(target[offset : offset + 3] - tracked[offset : offset + 3])
            )
            orientation_error = (
                _tool_axis_error(target[offset + 3 : offset + 7], tracked[offset + 3 : offset + 7])
                if roll_free[arm_index]
                else _quaternion_error(
                    target[offset + 3 : offset + 7], tracked[offset + 3 : offset + 7]
                )
            )
            if position_error > state.max_position_error_m:
                moving[arm_index] = False
                holds.append(f"{name} held: IK position error {position_error:.4f} m")
            elif orientation_error > state.max_orientation_error_rad:
                moving[arm_index] = False
                holds.append(f"{name} held: IK orientation error {orientation_error:.4f} rad")
    if any(moving):
        solved = _freeze_inactive_arm_joints(runtime, solved, previous, tuple(moving))
        solved = _smooth_command(runtime, state, solved, previous, moving, command, now)
        candidate = _limit_qpos(runtime, state, solved, previous)
        state.follow_tick_step_capped = _joints_differ(runtime, solved, candidate)
    else:
        candidate = np.asarray(previous, dtype=np.float32).copy()
    action, moving, notes, must_publish = _gate_command(
        config, runtime, state, candidate, previous, raw_qpos, current_qpos, moving
    )
    holds.extend(notes)
    holds[:0] = resumed
    held = tuple(on and not m for on, m in zip(engaged, moving, strict=True))
    state.rebase_arms = held if any(held) else ()
    note = "; ".join(holds)
    stages["cand"] = np.asarray(candidate, dtype=np.float64).copy()
    _log_arm_stages(runtime, state, now, active, moving, action, raw_qpos, stages, note)
    if not any(moving) and not must_publish and not _hold_changed(runtime, action, previous):
        return None, note  # nothing to change: the arms keep their last command
    return action, note


def _smooth_command(
    runtime: RuntimeState,
    state: TeleopExecutionState,
    solved: np.ndarray,
    previous: np.ndarray,
    moving: list[bool],
    command: CanonicalEefCommand,
    now: float | None,
) -> np.ndarray:
    """Opt-in joint smoothing (robots/smoothing.py) of the arms that move this tick. An arm that
    was just engaged, or was held, restarts from its last command so nothing lags a stale value."""
    smoother = state.smoother
    if smoother is None:
        return solved
    stamp = time.monotonic() if now is None else float(now)
    out = np.asarray(solved, dtype=np.float32).copy()
    for arm_index, joints in enumerate(_arm_joint_indices(runtime)):
        engaged_now = arm_index < len(command.latched_arms) and command.latched_arms[arm_index]
        if not moving[arm_index] or engaged_now:
            smoother.prime(arm_index, np.asarray(previous, dtype=np.float64)[joints], stamp)
            if not moving[arm_index]:
                continue
        out[joints] = smoother.apply(arm_index, np.asarray(solved, dtype=np.float64)[joints], stamp).astype(np.float32)
    return out


def _log_arm_stages(
    runtime: RuntimeState,
    state: TeleopExecutionState,
    now: float | None,
    active: tuple[bool, ...],
    moving: list[bool],
    action: np.ndarray,
    raw_qpos: np.ndarray,
    stages: dict[str, np.ndarray],
    note: str,
) -> None:
    """VR_POSE_LOG_DIR diagnosis: one row per engaged arm (never raises into the teleop loop)."""
    if log_dir() is None:
        return
    try:
        stamp = time.monotonic() if now is None else float(now)
        names = _arm_names(runtime)
        for arm_index, joints in enumerate(_arm_joint_indices(runtime)):
            if not active[arm_index]:
                continue
            if arm_index not in state.arm_logs:
                state.arm_logs[arm_index] = ArmLog.from_env(names[arm_index])
            log = state.arm_logs[arm_index]
            if log is None:
                continue
            arm_stages = {key: np.asarray(value)[joints] for key, value in stages.items()}
            arm_stages["act"] = np.asarray(action, dtype=np.float64)[joints]
            arm_stages["meas"] = np.asarray(raw_qpos, dtype=np.float64)[joints]
            grip = float(np.asarray(action, dtype=np.float64)[joints[-1] + 1])
            log.write(stamp, True, bool(moving[arm_index]), bool(state.follow_tick_step_capped), grip, note, arm_stages)
    except Exception as error:  # noqa: BLE001 - diagnosis must never cost a published action
        state.arm_logs = {index: None for index in range(8)}
        logger.warning("VR arm log stopped: %s", error)


def _joints_differ(runtime: RuntimeState, first: np.ndarray, second: np.ndarray) -> bool:
    """Whether any arm joint (not gripper) differs by more than roundoff."""
    gaps = np.abs(np.asarray(first, dtype=np.float64) - np.asarray(second, dtype=np.float64))
    gaps[list(runtime.robot.gripper_indices)] = 0.0
    return bool(np.any(gaps > _FOLLOW_CAPPED_RAD))


def _hold_changed(runtime: RuntimeState, action: np.ndarray, previous: np.ndarray) -> bool:
    """Whether a re-checked hold moves a joint target by more than feedback noise, so
    that arms at rest are not sent a stream of noise-sized corrections."""
    gaps = np.abs(np.asarray(action, dtype=np.float64) - np.asarray(previous, dtype=np.float64))
    gaps[list(runtime.robot.gripper_indices)] = 0.0
    return bool(np.any(gaps > _HOLD_DEADBAND_RAD))


def _recheck_hold(
    config: ConfigDict,
    runtime: RuntimeState,
    state: TeleopExecutionState,
    raw_qpos: np.ndarray,
    bounded_qpos: np.ndarray,
    now: float,
    still_active: Callable[[], bool] | None,
) -> PublishedTeleopAction | None:
    """A tick without a new command (idle, rejected or lost input): the SDK keeps driving
    the arms to the last command, so re-check it against the new feedback (see
    ``_gate_command``) and publish a correction if needed."""
    previous = state.last_safe_qpos
    if previous is None or state.halted_all or state.fault_latched:
        return None
    # A fresh reading for a stop: raw_qpos may predate the poll (Codex 17).
    faulted, stop = _stop_on_hardware_fault(runtime, state, now, still_active)
    if faulted:
        return stop
    action, _, notes, must_publish = _gate_command(
        config,
        runtime,
        state,
        previous,
        previous,
        raw_qpos,
        bounded_qpos,
        [False] * len(runtime.robot.arm_groups),
    )
    if notes:
        _report_fault(state, "; ".join(notes), now)
    if not must_publish and not _hold_changed(runtime, action, previous):
        return None
    if not state.active or (still_active is not None and not still_active()):
        return None
    faulted, stop = _stop_on_hardware_fault(runtime, state, now, still_active)
    if faulted:
        return stop
    action = _publishable(runtime, state, action, "held command")
    _publish_action(runtime, state, action)
    return PublishedTeleopAction(qpos=action)


def _hardware_fault(runtime: RuntimeState) -> str:
    """Why an enabled arm cannot follow commands, as the hardware node reports it."""
    query = getattr(runtime.transport, "hardware_fault", None)
    value = query() if callable(query) else ""
    return value if isinstance(value, str) else ""  # transports report text (mocks do not)


def _stop_on_hardware_fault(
    runtime: RuntimeState,
    state: TeleopExecutionState,
    now: float,
    still_active: Callable[[], bool] | None,
) -> tuple[bool, PublishedTeleopAction | None]:
    """An arm the node reports as not following (2026-11-05: the SDK's stall protection
    locked the right arm in damping and EVA kept commanding it for 80 s) gets nothing
    from teleop, and the other arms must not be steered around it: stop every arm where
    it is, once, then publish nothing until ARM goes off and on. Returns (inhibited, the
    published stop). Checked before feedback validation, which a sagging arm may fail,
    and again right before every publish (a fault may arrive during the poll or IK).

    Two states (Codex 17): ``fault_latched`` inhibits all teleop motion from the first
    report on, even if the report then clears; ``fault_stop_pending`` stays set until
    the stop was really published, so a stop that could not go out (no feedback, a
    publish error, teleop briefly inactive) is retried on the next call.

    The stop asks no arm to move: each arm's target is its joints read after the fault
    query (which drains newer observations). An arm read outside its
    limits by more than feedback noise (a faulted arm sagging) cannot get that, and a
    target at the limit would ask for motion: it keeps its last target, which already
    passed the gate, if the fault is still reported. With no last target, or once the
    report has cleared, nothing is published at all."""
    fault = _hardware_fault(runtime)
    if fault and not state.fault_latched:
        _sync_stop_state(state, len(runtime.robot.arm_groups))
        why = f"hardware reports {fault} (an SDK fault clears only when the hardware node restarts)"
        state.fault_latched = why
        state.fault_stop_pending = not state.halted_all  # an all-arm stop already went out
        _report_fault(state, f"all arms stopped, turn ARM off and on to resume: {why}", now)
    if not state.fault_latched:
        return False, None
    state.condition = TeleopExecutionCondition.REJECTED
    if not state.fault_stop_pending:
        return True, None
    if not state.active or (still_active is not None and not still_active()):
        return True, None
    try:
        qpos = _current_qpos(runtime)
    except Exception:
        return True, None  # no feedback to stop at now: retried on the next call
    why = state.fault_latched
    raw = np.asarray(qpos, dtype=np.float32)
    command = clip_to_limits(runtime.robot, raw).astype(np.float32)
    last = state.last_safe_qpos
    names = [group.name for group in runtime.robot.actuator_groups]
    for name, joints in zip(names, _arm_joint_indices(runtime), strict=True):
        if float(np.max(np.abs(command[joints] - raw[joints]))) > state.feedback_tolerance_rad + 1e-6:
            # Its last target is safe only for an arm reported faulted in this very
            # report (the SDK refuses it): a retry after the report cleared (Codex 18) or
            # another arm (Codex 19) could be driven back to an old pose. Then, as with
            # no last target, nothing is published.
            if last is None or not _reports_arm(fault, name):
                state.halted_all = why
                state.fault_stop_pending = False
                return True, None
            command[joints] = last[joints]
    grippers = list(runtime.robot.gripper_indices)
    command[grippers] = (raw if last is None else last)[grippers]
    validate_joint_positions(runtime.robot, command)
    state.gate_halts = [False] * len(runtime.robot.arm_groups)
    state.gate_halted_all = why
    _publish_action(runtime, state, command)
    state.fault_stop_pending = False
    return True, PublishedTeleopAction(qpos=command)


def _reports_arm(fault: str, name: str) -> bool:
    """Whether the node's report (``name=state; ...``, node.py ``arm_fault``) names it."""
    return any(entry.strip().startswith(f"{name}=") for entry in fault.split("; "))


def _anchor_qpos(
    runtime: RuntimeState, state: TeleopExecutionState, raw_qpos: np.ndarray
) -> np.ndarray:
    """The qpos matching ``_clearance_anchor_eef``: measured, except an arm held on the
    clearance and re-anchored, which is anchored at its kept command."""
    anchor = np.asarray(raw_qpos, dtype=np.float64).copy()
    if state.last_safe_qpos is None:
        return anchor
    last = np.asarray(state.last_safe_qpos, dtype=np.float64)
    for index, joints in enumerate(_arm_joint_indices(runtime)):
        walled = index < len(state.gate_clearance_held) and state.gate_clearance_held[index]
        rebase = index < len(state.rebase_arms) and state.rebase_arms[index]
        if walled and rebase:
            anchor[joints] = last[joints]
    return anchor


def _tool_axis_error(first: np.ndarray, second: np.ndarray, axis=(1.0, 0.0, 0.0)) -> float:
    """Angle (rad) between the tool axes of two wxyz orientations: the orientation error
    without the roll about that axis (roll_only: the roll is the last joint's own)."""
    from scipy.spatial.transform import Rotation

    def direction(wxyz: np.ndarray) -> np.ndarray:
        w, x, y, z = (float(v) for v in wxyz)
        return Rotation.from_quat([x, y, z, w]).apply(np.asarray(axis, dtype=np.float64))

    cosine = float(np.clip(np.dot(direction(first), direction(second)), -1.0, 1.0))
    return float(np.arccos(cosine))


def _clearance_anchor_eef(
    config: ConfigDict, runtime: RuntimeState, state: TeleopExecutionState, measured_eef: np.ndarray
) -> np.ndarray:
    """The EEF a client re-anchors at: measured, except the pose (not the gripper) of an
    arm held on the clearance, which is anchored at its kept command. From there the hand
    pulling back is judged against the command, so it passes at once; pushing on stays held.
    """
    walled = state.gate_clearance_held
    rebase = state.rebase_arms
    if state.last_safe_qpos is None or not any(
        w and r for w, r in zip(walled, rebase, strict=False)
    ):
        return measured_eef
    commanded = np.asarray(
        forward_canonical_eef(config, runtime, np.asarray(state.last_safe_qpos)), dtype=np.float32
    ).reshape(-1)
    anchor = measured_eef.copy()
    for index, (w, r) in enumerate(zip(walled, rebase, strict=False)):
        if w and r:
            anchor[index * 8 : index * 8 + 7] = commanded[index * 8 : index * 8 + 7]
    return anchor


def _resume_settled_arms(
    runtime: RuntimeState, state: TeleopExecutionState, raw_qpos: np.ndarray, now: float
) -> list[str]:
    """Clear the stop of every engaged arm that has rested on it for _HALT_RESUME_S.

    The stop command is where the arm was measured, so "rested" means every joint read
    within _HALT_SETTLE_RAD of it: the stop is done and the arm is not being pushed. The
    client re-anchors a stopped arm every tick (``rebase_arms``), so it resumes from where
    it is, with the hand's motion from then on, as after a new grip engagement. An arm
    that does not come to rest (blocked, sagging) stays stopped until the grip long-press.
    An all-arm stop (``halted_all``) or a hardware fault still needs ARM off and on.
    """
    if state.last_safe_qpos is None or state.halted_all or state.fault_latched:
        return []
    names = _arm_names(runtime)
    measured = np.asarray(raw_qpos, dtype=np.float64)
    last = np.asarray(state.last_safe_qpos, dtype=np.float64)
    notes = []
    for index, joints in enumerate(_arm_joint_indices(runtime)):
        if not (state.halted[index] and state.arm_engaged[index]):
            continue
        if float(np.max(np.abs(measured[joints] - last[joints]))) > _HALT_SETTLE_RAD:
            state.halted_at[index] = None  # still moving (or pushed): start over
            continue
        if state.halted_at[index] is None:
            state.halted_at[index] = now
            continue
        if now - float(state.halted_at[index]) >= _HALT_RESUME_S:
            state.halted[index] = False
            state.halted_at[index] = None
            notes.append(f"{names[index]} resumed: it came to rest on its stop")
    return notes


def _sync_stop_state(state: TeleopExecutionState, arm_count: int) -> None:
    """Stops last until the next activation or reset, which clear ``last_safe_qpos``."""
    if state.last_safe_qpos is None or len(state.halted) != arm_count:
        state.halted = [False] * arm_count
        state.halted_at = [None] * arm_count
        state.arm_engaged = [False] * arm_count
        state.halted_all = ""
        state.gate_halts = [False] * arm_count
        state.gate_halted_all = ""
    if len(state.halted_at) != len(state.halted):
        state.halted_at = [None] * len(state.halted)
    if len(state.tool_joint_anchor) != arm_count:
        state.tool_joint_anchor = [None] * arm_count


def _publishable(
    runtime: RuntimeState, state: TeleopExecutionState, action: np.ndarray, what: str
) -> np.ndarray:
    """The exact vector to publish: arm joints within feedback noise of a limit are put
    on it (see ``clip_within_tolerance``); anything further out raises."""
    value = clip_within_tolerance(runtime.robot, action, state.feedback_tolerance_rad, what=what)
    value = np.asarray(value, dtype=np.float32)
    validate_joint_positions(runtime.robot, value)
    return value


def _publish_action(runtime: RuntimeState, state: TeleopExecutionState, action: np.ndarray) -> None:
    """Publish one gated action. What the gate decided counts only once this succeeds."""
    try:
        runtime.transport.publish_action(action, target=OutputTarget.REAL.value)
    except Exception as error:
        raise TeleopExecutionError(f"teleop action publish failed: {error}") from error
    state.last_safe_qpos = action.copy()
    state.published_actions += 1
    state.halted = [a or b for a, b in zip(state.halted, state.gate_halts, strict=True)]
    state.halted_all = state.gate_halted_all or state.halted_all


def _gate_command(
    config: ConfigDict,
    runtime: RuntimeState,
    state: TeleopExecutionState,
    action: np.ndarray,
    previous: np.ndarray,
    raw_qpos: np.ndarray,
    bounded_qpos: np.ndarray,
    moving: Sequence[bool],
) -> tuple[np.ndarray, list[bool], list[str], bool]:
    """Final check of the exact vector to publish, every arm (held ones too).

    The invariant: every arm is asked along a path that passed the clearance check, or
    asked not to move. One exception, with nothing safer to do: a joint reading past its
    URDF limit stops at the limit, as a target past it is never published. That is at
    most ``feedback_tolerance_rad`` (more raises in ``bounded_feedback``), which must stay
    within feedback noise. Each arm ends on the first of these; grippers keep their target:

    1. New command (moving arms): clipped toward the measured arm, never deeper into the
       joint margin band than measured and never more than the lead from it, then
       checked as a new command along its whole path.
    2. Keep the last command: the SDK is already driving to it, so it gets the holding
       check. If the margin band moves it by more than feedback noise it is a new target
       and gets the new-command check. Never lead-clipped: an arm further than the lead
       from it (blocked, or moved by something else) goes to 3.
    3. Stop where the arm is measured: no motion is asked for. Following a sinking arm
       down would remove the force holding it up, so an arm gets one stop per engagement:
       it then keeps that target and takes no new command until the operator engages it
       again (a long press off and on).
    4. A stopped arm whose target is refused again has nothing left to try: every arm
       stops where it is, and nothing more is published until ARM goes off and on.

    So a target only ever changes by a checked command or by a stop, and the number of
    stops is bounded by what the operator does. Nothing here can walk a target down.

    Command-to-command jumps: every joint ends within ``max_qpos_step`` of its previous
    command, or between that command and the measured joint. So a target may jump by
    more than the step only toward where the arm really is.

    Returns (vector, moving, notes, whether it must be published however small).
    """
    names = _arm_names(runtime)
    arms = _arm_joint_indices(runtime)
    _sync_stop_state(state, len(arms))
    halted = state.halted
    moving = [bool(is_moving) and not halted[i] for i, is_moving in enumerate(moving)]
    notes = [
        f"{names[i]} is stopped: it resumes once it is still (or long-press its grip off and on)"
        for i in range(len(arms))
        if halted[i]
    ]
    lead = _lead_vector(runtime, state)
    margin = state.command_limit_margin_rad
    raw = np.asarray(raw_qpos, dtype=np.float64)
    last = np.asarray(previous, dtype=np.float32)
    command = limit_toward_measured(
        runtime.robot, action, raw, margin=margin, lead=lead, reference=last
    ).astype(np.float32)
    in_band = limit_toward_measured(runtime.robot, last, raw, margin=margin).astype(np.float32)
    stopped = np.asarray(bounded_qpos, dtype=np.float32)
    if np.any(lead > 0):
        ahead = np.abs(np.asarray(action, dtype=np.float64) - raw)
        ahead[list(runtime.robot.gripper_indices)] = 0.0
        state.follow_tick_lead_capped = bool(
            np.any((lead > 0) & (ahead > lead + _FOLLOW_CAPPED_RAD))
        )
    fixed: list[int] = []
    holding: list[int] = []
    halts = [False] * len(arms)
    walled = [False] * len(arms)
    halted_all = ""

    def stop(index: int, why: str) -> None:
        nonlocal halted_all
        if halted[index]:
            halted_all = halted_all or f"{names[index]} cannot keep its stop: {why}"
            return
        fixed.append(index)
        if index in holding:
            holding.remove(index)
        command[arms[index]] = stopped[arms[index]]
        halts[index] = True
        notes.append(f"{names[index]} stopped where it is: {why}")

    def keep(index: int) -> None:
        joints = arms[index]
        change = float(np.max(np.abs(in_band[joints] - last[joints])))
        unchanged = halted[index] or change <= _HOLD_DEADBAND_RAD
        command[joints] = last[joints] if unchanged else in_band[joints]
        gaps = np.abs(command[joints].astype(np.float64) - raw[joints])
        over = (lead[joints] > 0) & (gaps > lead[joints] + _HOLD_LEAD_SLACK_RAD)
        if np.any(over):
            stop(index, f"{float(np.max(gaps[over])):.3f} rad from its last command")
        elif unchanged:
            holding.append(index)

    try:
        for index in range(len(arms)):
            if not moving[index]:
                keep(index)
        if state.clearance is not None:
            from core.app.handlers.io import ensure_ik_solver

            solver = ensure_ik_solver(config, runtime)
            for _ in range(2 * len(arms) + 1):
                if halted_all:
                    break
                found = state.clearance.violations(
                    solver, command, raw, arms, fixed=fixed, holding=holding, previous=last
                )
                if not found:
                    break
                for index, message in found:
                    if moving[index]:
                        moving[index] = False
                        walled[index] = True
                        notes.append(f"{names[index]} held: {message}")
                        keep(index)
                    else:
                        stop(index, message)
            else:
                raise TeleopExecutionError("teleop clearance check did not settle")
    except TeleopExecutionError:
        raise
    except Exception as error:
        raise TeleopExecutionError(f"teleop clearance check failed: {error}") from error
    if halted_all:
        for joints in arms:
            command[joints] = stopped[joints]
        grippers = list(runtime.robot.gripper_indices)
        command[grippers] = last[grippers]
        moving = [False] * len(arms)
        notes = [f"all arms stopped, turn ARM off and on to resume: {halted_all}"]
    state.gate_halts = halts
    state.gate_halted_all = halted_all
    state.gate_clearance_held = [
        w and not h and not halted_all for w, h in zip(walled, halts, strict=True)
    ]
    return command, moving, notes, bool(halted_all) or any(halts)


def _note_follow(
    runtime: RuntimeState,
    state: TeleopExecutionState,
    action: np.ndarray,
    raw_qpos: np.ndarray,
    now: float,
    tick_ms: float,
) -> None:
    """Log once per second what limits the arm: how many ticks hit the joint step cap
    or the lead cap, the largest command-to-measured gap (the arm's own lag) and the
    slowest tick. Never raises: this is diagnostics on the control path."""
    try:
        state.follow_ticks += 1
        state.follow_step_capped += state.follow_tick_step_capped
        state.follow_lead_capped += state.follow_tick_lead_capped
        state.follow_max_tick_ms = max(state.follow_max_tick_ms, tick_ms)
        gaps = np.abs(np.asarray(action, dtype=np.float64) - raw_qpos)
        gaps[list(runtime.robot.gripper_indices)] = 0.0
        if float(gaps.max()) > state.follow_max_lead_rad:
            state.follow_max_lead_rad = float(gaps.max())
            state.follow_max_lead_joint = int(gaps.argmax())
        if now - state.follow_window_start < _FOLLOW_LOG_INTERVAL_S:
            return
        names = [
            f"{group.name}.{joint}"
            for group in runtime.robot.actuator_groups
            for joint in group.joint_names
        ]
        logger.info(
            "Teleop follow: ticks=%d step_capped=%d lead_capped=%d max_lead=%.3f rad (%s) "
            "max_tick=%.1f ms",
            state.follow_ticks,
            state.follow_step_capped,
            state.follow_lead_capped,
            state.follow_max_lead_rad,
            names[state.follow_max_lead_joint],
            state.follow_max_tick_ms,
        )
        state.follow_window_start = now
        state.follow_ticks = state.follow_step_capped = state.follow_lead_capped = 0
        state.follow_max_lead_rad = state.follow_max_tick_ms = 0.0
    except Exception:
        pass


def _arm_joint_indices(runtime: RuntimeState) -> list[np.ndarray]:
    """Per arm group, its joint indices in the full qpos (gripper excluded)."""
    out, offset = [], 0
    for group in runtime.robot.actuator_groups:
        indices = np.arange(offset, offset + group.dof)
        if group.gripper_index is not None:
            out.append(np.delete(indices, group.gripper_index))
        offset += group.dof
    return out


def _step_active_teleop(
    config: ConfigDict,
    runtime: RuntimeState,
    state: TeleopExecutionState,
    client: TeleopClient,
    current_time: float,
    *,
    still_active: Callable[[], bool] | None = None,
) -> PublishedTeleopAction | None:
    tick_started = time.monotonic()
    state.follow_tick_step_capped = state.follow_tick_lead_capped = False
    _sync_stop_state(state, len(runtime.robot.arm_groups))
    if state.halted_all or state.fault_latched:
        _, stop = _stop_on_hardware_fault(runtime, state, current_time, still_active)
        if stop is not None:  # a pending fault stop went out now
            return stop
        state.condition = TeleopExecutionCondition.REJECTED
        _report_fault(
            state,
            "all arms stopped, turn ARM off and on to resume: "
            f"{state.halted_all or state.fault_latched}",
            current_time,
        )
        return None
    # Fault first: its query drains newer observations, so a stop reads joints after it
    # (Codex 19: a reading taken before could send a healthy joint back).
    faulted, stop = _stop_on_hardware_fault(runtime, state, current_time, still_active)
    if faulted:
        return stop
    raw_qpos = _current_qpos(runtime)
    current_qpos = bounded_feedback(runtime.robot, raw_qpos, state.feedback_tolerance_rad)
    state.feedback_correction_rad = float(np.max(np.abs(current_qpos - raw_qpos)))
    if state.feedback_correction_rad > state.max_qpos_step + 1e-6:
        raise TeleopExecutionError("Feedback correction exceeds teleop per-tick motion budget")
    try:
        measured_eef = np.asarray(
            forward_canonical_eef(config, runtime, raw_qpos), dtype=np.float32
        ).reshape(-1)[: 8 * len(runtime.robot.arm_groups)]
        anchor_eef = _clearance_anchor_eef(config, runtime, state, measured_eef)
        state.anchor_qpos = _anchor_qpos(runtime, state, raw_qpos)
    except Exception as error:
        raise TeleopExecutionError(f"teleop FK failed: {error}") from error
    try:
        # Pending re-anchors stay pending until a poll returns a command: only then
        # has the client run every arm's retargeter (a rejected, idle or stale poll
        # may stop before the flagged arm).
        result = client.poll(
            TeleopContext(
                measured_qpos=raw_qpos.copy(),
                measured_eef=anchor_eef,
                now=current_time,
                rebase_arms=state.rebase_arms,
            )
        )
    except TeleopClientError as error:
        state.last_fault = str(error)
        state.condition = TeleopExecutionCondition.IDLE
        return _recheck_hold(
            config, runtime, state, raw_qpos, current_qpos, current_time, still_active
        )
    except Exception as error:
        raise TeleopExecutionError(f"teleop client failed: {error}") from error
    if result.kind is TeleopResultKind.REJECTED:
        state.condition = TeleopExecutionCondition.REJECTED
        _report_fault(state, result.message, current_time)
        return _recheck_hold(
            config, runtime, state, raw_qpos, current_qpos, current_time, still_active
        )
    if result.kind is TeleopResultKind.IDLE:
        state.condition = TeleopExecutionCondition.IDLE
        state.last_fault = ""
        return _recheck_hold(
            config, runtime, state, raw_qpos, current_qpos, current_time, still_active
        )
    if result.kind is not TeleopResultKind.COMMAND or result.command is None:
        raise TeleopExecutionError(f"unsupported teleop result kind: {result.kind!r}")
    state.rebase_arms = ()
    command = result.command
    hold_note = ""
    if isinstance(command, CanonicalEefCommand):
        action, hold_note = _solve_eef_command(
            config, runtime, state, command, current_qpos, raw_qpos, current_time
        )
        if action is None:
            state.condition = TeleopExecutionCondition.REJECTED
            _report_fault(state, hold_note, current_time)
            return None
    elif isinstance(command, QposCommand):
        previous = current_qpos if state.last_safe_qpos is None else state.last_safe_qpos
        limited = _limit_qpos(runtime, state, command.value, previous)
        state.follow_tick_step_capped = _joints_differ(runtime, command.value, limited)
        action, _, notes, _ = _gate_command(
            config,
            runtime,
            state,
            limited,
            previous,
            raw_qpos,
            current_qpos,
            [True] * len(runtime.robot.arm_groups),
        )
        hold_note = "; ".join(notes)
    else:
        raise TeleopExecutionError(f"unsupported teleop command: {type(command).__name__}")
    if not state.active or (still_active is not None and not still_active()):
        return None
    validator = getattr(client, "validate_result", None)
    if callable(validator):
        try:
            result_is_current = bool(validator(result))
        except Exception as error:
            raise TeleopExecutionError(f"teleop input validation failed: {error}") from error
        if not result_is_current:
            raise TeleopExecutionError("teleop input changed before publish")
    faulted, stop = _stop_on_hardware_fault(runtime, state, current_time, still_active)
    if faulted:
        return stop
    action = _publishable(runtime, state, action, "new command")
    _publish_action(runtime, state, action)
    state.condition = TeleopExecutionCondition.COMMANDING
    state.motion_started = True
    _report_fault(state, hold_note, current_time)
    _note_follow(
        runtime, state, action, raw_qpos, current_time, (time.monotonic() - tick_started) * 1e3
    )
    return PublishedTeleopAction(qpos=action)


def step_teleop(
    config: ConfigDict,
    runtime: RuntimeState,
    session: SessionState,
    *,
    now: float | None = None,
) -> PublishedTeleopAction | None:
    """Poll one client command and publish at most one robot action."""
    return _step_client_teleop(
        config,
        runtime,
        active=(
            runtime.collection_teleop_armed
            and runtime.collection_teleop_active
            and session.mode is SessionMode.COLLECT
        ),
        still_active=lambda: (
            runtime.collection_teleop_armed
            and runtime.collection_teleop_active
            and session.mode is SessionMode.COLLECT
        ),
        dropped_label="teleop",
        now=now,
    )


def activate_rollout_teleop(
    config: ConfigDict,
    runtime: RuntimeState,
    session: SessionState,
) -> bool:
    """Arm client teleop for rollout intervention without touching collection state."""
    try:
        state = _execution(runtime)
        client = getattr(runtime, "teleop_client", None)
        if state.control_source != TELEOP_CONTROL_SOURCE_CLIENT or client is None:
            _ensure_teleop_setup(config, runtime)
            state = _execution(runtime)
            client = getattr(runtime, "teleop_client", None)
        if state.control_source != TELEOP_CONTROL_SOURCE_CLIENT or client is None:
            raise TeleopExecutionError("Configured teleop client is unavailable")
        client.start()
        status = client.status()
        if not status.connected:
            raise TeleopExecutionError(status.source_error or "Teleop client is not connected")
        client.reset(require_neutral=False)
    except Exception as error:
        session.last_error = f"Cannot activate rollout teleop: {error}"
        logger.exception("Rollout teleop activation failed")
        return False
    state.active = True
    state.condition = TeleopExecutionCondition.IDLE
    state.motion_started = False
    state.last_safe_qpos = None
    state.fault_latched = ""
    state.fault_stop_pending = False
    state.rebase_arms = ()
    state.last_fault = ""
    session.last_error = ""
    return True


def deactivate_rollout_teleop(runtime: RuntimeState) -> None:
    """Drop rollout-intervention teleop state while keeping the client alive."""
    client = getattr(runtime, "teleop_client", None)
    if client is not None:
        client.reset()
    state = _execution(runtime)
    state.active = False
    state.condition = TeleopExecutionCondition.IDLE
    state.motion_started = False
    state.last_safe_qpos = None
    state.fault_latched = ""
    state.fault_stop_pending = False
    state.rebase_arms = ()
    state.last_fault = ""


def step_rollout_teleop(
    config: ConfigDict,
    runtime: RuntimeState,
    session: SessionState,
    *,
    now: float | None = None,
) -> PublishedTeleopAction | None:
    """Poll one client command and publish at most one RL intervention action."""
    return _step_client_teleop(
        config,
        runtime,
        active=runtime.rollout_intervention_active and session.mode is SessionMode.REAL,
        still_active=lambda: (
            runtime.rollout_intervention_active and session.mode is SessionMode.REAL
        ),
        dropped_label="rollout teleop",
        now=now,
    )


def _step_client_teleop(
    config: ConfigDict,
    runtime: RuntimeState,
    *,
    active: bool,
    still_active: Callable[[], bool],
    dropped_label: str,
    now: float | None,
) -> PublishedTeleopAction | None:
    state = _execution(runtime)
    client = getattr(runtime, "teleop_client", None)
    if (
        state.control_source != TELEOP_CONTROL_SOURCE_CLIENT
        or client is None
        or not state.active
        or not active
    ):
        return None
    current_time = time.monotonic() if now is None else float(now)
    try:
        _flush_fault_window(state, current_time)
        return _step_active_teleop(
            config,
            runtime,
            state,
            client,
            current_time,
            still_active=still_active,
        )
    except Exception as error:
        state.condition = TeleopExecutionCondition.REJECTED
        try:
            _report_fault(
                state,
                _describe_error(error),
                current_time,
                label=f"Dropped {dropped_label} tick",
                error_type=_error_types(error),
            )
        except Exception:
            # Diagnostics must never stop the control loop (e.g. a raising log handler).
            state.last_fault = f"Dropped {dropped_label} tick (fault report failed)"
        # The dropped tick published nothing, so the last command still stands.
        try:
            faulted, stop = _stop_on_hardware_fault(runtime, state, current_time, still_active)
            if faulted:
                return stop
            raw_qpos = _current_qpos(runtime)
            bounded_qpos = bounded_feedback(runtime.robot, raw_qpos, state.feedback_tolerance_rad)
            return _recheck_hold(
                config, runtime, state, raw_qpos, bounded_qpos, current_time, still_active
            )
        except Exception:
            return None


def drain_teleop_events(runtime: RuntimeState) -> tuple[TeleopOperatorEvent, ...]:
    client = getattr(runtime, "teleop_client", None)
    return () if client is None else client.drain_events()


def acknowledge_teleop_event(
    runtime: RuntimeState,
    event: TeleopOperatorEvent,
    *,
    accepted: bool,
    message: str,
) -> None:
    client = getattr(runtime, "teleop_client", None)
    if client is not None:
        client.acknowledge_event(event, accepted=accepted, message=message)


def teleop_status(runtime: RuntimeState) -> dict[str, object] | None:
    """Return the lightweight input-source status exposed by the Console API."""
    state = _execution(runtime)
    if state.control_source != TELEOP_CONTROL_SOURCE_CLIENT:
        return None
    client = getattr(runtime, "teleop_client", None)
    source = None if client is None else client.status()
    return {
        "control_source": state.control_source,
        "client_type": state.client_type,
        "active": state.active,
        "condition": state.condition.value,
        "connected": False if source is None else source.connected,
        "input_age_ms": None if source is None else source.input_age_ms,
        "engaged_groups": [] if source is None else list(source.engaged_groups),
        "held_groups": [] if source is None else list(source.held_groups),
        "authorized_groups": [] if source is None else list(source.authorized_groups),
        "pressed_controls": [] if source is None else list(source.pressed_controls),
        "hold_progress": {} if source is None else dict(source.hold_progress),
        "neutral": False if source is None else source.neutral,
        "motion_started": state.motion_started,
        "published_actions": state.published_actions,
        "feedback_correction_rad": state.feedback_correction_rad,
        "last_fault": state.last_fault,
        "source_error": "" if source is None else source.source_error,
    }


__all__ = [
    "TELEOP_CONTROL_SOURCE_CLIENT",
    "TELEOP_CONTROL_SOURCE_TRANSPORT",
    "TeleopExecutionError",
    "TeleopExecutionCondition",
    "TeleopExecutionState",
    "PublishedTeleopAction",
    "acknowledge_teleop_event",
    "activate_teleop",
    "activate_rollout_teleop",
    "close_teleop",
    "deactivate_rollout_teleop",
    "deactivate_teleop",
    "drain_teleop_events",
    "prewarm_teleop_ik",
    "reset_teleop",
    "setup_teleop",
    "start_teleop_input",
    "step_rollout_teleop",
    "step_teleop",
    "teleop_control_source",
    "teleop_status",
]
