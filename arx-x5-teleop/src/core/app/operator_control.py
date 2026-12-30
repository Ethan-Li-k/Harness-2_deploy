"""Device-independent operator action routing shared by all producers."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from core.app.state import RuntimeState, SessionMode, SessionState, SessionStatus
from core.config import ConfigDict
from teleop_client.base import TeleopOperatorEvent

logger = logging.getLogger(__name__)


def _collection_recording(runtime: RuntimeState, session: SessionState) -> bool:
    logger_obj = runtime.episode_logger
    return (
        session.mode is SessionMode.COLLECT
        and session.status is SessionStatus.RUNNING
        and logger_obj is not None
        and logger_obj.has_active_episode
    )


def _collection_ready(runtime: RuntimeState, session: SessionState, execution: Any) -> bool:
    return bool(
        getattr(execution, "active", False)
        and runtime.collection_teleop_armed
        and runtime.collection_teleop_active
        and session.mode is SessionMode.COLLECT
    )


def resolve_operator_action(
    runtime: RuntimeState,
    session: SessionState,
    action: str,
    *,
    source: str = "ui",
) -> str | None:
    """Resolve one device-independent operator action into an internal command.

    Args:
        runtime: Current runtime state.
        session: Current session state.
        action: Semantic operator action emitted by UI or a hardware adapter.
        source: Human-readable producer used only for logs.

    Returns:
        A concrete ``web:*`` command, or None when the action is invalid for the
        current state.
    """
    normalized = action.strip().lower()
    command = {
        "gripper_left_open": "web:gripper:l:open:0",
        "gripper_left_close": "web:gripper:l:close:0",
        "gripper_right_open": "web:gripper:r:open:0",
        "gripper_right_close": "web:gripper:r:close:0",
    }.get(normalized)
    if command is not None:
        session.last_error = ""
        return command

    if normalized not in {
        "start",
        "accept",
        "cancel",
        "rollout_toggle",
        "rollout_reset",
        "intervention_toggle",
        "intervention_accept",
    }:
        session.last_error = f"Unsupported operator action: {normalized!r}"
        return None

    if normalized == "rollout_toggle":
        if runtime.rollout_intervention_active:
            command = None
        elif (
            runtime.rollout_episode_logger is not None
            and runtime.rollout_episode_logger.has_active_episode
        ) or (
            session.status is SessionStatus.RUNNING
            and session.mode in (SessionMode.REAL, SessionMode.SIM)
        ):
            command = "web:rollout_save"
        elif (
            session.status is SessionStatus.READY
            and session.mode in (SessionMode.REAL, SessionMode.SIM)
            and session.is_setup_done
        ):
            command = "web:run"
        else:
            command = None
    elif normalized == "rollout_reset":
        command = (
            "web:console_reset" if session.mode in (SessionMode.REAL, SessionMode.SIM) else None
        )
    elif normalized == "intervention_toggle":
        if runtime.rollout_intervention_active:
            command = "web:rollout_intervention_abandon"
        elif session.status is SessionStatus.RUNNING and session.mode in (
            SessionMode.REAL,
            SessionMode.SIM,
        ):
            command = "web:halt"
        else:
            command = None
    elif normalized == "intervention_accept":
        command = "web:run" if runtime.rollout_intervention_active else None
    elif normalized == "start":
        if session.mode is SessionMode.COLLECT and session.status is not SessionStatus.RUNNING:
            command = "web:collect_start"
        elif session.status is SessionStatus.RUNNING and session.mode in (
            SessionMode.REAL,
            SessionMode.SIM,
        ):
            command = "web:halt"
        elif runtime.rollout_intervention_active:
            command = "web:run"
        else:
            command = None
    elif normalized == "accept":
        if _collection_recording(runtime, session):
            command = "web:collect_stop"
        elif runtime.rollout_intervention_active:
            command = "web:run"
        elif runtime.rollout_save_ready:
            command = "web:rollout_save"
        else:
            command = None
    else:
        if _collection_recording(runtime, session):
            command = "web:collect_cancel"
        elif runtime.rollout_intervention_active:
            command = "web:rollout_intervention_abandon"
        else:
            command = None

    if command is None:
        session.last_error = (
            f"Operator action {normalized!r} is not valid in "
            f"mode={session.mode.value} status={session.status.value}"
        )
        logger.info(
            "[OPERATOR] source=%s action=%s ignored mode=%s status=%s",
            source,
            normalized,
            session.mode.value,
            session.status.value,
        )
        return None

    session.last_error = ""
    logger.info(
        "[OPERATOR] source=%s action=%s resolved=%s",
        source,
        normalized,
        command,
    )
    return command


def maybe_start_operator_action_listener(
    config: ConfigDict,
    runtime: RuntimeState,
) -> None:
    """Subscribe to semantic operator actions and enqueue internal web commands."""
    operator_cfg = config.get("operator_control") or {}
    if not operator_cfg.get("enabled", False):
        return
    if config.transport.type != "ros2":
        logger.warning("operator_control requires ros2 transport, got %s", config.transport.type)
        return
    if runtime.command_queue is None:
        raise RuntimeError("operator_control requires runtime.command_queue")
    command_queue = runtime.command_queue

    from std_msgs.msg import String

    from transport.ros2 import get_ros2_runtime

    topic = str(operator_cfg.get("action_topic", "/eva/operator_action"))
    ros_runtime = get_ros2_runtime(config.transport.node_name)

    def on_action(msg: String) -> None:
        action = msg.data.strip().lower()
        if not action:
            logger.warning("[OPERATOR] ignored empty operator event")
            return
        command_queue.put(f"web:operator_action:{action}:external")

    ros_runtime.node.create_subscription(String, topic, on_action, 10)
    logger.info("[OPERATOR] listening for semantic actions on %s", topic)


def _dispatch_teleop_command(
    command: str,
    config: ConfigDict,
    runtime: RuntimeState,
    session: SessionState,
    dispatch: Callable[[str, ConfigDict, RuntimeState, SessionState], None],
    *,
    error_log: str,
) -> str | None:
    session.last_error = ""
    try:
        dispatch(command, config, runtime, session)
    except Exception as error:
        logger.exception(error_log)
        return f"Operator dispatch failed: {error}"
    return None


def _record_intent(
    event: TeleopOperatorEvent,
    config: ConfigDict,
    runtime: RuntimeState,
    session: SessionState,
    execution: Any,
    dispatch: Callable[[str, ConfigDict, RuntimeState, SessionState], None],
) -> tuple[bool, str]:
    """PICO A: short = start / stop and save, long = cancel (the episode is discarded).

    Recording is independent of enabling (B) and HOME (X): A works in every control
    state and never changes it. A with ARM OFF opens the collection stream (ARM on)
    with control disabled; B enables it."""
    recording = _collection_recording(runtime, session)
    if not recording:
        if event.intent == "record_cancel":
            return False, "No recording to cancel"
        if not _collection_ready(runtime, session, execution):
            message = _dispatch_teleop_command(
                "web:collect_arm:on",
                config,
                runtime,
                session,
                dispatch,
                error_log="Teleop ARM dispatch before recording failed",
            )
            if message is not None:
                return False, message
            if not _collection_ready(runtime, session, execution):
                return False, session.last_error or "Collection ARM did not turn on"
            # Recording does not enable control: the arms follow only after B.
            message = _dispatch_teleop_command(
                "web:collect_pause:on",
                config,
                runtime,
                session,
                dispatch,
                error_log="Teleop disable before recording failed",
            )
            if message is not None or not getattr(runtime, "collection_teleop_paused", False):
                return False, message or session.last_error or "Control could not be disabled"
    action = "cancel" if event.intent == "record_cancel" else ("accept" if recording else "start")
    command = resolve_operator_action(runtime, session, action, source="teleop_client")
    if command is None:
        return False, session.last_error or "Operator intent is invalid in the current state"
    message = _dispatch_teleop_command(
        command,
        config,
        runtime,
        session,
        dispatch,
        error_log=f"Teleop operator dispatch failed for {event.intent}",
    )
    if message is not None:
        return False, message
    accepted = (_collection_recording(runtime, session) == (action == "start")) and not bool(
        session.last_error
    )
    if not accepted:
        return False, session.last_error or "Collection recording state did not change"
    return True, {
        "start": "Collection recording started",
        "accept": "Collection episode saved",
        "cancel": "Collection recording cancelled",
    }[action]


def handle_teleop_operator_event(
    event: TeleopOperatorEvent,
    config: ConfigDict,
    runtime: RuntimeState,
    session: SessionState,
    *,
    dispatch: Callable[[str, ConfigDict, RuntimeState, SessionState], None],
) -> None:
    """Route validated VR intents through the same commands used by the Console."""
    from core.app.handlers.teleop import acknowledge_teleop_event

    client = getattr(runtime, "teleop_client", None)
    execution = getattr(runtime, "teleop_execution", None)
    accepted = False
    message = ""
    if client is None or execution is None:
        message = "Teleop client is unavailable"
    elif getattr(runtime, "collection_reset_active", False) or (
        getattr(runtime, "collection_reset_finished_at", 0.0) > 0
        and event.received_at <= runtime.collection_reset_finished_at
        # A short A pressed during HOME while a recording is running is a save: it
        # moves nothing, and dropping it left the operator pressing A to no effect.
        and not (
            event.intent == "record_toggle"
            and _collection_recording(runtime, session)
        )
    ):
        message = "Control received before HOME completed; repeat it after reset"
    elif runtime.rl_active and event.intent in {
        "arm_toggle",
        "home",
        "record_toggle",
        "record_cancel",
    }:
        message = "Collection VR controls are unavailable in the RL workspace"
    elif event.intent == "arm_toggle" and (
        bool(getattr(runtime, "collection_teleop_paused", False))
        or (runtime.collection_teleop_armed and runtime.collection_teleop_active)
    ):
        # B = enable / disable control (2026-11-07). Once ARM is on, B only pauses and
        # resumes following: the arms hold, the collection stream and any recording keep
        # running (recording is A's business alone), and X may HOME while disabled.
        pause = not bool(getattr(runtime, "collection_teleop_paused", False))
        message = _dispatch_teleop_command(
            f"web:collect_pause:{'on' if pause else 'off'}",
            config,
            runtime,
            session,
            dispatch,
            error_log="Teleop pause dispatch failed",
        )
        if message is None:
            accepted = bool(getattr(runtime, "collection_teleop_paused", False)) is pause
            recording = _collection_recording(runtime, session)
            if not accepted:
                message = session.last_error or "Teleop pause state did not change"
            elif pause:
                message = (
                    "Control disabled, recording continues: X = HOME, B = enable"
                    if recording
                    else "Control disabled: X = HOME, B = enable"
                )
            else:
                message = "Control enabled: release and grip again to follow"
    elif event.intent == "arm_toggle":
        enabled = not bool(runtime.collection_teleop_armed)
        message = _dispatch_teleop_command(
            f"web:collect_arm:{'on' if enabled else 'off'}",
            config,
            runtime,
            session,
            dispatch,
            error_log="Teleop ARM dispatch failed",
        )
        if message is None:
            accepted = bool(runtime.collection_teleop_armed) is enabled
            message = (
                f"Collection ARM {'enabled' if enabled else 'disabled'}"
                if accepted
                else (session.last_error or "Collection ARM state did not change")
            )
    elif event.intent == "home" and bool(getattr(runtime, "collection_teleop_paused", False)):
        recording = _collection_recording(runtime, session)
        message = _dispatch_teleop_command(
            "web:collect_home",
            config,
            runtime,
            session,
            dispatch,
            error_log="Teleop HOME dispatch failed",
        )
        if message is None:
            accepted = not bool(session.last_error)
            message = (
                ("HOME done, recording continues: A = save, hold A = cancel" if recording else "HOME done")
                if accepted
                else session.last_error
            )
    elif event.intent == "home":
        message = _dispatch_teleop_command(
            "web:collect_home",
            config,
            runtime,
            session,
            dispatch,
            error_log="Teleop HOME dispatch failed",
        )
        if message is None:
            accepted = (
                not bool(runtime.collection_teleop_armed)
                and not bool(runtime.collection_teleop_active)
                and not bool(getattr(execution, "active", False))
            )
            message = (
                "Collection HOME requested"
                if accepted
                else (session.last_error or "Collection HOME requires ARM OFF")
            )
    elif event.intent == "intervention_toggle":
        intervention_active = bool(runtime.rollout_intervention_active)
        if not bool(runtime.rl_active):
            message = "VR intervention requires the active RL workspace"
        elif session.mode is not SessionMode.REAL:
            message = "VR intervention requires RL REAL mode"
        elif not session.is_setup_done:
            message = "Complete RL setup before using the VR intervention control"
        elif not intervention_active and not bool(runtime.rollout_intervention_enabled):
            message = "Enable RL HIL before using the VR intervention control"
        elif not intervention_active:
            from core.app.handlers.recording import rollout_hil_status

            hil_status = rollout_hil_status(config, runtime)
            if not hil_status.supported or hil_status.error:
                message = hil_status.error or "Transport does not support RL HIL"
            elif session.status is not SessionStatus.RUNNING:
                message = "VR intervention requires a running RL policy"
            else:
                message = ""
        else:
            message = ""
        if not message:
            command = resolve_operator_action(
                runtime,
                session,
                event.intent,
                source="teleop_client",
            )
            if command is None:
                message = session.last_error or "RL intervention is invalid in the current state"
            else:
                message = _dispatch_teleop_command(
                    command,
                    config,
                    runtime,
                    session,
                    dispatch,
                    error_log="Teleop RL intervention dispatch failed",
                )
                if message is None:
                    now_active = bool(runtime.rollout_intervention_active)
                    accepted = now_active is not intervention_active and not bool(
                        session.last_error
                    )
                    message = (
                        "RL intervention abandoned"
                        if intervention_active and accepted
                        else (
                            "RL intervention started"
                            if accepted
                            else (session.last_error or "RL intervention state did not change")
                        )
                    )
    elif event.intent not in {"record_toggle", "record_cancel"}:
        message = f"Unsupported V1 teleop operator intent: {event.intent!r}"
    else:
        accepted, message = _record_intent(event, config, runtime, session, execution, dispatch)
    session.last_error = "" if accepted else message
    # VR buttons (A record, B enable / disable, X HOME) were not in eva.log, so a press that did not
    # start a recording could not be told from no press at all.
    (logger.info if accepted else logger.warning)(
        "[OPERATOR] source=vr intent=%s accepted=%s: %s", event.intent, accepted, message
    )
    acknowledge_teleop_event(runtime, event, accepted=accepted, message=message)
