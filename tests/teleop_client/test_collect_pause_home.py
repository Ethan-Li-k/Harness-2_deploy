"""PICO flow (2026-11-07, second version): B enables / disables control; X drives HOME
only while disabled and a running recording keeps it; recording is a separate line:
A starts, A again stops and saves, long A cancels, in every control state. An episode
can so cover HOME -> task -> HOME.

Goes through the real operator routing (handle_teleop_operator_event) with the real
command dispatcher (run.handle_command) and the real HOME trajectory (reset_with_setup).
"""

from __future__ import annotations

import numpy as np

from core.app import run as app_run
from core.app.operator_control import handle_teleop_operator_event
from core.app.state import SessionMode, SessionStatus
from core.config import ConfigDict
from teleop_client.base import TeleopOperatorEvent
from tests.teleop_client.test_handler import _Client, _config, _runtime, _session


class _Rate:
    def sleep(self) -> None:
        pass


class _Logger:
    is_collection_enabled = True

    def __init__(self) -> None:
        self.has_active_episode = False
        self.actions: list[np.ndarray] = []
        self.saved = 0
        self.cancelled = 0

    def is_queue_full(self) -> bool:
        return False

    def start_episode(self, *, task, collection_min_capture_time=None, collection_dataset=None) -> None:
        self.has_active_episode = True

    def ingest_collection_action(self, timestamp, qpos) -> None:
        assert self.has_active_episode
        self.actions.append(np.asarray(qpos, dtype=np.float32).copy())

    def ingest_collection_client_snapshot(self, snapshot) -> None:
        pass

    def end_episode(self) -> bool:
        self.has_active_episode = False
        self.saved += 1
        return True

    def cancel_episode(self, _reason) -> None:
        self.has_active_episode = False
        self.cancelled += 1


HOME = np.zeros(4, dtype=np.float32)
AWAY = np.asarray([0.6, 0.7, -0.5, 0.3], dtype=np.float32)  # joints, gripper at 1 / 3


def _setup(*, armed: bool = True):
    client = _Client([])
    runtime = _runtime(client)
    transport = runtime.transport
    transport.create_rate = lambda _hz: _Rate()
    transport.is_shutdown = lambda: False
    transport.has_sim_publishers = lambda: False
    transport.clear_collection_backlog = lambda: 0.0
    transport.acquire_collection_raw = lambda: None
    transport.collection_diagnostics = lambda: ""
    transport.qpos = AWAY.copy()
    runtime.episode_logger = _Logger()
    runtime.collection_teleop_armed = armed
    runtime.collection_teleop_active = armed
    runtime.teleop_execution.active = armed
    config = _config()
    config.inference_cfg = ConfigDict(publish_rate=30.0)
    session = _session()
    session.selected_collect_task = "Plug the charger into the power strip."
    session.status = SessionStatus.READY
    return config, runtime, session, client


_ids = iter(range(1, 10_000))


def _press(config, runtime, session, intent: str) -> tuple[bool, str]:
    event = TeleopOperatorEvent("pico", next(_ids), intent, 1e9)  # after any HOME
    acks: list[tuple[bool, str]] = []
    runtime.teleop_client.acknowledge_event = lambda _e, *, accepted, message: acks.append((accepted, message))
    handle_teleop_operator_event(event, config, runtime, session, dispatch=app_run.handle_command)
    assert len(acks) == 1
    return acks[0]


def test_b_enables_and_disables_x_homes_while_disabled_a_records_throughout() -> None:
    config, runtime, session, client = _setup()  # ARM on, control enabled
    logger_obj = runtime.episode_logger
    assert _press(config, runtime, session, "record_toggle")[0]
    assert logger_obj.has_active_episode and session.status is SessionStatus.RUNNING
    assert not runtime.collection_teleop_paused  # A does not change the control state

    # X while enabled: refused, nothing moves, the recording goes on.
    accepted, message = _press(config, runtime, session, "home")
    assert not accepted and "Press B" in message
    assert runtime.transport.published == [] and logger_obj.has_active_episode

    # B: disable; the recording and ARM stay on, anchors dropped (grip released first).
    accepted, message = _press(config, runtime, session, "arm_toggle")
    assert accepted and "disabled" in message and "recording continues" in message, message
    assert runtime.collection_teleop_paused and runtime.collection_teleop_armed
    assert logger_obj.has_active_episode and session.status is SessionStatus.RUNNING
    assert client.resets[-1] is True

    # X: HOME, recorded into the same episode.
    accepted, message = _press(config, runtime, session, "home")
    assert accepted, message
    published = [action for target, action in runtime.transport.published if target == "real"]
    assert len(published) > 5
    np.testing.assert_allclose(published[-1][[0, 2]], HOME[[0, 2]], atol=1e-4)  # joints home
    np.testing.assert_allclose(published[-1][[1, 3]], AWAY[[1, 3]])  # grippers untouched
    assert len(logger_obj.actions) == len(published)
    np.testing.assert_allclose(logger_obj.actions[-1], published[-1])
    assert logger_obj.has_active_episode and logger_obj.saved == 0
    assert session.mode is SessionMode.COLLECT and session.status is SessionStatus.RUNNING
    assert runtime.collection_teleop_paused and not runtime.collection_reset_active

    # A: stop and save; the control stays disabled.
    accepted, message = _press(config, runtime, session, "record_toggle")
    assert accepted and message == "Collection episode saved"
    assert logger_obj.saved == 1 and not logger_obj.has_active_episode
    assert runtime.collection_teleop_paused

    # Next episode: A records with control still disabled; B enables.
    assert _press(config, runtime, session, "record_toggle")[0]
    assert logger_obj.has_active_episode and runtime.collection_teleop_paused
    accepted, message = _press(config, runtime, session, "arm_toggle")
    assert accepted and "enabled" in message and not runtime.collection_teleop_paused
    assert logger_obj.has_active_episode


def test_long_a_cancels_in_any_control_state() -> None:
    config, runtime, session, _client = _setup()
    logger_obj = runtime.episode_logger
    assert _press(config, runtime, session, "record_toggle")[0]
    assert _press(config, runtime, session, "record_cancel") == (True, "Collection recording cancelled")
    assert _press(config, runtime, session, "arm_toggle")[0]  # disabled
    assert _press(config, runtime, session, "record_toggle")[0]
    assert _press(config, runtime, session, "record_cancel") == (True, "Collection recording cancelled")
    assert logger_obj.cancelled == 2 and logger_obj.saved == 0
    assert runtime.collection_teleop_paused  # cancelling does not touch the control
    assert _press(config, runtime, session, "record_cancel") == (False, "No recording to cancel")


def test_x_homes_while_disabled_without_a_recording() -> None:
    config, runtime, session, _client = _setup()
    assert _press(config, runtime, session, "arm_toggle")[0]  # disabled, ARM stays on
    assert runtime.collection_teleop_armed and runtime.collection_teleop_paused
    accepted, message = _press(config, runtime, session, "home")
    assert accepted and message == "HOME done", message
    assert runtime.transport.published and runtime.episode_logger.actions == []
    assert runtime.collection_teleop_paused  # still disabled after HOME


def test_b_from_arm_off_enables_control() -> None:
    config, runtime, session, _client = _setup(armed=False)
    # The shared collect_arm command (prewarm + activation) is covered elsewhere.
    calls: list[str] = []

    def dispatch(command, _config, rt, _session):
        calls.append(command)
        rt.collection_teleop_armed = rt.collection_teleop_active = True

    event = TeleopOperatorEvent("pico", next(_ids), "arm_toggle", 1e9)
    runtime.teleop_client.acknowledge_event = lambda *_a, **_k: None
    handle_teleop_operator_event(event, config, runtime, session, dispatch=dispatch)
    assert calls == ["web:collect_arm:on"] and not runtime.collection_teleop_paused


def test_a_with_arm_off_records_with_control_disabled(monkeypatch) -> None:
    monkeypatch.setattr(app_run, "prewarm_teleop_ik", lambda *_args: True)
    config, runtime, session, client = _setup(armed=False)
    accepted, message = _press(config, runtime, session, "record_toggle")
    assert accepted and message == "Collection recording started", message
    assert runtime.collection_teleop_armed and runtime.collection_teleop_active
    assert runtime.collection_teleop_paused  # recording does not enable control
    assert runtime.episode_logger.has_active_episode


def test_arm_off_from_the_console_clears_the_pause() -> None:
    config, runtime, session, _client = _setup()
    assert _press(config, runtime, session, "record_toggle")[0]
    assert _press(config, runtime, session, "arm_toggle")[0]
    app_run.handle_command("web:collect_arm:off", config, runtime, session)
    assert runtime.episode_logger.saved == 1  # the console ARM OFF still saves
    assert not runtime.collection_teleop_paused and not runtime.collection_teleop_armed
