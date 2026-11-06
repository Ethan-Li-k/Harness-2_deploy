from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest

from core.app import run as app_run
from core.app.handlers import control, recording, teleop
from core.app.handlers import io as handler_io
from core.app.state import RuntimeState, SessionMode, SessionState, SessionStatus
from core.config import ConfigDict
from robots.base import ActuatorGroup, CameraSpec, ObservationSchema, Robot
from teleop_client.base import (
    CanonicalEefCommand,
    QposCommand,
    TeleopClientError,
    TeleopInputToken,
    TeleopResult,
    TeleopStatus,
)


class _Transport:
    def __init__(self) -> None:
        self.qpos = np.zeros(4, dtype=np.float32)
        self.published: list[tuple[str, np.ndarray]] = []
        self.started = 0
        self.stopped = 0
        self.hil_relay_enabled: list[bool] = []
        self.fail_reset_hil = False
        self.fail_relay = False
        self.fail_start = False
        self.fail_stop = False

    def get_latest_qpos(self):
        return self.qpos.copy()

    def publish_action(self, action, target="real"):
        self.published.append((target, np.asarray(action).copy()))

    def supports_collection(self):
        return True

    def reset_hil_control(self):
        if self.fail_reset_hil:
            raise RuntimeError("reset HIL failed")

    def set_hil_relay_enabled(self, enabled):
        self.hil_relay_enabled.append(bool(enabled))
        if self.fail_relay:
            raise RuntimeError("relay off failed")

    def start_collection(self):
        self.started += 1
        if self.fail_start:
            raise RuntimeError("start collection failed")

    def stop_collection(self):
        self.stopped += 1
        if self.fail_stop:
            raise RuntimeError("stop collection failed")


class _Client:
    def __init__(self, results) -> None:
        self.results = list(results)
        self.resets: list[bool] = []
        self.starts = 0
        self.closes = 0
        self.connected = True
        self.neutral = True
        self.source_error = ""
        self.fail_start = False
        self.fail_reset = False
        self.fail_close = False
        self.worker_running = False

    def start(self):
        self.starts += 1
        if self.fail_start:
            raise RuntimeError("client start failed")
        self.worker_running = True

    def close(self):
        self.closes += 1
        self.worker_running = False
        if self.fail_close:
            raise RuntimeError("client close failed")

    def poll(self, _context):
        value = self.results.pop(0)
        if isinstance(value, Exception):
            raise value
        return value

    def reset(self, *, require_neutral=False):
        self.resets.append(require_neutral)
        if self.fail_reset:
            raise RuntimeError("client reset failed")

    def status(self):
        return TeleopStatus(
            source_type="test",
            connected=self.connected,
            neutral=self.neutral,
            source_error=self.source_error,
        )


class _GenerationClient(_Client):
    def __init__(self, result) -> None:
        super().__init__([result])
        self.result_is_current = True

    def validate_result(self, _result) -> bool:
        return self.result_is_current


def _robot() -> Robot:
    return Robot(
        "test",
        (
            ActuatorGroup("left_arm", 2, ("l0", "lg"), gripper_index=1),
            ActuatorGroup("right_arm", 2, ("r0", "rg"), gripper_index=1),
        ),
        np.zeros(4, dtype=np.float32),
        ObservationSchema((CameraSpec("front", "cam"),), ("left_arm", "right_arm")),
    )


def _config() -> ConfigDict:
    return ConfigDict(
        collection=ConfigDict(
            teleop=ConfigDict(
                control_source="client",
                client=ConfigDict(type="test", gripper=ConfigDict(open_value=1.0, close_value=0.0)),
                safety=ConfigDict(
                    max_qpos_step=0.1,
                    max_position_error_m=0.05,
                    max_orientation_error_rad=0.2,
                ),
            )
        )
    )


def _runtime(client) -> RuntimeState:
    runtime = RuntimeState(robot=_robot(), transport=_Transport())
    runtime.teleop_client = client
    runtime.teleop_execution = teleop.TeleopExecutionState(
        control_source="client", client_type="test", active=True, max_qpos_step=0.1
    )
    runtime.collection_teleop_armed = True
    runtime.collection_teleop_active = True
    return runtime


def _session() -> SessionState:
    return SessionState(mode=SessionMode.COLLECT)


def test_handler_dispatches_qpos_and_limits_joint_step(monkeypatch) -> None:
    client = _Client([TeleopResult.from_command(QposCommand(np.asarray([0.3, 0.5, -0.2, -1.0])))])
    runtime = _runtime(client)
    monkeypatch.setattr(teleop, "forward_canonical_eef", lambda *_args: np.zeros(16))

    assert teleop.step_teleop(_config(), runtime, _session(), now=1.0)
    target, action = runtime.transport.published[0]
    assert target == "real"
    np.testing.assert_allclose(action, [0.1, 0.5, -0.1, 0.0])


def test_rollout_step_dispatches_client_qpos_without_collection_gate(monkeypatch) -> None:
    client = _Client([TeleopResult.from_command(QposCommand(np.asarray([0.2, 0.5, 0.2, 0.0])))])
    runtime = _runtime(client)
    runtime.collection_teleop_armed = False
    runtime.collection_teleop_active = False
    runtime.rollout_intervention_active = True
    session = SessionState(mode=SessionMode.REAL)
    monkeypatch.setattr(teleop, "forward_canonical_eef", lambda *_args: np.zeros(16))

    assert teleop.step_rollout_teleop(_config(), runtime, session, now=1.0)
    assert runtime.transport.published[0][0] == "real"
    np.testing.assert_allclose(runtime.transport.published[0][1], [0.1, 0.5, 0.1, 0.0])


def test_activate_rollout_teleop_requires_connected_client() -> None:
    client = _Client([])
    runtime = _runtime(client)
    runtime.teleop_execution.active = False
    runtime.collection_teleop_armed = False
    runtime.collection_teleop_active = False
    session = SessionState(mode=SessionMode.REAL)

    assert teleop.activate_rollout_teleop(_config(), runtime, session) is True

    assert client.starts == 1
    assert client.resets == [False]
    assert runtime.teleop_execution.active is True


def test_activate_rollout_teleop_does_not_require_neutral_client() -> None:
    client = _Client([])
    client.neutral = False
    runtime = _runtime(client)
    runtime.teleop_execution.active = False
    runtime.collection_teleop_armed = False
    runtime.collection_teleop_active = False
    session = SessionState(mode=SessionMode.REAL)

    assert teleop.activate_rollout_teleop(_config(), runtime, session) is True

    assert client.starts == 1
    assert client.resets == [False]
    assert runtime.teleop_execution.active is True
    assert session.last_error == ""


def test_deactivate_rollout_teleop_leaves_state_active_when_neutral_reset_fails() -> None:
    client = _Client([])
    client.fail_reset = True
    runtime = _runtime(client)
    runtime.collection_teleop_armed = False
    runtime.collection_teleop_active = False
    runtime.rollout_intervention_active = True

    with pytest.raises(RuntimeError, match="client reset failed"):
        teleop.deactivate_rollout_teleop(runtime)

    assert runtime.teleop_execution.active is True
    assert runtime.teleop_execution.condition is teleop.TeleopExecutionCondition.IDLE
    assert runtime.teleop_execution.last_fault == ""


def test_prewarm_teleop_ik_runs_once_without_publishing() -> None:
    class _Solver:
        def __init__(self) -> None:
            self.fk_calls: list[np.ndarray] = []
            self.solve_calls: list[tuple[np.ndarray, np.ndarray]] = []

        def fk_chunk(self, qpos_chunk):
            self.fk_calls.append(np.asarray(qpos_chunk).copy())
            return np.zeros((1, 16), dtype=np.float32)

        def solve_chunk(self, eef_chunk, *, seed_qpos):
            self.solve_calls.append((np.asarray(eef_chunk).copy(), np.asarray(seed_qpos).copy()))
            return np.asarray(seed_qpos, dtype=np.float32).reshape(1, -1)

    runtime = _runtime(_Client([]))
    solver = _Solver()
    runtime.ik_solver = solver
    runtime.transport.get_latest_qpos = lambda: (_ for _ in ()).throw(
        AssertionError("prewarm must not read live qpos")
    )

    assert teleop.prewarm_teleop_ik(_config(), runtime)
    assert teleop.prewarm_teleop_ik(_config(), runtime)

    assert len(solver.fk_calls) == 2
    assert len(solver.solve_calls) == 1
    np.testing.assert_allclose(solver.solve_calls[0][1], runtime.robot.initial_qpos)
    assert runtime.transport.published == []
    assert runtime.teleop_execution.ik_prewarmed is True


def test_ik_solver_uses_latest_transport_state_as_seed() -> None:
    runtime = _runtime(_Client([]))
    live_qpos = np.asarray([0.2, 0.8, -0.3, 0.4], dtype=np.float32)
    runtime.transport.qpos = live_qpos.copy()
    captured: dict[str, object] = {}
    runtime.robot.build_kinematics = lambda **kwargs: captured.update(kwargs) or object()
    config = SimpleNamespace(
        inference_cfg=SimpleNamespace(publish_rate=30),
        robot=SimpleNamespace(eef_reference_frame="world"),
    )

    handler_io.ensure_ik_solver(config, runtime)

    seeded_groups = captured["initial_qpos_groups"]
    assert isinstance(seeded_groups, list)
    np.testing.assert_array_equal(seeded_groups[0], live_qpos[:2])
    np.testing.assert_array_equal(seeded_groups[1], live_qpos[2:])


def test_tab_switch_to_collect_prewarms_teleop_ik(monkeypatch) -> None:
    runtime = _runtime(_Client([]))
    runtime.collection_teleop_armed = False
    runtime.collection_teleop_active = False
    runtime.teleop_execution.active = False
    calls: list[str] = []
    monkeypatch.setattr(
        app_run,
        "prewarm_teleop_ik",
        lambda *_args: calls.append("prewarm") or True,
    )

    app_run.handle_command("web:tab_switch:collect", _config(), runtime, _session())

    assert calls == ["prewarm"]
    assert runtime.collection_teleop_armed is False


def test_client_teleop_ignores_legacy_sim_output_target(monkeypatch) -> None:
    client = _Client([TeleopResult.from_command(QposCommand(np.zeros(4)))])
    runtime = _runtime(client)
    config = _config()
    config.collection.teleop.output_target = "sim"
    monkeypatch.setattr(teleop, "forward_canonical_eef", lambda *_args: np.zeros(16))

    assert teleop.step_teleop(config, runtime, _session(), now=1.0)
    assert runtime.transport.published[0][0] == "real"


def test_handler_rejects_result_when_worker_generation_changes_before_publish(monkeypatch) -> None:
    target = np.asarray(
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0] * 2,
        dtype=np.float32,
    )
    client = _GenerationClient(
        TeleopResult.from_command(
            CanonicalEefCommand(target, (True, True)),
            source_token=TeleopInputToken(1),
        )
    )
    runtime = _runtime(client)
    solving = threading.Event()
    release = threading.Event()
    monkeypatch.setattr(teleop, "forward_canonical_eef", lambda *_args: target.copy())

    def solve(*_args, **_kwargs):
        solving.set()
        assert release.wait(timeout=1.0)
        return np.zeros(4, dtype=np.float32)

    monkeypatch.setattr(teleop, "solve_canonical_eef", solve)
    errors: list[Exception] = []

    def run_step() -> None:
        try:
            teleop.step_teleop(_config(), runtime, _session(), now=1.0)
        except Exception as error:
            errors.append(error)

    worker = threading.Thread(target=run_step)
    worker.start()
    assert solving.wait(timeout=1.0)
    client.result_is_current = False
    release.set()
    worker.join(timeout=1.0)

    assert errors == []
    assert "changed before publish" in runtime.teleop_execution.last_fault
    assert runtime.transport.published == []


def test_handler_skips_collection_publish_when_collection_deactivates_mid_tick(monkeypatch) -> None:
    target = np.asarray(
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0] * 2,
        dtype=np.float32,
    )
    client = _GenerationClient(
        TeleopResult.from_command(
            CanonicalEefCommand(target, (True, True)),
            source_token=TeleopInputToken(2),
        )
    )
    runtime = _runtime(client)
    solving = threading.Event()
    release = threading.Event()
    monkeypatch.setattr(teleop, "forward_canonical_eef", lambda *_args: target.copy())

    def solve(*_args, **_kwargs):
        solving.set()
        assert release.wait(timeout=1.0)
        return np.zeros(4, dtype=np.float32)

    monkeypatch.setattr(teleop, "solve_canonical_eef", solve)

    def run_step() -> None:
        teleop.step_teleop(_config(), runtime, _session(), now=1.0)

    worker = threading.Thread(target=run_step)
    worker.start()
    assert solving.wait(timeout=1.0)
    runtime.collection_teleop_active = False
    release.set()
    worker.join(timeout=1.0)

    assert runtime.transport.published == []


def test_handler_solves_canonical_eef_and_checks_residual(monkeypatch) -> None:
    target = np.asarray(
        [0.4, 0.1, 0.3, 1, 0, 0, 0, 1, 0.5, -0.1, 0.2, 1, 0, 0, 0, 0],
        dtype=np.float32,
    )
    client = _Client([TeleopResult.from_command(CanonicalEefCommand(target, (True, True)))])
    runtime = _runtime(client)
    monkeypatch.setattr(teleop, "forward_canonical_eef", lambda *_args: target.copy())
    monkeypatch.setattr(teleop, "solve_canonical_eef", lambda *_args, **_kwargs: np.zeros(4))

    assert teleop.step_teleop(_config(), runtime, _session(), now=1.0)
    assert len(runtime.transport.published) == 1


@pytest.mark.parametrize(
    ("active_arms", "expected"),
    [
        ((True, False), [0.05, 0.8, -0.03, 0.2]),
        ((False, True), [0.02, 0.8, 0.05, 0.2]),
        ((True, True), [0.05, 0.8, 0.05, 0.2]),
        ((False, False), [0.02, 0.8, -0.03, 0.2]),
    ],
)
def test_handler_freezes_inactive_arm_joints_but_allows_gripper(
    monkeypatch,
    active_arms: tuple[bool, ...],
    expected: list[float],
) -> None:
    target = np.asarray(
        [0.4, 0.1, 0.3, 1, 0, 0, 0, 0.8, 0.5, -0.1, 0.2, 1, 0, 0, 0, 0.2],
        dtype=np.float32,
    )
    client = _Client([TeleopResult.from_command(CanonicalEefCommand(target, active_arms))])
    runtime = _runtime(client)
    runtime.transport.qpos = np.asarray([0.01, 0.3, -0.04, 0.7], dtype=np.float32)
    runtime.teleop_execution.last_safe_qpos = np.asarray([0.02, 0.4, -0.03, 0.6], dtype=np.float32)
    monkeypatch.setattr(teleop, "forward_canonical_eef", lambda *_args: target.copy())
    monkeypatch.setattr(
        teleop,
        "solve_canonical_eef",
        lambda *_args, **_kwargs: np.asarray([0.05, 0.8, 0.05, 0.2], dtype=np.float32),
    )

    assert teleop.step_teleop(_config(), runtime, _session(), now=1.0)
    np.testing.assert_allclose(runtime.transport.published[0][1], expected)


def test_handler_drops_disconnected_and_stale_ticks_without_stopping(monkeypatch) -> None:
    client = _Client(
        [
            TeleopClientError("not connected"),
            TeleopResult.from_command(QposCommand(np.zeros(4))),
            TeleopClientError("stale"),
        ]
    )
    runtime = _runtime(client)
    monkeypatch.setattr(teleop, "forward_canonical_eef", lambda *_args: np.zeros(16))

    assert not teleop.step_teleop(_config(), runtime, _session(), now=1.0)
    assert runtime.teleop_execution.condition is teleop.TeleopExecutionCondition.IDLE
    assert runtime.teleop_execution.last_fault == "not connected"
    assert teleop.step_teleop(_config(), runtime, _session(), now=1.1)
    assert runtime.teleop_execution.condition is teleop.TeleopExecutionCondition.COMMANDING
    assert not teleop.step_teleop(_config(), runtime, _session(), now=1.2)
    assert runtime.teleop_execution.condition is teleop.TeleopExecutionCondition.IDLE
    assert runtime.teleop_execution.last_fault == "stale"
    assert runtime.collection_teleop_active


def test_handler_retries_after_rejected_tick_without_neutral_gate(monkeypatch) -> None:
    client = _Client(
        [
            TeleopResult.rejected("target outside workspace"),
            TeleopResult.idle(),
            TeleopResult.idle(),
        ]
    )
    client.neutral = False
    runtime = _runtime(client)
    session = _session()
    session.status = teleop.SessionStatus.RUNNING
    monkeypatch.setattr(teleop, "forward_canonical_eef", lambda *_args: np.zeros(16))

    assert not teleop.step_teleop(_config(), runtime, session, now=1.0)
    assert runtime.teleop_execution.condition is teleop.TeleopExecutionCondition.REJECTED
    assert runtime.teleop_execution.last_fault == "target outside workspace"
    assert runtime.collection_teleop_active
    assert session.status is teleop.SessionStatus.RUNNING
    assert runtime.transport.published == []

    assert not teleop.step_teleop(_config(), runtime, session, now=1.1)
    assert runtime.teleop_execution.condition is teleop.TeleopExecutionCondition.IDLE
    assert runtime.teleop_execution.last_fault == ""


def test_publish_failure_drops_tick_and_keeps_teleop_active(monkeypatch) -> None:
    client = _Client([TeleopResult.from_command(QposCommand(np.zeros(4)))])
    runtime = _runtime(client)
    monkeypatch.setattr(teleop, "forward_canonical_eef", lambda *_args: np.zeros(16))

    def fail_publish(*_args, **_kwargs):
        raise RuntimeError("transport unavailable")

    monkeypatch.setattr(runtime.transport, "publish_action", fail_publish)

    assert not teleop.step_teleop(_config(), runtime, _session(), now=1.0)
    assert runtime.teleop_execution.condition is teleop.TeleopExecutionCondition.REJECTED
    assert "transport unavailable" in runtime.teleop_execution.last_fault
    assert runtime.collection_teleop_active


def test_ik_rejection_and_later_stale_tick_do_not_reset_anchor_or_stop(monkeypatch) -> None:
    target = np.asarray(
        [0.4, 0.1, 0.3, 1, 0, 0, 0, 1, 0.5, -0.1, 0.2, 1, 0, 0, 0, 0],
        dtype=np.float32,
    )
    tracked = target.copy()
    tracked[0] += 0.1
    client = _Client(
        [
            TeleopResult.from_command(CanonicalEefCommand(target, (True, False))),
            TeleopClientError("stale after rejection"),
        ]
    )
    runtime = _runtime(client)
    runtime.teleop_execution.motion_started = True
    forward_values = iter((target, tracked, target))
    monkeypatch.setattr(teleop, "forward_canonical_eef", lambda *_args: next(forward_values))
    monkeypatch.setattr(teleop, "solve_canonical_eef", lambda *_args, **_kwargs: np.zeros(4))

    assert not teleop.step_teleop(_config(), runtime, _session(), now=1.0)
    assert runtime.teleop_execution.condition is teleop.TeleopExecutionCondition.REJECTED
    assert runtime.teleop_execution.motion_started
    assert "IK position error" in runtime.teleop_execution.last_fault
    assert client.resets == []

    assert not teleop.step_teleop(_config(), runtime, _session(), now=1.1)
    assert runtime.teleop_execution.condition is teleop.TeleopExecutionCondition.IDLE
    assert runtime.collection_teleop_active


def test_transport_lifecycle_does_not_require_client() -> None:
    runtime = RuntimeState(robot=_robot(), transport=_Transport())
    runtime.collection_teleop_armed = True
    session = _session()
    config = ConfigDict(collection=ConfigDict(teleop=ConfigDict(control_source="transport")))

    assert teleop.activate_teleop(config, runtime, session)
    teleop.deactivate_teleop(config, runtime, session)
    teleop.deactivate_teleop(config, runtime, session)

    assert runtime.transport.started == 1
    assert runtime.transport.stopped == 1


def test_select_mode_stops_teleop_but_keeps_input_worker(monkeypatch) -> None:
    client = _Client([])
    client.worker_running = True
    runtime = _runtime(client)
    session = _session()
    runtime.teleop_execution.condition = teleop.TeleopExecutionCondition.REJECTED
    runtime.teleop_execution.last_fault = "stale input"
    runner = object()
    runtime.collection_capture_runner = runner
    stopped_capture = []

    def stop_capture(current_runtime) -> None:
        stopped_capture.append(current_runtime.collection_capture_runner)
        current_runtime.collection_capture_runner = None

    monkeypatch.setattr(teleop, "stop_collection_capture", stop_capture)

    control.select_mode(SessionMode.SIM, ConfigDict(), session, runtime)

    assert stopped_capture == [runner]
    assert client.resets == [False]
    assert client.closes == 0
    assert client.worker_running is True
    assert runtime.teleop_execution.active is False
    assert runtime.teleop_execution.condition is teleop.TeleopExecutionCondition.IDLE
    assert runtime.teleop_execution.last_fault == ""
    assert runtime.collection_teleop_active is False
    assert runtime.transport.stopped == 1


# Only the select_mode function itself: the console select_mode/tab_switch commands are
# refused while ARM is on (run.py _refuse_leaving_collect, tested below).
@pytest.mark.parametrize(("entrypoint", "stop_module"), [("select_mode", control)])
@pytest.mark.parametrize("message", ["capture stop failed", "episode finalize failed"])
def test_collection_exit_deactivates_when_collection_stop_raises(
    monkeypatch,
    entrypoint: str,
    stop_module,
    message: str,
) -> None:
    client = _Client([])
    runtime = _runtime(client)
    runtime.teleop_execution.active = True
    runtime.collection_teleop_active = True
    session = _session()
    session.status = SessionStatus.RUNNING

    def fail_stop(*_args) -> None:
        raise RuntimeError(message)

    monkeypatch.setattr(stop_module, "collect_stop", fail_stop)
    monkeypatch.setattr(teleop, "stop_collection_capture", lambda _runtime: None)

    with pytest.raises(RuntimeError, match=message):
        if entrypoint == "select_mode":
            control.select_mode(SessionMode.SIM, ConfigDict(), session, runtime)
        else:
            app_run.handle_command("web:tab_switch:manual", _config(), runtime, session)

    assert runtime.collection_teleop_active is False
    assert runtime.teleop_execution.active is False
    assert client.closes == 0
    assert runtime.transport.stopped == 1
    assert runtime.transport.published == []
    assert session.last_error == ""


@pytest.mark.parametrize(
    ("command", "reset_message"),
    [
        ("web:collect_arm:off", "ARM OFF must not reset robot"),
    ],
)
def test_collection_exit_saves_and_stops_teleop_without_robot_reset(
    monkeypatch,
    command: str,
    reset_message: str,
) -> None:
    runtime = _runtime(_Client([]))
    session = _session()
    session.status = SessionStatus.RUNNING
    calls: list[str] = []

    def save(*_args) -> None:
        calls.append("save")
        session.status = SessionStatus.READY

    def stop(*_args) -> None:
        calls.append("stop_teleop")
        runtime.collection_teleop_active = False
        runtime.teleop_execution.active = False

    monkeypatch.setattr(app_run, "collect_stop", save)
    monkeypatch.setattr(app_run, "collect_stop_teleop", stop)
    monkeypatch.setattr(
        app_run,
        "run_reset",
        lambda *_args: (_ for _ in ()).throw(AssertionError(reset_message)),
    )

    app_run.handle_command(command, _config(), runtime, session)

    assert calls == ["save", "stop_teleop"]
    assert runtime.collection_teleop_armed is False
    assert session.mode is SessionMode.SELECT
    assert session.status is SessionStatus.UNSET


@pytest.mark.parametrize("initial_mode", [SessionMode.SIM, SessionMode.SELECT])
def test_collect_home_runs_reset_only_when_disarmed(monkeypatch, initial_mode) -> None:
    runtime = _runtime(_Client([]))
    runtime.collection_teleop_armed = False
    runtime.collection_teleop_active = False
    runtime.teleop_execution.active = False
    session = _session()
    calls: list[str] = []

    session.mode = initial_mode
    def reset(_config, _runtime, current_session, *, collection_home=False):
        assert collection_home is True
        assert current_session.mode is initial_mode
        calls.append("run_reset")
    monkeypatch.setattr(app_run, "run_reset", reset)

    app_run.handle_command("web:collect_home", _config(), runtime, session)

    assert calls == ["run_reset"]

    runtime.collection_teleop_armed = True
    session.last_error = ""
    app_run.handle_command("web:collect_home", _config(), runtime, session)
    assert calls == ["run_reset"]
    assert session.last_error == "Collection HOME requires ARM OFF"


def test_deactivate_then_reactivate_reuses_input_client(monkeypatch) -> None:
    client = _Client([])
    runtime = _runtime(client)
    session = _session()
    config = _config()
    runtime.teleop_execution.active = True
    runtime.collection_teleop_active = True
    teleop.deactivate_teleop(config, runtime, session)

    monkeypatch.setattr(teleop, "forward_canonical_eef", lambda *_args: np.zeros(16))
    monkeypatch.setattr(
        teleop,
        "solve_canonical_eef",
        lambda *_args, **_kwargs: runtime.transport.qpos.copy(),
    )

    assert runtime.teleop_client is client
    assert client.closes == 0
    assert teleop.activate_teleop(config, runtime, session)
    assert client.starts == 1
    assert runtime.collection_teleop_active is True
    assert runtime.teleop_execution.active is True


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("reset", "client reset failed"),
        ("relay", "relay off failed"),
        ("stop", "stop collection failed"),
    ],
)
def test_deactivate_attempts_all_cleanup_steps(failure, message) -> None:
    client = _Client([])
    runtime = _runtime(client)
    session = _session()
    runtime.last_collection_timestamp = 12.0
    if failure == "reset":
        client.fail_reset = True
    elif failure == "relay":
        runtime.transport.fail_relay = True
    elif failure == "stop":
        runtime.transport.fail_stop = True

    with pytest.raises(RuntimeError, match=message):
        teleop.deactivate_teleop(_config(), runtime, session)

    assert runtime.teleop_execution.active is False
    assert runtime.collection_teleop_active is False
    assert runtime.last_collection_timestamp is None
    assert runtime.teleop_execution.condition is teleop.TeleopExecutionCondition.REJECTED
    assert message in runtime.teleop_execution.last_fault
    assert client.closes == 0
    assert runtime.transport.hil_relay_enabled == [False]
    assert runtime.transport.stopped == 1


@pytest.mark.parametrize("failure", ["start", "reset", "collection"])
def test_activate_failure_keeps_input_client_and_leaves_collection_inactive(
    monkeypatch, failure
) -> None:
    client = _Client([])
    runtime = _runtime(client)
    runtime.collection_teleop_active = False
    runtime.teleop_execution.active = False
    session = _session()
    config = _config()
    monkeypatch.setattr(teleop, "forward_canonical_eef", lambda *_args: np.zeros(16))
    monkeypatch.setattr(
        teleop,
        "solve_canonical_eef",
        lambda *_args, **_kwargs: runtime.transport.qpos.copy(),
    )
    if failure == "start":
        client.fail_start = True
        expected = "client start failed"
    elif failure == "reset":
        client.fail_reset = True
        expected = "client reset failed"
    else:
        runtime.transport.fail_start = True
        expected = "start collection failed"

    assert teleop.activate_teleop(config, runtime, session) is False
    assert expected in session.last_error
    assert runtime.collection_teleop_active is False
    assert runtime.teleop_execution.active is False
    assert client.closes == 0
    if failure == "collection":
        assert runtime.transport.stopped == 1
    else:
        assert runtime.transport.stopped == 0


def test_setup_teleop_uses_generic_builder_and_robot_gripper_limits(monkeypatch) -> None:
    client = _Client([])
    runtime = RuntimeState(robot=_robot(), transport=_Transport())
    config = _config()
    config.robot = ConfigDict(gripper_open=0.8, gripper_close=0.2)
    captured = {}

    def fake_build_client(client_config, *, arm_group_names):
        captured["config"] = client_config
        captured["arms"] = arm_group_names
        return client

    monkeypatch.setattr(teleop, "build_client", fake_build_client)
    teleop.setup_teleop(config, runtime)

    assert runtime.teleop_client is client
    assert client.starts == 0
    assert captured == {
        "config": config.collection.teleop.client,
        "arms": ("left_arm", "right_arm"),
    }
    assert runtime.teleop_execution.gripper_min == 0.2
    assert runtime.teleop_execution.gripper_max == 0.8


def test_activate_teleop_lazily_builds_and_starts_client(monkeypatch) -> None:
    client = _Client([])
    runtime = RuntimeState(robot=_robot(), transport=_Transport())
    config = _config()
    config.robot = ConfigDict(gripper_open=1.0, gripper_close=0.0)
    runtime.collection_teleop_armed = True
    session = _session()
    monkeypatch.setattr(teleop, "build_client", lambda *_args, **_kwargs: client)
    monkeypatch.setattr(teleop, "forward_canonical_eef", lambda *_args: np.zeros(16))
    monkeypatch.setattr(
        teleop,
        "solve_canonical_eef",
        lambda *_args, **_kwargs: runtime.transport.qpos.copy(),
    )

    assert teleop.activate_teleop(config, runtime, session)

    assert runtime.teleop_client is client
    assert client.starts == 1
    assert client.resets == [False]
    assert runtime.collection_teleop_active is True
    assert session.status is SessionStatus.READY


def test_activate_teleop_does_not_require_neutral_client(monkeypatch) -> None:
    client = _Client([])
    client.neutral = False
    runtime = RuntimeState(robot=_robot(), transport=_Transport())
    config = _config()
    config.robot = ConfigDict(gripper_open=1.0, gripper_close=0.0)
    runtime.collection_teleop_armed = True
    session = _session()
    monkeypatch.setattr(teleop, "build_client", lambda *_args, **_kwargs: client)

    assert teleop.activate_teleop(config, runtime, session) is True

    assert client.starts == 1
    assert client.resets == [False]
    assert runtime.collection_teleop_active is True
    assert session.last_error == ""


def test_lazy_client_start_failure_keeps_client_for_retry(monkeypatch) -> None:
    class StartFailClient(_Client):
        def start(self):
            super().start()
            raise RuntimeError("start failed")

    client = StartFailClient([])
    runtime = RuntimeState(robot=_robot(), transport=_Transport())
    config = _config()
    config.robot = ConfigDict(gripper_open=1.0, gripper_close=0.0)
    runtime.collection_teleop_armed = True
    session = _session()
    monkeypatch.setattr(teleop, "build_client", lambda *_args, **_kwargs: client)

    assert teleop.activate_teleop(config, runtime, session) is False

    assert client.starts == 1
    assert client.closes == 0
    assert runtime.teleop_client is client
    assert "start failed" in session.last_error


def test_close_teleop_retains_client_when_shutdown_fails() -> None:
    class CloseFailClient(_Client):
        def close(self):
            super().close()
            raise RuntimeError("worker still running")

    client = CloseFailClient([])
    runtime = _runtime(client)

    teleop.close_teleop(runtime)

    assert client.closes == 1
    assert runtime.teleop_client is client
    assert runtime.teleop_execution.active is False
    assert "worker still running" in runtime.teleop_execution.last_fault


def test_close_teleop_active_collection_stops_transport_once() -> None:
    client = _Client([])
    runtime = _runtime(client)

    teleop.close_teleop(runtime)
    teleop.close_teleop(runtime)

    assert runtime.collection_teleop_active is False
    assert runtime.teleop_execution.active is False
    assert runtime.transport.stopped == 1
    assert runtime.teleop_client is None


class _CollectionLogger:
    is_collection_enabled = True

    def __init__(self, *, fail_stage: str = "") -> None:
        self.fail_stage = fail_stage
        self.has_active_episode = False
        self.cancelled = 0

    def is_queue_full(self) -> bool:
        return False

    def start_episode(
        self,
        *,
        task,
        collection_min_capture_time=None,
        collection_dataset=None,
    ) -> None:
        del task, collection_min_capture_time, collection_dataset
        if self.fail_stage == "start_episode":
            self.has_active_episode = True
            raise RuntimeError("episode open failed")
        self.has_active_episode = True

    def cancel_episode(self, _reason: str) -> None:
        self.cancelled += 1
        self.has_active_episode = False


@pytest.mark.parametrize(
    ("control_source", "fail_stage"),
    [
        ("client", "clear_backlog"),
        ("transport", "start_episode"),
        ("transport", "capture"),
    ],
)
def test_collect_start_failure_cancels_episode_and_deactivates_teleop(
    monkeypatch,
    control_source: str,
    fail_stage: str,
) -> None:
    client = _Client([])
    runtime = _runtime(client)
    logger_obj = _CollectionLogger(fail_stage=fail_stage)
    runtime.episode_logger = logger_obj
    runtime.transport.clear_collection_backlog = lambda: (
        (_ for _ in ()).throw(RuntimeError("backlog failed"))
        if fail_stage == "clear_backlog"
        else 1.0
    )
    runtime.teleop_execution.control_source = control_source
    config = _config()
    config.inference_cfg = ConfigDict(publish_rate=30.0)
    config.collection.teleop.control_source = control_source
    session = _session()
    session.selected_collect_task = "pick"

    monkeypatch.setattr(recording, "activate_teleop", lambda *_args: True)
    if fail_stage == "capture":
        monkeypatch.setattr(
            recording,
            "start_collection_capture",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("capture start failed")),
        )

    assert not recording.collect_start(config, runtime, session)
    assert runtime.collection_teleop_active is False
    assert runtime.teleop_execution.active is False
    assert client.closes == 0
    assert runtime.transport.stopped == 1
    assert logger_obj.has_active_episode is False
    if fail_stage != "clear_backlog":
        assert logger_obj.cancelled == 1
    assert "Collection start failed" in session.last_error


def test_handler_held_arm_ik_roundoff_does_not_veto_the_moving_arm(monkeypatch) -> None:
    """Real Robodojo failure: right J3 IK roundoff (-2e-4 rad) dropped every left-arm tick."""
    target = np.asarray(
        [0.4, 0.1, 0.3, 1, 0, 0, 0, 0.8, 0.5, -0.1, 0.2, 1, 0, 0, 0, 0.2],
        dtype=np.float32,
    )
    client = _Client([TeleopResult.from_command(CanonicalEefCommand(target, (True, False)))])
    runtime = _runtime(client)
    runtime.robot.joint_position_limits = {
        group.name: {name: (0.0, 1.0) for name in group.joint_names}
        for group in runtime.robot.actuator_groups
    }
    runtime.transport.qpos = np.asarray([0.01, 0.3, 0.0, 0.7], dtype=np.float32)
    monkeypatch.setattr(teleop, "forward_canonical_eef", lambda *_args: target.copy())
    monkeypatch.setattr(
        teleop,
        "solve_canonical_eef",
        lambda *_args, **_kwargs: np.asarray([0.05, 0.8, -2e-4, 0.2], dtype=np.float32),
    )

    assert teleop.step_teleop(_config(), runtime, _session(), now=1.0)
    np.testing.assert_allclose(runtime.transport.published[0][1], [0.05, 0.8, 0.0, 0.2])


class _RecordingClient(_Client):
    def __init__(self, results) -> None:
        super().__init__(results)
        self.contexts = []

    def poll(self, context):
        self.contexts.append(context)
        return super().poll(context)


def test_handler_holds_only_the_unreachable_arm_and_asks_the_client_to_rebase_it(
    monkeypatch,
) -> None:
    """Real Robodojo failure: one arm's IK error dropped both arms' ticks until reset."""
    target = np.asarray(
        [0.4, 0.1, 0.3, 1, 0, 0, 0, 0.8, 0.5, -0.1, 0.2, 1, 0, 0, 0, 0.2],
        dtype=np.float32,
    )
    unreachable = target.copy()
    unreachable[8] += 0.1  # right arm 10 cm off (limit 5 cm)
    command = TeleopResult.from_command(CanonicalEefCommand(target, (True, True)))
    client = _RecordingClient([command, command])
    runtime = _runtime(client)
    runtime.transport.qpos = np.asarray([0.01, 0.3, -0.04, 0.7], dtype=np.float32)
    forward_values = iter((target, unreachable, target, target))
    monkeypatch.setattr(teleop, "forward_canonical_eef", lambda *_args: next(forward_values))
    monkeypatch.setattr(
        teleop,
        "solve_canonical_eef",
        lambda *_args, **_kwargs: np.asarray([0.05, 0.8, 0.05, 0.2], dtype=np.float32),
    )

    assert teleop.step_teleop(_config(), runtime, _session(), now=1.0)
    # Left moves; right keeps its joint but its gripper still follows the trigger.
    np.testing.assert_allclose(runtime.transport.published[0][1], [0.05, 0.8, -0.04, 0.2])
    state = runtime.teleop_execution
    assert state.condition is teleop.TeleopExecutionCondition.COMMANDING
    assert "right_arm held: IK position error 0.1000 m" in state.last_fault
    assert state.rebase_arms == (False, True)

    assert teleop.step_teleop(_config(), runtime, _session(), now=1.1)
    assert client.contexts[0].rebase_arms == ()
    assert client.contexts[1].rebase_arms == (False, True)
    np.testing.assert_allclose(runtime.transport.published[1][1], [0.05, 0.8, 0.05, 0.2])
    assert state.rebase_arms == ()
    assert state.last_fault == ""


def test_handler_holds_an_arm_whose_ik_overshoots_past_the_tolerance(monkeypatch) -> None:
    target = np.asarray(
        [0.4, 0.1, 0.3, 1, 0, 0, 0, 0.8, 0.5, -0.1, 0.2, 1, 0, 0, 0, 0.2],
        dtype=np.float32,
    )
    client = _Client([TeleopResult.from_command(CanonicalEefCommand(target, (True, True)))])
    runtime = _runtime(client)
    runtime.robot.joint_position_limits = {
        group.name: {name: (0.0, 1.0) for name in group.joint_names}
        for group in runtime.robot.actuator_groups
    }
    runtime.teleop_execution.ik_limit_tolerance_rad = 0.02
    runtime.transport.qpos = np.asarray([0.01, 0.3, 0.95, 0.7], dtype=np.float32)
    monkeypatch.setattr(teleop, "forward_canonical_eef", lambda *_args: target.copy())
    monkeypatch.setattr(
        teleop,
        "solve_canonical_eef",
        lambda *_args, **_kwargs: np.asarray([0.05, 0.8, 1.2, 0.2], dtype=np.float32),
    )

    assert teleop.step_teleop(_config(), runtime, _session(), now=1.0)
    np.testing.assert_allclose(runtime.transport.published[0][1], [0.05, 0.8, 0.95, 0.2])
    assert "right_arm held: IK limit: right_arm.r0=1.20000" in runtime.teleop_execution.last_fault
    assert runtime.teleop_execution.rebase_arms == (False, True)


def test_handler_publishes_nothing_when_every_active_arm_is_held(monkeypatch) -> None:
    target = np.asarray(
        [0.4, 0.1, 0.3, 1, 0, 0, 0, 0.8, 0.5, -0.1, 0.2, 1, 0, 0, 0, 0.2],
        dtype=np.float32,
    )
    tracked = target.copy()
    tracked[0] += 0.1
    tracked[8] += 0.1
    client = _Client([TeleopResult.from_command(CanonicalEefCommand(target, (True, True)))])
    runtime = _runtime(client)
    forward_values = iter((target, tracked))
    monkeypatch.setattr(teleop, "forward_canonical_eef", lambda *_args: next(forward_values))
    monkeypatch.setattr(teleop, "solve_canonical_eef", lambda *_args, **_kwargs: np.zeros(4))

    assert not teleop.step_teleop(_config(), runtime, _session(), now=1.0)
    assert runtime.transport.published == []
    state = runtime.teleop_execution
    assert state.condition is teleop.TeleopExecutionCondition.REJECTED
    assert "left_arm held" in state.last_fault and "right_arm held" in state.last_fault
    assert state.rebase_arms == (True, True)


def test_teleop_faults_are_logged_at_most_once_per_second(monkeypatch, caplog) -> None:
    client = _Client([TeleopResult.rejected("VR anchor outside workspace")] * 3)
    runtime = _runtime(client)
    monkeypatch.setattr(teleop, "forward_canonical_eef", lambda *_args: np.zeros(16))

    with caplog.at_level("WARNING", logger=teleop.logger.name):
        for now in (1.0, 1.5, 2.1):
            assert not teleop.step_teleop(_config(), runtime, _session(), now=now)
    messages = [r.getMessage() for r in caplog.records if "anchor outside" in r.getMessage()]
    assert messages == ["Teleop: VR anchor outside workspace"] * 2


def test_a_pending_rebase_survives_rejected_and_stale_polls(monkeypatch) -> None:
    """Codex review: a hold's re-anchor request was lost if the next poll did not
    reach the flagged arm (untracked controller, refused anchor, stale input)."""
    target = np.asarray(
        [0.4, 0.1, 0.3, 1, 0, 0, 0, 0.8, 0.5, -0.1, 0.2, 1, 0, 0, 0, 0.2],
        dtype=np.float32,
    )
    unreachable = target.copy()
    unreachable[8] += 0.1
    command = TeleopResult.from_command(CanonicalEefCommand(target, (True, True)))
    client = _RecordingClient(
        [
            command,
            TeleopResult.rejected("VR right controller is not tracked"),
            TeleopClientError("VR input frame stale for 300 ms"),
            command,
        ]
    )
    runtime = _runtime(client)
    forward_values = iter((target, unreachable, target, target, target, target))
    monkeypatch.setattr(teleop, "forward_canonical_eef", lambda *_args: next(forward_values))
    monkeypatch.setattr(
        teleop,
        "solve_canonical_eef",
        lambda *_args, **_kwargs: np.asarray([0.05, 0.8, 0.05, 0.2], dtype=np.float32),
    )

    assert teleop.step_teleop(_config(), runtime, _session(), now=1.0)
    assert not teleop.step_teleop(_config(), runtime, _session(), now=1.1)
    assert not teleop.step_teleop(_config(), runtime, _session(), now=1.2)
    assert teleop.step_teleop(_config(), runtime, _session(), now=1.3)
    assert [c.rebase_arms for c in client.contexts] == [
        (),
        (False, True),
        (False, True),
        (False, True),
    ]
    assert runtime.teleop_execution.rebase_arms == ()


def test_repeated_tick_exceptions_are_logged_at_most_once_per_second(
    monkeypatch, caplog
) -> None:
    client = _Client([TeleopResult.from_command(QposCommand(np.zeros(4)))] * 3)
    runtime = _runtime(client)
    monkeypatch.setattr(teleop, "forward_canonical_eef", lambda *_args: np.zeros(16))

    def fail_publish(*_args, **_kwargs):
        raise RuntimeError("transport unavailable")

    monkeypatch.setattr(runtime.transport, "publish_action", fail_publish)
    with caplog.at_level("WARNING", logger=teleop.logger.name):
        for now in (1.0, 1.5, 2.1):
            assert not teleop.step_teleop(_config(), runtime, _session(), now=now)
    dropped = [r.getMessage() for r in caplog.records if "transport unavailable" in r.getMessage()]
    assert len(dropped) == 2
    assert all(message.startswith("Dropped teleop tick: ") for message in dropped)
    assert "transport unavailable" in runtime.teleop_execution.last_fault


def test_fault_log_throttle_is_per_kind_so_a_new_failure_is_never_hidden(
    monkeypatch, caplog
) -> None:
    """Codex review round 2: a shared throttle let a hold warning hide a publish failure."""
    client = _Client(
        [
            TeleopResult.rejected("right_arm held: IK position error 0.0453 m"),
            TeleopResult.rejected("right_arm held: IK position error 0.0471 m"),
            TeleopResult.from_command(QposCommand(np.zeros(4))),
        ]
    )
    runtime = _runtime(client)
    monkeypatch.setattr(teleop, "forward_canonical_eef", lambda *_args: np.zeros(16))

    def fail_publish(*_args, **_kwargs):
        raise RuntimeError("transport unavailable")

    monkeypatch.setattr(runtime.transport, "publish_action", fail_publish)
    with caplog.at_level("WARNING", logger=teleop.logger.name):
        for now in (1.0, 1.05, 1.1):
            assert not teleop.step_teleop(_config(), runtime, _session(), now=now)
    messages = [r.getMessage() for r in caplog.records if r.name == teleop.logger.name]
    # The same kind (only the error value changed) is throttled; the new failure is not.
    assert messages == [
        "Teleop: right_arm held: IK position error 0.0453 m",
        "Dropped teleop tick: teleop action publish failed: transport unavailable",
    ]


def test_fault_kinds_keep_joint_names_exception_types_and_empty_messages(
    monkeypatch, caplog
) -> None:
    """Codex review round 3: joint1/joint2, ValueError/RuntimeError and a bare exception
    must not be merged into one throttled kind (or dropped)."""
    state = teleop.TeleopExecutionState()
    with caplog.at_level("WARNING", logger=teleop.logger.name):
        teleop._report_fault(state, "left_arm held: IK limit: left_arm.joint1=1.6 outside", 1.0)
        teleop._report_fault(state, "left_arm held: IK limit: left_arm.joint2=1.7 outside", 1.1)
        teleop._report_fault(state, "left_arm held: IK limit: left_arm.joint2=1.8 outside", 1.2)
    assert [r.getMessage() for r in caplog.records] == [
        "Teleop: left_arm held: IK limit: left_arm.joint1=1.6 outside",
        "Teleop: left_arm held: IK limit: left_arm.joint2=1.7 outside",
    ]

    client = _Client([TeleopResult.from_command(QposCommand(np.zeros(4)))] * 4)
    runtime = _runtime(client)
    monkeypatch.setattr(teleop, "forward_canonical_eef", lambda *_args: np.zeros(16))
    errors = iter((ValueError("bad input"), RuntimeError("bad input"), ValueError("bad input")))

    def fail_publish(*_args, **_kwargs):
        raise next(errors)

    monkeypatch.setattr(runtime.transport, "publish_action", fail_publish)
    caplog.clear()
    with caplog.at_level("WARNING", logger=teleop.logger.name):
        for now in (2.0, 2.05, 2.1):
            assert not teleop.step_teleop(_config(), runtime, _session(), now=now)

        def bare_failure(*_args, **_kwargs):
            raise AssertionError()

        monkeypatch.setattr(teleop, "validate_joint_positions", bare_failure)
        assert not teleop.step_teleop(_config(), runtime, _session(), now=2.15)
    # The wrapped ValueError and RuntimeError are separate kinds (the third tick repeats
    # the first and is throttled); the bare AssertionError is logged by its repr.
    assert [r.getMessage() for r in caplog.records if r.name == teleop.logger.name] == [
        "Dropped teleop tick: teleop action publish failed: bad input",
        "Dropped teleop tick: teleop action publish failed: bad input",
        "Dropped teleop tick: AssertionError()",
    ]
    assert runtime.teleop_execution.last_fault == "AssertionError()"


def _kind_count(messages: list[tuple[str, str, float]]) -> int:
    """Log each (message, error_type, now) and count the warnings it produced."""
    state = teleop.TeleopExecutionState()
    logged = []
    original = teleop.logger.warning
    teleop.logger.warning = lambda *args: logged.append(args)
    try:
        for message, error_type, now in messages:
            teleop._report_fault(state, message, now, error_type=error_type)
    finally:
        teleop.logger.warning = original
    return len(logged)


def test_fault_kinds_ignore_addresses_and_array_padding() -> None:
    """Codex review round 4: a hex address or numpy padding must not make every
    repeat of one failure a new kind."""
    assert _kind_count(
        [
            ("teleop IK failed: solver <Solver object at 0x7f3a2b10> diverged", "", 1.0),
            ("teleop IK failed: solver <Solver object at 0x7f3a2c58> diverged", "", 1.03),
        ]
    ) == 1
    first, second = (str(np.array([0.01, value] * 7)) for value in (0.02, 0.02001))
    assert first.replace(" ", "") != second.replace(" ", "")  # padding really differs
    assert _kind_count([(f"bad qpos {first}", "", 1.0), (f"bad qpos {second}", "", 1.03)]) == 1
    # numpy prints whole floats as "1." and repr(np.float64) as "np.float64(1.0)".
    assert _kind_count([("err [1. 0.]", "", 1.0), ("err [1.5 0.]", "", 1.03)]) == 1


def test_fault_kinds_follow_the_implicit_exception_context() -> None:
    def raised(context: Exception) -> BaseException:
        try:
            try:
                raise context
            except Exception:
                raise RuntimeError("transport unavailable")
        except RuntimeError as error:
            return error

    value, os_error = raised(ValueError("x")), raised(OSError("y"))
    assert teleop._error_types(value) == "RuntimeError<-ValueError"
    assert teleop._error_types(os_error) == "RuntimeError<-OSError"
    suppressed = RuntimeError("explicit")
    suppressed.__context__, suppressed.__suppress_context__ = ValueError(), True
    assert teleop._error_types(suppressed) == "RuntimeError"
    cyclic = RuntimeError("a")
    cyclic.__context__ = ValueError("b")
    cyclic.__context__.__context__ = cyclic
    assert teleop._error_types(cyclic) == "RuntimeError<-ValueError"


def test_an_exception_whose_str_raises_does_not_escape_the_tick(monkeypatch, caplog) -> None:
    class Unprintable(Exception):
        def __str__(self) -> str:
            raise TypeError("no str")

        def __repr__(self) -> str:
            raise TypeError("no repr")

    client = _Client([TeleopResult.from_command(QposCommand(np.zeros(4)))])
    runtime = _runtime(client)
    monkeypatch.setattr(teleop, "forward_canonical_eef", lambda *_args: np.zeros(16))

    def unprintable(*_args, **_kwargs):
        raise Unprintable()

    monkeypatch.setattr(teleop, "validate_joint_positions", unprintable)
    with caplog.at_level("WARNING", logger=teleop.logger.name):
        assert not teleop.step_teleop(_config(), runtime, _session(), now=1.0)
    assert runtime.teleop_execution.last_fault == "<unprintable Unprintable>"
    assert [r.getMessage() for r in caplog.records] == [
        "Dropped teleop tick: <unprintable Unprintable>"
    ]


def test_fault_warnings_have_an_overall_budget_and_summarize_the_excess(caplog) -> None:
    """Whatever the kind key misses, a per-tick changing message cannot flood the log;
    over-budget faults (Codex round 5: even one competing with the flood every tick)
    are summarized with their counts once the window ends."""
    state = teleop.TeleopExecutionState()
    with caplog.at_level("WARNING", logger=teleop.logger.name):
        for window in range(3):
            for tick in range(30):  # 30 Hz: 5 unstable kinds, then one real fault
                now = 1.0 + window + tick / 30
                if tick < 5:
                    teleop._report_fault(state, f"unstable tok{window}x{tick}", now)
                else:
                    teleop._report_fault(state, "transport unavailable", now)
        teleop._flush_fault_window(state, 4.0)
    messages = [r.getMessage() for r in caplog.records]
    summaries = [m for m in messages if m.startswith("Teleop faults over the log budget")]
    # The summary at 2.0 counts as logging the fault, so its own 1 s throttle skips
    # window 2; window 3's repeats are summarized at 4.0. Never more than budget + 1
    # lines per window.
    assert summaries == [
        "Teleop faults over the log budget: Teleop: transport unavailable (x25)",
        "Teleop faults over the log budget: Teleop: transport unavailable (x25)",
    ]
    assert len(messages) == 3 * teleop._FAULT_LOG_BUDGET + 2


def test_a_one_tick_fault_over_budget_is_summarized_after_recovery(
    monkeypatch, caplog
) -> None:
    state = teleop.TeleopExecutionState()
    for tick in range(teleop._FAULT_LOG_BUDGET):
        teleop._report_fault(state, f"unstable tok{tick}", 1.0 + tick / 30)
    caplog.clear()
    with caplog.at_level("WARNING", logger=teleop.logger.name):
        teleop._report_fault(state, "right_arm held: IK position error 0.05 m", 1.2)
        assert caplog.records == []
        # Recovered: the next ticks publish normally; the window still ends.
        client = _Client([TeleopResult.from_command(QposCommand(np.zeros(4)))])
        runtime = _runtime(client)
        runtime.teleop_execution.fault_logged_at = state.fault_logged_at
        runtime.teleop_execution.fault_window_start = state.fault_window_start
        runtime.teleop_execution.fault_window_logged = state.fault_window_logged
        runtime.teleop_execution.faults_pending = state.faults_pending
        monkeypatch.setattr(teleop, "forward_canonical_eef", lambda *_args: np.zeros(16))
        assert teleop.step_teleop(_config(), runtime, _session(), now=2.1)
    assert [r.getMessage() for r in caplog.records] == [
        "Teleop faults over the log budget: "
        "Teleop: right_arm held: IK position error 0.05 m (x1)"
    ]


def test_a_failing_fault_report_never_escapes_the_tick(monkeypatch) -> None:
    """Codex round 5: a raising log handler (or __cause__ property) must not stop the
    control loop."""
    client = _Client([TeleopResult.from_command(QposCommand(np.zeros(4)))])
    runtime = _runtime(client)
    monkeypatch.setattr(teleop, "forward_canonical_eef", lambda *_args: np.zeros(16))

    def fail_publish(*_args, **_kwargs):
        raise RuntimeError("transport unavailable")

    def broken_log(*_args, **_kwargs):
        raise OSError("log disk full")

    monkeypatch.setattr(runtime.transport, "publish_action", fail_publish)
    monkeypatch.setattr(teleop.logger, "warning", broken_log)
    assert not teleop.step_teleop(_config(), runtime, _session(), now=1.0)
    # Round 7: logging itself never raises any more, so the real fault is kept.
    assert "transport unavailable" in runtime.teleop_execution.last_fault
    assert runtime.teleop_execution.condition is teleop.TeleopExecutionCondition.REJECTED


def test_a_full_kind_table_keeps_recent_kinds_throttled(caplog) -> None:
    """Codex round 5: reaching the kind cap must not reset a recent kind's throttle."""
    state = teleop.TeleopExecutionState()
    for index in range(teleop._FAULT_KINDS_MAX - 1):
        teleop._mark_fault_logged(state, f"old kind {index}", 0.0)
    with caplog.at_level("WARNING", logger=teleop.logger.name):
        teleop._report_fault(state, "recent fault", 16.1)
        for index in range(3):
            teleop._report_fault(state, f"new kind tok{index}", 16.2 + index / 30)
        teleop._report_fault(state, "recent fault", 17.0)
    messages = [r.getMessage() for r in caplog.records]
    assert messages.count("Teleop: recent fault") == 1
    assert len(state.fault_logged_at) <= teleop._FAULT_KINDS_MAX


def test_a_failing_summary_log_does_not_stall_the_control_loop(monkeypatch) -> None:
    """Codex round 6: the window must advance even if logging the summary raises."""
    client = _Client([TeleopResult.from_command(QposCommand(np.zeros(4)))] * 3)
    runtime = _runtime(client)
    state = runtime.teleop_execution
    state.faults_pending = {"kind": ("Teleop: something", 3)}
    state.fault_window_start = 0.0
    monkeypatch.setattr(teleop, "forward_canonical_eef", lambda *_args: np.zeros(16))

    def broken_log(*_args, **_kwargs):
        raise OSError("log disk full")

    monkeypatch.setattr(teleop.logger, "warning", broken_log)
    published = [teleop.step_teleop(_config(), runtime, _session(), now=t) for t in (2.0, 2.1, 2.2)]
    assert all(result is not None for result in published)
    assert state.faults_pending == {}


def test_commands_never_run_more_than_the_lead_ahead_of_the_measured_arm() -> None:
    from robots.safety import limit_toward_measured

    runtime = _runtime(_Client([]))
    runtime.robot.joint_position_limits = _unit_limits(runtime)
    grippers = list(runtime.robot.gripper_indices)
    measured = np.zeros(runtime.robot.total_action_dim, dtype=np.float32)
    command = np.full_like(measured, 0.4)
    out = limit_toward_measured(runtime.robot, command, measured, lead=0.15)
    joints = [i for i in range(out.size) if i not in grippers]
    np.testing.assert_allclose(out[joints], 0.15)
    np.testing.assert_allclose(out[grippers], 0.4)  # grippers are not arm joints


def _unit_limits(runtime):
    return {
        group.name: {name: (0.0, 1.0) for name in group.joint_names}
        for group in runtime.robot.actuator_groups
    }


def _gate_case(monkeypatch, *, previous, measured, solved, active=(True, False), fk_offset=None):
    """One EEF tick on the 2 x (1 joint + gripper) test robot with [0, 1] limits."""
    target = np.asarray([0, 0, 0, 1, 0, 0, 0, 0.5] * 2, dtype=np.float32)
    client = _Client([TeleopResult.from_command(CanonicalEefCommand(target, active))])
    runtime = _runtime(client)
    runtime.robot.joint_position_limits = _unit_limits(runtime)
    runtime.transport.qpos = np.asarray(measured, dtype=np.float32)
    state = runtime.teleop_execution
    state.last_safe_qpos = np.asarray(previous, dtype=np.float32)
    tracked = target.copy()
    if fk_offset is not None:
        tracked[: fk_offset.size] += fk_offset
    monkeypatch.setattr(teleop, "forward_canonical_eef", lambda *_args: tracked.copy())
    monkeypatch.setattr(
        teleop, "solve_canonical_eef", lambda *_a, **_k: np.asarray(solved, dtype=np.float32)
    )
    return runtime, state


def test_a_held_arm_too_far_from_its_last_command_stops_where_it_is(monkeypatch) -> None:
    """Codex rounds 7 and 9: a held arm's last command 0.25 rad from the arm is past the
    0.15 rad lead. Clipping it would be a new, unchecked target: the arm stops instead."""
    runtime, state = _gate_case(
        monkeypatch, previous=[0.0, 0.5, 0.40, 0.5], measured=[0.0, 0.5, 0.15, 0.5],
        solved=[0.05, 0.5, 0.9, 0.5],
    )
    state.max_command_lead_rad = 0.15
    assert teleop.step_teleop(_config(), runtime, _session(), now=1.0)
    np.testing.assert_allclose(runtime.transport.published[0][1], [0.05, 0.5, 0.15, 0.5], atol=1e-6)
    assert "right_arm stopped where it is" in state.last_fault


def test_a_joint_never_ends_deeper_in_the_margin_band_than_measured(monkeypatch) -> None:
    """Codex round 7: previous 0.02, measured 0.06, IK 0.01 published 0.02, deeper
    into the 5 deg band at the 0 limit than the joint really is."""
    runtime, state = _gate_case(
        monkeypatch, previous=[0.02, 0.5, 0.5, 0.5], measured=[0.06, 0.5, 0.5, 0.5],
        solved=[0.01, 0.5, 0.5, 0.5],
    )
    state.command_limit_margin_rad = 0.0872665
    assert teleop.step_teleop(_config(), runtime, _session(), now=1.0)
    assert runtime.transport.published[0][1][0] == pytest.approx(0.06)


class _StubClearance:
    """Arm i is unsafe whenever its joint command is above ``bad_above[i]``."""

    def __init__(self, bad_above):
        self.bad_above = bad_above
        self.calls = []

    def violations(
        self, _solver, command, measured, arm_joints, fixed=(), holding=(), previous=None
    ):
        self.calls.append(np.asarray(command).copy())
        return [
            (i, "too low")
            for i, joints in enumerate(arm_joints)
            if i not in fixed and float(np.max(command[joints])) > self.bad_above[i]
        ]


def test_a_held_arm_whose_last_command_turned_unsafe_stops_where_it_is(monkeypatch) -> None:
    """Codex round 7: the held (or idle) arm's last command was re-published without a
    check; an earlier recovery command can be unsafe against newer feedback."""
    import core.app.handlers.io as io

    monkeypatch.setattr(io, "ensure_ik_solver", lambda *_args: object())
    runtime, state = _gate_case(
        monkeypatch, previous=[0.0, 0.5, 0.40, 0.5], measured=[0.0, 0.5, 0.20, 0.5],
        solved=[0.05, 0.5, 0.9, 0.5],
    )
    state.clearance = _StubClearance([1.0, 0.35])
    assert teleop.step_teleop(_config(), runtime, _session(), now=1.0)
    np.testing.assert_allclose(runtime.transport.published[0][1], [0.05, 0.5, 0.20, 0.5], atol=1e-6)
    assert "right_arm stopped where it is: too low" in state.last_fault


def test_a_moving_arm_falls_back_to_its_last_command_then_to_a_stop(monkeypatch) -> None:
    import core.app.handlers.io as io

    monkeypatch.setattr(io, "ensure_ik_solver", lambda *_args: object())
    # The new command (0.5) is unsafe, the last one (0.3) is fine: held there.
    runtime, state = _gate_case(
        monkeypatch, previous=[0.30, 0.5, 0.5, 0.5], measured=[0.25, 0.5, 0.5, 0.5],
        solved=[0.9, 0.5, 0.5, 0.5],
    )
    state.clearance = _StubClearance([0.35, 1.0])
    # Held exactly at its last command: nothing new to publish, the client re-anchors.
    assert teleop.step_teleop(_config(), runtime, _session(), now=1.0) is None
    assert runtime.transport.published == []
    np.testing.assert_allclose(state.clearance.calls[-1], [0.30, 0.5, 0.5, 0.5], atol=1e-6)
    assert state.rebase_arms == (True, False)
    # Both unsafe: it stops at the measured joint, and the client re-anchors it.
    runtime, state = _gate_case(
        monkeypatch, previous=[0.40, 0.5, 0.5, 0.5], measured=[0.25, 0.5, 0.5, 0.5],
        solved=[0.9, 0.5, 0.5, 0.5],
    )
    state.clearance = _StubClearance([0.35, 1.0])
    assert teleop.step_teleop(_config(), runtime, _session(), now=1.0)
    np.testing.assert_allclose(runtime.transport.published[0][1], [0.25, 0.5, 0.5, 0.5], atol=1e-6)
    assert state.rebase_arms == (True, False)


def test_when_every_arm_is_held_an_unsafe_last_command_is_still_replaced(monkeypatch) -> None:
    import core.app.handlers.io as io

    monkeypatch.setattr(io, "ensure_ik_solver", lambda *_args: object())
    # The only active arm misses its target by 1 m (held), and its last command is unsafe.
    runtime, state = _gate_case(
        monkeypatch, previous=[0.40, 0.5, 0.5, 0.5], measured=[0.25, 0.5, 0.5, 0.5],
        solved=[0.45, 0.5, 0.5, 0.5], fk_offset=np.asarray([1.0, 0, 0]),
    )
    state.clearance = _StubClearance([0.35, 1.0])
    assert teleop.step_teleop(_config(), runtime, _session(), now=1.0)
    np.testing.assert_allclose(runtime.transport.published[0][1], [0.25, 0.5, 0.5, 0.5], atol=1e-6)
    # Nothing unsafe and nothing moving: nothing new is published.
    runtime, state = _gate_case(
        monkeypatch, previous=[0.30, 0.5, 0.5, 0.5], measured=[0.25, 0.5, 0.5, 0.5],
        solved=[0.45, 0.5, 0.5, 0.5], fk_offset=np.asarray([1.0, 0, 0]),
    )
    state.clearance = _StubClearance([0.35, 1.0])
    assert teleop.step_teleop(_config(), runtime, _session(), now=1.0) is None
    assert runtime.transport.published == []


def test_the_follow_summary_says_what_limits_the_arm(monkeypatch, caplog) -> None:
    runtime, state = _gate_case(
        monkeypatch, previous=[0.40, 0.5, 0.5, 0.5], measured=[0.25, 0.5, 0.5, 0.5],
        solved=[0.9, 0.5, 0.5, 0.5],
    )
    state.max_command_lead_rad = 0.20
    with caplog.at_level("INFO", logger=teleop.logger.name):
        assert teleop.step_teleop(_config(), runtime, _session(), now=1.0)
    lines = [r.getMessage() for r in caplog.records if "Teleop follow" in r.getMessage()]
    assert len(lines) == 1
    # Step cap: 0.40 -> 0.50. Lead cap: 0.25 + 0.20 = 0.45, which is what was published.
    assert "ticks=1 step_capped=1 lead_capped=1 max_lead=0.200 rad (left_arm.l0)" in lines[0]
    assert state.follow_ticks == 0


def _idle_case(monkeypatch, result, previous, measured):
    client = _Client([result])
    runtime = _runtime(client)
    runtime.robot.joint_position_limits = _unit_limits(runtime)
    runtime.transport.qpos = np.asarray(measured, dtype=np.float32)
    state = runtime.teleop_execution
    state.last_safe_qpos = np.asarray(previous, dtype=np.float32)
    monkeypatch.setattr(teleop, "forward_canonical_eef", lambda *_args: np.zeros(16))
    import core.app.handlers.io as io

    monkeypatch.setattr(io, "ensure_ik_solver", lambda *_args: object())
    return runtime, state


_NO_COMMAND = {
    "idle": lambda: TeleopResult.idle(),
    "rejected": lambda: TeleopResult.rejected("input is stale"),
    "lost": lambda: TeleopClientError("WebXR frame lost"),
}


@pytest.mark.parametrize("kind", sorted(_NO_COMMAND))
def test_ticks_without_a_command_still_check_the_held_command(monkeypatch, kind) -> None:
    """Codex round 8: idle, rejected and lost-input ticks returned without any check,
    while the SDK kept driving the arm to the last command."""
    runtime, state = _idle_case(
        monkeypatch, _NO_COMMAND[kind](), [0.40, 0.5, 0.5, 0.5], [0.20, 0.5, 0.5, 0.5]
    )

    class _Clearance(_StubClearance):
        def deeper(self, *_args):
            return False

    state.clearance = _Clearance([0.35, 1.0])
    published = teleop.step_teleop(_config(), runtime, _session(), now=1.0)
    assert published is not None
    np.testing.assert_allclose(runtime.transport.published[0][1], [0.20, 0.5, 0.5, 0.5], atol=1e-6)
    assert "left_arm stopped where it is: too low" in state.last_fault
    np.testing.assert_allclose(state.last_safe_qpos, [0.20, 0.5, 0.5, 0.5], atol=1e-6)


@pytest.mark.parametrize("kind", sorted(_NO_COMMAND))
def test_a_safe_hold_publishes_nothing_and_ignores_encoder_noise(monkeypatch, kind) -> None:
    runtime, state = _idle_case(
        monkeypatch, _NO_COMMAND[kind](), [0.40, 0.5, 0.5, 0.5], [0.401, 0.5, 0.5, 0.5]
    )
    state.max_command_lead_rad = 0.30
    state.clearance = _StubClearance([1.0, 1.0])
    assert teleop.step_teleop(_config(), runtime, _session(), now=1.0) is None
    assert runtime.transport.published == []


def test_a_hold_never_moves_an_arm_toward_a_far_away_last_command(monkeypatch) -> None:
    """Blocked, or moved by something else: it stops at the measured joint, not 0.30 rad
    toward the old target as the lead clip alone would."""
    runtime, state = _idle_case(
        monkeypatch, TeleopResult.idle(), [0.90, 0.5, 0.5, 0.5], [0.20, 0.5, 0.5, 0.5]
    )
    state.max_command_lead_rad = 0.30
    assert teleop.step_teleop(_config(), runtime, _session(), now=1.0) is not None
    np.testing.assert_allclose(runtime.transport.published[0][1], [0.20, 0.5, 0.5, 0.5], atol=1e-6)
    assert "left_arm stopped where it is" in state.last_fault


def test_a_hold_before_any_command_publishes_nothing(monkeypatch) -> None:
    runtime, state = _idle_case(
        monkeypatch, TeleopResult.idle(), [0.0, 0.0, 0.0, 0.0], [0.5, 0.5, 0.5, 0.5]
    )
    state.last_safe_qpos = None
    state.clearance = _StubClearance([0.0, 0.0])
    assert teleop.step_teleop(_config(), runtime, _session(), now=1.0) is None
    assert runtime.transport.published == []


def test_a_dropped_tick_still_checks_the_held_command(monkeypatch) -> None:
    runtime, state = _idle_case(
        monkeypatch, RuntimeError("client bug"), [0.90, 0.5, 0.5, 0.5], [0.20, 0.5, 0.5, 0.5]
    )
    state.max_command_lead_rad = 0.30
    assert teleop.step_teleop(_config(), runtime, _session(), now=1.0) is not None
    np.testing.assert_allclose(runtime.transport.published[0][1], [0.20, 0.5, 0.5, 0.5], atol=1e-6)


def test_a_stop_is_published_however_small_it_is(monkeypatch) -> None:
    """Codex round 9: the arm rose 0.004 rad out of the band, the last command was refused
    and the stop chosen, but the noise deadband dropped it, and the SDK kept driving down."""
    for result in (TeleopResult.idle(), TeleopResult.rejected("stale")):
        runtime, state = _idle_case(
            monkeypatch, result, [0.40, 0.5, 0.5, 0.5], [0.397, 0.5, 0.5, 0.5]
        )
        state.clearance = _StubClearance([0.398, 1.0])
        assert teleop.step_teleop(_config(), runtime, _session(), now=1.0) is not None
        np.testing.assert_allclose(
            runtime.transport.published[0][1], [0.397, 0.5, 0.5, 0.5], atol=1e-6
        )
    # The same through the all-arms-held EEF path.
    runtime, state = _gate_case(
        monkeypatch, previous=[0.40, 0.5, 0.5, 0.5], measured=[0.397, 0.5, 0.5, 0.5],
        solved=[0.45, 0.5, 0.5, 0.5], fk_offset=np.asarray([1.0, 0, 0]),
    )
    import core.app.handlers.io as io

    monkeypatch.setattr(io, "ensure_ik_solver", lambda *_args: object())
    state.clearance = _StubClearance([0.398, 1.0])
    assert teleop.step_teleop(_config(), runtime, _session(), now=1.0) is not None
    np.testing.assert_allclose(runtime.transport.published[0][1], [0.397, 0.5, 0.5, 0.5], atol=1e-6)


def _stop_case(monkeypatch, results, solved):
    """A left arm stopped at 0.3 by a clearance check refusing targets above 0.35."""
    import core.app.handlers.io as io

    runtime, state = _gate_case(
        monkeypatch, previous=[0.5, 0.5, 0.5, 0.5], measured=[0.3, 0.5, 0.5, 0.5], solved=solved
    )
    runtime.teleop_client = _Client(results)
    monkeypatch.setattr(io, "ensure_ik_solver", lambda *_args: object())
    state.clearance = _StubClearance([0.35, 1.0])
    return runtime, state


def _eef_result(active):
    target = np.asarray([0, 0, 0, 1, 0, 0, 0, 0.5] * 2, dtype=np.float32)
    return TeleopResult.from_command(CanonicalEefCommand(target, active))


def _left_targets(runtime):
    return [float(action[0]) for _, action in runtime.transport.published]


def test_a_stopped_arm_takes_no_command_until_the_operator_engages_it_again(monkeypatch) -> None:
    """Codex round 10: each accepted command re-armed the stop, so stops alternating with
    tiny accepted commands walked the target down. Only a new engagement re-arms it."""
    on, off = (True, False), (False, False)
    runtime, state = _stop_case(
        monkeypatch, [_eef_result(a) for a in (on, on, on, off, off, on)], [0.32, 0.5, 0.5, 0.5]
    )
    for i in range(3):
        teleop.step_teleop(_config(), runtime, _session(), now=1.0 + i / 30)
    assert state.halted == [True, False]
    assert _left_targets(runtime) == pytest.approx([0.3] * 3)  # stopped; commands ignored
    assert state.rebase_arms == (True, False) and "left_arm is stopped" in state.last_fault
    # Releasing alone does not re-arm it; the rising edge of the next engagement does.
    teleop.step_teleop(_config(), runtime, _session(), now=1.2)
    teleop.step_teleop(_config(), runtime, _session(), now=1.3)
    assert state.halted == [True, False]
    assert _left_targets(runtime)[-1] == pytest.approx(0.3)
    teleop.step_teleop(_config(), runtime, _session(), now=1.4)
    assert state.halted == [False, False]
    assert _left_targets(runtime)[-1] == pytest.approx(0.32)


def test_an_arm_held_on_the_clearance_is_re_anchored_at_its_command(monkeypatch) -> None:
    """2026-11-06: both arms sat 9.6 cm apart (inside the 10 cm band) and every command
    was refused for 74 s. A held arm was re-anchored at its measured pose, which rested a
    little deeper than its command, so every new target started deeper and was refused.
    A clearance hold re-anchors the pose at the kept command; the gripper stays measured."""
    import core.app.handlers.io as io

    monkeypatch.setattr(io, "ensure_ik_solver", lambda *_args: object())
    runtime, state = _gate_case(
        monkeypatch, previous=[0.30, 0.2, 0.5, 0.5], measured=[0.33, 0.7, 0.5, 0.5],
        solved=[0.40, 0.5, 0.5, 0.5],
    )
    state.clearance = _StubClearance([0.35, 1.0])
    teleop.step_teleop(_config(), runtime, _session(), now=1.0)
    assert "left_arm held: too low" in state.last_fault and not state.halted[0]
    assert state.rebase_arms == (True, False) and state.gate_clearance_held == [True, False]
    monkeypatch.setattr(  # FK: x = J1 of each arm, gripper = its gripper entry
        teleop,
        "forward_canonical_eef",
        lambda _c, _r, q: np.r_[q[0], 0, 0, 1, 0, 0, 0, q[1], q[2], 0, 0, 1, 0, 0, 0, q[3]],
    )
    measured = np.tile(np.asarray([0.33, 0, 0, 1, 0, 0, 0, 0.7], dtype=np.float32), 2)
    anchor = teleop._clearance_anchor_eef(_config(), runtime, state, measured)
    assert anchor[0] == pytest.approx(float(state.last_safe_qpos[0]))  # the kept command
    assert anchor[7] == pytest.approx(0.7)  # gripper: measured
    np.testing.assert_array_equal(anchor[8:], measured[8:])  # the other arm: measured


def test_a_stopped_arm_resumes_by_itself_once_it_rests_on_its_stop(monkeypatch) -> None:
    """2026-11-06: a right arm stopped near the left one stayed stopped for 87 s; the
    operator never did the two 1 s grip long-presses. An engaged arm resting within
    _HALT_SETTLE_RAD of its stop for _HALT_RESUME_S resumes from where it is."""
    runtime, state = _stop_case(monkeypatch, [_eef_result((True, False))] * 40, [0.32, 0.5, 0.5, 0.5])
    teleop.step_teleop(_config(), runtime, _session(), now=1.0)
    assert state.halted == [True, False]
    times = [1.0 + i / 30 for i in range(1, 30)]
    resumed_at = None
    for now in times:
        teleop.step_teleop(_config(), runtime, _session(), now=now)
        if resumed_at is None and not state.halted[0]:
            resumed_at = now
    # First still tick seen at 1.033, so it resumes 0.5 s after that, not before.
    assert resumed_at is not None and 1.0 + 0.5 <= resumed_at <= 1.0 + 0.5 + 2 / 30 + 1e-9
    assert _left_targets(runtime)[0] == pytest.approx(0.3)
    assert _left_targets(runtime)[-1] == pytest.approx(0.32)


def test_a_stopped_arm_that_is_not_still_stays_stopped(monkeypatch) -> None:
    """Blocked or sagging (measured away from its stop command): no automatic resume."""
    runtime, state = _stop_case(monkeypatch, [_eef_result((True, False))] * 40, [0.32, 0.5, 0.5, 0.5])
    teleop.step_teleop(_config(), runtime, _session(), now=1.0)
    assert state.halted == [True, False]
    for i in range(1, 40):
        q = np.asarray(runtime.transport.qpos, dtype=np.float32).copy()
        q[0] = 0.33  # 0.03 rad off its stop
        runtime.transport.qpos = q
        teleop.step_teleop(_config(), runtime, _session(), now=1.0 + i / 30)
    assert state.halted[0]


def test_a_stopped_arm_refused_again_stops_everything_until_arm_is_cycled(monkeypatch) -> None:
    """Codex round 10: a latched arm kept a refused target, exempt from the check. With
    no other way out left, every arm stops and nothing more is published."""
    runtime, state = _stop_case(monkeypatch, [_eef_result((True, False))], [0.32, 0.5, 0.5, 0.5])
    assert teleop.step_teleop(_config(), runtime, _session(), now=1.0) is not None
    assert state.halted == [True, False] and not state.halted_all
    runtime.transport.qpos = np.asarray([0.31, 0.5, 0.48, 0.5], dtype=np.float32)
    state.clearance.bad_above = [0.25, 1.0]  # the kept 0.3 is refused now
    runtime.teleop_client = _Client([TeleopResult.idle()] * 3)
    assert teleop.step_teleop(_config(), runtime, _session(), now=1.1) is not None
    np.testing.assert_allclose(
        runtime.transport.published[-1][1], [0.31, 0.5, 0.48, 0.5], atol=1e-6
    )
    assert "all arms stopped" in state.halted_all + state.last_fault
    count = len(runtime.transport.published)
    assert teleop.step_teleop(_config(), runtime, _session(), now=1.2) is None
    assert len(runtime.transport.published) == count and "turn ARM off" in state.last_fault
    # Nor through the path that re-checks a hold after a dropped tick.
    here = np.asarray([0.31, 0.5, 0.48, 0.5], dtype=np.float32)
    assert teleop._recheck_hold(_config(), runtime, state, here, here, 1.25, None) is None
    assert len(runtime.transport.published) == count
    # Turning ARM off and on clears it.
    teleop.reset_teleop(runtime)
    teleop._sync_stop_state(state, 2)
    assert state.halted == [False, False] and not state.halted_all


def test_a_stop_that_was_never_published_is_not_used_up(monkeypatch) -> None:
    """Codex round 10: the stop was recorded before validation and publication, so a
    failed publish left the arm with a used stop that never reached the robot."""
    runtime, state = _stop_case(
        monkeypatch, [_eef_result((True, False)), _eef_result((True, False))], [0.32, 0.5, 0.5, 0.5]
    )
    publish = runtime.transport.publish_action

    def fail(*_args, **_kwargs):
        raise RuntimeError("bus down")

    runtime.transport.publish_action = fail
    assert teleop.step_teleop(_config(), runtime, _session(), now=1.0) is None
    assert state.halted == [False, False]
    runtime.transport.publish_action = publish
    assert teleop.step_teleop(_config(), runtime, _session(), now=1.1) is not None
    assert _left_targets(runtime)[-1] == pytest.approx(0.3)
    assert state.halted == [True, False]


def test_a_sagging_joint_cannot_walk_a_qpos_target_into_the_margin_band(monkeypatch) -> None:
    """Codex round 11: the Qpos path had no last-command baseline for the margin band.
    Feedback 1 mrad below the last target, a request for 0: 0.08 walked to 0 in 80 ticks."""
    runtime, state = _gate_case(
        monkeypatch, previous=[0.08, 0.5, 0.5, 0.5], measured=[0.079, 0.5, 0.5, 0.5],
        solved=[0.08, 0.5, 0.5, 0.5],
    )
    state.command_limit_margin_rad = 0.0872665
    request = np.asarray([0.0, 0.5, 0.5, 0.5], dtype=np.float32)
    for k in range(80):
        runtime.teleop_client = _Client([TeleopResult.from_command(QposCommand(request))])
        teleop.step_teleop(_config(), runtime, _session(), now=1.0 + k / 30)
        target = runtime.transport.published[-1][1].copy()
        assert target[0] >= 0.08 - 1e-6, (k, target[0])
        target[0] -= 0.001
        runtime.transport.qpos = target
    # A joint really above the band still takes it, down to the band's edge.
    runtime.transport.qpos = np.asarray([0.3, 0.5, 0.5, 0.5], dtype=np.float32)
    state.last_safe_qpos = np.asarray([0.3, 0.5, 0.5, 0.5], dtype=np.float32)
    state.max_qpos_step = 0.5
    runtime.teleop_client = _Client([TeleopResult.from_command(QposCommand(request))])
    teleop.step_teleop(_config(), runtime, _session(), now=9.0)
    assert runtime.transport.published[-1][1][0] == pytest.approx(0.0872665)


def _flags(state):
    return state.follow_tick_step_capped, state.follow_tick_lead_capped


def test_follow_flags_name_the_limit_that_acted(monkeypatch) -> None:
    """Codex round 8: a clearance fallback read as lead_capped with the lead disabled,
    an all-held tick as step_capped, and Qpos commands inherited stale flags."""
    import core.app.handlers.io as io

    monkeypatch.setattr(io, "ensure_ik_solver", lambda *_args: object())
    # Clearance fallback, no lead configured: neither flag from the fallback itself.
    runtime, state = _gate_case(
        monkeypatch, previous=[0.30, 0.5, 0.5, 0.5], measured=[0.25, 0.5, 0.5, 0.5],
        solved=[0.32, 0.5, 0.5, 0.5],
    )
    state.clearance = _StubClearance([0.31, 1.0])
    teleop.step_teleop(_config(), runtime, _session(), now=1.0)
    assert _flags(state) == (False, False)
    # All arms held by the IK check: the step clip never ran.
    runtime, state = _gate_case(
        monkeypatch, previous=[0.30, 0.5, 0.5, 0.5], measured=[0.30, 0.5, 0.5, 0.5],
        solved=[0.9, 0.5, 0.5, 0.5], fk_offset=np.asarray([1.0, 0, 0]),
    )
    teleop.step_teleop(_config(), runtime, _session(), now=1.0)
    assert _flags(state) == (False, False)
    # Qpos command: stale flags are cleared, and a real step clip is seen.
    client = _Client(
        [
            TeleopResult.from_command(QposCommand(np.asarray([0.0, 0.5, 0.0, 0.5]))),
            TeleopResult.from_command(QposCommand(np.asarray([0.9, 0.5, 0.0, 0.5]))),
        ]
    )
    runtime = _runtime(client)
    state = runtime.teleop_execution
    runtime.transport.qpos = np.zeros(4, dtype=np.float32)
    monkeypatch.setattr(teleop, "forward_canonical_eef", lambda *_args: np.zeros(16))
    state.follow_tick_step_capped = state.follow_tick_lead_capped = True
    teleop.step_teleop(_config(), runtime, _session(), now=1.0)
    assert _flags(state) == (False, False)
    teleop.step_teleop(_config(), runtime, _session(), now=1.1)
    assert _flags(state) == (True, False)


def test_a_raising_log_handler_never_loses_a_published_action(monkeypatch) -> None:
    """Codex round 7: with one arm held, the post-publish fault log raised, and the
    tick reported nothing although the action had gone out."""
    runtime, state = _gate_case(
        monkeypatch, previous=[0.0, 0.5, 0.5, 0.5], measured=[0.0, 0.5, 0.5, 0.5],
        solved=[0.05, 0.5, 0.5, 0.5], active=(True, True),
        fk_offset=np.asarray([0, 0, 0, 0, 0, 0, 0, 0, 1.0, 0, 0]),
    )

    def broken_log(*_args, **_kwargs):
        raise OSError("log disk full")

    monkeypatch.setattr(teleop.logger, "warning", broken_log)
    published = teleop.step_teleop(_config(), runtime, _session(), now=1.0)
    assert published is not None and len(runtime.transport.published) == 1
    assert "right_arm held" in state.last_fault


@pytest.mark.parametrize(
    "command",
    ["web:select_mode:sim", "web:select_mode:manual", "web:tab_switch:manual", "web:tab_switch:debug"],
)
def test_console_cannot_leave_collect_while_arm_is_on(monkeypatch, command: str) -> None:
    """2026-11-06 17:19:28: a console reload pushed select_mode sim mid-teleop, which
    stopped teleop and left the ARM flag on (HOME then refused). Leaving COLLECT from
    the console is refused while ARM is on; nothing changes."""
    runtime = _runtime(_Client([]))
    session = _session()
    session.status = SessionStatus.RUNNING
    calls: list[str] = []
    monkeypatch.setattr(app_run, "collect_stop", lambda *_args: calls.append("save"))
    monkeypatch.setattr(app_run, "collect_stop_teleop", lambda *_args: calls.append("stop"))
    monkeypatch.setattr(control, "collect_stop", lambda *_args: calls.append("save"))
    monkeypatch.setattr(control, "collect_stop_teleop", lambda *_args: calls.append("stop"))

    app_run.handle_command(command, _config(), runtime, session)

    assert calls == []
    assert runtime.collection_teleop_armed is True
    assert runtime.collection_teleop_active is True
    assert runtime.teleop_execution.active is True
    assert session.mode is SessionMode.COLLECT
    assert session.status is SessionStatus.RUNNING
    assert session.last_error == app_run.COLLECT_MODE_LOCKED_ERROR


def test_console_mode_switch_works_after_arm_off(monkeypatch) -> None:
    runtime = _runtime(_Client([]))
    session = _session()

    def stop(*_args) -> None:
        runtime.collection_teleop_active = False
        runtime.teleop_execution.active = False

    monkeypatch.setattr(app_run, "collect_stop_teleop", stop)
    app_run.handle_command("web:select_mode:sim", _config(), runtime, session)
    assert session.mode is SessionMode.COLLECT  # refused while ARM on

    app_run.handle_command("web:collect_arm:off", _config(), runtime, session)
    assert runtime.collection_teleop_armed is False and session.mode is SessionMode.SELECT
    app_run.handle_command("web:select_mode:sim", _config(), runtime, session)
    assert session.mode is SessionMode.SIM
    assert session.last_error == ""


def test_console_may_reselect_collect_while_arm_is_on() -> None:
    runtime = _runtime(_Client([]))
    session = _session()
    app_run.handle_command("web:select_mode:collect", _config(), runtime, session)
    assert session.mode is SessionMode.COLLECT
    assert runtime.collection_teleop_active is True
    assert session.last_error == ""
