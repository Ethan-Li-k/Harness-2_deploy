"""EVA stops teleop, and every other real motion, when the node reports an arm fault.

2026-11-05 the right J1 was blocked, the SDK's stall protection locked that arm in
damping (it then rejects every command until the node restarts), and EVA, not told,
kept commanding both arms for 80 s while the damped arm sank. The node now puts every
non-online enabled arm in ``WireObservation.hardware_fault``. Teleop stops all arms
where they are, once, and publishes nothing until ARM goes off and on; HOME, replay,
policy chunks and rollback refuse to start or go on (``control.publish_action``).

The arm model trails its commands (measured != last command), and ARM off/on goes
through the public activate/deactivate calls.
"""

import logging

import numpy as np
import pytest

from core.app.handlers import control, teleop
from core.app.state import OutputTarget, SessionMode, SessionState, SessionStatus
from robots.safety import validate_joint_positions
from tests.teleop_client import test_robodojo_teleop_loop as loop_
from tests.teleop_client.test_robodojo_station import REAL_CFG, UPSTREAM_WS_FROM_XR

RATE = 30
FAULT = "right_arm=fault(关节 joint1 (CAN ID 1) 堵转: 力矩 -27.17Nm 已达上限 27.0Nm)"


class _FaultyTransport:
    """Each read moves the arms half way to the last command; records publishes."""

    def __init__(self, robot):
        self.q = np.asarray(robot.initial_qpos, dtype=np.float64).copy()
        self.target = self.q.copy()
        self.fault = ""
        self.published = []
        self.frozen = False  # a faulted, damped arm does not follow

    def get_latest_qpos(self):
        if not self.frozen:
            self.q = self.q + 0.5 * (self.target - self.q)
        return self.q.astype(np.float32)

    def publish_action(self, action, target=None):
        assert target == OutputTarget.REAL.value
        self.published.append(np.asarray(action, dtype=np.float32).copy())
        self.target = np.asarray(action, dtype=np.float64).copy()

    def hardware_fault(self):
        return self.fault

    # What ARM on/off asks of the transport.
    def supports_collection(self):
        return True

    def start_collection(self):
        pass

    def stop_collection(self):
        pass

    def reset_hil_control(self):
        pass

    def set_hil_relay_enabled(self, enabled):
        pass

    def has_sim_publishers(self):
        return False

    def record_collection_gripper_action(self, group_name, value):
        pass

    def create_rate(self, hz):
        return type("Rate", (), {"sleep": lambda self: None})()


@pytest.fixture()
def faulty():
    config, runtime, hand = loop_._make_loop(REAL_CFG)
    runtime.transport = _FaultyTransport(runtime.robot)
    hand.start = lambda: None
    hand.reset = lambda require_neutral=False: None
    session = SessionState()
    session.mode = SessionMode.COLLECT
    runtime.collection_teleop_armed = True
    runtime.teleop_execution.active = False
    loop_._restart(runtime, hand, "right")
    runtime.transport.q = np.asarray(runtime.robot.initial_qpos, dtype=np.float64).copy()
    runtime.transport.target = runtime.transport.q.copy()
    assert teleop.activate_teleop(config, runtime, session), session.last_error
    session.mode = SessionMode.COLLECT
    logging.disable(logging.WARNING)
    yield config, runtime, hand, session
    logging.disable(logging.NOTSET)


def _reach(hand, k, ticks=45):
    s = min(k / ticks, 1.0)
    hand.position["right"] = UPSTREAM_WS_FROM_XR.T @ (np.asarray([0.10, 0.0, 0.05]) * s)


def _tick(config, runtime, session, k):
    return teleop.step_teleop(config, runtime, session, now=k / RATE)


def _arm_off_on(config, runtime, session):
    teleop.deactivate_teleop(config, runtime, session)
    session.mode = SessionMode.COLLECT
    assert teleop.activate_teleop(config, runtime, session), session.last_error
    session.mode = SessionMode.COLLECT


def _arms(runtime):
    return np.concatenate(teleop._arm_joint_indices(runtime))


def _follow(config, runtime, hand, session, ticks):
    for k in range(1, ticks + 1):
        _reach(hand, k)
        _tick(config, runtime, session, k)


def test_a_reported_fault_stops_every_arm_where_it_is_once(faulty) -> None:
    config, runtime, hand, session = faulty
    transport, state = runtime.transport, runtime.teleop_execution
    _follow(config, runtime, hand, session, 15)
    last = transport.published[-1].copy()
    transport.fault = FAULT
    count = len(transport.published)

    stop = _tick(config, runtime, session, 16)

    assert stop is not None and len(transport.published) == count + 1
    measured = transport.q.astype(np.float32)  # what the stop tick read
    arms = _arms(runtime)
    np.testing.assert_allclose(stop.qpos[arms], measured[arms], atol=1e-6)
    assert np.abs(last[arms] - measured[arms]).max() > 1e-3  # the arm was really moving
    grippers = list(runtime.robot.gripper_indices)
    np.testing.assert_array_equal(stop.qpos[grippers], last[grippers])
    assert FAULT in state.halted_all and FAULT in state.last_fault
    for k in range(17, 60):  # the hand keeps moving, the fault stays
        _reach(hand, k)
        assert _tick(config, runtime, session, k) is None
    assert len(transport.published) == count + 1


def test_arm_off_and_on_cannot_resume_while_the_fault_lasts(faulty) -> None:
    config, runtime, hand, session = faulty
    transport, state = runtime.transport, runtime.teleop_execution
    _follow(config, runtime, hand, session, 10)
    transport.fault = FAULT
    _tick(config, runtime, session, 11)
    count = len(transport.published)
    _arm_off_on(config, runtime, session)
    for k in range(12, 30):
        _reach(hand, k)
        _tick(config, runtime, session, k)
    assert len(transport.published) == count + 1  # one more stop where it is, then nothing
    assert FAULT in state.halted_all
    transport.fault = ""  # the hardware node was restarted
    _tick(config, runtime, session, 30)
    assert len(transport.published) == count + 1  # still stopped until ARM off/on
    _arm_off_on(config, runtime, session)
    loop_._restart(runtime, hand, "right")
    transport.q = np.asarray(transport.q)  # keep where the arms are
    before = transport.q.copy()
    for k in range(31, 70):
        _reach(hand, k - 30)
        _tick(config, runtime, session, k)
    assert not state.halted_all
    assert len(transport.published) > count + 10
    assert np.abs(transport.q - before).max() > 0.01  # it follows again


def _sag(runtime, transport):
    lower = runtime.robot.joint_position_limits["right_arm"]["joint2"][0]
    j2 = 7 + runtime.robot.actuator_groups[1].joint_names.index("joint2")
    transport.frozen = True
    transport.q[j2] = lower - 0.2  # far outside the feedback tolerance
    return j2


def test_a_faulted_arm_sagging_past_its_limit_keeps_its_last_target(faulty) -> None:
    """Codex 14: clipping a reading 0.2 rad past the limit asked for 0.2 rad of motion."""
    config, runtime, hand, session = faulty
    transport = runtime.transport
    _follow(config, runtime, hand, session, 10)
    last = transport.published[-1].copy()
    j2 = _sag(runtime, transport)
    transport.fault = FAULT
    count = len(transport.published)

    stop = _tick(config, runtime, session, 11)

    assert stop is not None and len(transport.published) == count + 1
    validate_joint_positions(runtime.robot, stop.qpos)
    right, left = teleop._arm_joint_indices(runtime)[1], teleop._arm_joint_indices(runtime)[0]
    np.testing.assert_array_equal(stop.qpos[right], last[right])  # asks nothing new
    assert stop.qpos[j2] == last[j2]
    np.testing.assert_allclose(stop.qpos[left], transport.q[left], atol=1e-6)


def test_a_sagging_arm_without_any_target_gets_no_publish(faulty) -> None:
    config, runtime, hand, session = faulty
    transport, state = runtime.transport, runtime.teleop_execution
    _sag(runtime, transport)
    transport.fault = FAULT
    assert _tick(config, runtime, session, 1) is None
    assert transport.published == [] and FAULT in state.halted_all
    for k in range(2, 10):
        _reach(hand, k)
        _tick(config, runtime, session, k)
    assert transport.published == []


def test_a_fault_during_a_dropped_tick_still_stops(faulty) -> None:
    """Codex 14: the dropped-tick handler validated feedback first, which a sagging arm
    fails, so it skipped the stop."""
    config, runtime, hand, session = faulty
    transport, state = runtime.transport, runtime.teleop_execution
    _follow(config, runtime, hand, session, 10)
    last = transport.published[-1].copy()
    poll = hand.poll

    def failing_poll(context):
        _sag(runtime, transport)
        transport.q[teleop._arm_joint_indices(runtime)[0]] += 0.01  # the left arm is elsewhere
        transport.fault = FAULT
        raise RuntimeError("IK blew up")

    hand.poll = failing_poll
    count = len(transport.published)
    stop = _tick(config, runtime, session, 11)
    hand.poll = poll
    assert stop is not None and len(transport.published) == count + 1
    left, right = teleop._arm_joint_indices(runtime)
    np.testing.assert_array_equal(stop.qpos[right], last[right])
    # The healthy arm stops where it is read now, not at its (moving) last target.
    np.testing.assert_allclose(stop.qpos[left], transport.q.astype(np.float32)[left], atol=1e-6)
    assert np.abs(last[left] - transport.q[left]).max() > 1e-3
    assert FAULT in state.halted_all


def test_nothing_is_published_on_a_fault_once_teleop_is_inactive(faulty) -> None:
    config, runtime, hand, session = faulty
    transport, state = runtime.transport, runtime.teleop_execution
    _follow(config, runtime, hand, session, 2)
    transport.fault = FAULT
    count = len(transport.published)
    result = teleop._step_active_teleop(
        config, runtime, state, hand, 3 / RATE, still_active=lambda: False
    )
    assert result is None and len(transport.published) == count
    assert not state.halted_all  # a stop counts only once published


def test_home_and_every_other_real_motion_refuse_on_a_fault(faulty) -> None:
    """Codex 14: RESET/HOME, replay, chunks and rollback never looked at the fault."""
    config, runtime, hand, session = faulty
    transport = runtime.transport
    teleop.deactivate_teleop(config, runtime, session)
    transport.fault = FAULT
    count = len(transport.published)
    assert not control.reset_with_setup(config, runtime, session, OutputTarget.REAL)
    assert FAULT in session.last_error and "HOME/RESET refused" in session.last_error
    assert control.publish_action(runtime, transport.q.astype(np.float32), OutputTarget.REAL.value) is False
    chunk = np.repeat(transport.q[None].astype(np.float32), 3, axis=0)
    assert not control.publish_action_chunk(config, runtime, chunk, OutputTarget.REAL, session=session)
    assert len(transport.published) == count
    transport.fault = ""
    assert control.publish_action(runtime, transport.q.astype(np.float32), OutputTarget.REAL.value)
    assert len(transport.published) == count + 1


def test_a_fault_during_home_stops_the_trajectory(faulty, monkeypatch) -> None:
    config, runtime, hand, session = faulty
    transport = runtime.transport
    teleop.deactivate_teleop(config, runtime, session)
    transport.q[0] += 0.3  # some way from HOME: a multi-step trajectory
    monkeypatch.setattr(control, "poll_motion_commands", lambda *a, **k: False)
    published = transport.published
    original = transport.publish_action

    def publish(action, target=None):
        original(action, target)
        if len(published) == 3:
            transport.fault = FAULT

    transport.publish_action = publish
    count = len(published)
    assert not control.reset_with_setup(config, runtime, session, OutputTarget.REAL)
    assert len(published) == 3 and count == 0
    assert "HOME/RESET refused" in session.last_error


def test_transports_without_fault_reports_keep_working() -> None:
    """Fake stacks and other robots: no ``hardware_fault`` means none reported."""
    config, runtime, hand = loop_._make_loop(REAL_CFG)
    loop_._restart(runtime, hand, "right")
    assert not hasattr(runtime.transport, "hardware_fault")
    _reach(hand, 1)
    assert teleop._step_active_teleop(config, runtime, runtime.teleop_execution, hand, 1 / RATE) is not None
    assert control.hardware_fault(runtime) == ""


def test_a_stop_that_published_nothing_still_holds_after_the_fault_clears(faulty) -> None:
    """Codex 15: with no last target the halt was cleared on the next tick, so teleop
    resumed without ARM off/on once the fault and the feedback recovered."""
    config, runtime, hand, session = faulty
    transport, state = runtime.transport, runtime.teleop_execution
    home = transport.q.copy()
    _sag(runtime, transport)
    transport.fault = FAULT
    assert _tick(config, runtime, session, 1) is None and transport.published == []
    transport.fault, transport.frozen, transport.q = "", False, home.copy()  # recovered
    for k in range(2, 20):
        _reach(hand, k)
        assert _tick(config, runtime, session, k) is None
    assert transport.published == [] and FAULT in state.fault_latched
    _arm_off_on(config, runtime, session)
    _follow(config, runtime, hand, session, 10)
    assert transport.published and not state.fault_latched


def test_manual_moves_and_grippers_do_not_advance_on_a_dropped_publish(faulty, monkeypatch) -> None:
    """Codex 15: a manual SEND during a fault recorded its unsent target as reached, so
    the next SEND after recovery jumped from the real pose to it."""
    config, runtime, hand, session = faulty
    transport = runtime.transport
    teleop.deactivate_teleop(config, runtime, session)
    monkeypatch.setattr(control, "poll_motion_commands", lambda *a, **k: False)
    start = transport.q.astype(np.float32).copy()
    session.manual_real_qpos = start.copy()
    target = start.copy()
    target[0] += 0.4
    transport.fault = FAULT
    assert not control._publish_manual_real_qpos(config, runtime, session, target)
    np.testing.assert_array_equal(session.manual_real_qpos, start)
    assert transport.published == [] and "Manual move refused" in session.last_error
    locks = dict(session.gripper_locks)
    assert not control.apply_gripper_command(
        config, runtime, session, None, decide=lambda value: 1.0, lock=True, stream=False
    )
    assert session.gripper_locks == locks and transport.published == []
    assert not control.publish_real_action_with_preview(config, runtime, start, session=session)
    assert transport.published == []


def test_a_dropped_real_action_is_not_previewed_or_recorded(faulty, monkeypatch) -> None:
    config, runtime, hand, session = faulty
    transport = runtime.transport
    recorded = []
    monkeypatch.setattr(transport, "has_sim_publishers", lambda: True)  # SIM would assert
    monkeypatch.setattr(control, "record_executed_action", lambda *a, **k: recorded.append(a))
    transport.fault = FAULT
    action = transport.q.astype(np.float32)
    assert not control.publish_real_action_with_preview(config, runtime, action, session=session)
    assert transport.published == [] and recorded == []


def test_a_fault_reported_while_the_hand_is_polled_turns_the_command_into_the_stop(faulty) -> None:
    """Codex 16: the fault was checked only at the start of the tick; one reported during
    the poll or the IK solve still sent the moving command and counted it."""
    config, runtime, hand, session = faulty
    transport, state = runtime.transport, runtime.teleop_execution
    _follow(config, runtime, hand, session, 10)
    last = transport.published[-1].copy()
    poll = hand.poll

    def poll_then_fault(context):
        result = poll(context)
        transport.fault = FAULT
        return result

    hand.poll = poll_then_fault
    _reach(hand, 11)
    count, actions = len(transport.published), state.published_actions
    stop = _tick(config, runtime, session, 11)
    hand.poll = poll
    assert stop is not None and len(transport.published) == count + 1
    arms = _arms(runtime)
    measured = transport.q.astype(np.float32)  # the fresh reading the stop used
    np.testing.assert_allclose(stop.qpos[arms], measured[arms], atol=1e-6)
    grippers = list(runtime.robot.gripper_indices)
    np.testing.assert_array_equal(stop.qpos[grippers], last[grippers])
    np.testing.assert_array_equal(state.last_safe_qpos, stop.qpos)
    assert state.published_actions == actions + 1 and FAULT in state.fault_latched
    assert not state.motion_started or state.condition is teleop.TeleopExecutionCondition.REJECTED
    for k in range(12, 20):
        _reach(hand, k)
        assert _tick(config, runtime, session, k) is None
    assert len(transport.published) == count + 1


def test_a_fault_reported_while_a_hold_is_rechecked_stops(faulty, monkeypatch) -> None:
    config, runtime, hand, session = faulty
    transport, state = runtime.transport, runtime.teleop_execution
    _follow(config, runtime, hand, session, 10)
    gate = teleop._gate_command

    def gate_then_fault(*args, **kwargs):
        action, halts, notes, _ = gate(*args, **kwargs)
        transport.fault = FAULT
        return action, halts, notes, True  # would publish a correction

    monkeypatch.setattr(teleop, "_gate_command", gate_then_fault)
    raw = transport.get_latest_qpos()
    count = len(transport.published)
    stop = teleop._recheck_hold(config, runtime, state, raw, raw, 11 / RATE, None)
    assert stop is not None and len(transport.published) == count + 1
    arms = _arms(runtime)
    np.testing.assert_allclose(stop.qpos[arms], transport.q.astype(np.float32)[arms], atol=1e-6)
    assert FAULT in state.fault_latched


def test_a_gripper_fault_after_the_precheck_leaves_the_locks(faulty) -> None:
    """Codex 16: the lock changed before the publish was dropped."""
    config, runtime, hand, session = faulty
    transport = runtime.transport
    teleop.deactivate_teleop(config, runtime, session)
    read = transport.get_latest_qpos

    def read_then_fault():
        transport.fault = FAULT
        return read()

    transport.get_latest_qpos = read_then_fault
    session.gripper_locks = {"left_arm": 2.0}
    for lock in (True, False):
        transport.fault = ""
        assert not control.apply_gripper_command(
            config, runtime, session, None, decide=lambda value: 4.0, lock=lock, stream=False
        )
        assert session.gripper_locks == {"left_arm": 2.0} and transport.published == []
    transport.get_latest_qpos = read
    transport.fault = ""
    assert control.apply_gripper_command(
        config, runtime, session, None, decide=lambda value: 4.0, lock=True, stream=False
    )
    assert set(session.gripper_locks.values()) == {4.0} and len(transport.published) == 1


def _with_sim(monkeypatch, transport):
    order = []
    real = transport.publish_action

    def publish(action, target=None):
        order.append(target)
        if target == OutputTarget.REAL.value:
            real(action, target)

    monkeypatch.setattr(transport, "has_sim_publishers", lambda: True)
    monkeypatch.setattr(transport, "publish_action", publish)
    return order


def test_the_preview_and_the_recording_follow_only_what_the_real_arm_got(faulty, monkeypatch) -> None:
    """Codex 16: the SIM preview went out before the REAL publish could be dropped."""
    config, runtime, hand, session = faulty
    transport = runtime.transport
    order = _with_sim(monkeypatch, transport)
    recorded = []
    monkeypatch.setattr(control, "record_executed_action", lambda *a, **k: recorded.append(1))
    action = transport.q.astype(np.float32)
    assert control.publish_real_action_with_preview(config, runtime, action, session=session)
    assert order == ["real", "sim"] and recorded == [1]
    transport.fault = FAULT
    assert not control.publish_real_action_with_preview(config, runtime, action, session=session)
    assert order == ["real", "sim"] and recorded == [1]


class _Strategy:
    runs_background_loop = True

    def __init__(self, action):
        self.action = action

    def is_loop_running(self):
        return True

    def pop_next_action(self):
        return self.action.copy()


def test_a_policy_run_stops_on_a_fault_without_advancing(faulty, monkeypatch) -> None:
    config, runtime, hand, session = faulty
    transport = runtime.transport
    teleop.deactivate_teleop(config, runtime, session)
    order = _with_sim(monkeypatch, transport)
    session.mode, session.status = SessionMode.REAL, SessionStatus.RUNNING
    action = transport.q.astype(np.float32)
    runtime.infer_strategy = _Strategy(action)
    transport.fault = FAULT
    assert not control.publish_next_action(config, runtime, session)  # loop strategy
    assert order == [] and session.step_index == 0 and session.status is SessionStatus.READY
    assert "Policy run refused" in session.last_error

    runtime.infer_strategy = None  # chunk flow
    session.status = SessionStatus.RUNNING
    session.action_chunk, session.chunk_index = np.repeat(action[None], 3, axis=0), 0
    monkeypatch.setattr(control, "ensure_action_chunk", lambda *a, **k: True)
    assert not control.publish_next_action(config, runtime, session)
    assert order == [] and (session.step_index, session.chunk_index) == (0, 0)
    assert session.status is SessionStatus.READY
    transport.fault = ""
    session.status = SessionStatus.RUNNING
    assert control.publish_next_action(config, runtime, session)
    assert order == ["real", "sim"] and (session.step_index, session.chunk_index) == (1, 1)


class _Replay:
    def __init__(self, frames):
        self.frames = frames

    def seek(self, index):
        self.index = index


def test_a_replay_stops_on_a_fault_without_skipping_frames(faulty, monkeypatch) -> None:
    from core.app.handlers import io

    config, runtime, hand, session = faulty
    transport = runtime.transport
    teleop.deactivate_teleop(config, runtime, session)
    order = _with_sim(monkeypatch, transport)
    frames = np.repeat(transport.q.astype(np.float32)[None], 4, axis=0)
    runtime.replay_source = _Replay(frames)
    monkeypatch.setattr(io, "_replay_total_frames", lambda runtime, replay: len(frames))
    monkeypatch.setattr(io, "_replay_action_at", lambda config, runtime, i: frames[i].copy())
    monkeypatch.setattr(transport, "is_offline", lambda: False, raising=False)
    session.mode, session.status = SessionMode.REAL, SessionStatus.RUNNING
    transport.fault = FAULT
    assert not io._publish_replay_frame(config, runtime, session)
    assert order == [] and session.step_index == 0 and session.status is SessionStatus.READY
    transport.fault = ""
    session.status = SessionStatus.RUNNING
    assert io._publish_replay_frame(config, runtime, session)
    assert order == ["real", "sim"] and session.step_index == 1


def test_a_rollback_refuses_and_stops_on_a_fault(faulty, monkeypatch) -> None:
    from core.app.handlers import recording

    config, runtime, hand, session = faulty
    transport = runtime.transport
    teleop.deactivate_teleop(config, runtime, session)
    monkeypatch.setattr(control, "poll_motion_commands", lambda *a, **k: False)
    target = transport.q.astype(np.float32).copy()
    target[0] += 0.3  # several manual steps away
    runtime.rollout_intervention_pre_qpos = target
    transport.frozen = True  # the reading stays put while the trajectory goes out
    transport.fault = FAULT
    assert not recording.rollback_rollout_intervention(config, runtime, session)
    assert transport.published == [] and "Intervention rollback refused" in session.last_error
    transport.fault = ""
    real = transport.publish_action

    def publish_then_fault(action, target=None):
        real(action, target)
        transport.fault = FAULT

    monkeypatch.setattr(transport, "publish_action", publish_then_fault)
    session.last_error = ""
    assert not recording.rollback_rollout_intervention(config, runtime, session)
    assert len(transport.published) == 1 and "Intervention rollback refused" in session.last_error


def _fault_from_query(monkeypatch, transport, n):
    """The node reports the fault from the n-th query on (between a check and a publish)."""
    queries = []

    def query():
        queries.append(1)
        return FAULT if len(queries) >= n else ""

    monkeypatch.setattr(transport, "hardware_fault", query)
    return queries


def test_a_replay_frame_dropped_after_its_check_does_not_advance(faulty, monkeypatch) -> None:
    from core.app.handlers import io

    config, runtime, hand, session = faulty
    transport = runtime.transport
    teleop.deactivate_teleop(config, runtime, session)
    order = _with_sim(monkeypatch, transport)
    frames = np.repeat(transport.q.astype(np.float32)[None], 4, axis=0)
    runtime.replay_source = _Replay(frames)
    monkeypatch.setattr(io, "_replay_total_frames", lambda runtime, replay: len(frames))
    monkeypatch.setattr(io, "_replay_action_at", lambda config, runtime, i: frames[i].copy())
    monkeypatch.setattr(transport, "is_offline", lambda: False, raising=False)
    session.mode, session.status = SessionMode.REAL, SessionStatus.RUNNING
    _fault_from_query(monkeypatch, transport, 2)  # the pre-check passes, the publish drops
    assert not io._publish_replay_frame(config, runtime, session)
    assert order == [] and session.step_index == 0 and session.status is SessionStatus.READY


def test_a_rollback_step_dropped_after_its_check_stops(faulty, monkeypatch) -> None:
    from core.app.handlers import recording

    config, runtime, hand, session = faulty
    transport = runtime.transport
    teleop.deactivate_teleop(config, runtime, session)
    monkeypatch.setattr(control, "poll_motion_commands", lambda *a, **k: False)
    target = transport.q.astype(np.float32).copy()
    target[0] += 0.3
    runtime.rollout_intervention_pre_qpos = target
    transport.frozen = True
    _fault_from_query(monkeypatch, transport, 4)  # step 1: check, publish; step 2: check, drop
    assert not recording.rollback_rollout_intervention(config, runtime, session)
    assert len(transport.published) == 1 and "Intervention rollback refused" in session.last_error
    np.testing.assert_array_equal(session.sim_preview_qpos, transport.published[0])


def test_a_fault_reported_during_an_idle_poll_stops_at_a_fresh_reading(faulty) -> None:
    """Codex 17: an idle poll re-checked the hold with the reading from before the poll,
    so a healthy arm that moved meanwhile was sent back."""
    from teleop_client.base import TeleopResult

    config, runtime, hand, session = faulty
    transport, state = runtime.transport, runtime.teleop_execution
    _follow(config, runtime, hand, session, 10)
    poll = hand.poll

    def idle_poll_then_fault(context):
        transport.q = transport.q + 0.02  # the arms kept moving during the poll
        transport.frozen = True
        transport.fault = FAULT
        return TeleopResult.idle()

    hand.poll = idle_poll_then_fault
    stop = _tick(config, runtime, session, 11)
    hand.poll = poll
    assert stop is not None
    arms = _arms(runtime)
    np.testing.assert_allclose(stop.qpos[arms], transport.q.astype(np.float32)[arms], atol=1e-6)


def test_a_fault_stop_that_failed_to_publish_is_retried(faulty, monkeypatch) -> None:
    """Codex 17/18: the latch was set before the stop went out, so a publish error left
    the healthy arm on its moving target; the retry must stop at the pose read then."""
    config, runtime, hand, session = faulty
    transport, state = runtime.transport, runtime.teleop_execution
    _follow(config, runtime, hand, session, 10)
    real = transport.publish_action
    failing = [True]

    def publish(action, target=None):
        if failing[0]:
            raise OSError("ZMQ send failed")
        real(action, target)

    monkeypatch.setattr(transport, "publish_action", publish)
    transport.fault = FAULT
    count = len(transport.published)
    assert _tick(config, runtime, session, 11) is None  # stop and its retry both failed
    assert len(transport.published) == count
    assert FAULT in state.fault_latched and state.fault_stop_pending
    transport.q = transport.q + 0.01  # the arms moved on, then hold still
    transport.frozen = True
    failing[0] = False
    stop = _tick(config, runtime, session, 12)
    assert stop is not None and len(transport.published) == count + 1
    np.testing.assert_array_equal(stop.qpos[_arms(runtime)], transport.q.astype(np.float32)[_arms(runtime)])
    assert not state.fault_stop_pending
    for k in range(13, 20):
        _reach(hand, k)
        assert _tick(config, runtime, session, k) is None
    assert len(transport.published) == count + 1


def test_a_retried_stop_after_the_report_cleared_never_replays_an_old_target(faulty) -> None:
    """Codex 18: with the report gone, a sagging (out of limit) arm got its old target
    back, which a recovered arm would follow."""
    config, runtime, hand, session = faulty
    transport, state = runtime.transport, runtime.teleop_execution
    _follow(config, runtime, hand, session, 10)
    read = transport.get_latest_qpos
    transport.get_latest_qpos = lambda: None  # no feedback when the fault shows up
    transport.fault = FAULT
    count = len(transport.published)
    assert teleop._step_active_teleop(config, runtime, state, hand, 11 / RATE) is None
    assert FAULT in state.fault_latched and state.fault_stop_pending  # nothing to stop at
    transport.get_latest_qpos, transport.fault = read, ""  # report cleared
    _sag(runtime, transport)
    assert _tick(config, runtime, session, 12) is None
    assert len(transport.published) == count and state.halted_all
    assert not state.fault_stop_pending


def test_a_fault_seen_without_feedback_still_latches_and_stops_later(faulty) -> None:
    """Codex 17: a late fault with no fresh feedback was forgotten; if the report then
    cleared, teleop resumed without ARM off/on and without any stop."""
    config, runtime, hand, session = faulty
    transport, state = runtime.transport, runtime.teleop_execution
    _follow(config, runtime, hand, session, 10)
    poll, read = hand.poll, transport.get_latest_qpos
    moving = transport.published[-1].copy()

    def poll_then_fault_and_no_feedback(context):
        result = poll(context)
        reports = [FAULT]  # reported once only: a second query must not be trusted
        transport.hardware_fault = lambda: reports.pop() if reports else ""
        transport.get_latest_qpos = lambda: None
        return result

    hand.poll = poll_then_fault_and_no_feedback
    count = len(transport.published)
    assert _tick(config, runtime, session, 11) is None
    hand.poll = poll
    assert len(transport.published) == count  # neither the command nor a stop
    assert FAULT in state.fault_latched and state.fault_stop_pending
    del transport.hardware_fault  # back to the class method
    transport.get_latest_qpos, transport.fault = read, ""  # feedback back, report cleared
    stop = _tick(config, runtime, session, 12)
    assert stop is not None and len(transport.published) == count + 1
    assert not np.array_equal(stop.qpos, moving) and not state.fault_stop_pending
    for k in range(13, 20):
        _reach(hand, k)
        assert _tick(config, runtime, session, k) is None
    assert len(transport.published) == count + 1


def test_an_out_of_limit_arm_not_named_in_the_report_gets_no_old_target(faulty) -> None:
    """Codex 19: any fault let every out-of-limit arm keep its last target; only the arm
    the report names is known to refuse it."""
    config, runtime, hand, session = faulty
    transport, state = runtime.transport, runtime.teleop_execution
    _follow(config, runtime, hand, session, 10)
    _sag(runtime, transport)  # the right arm reads out of limit
    transport.fault = "left_arm=fault(关节 joint3 堵转)"  # but the left one is reported
    count = len(transport.published)
    assert _tick(config, runtime, session, 11) is None
    assert len(transport.published) == count and "left_arm" in state.halted_all
    transport.fault = FAULT  # the right arm, named
    assert teleop._reports_arm(FAULT, "right_arm") and not teleop._reports_arm(FAULT, "left_arm")
    assert teleop._reports_arm("left_arm=offline; right_arm=fault(x)", "right_arm")


def test_the_first_stop_reads_the_joints_after_the_fault_query(faulty, monkeypatch) -> None:
    """Codex 19: ZmqTransport.hardware_fault drains newer observations, so joints read
    before it are older than the report; the stop sent a healthy joint back."""
    config, runtime, hand, session = faulty
    transport = runtime.transport
    _follow(config, runtime, hand, session, 10)
    transport.frozen = True

    def drain_then_report():
        transport.q = transport.q + 0.01  # the drained observation is newer
        return FAULT

    monkeypatch.setattr(transport, "hardware_fault", drain_then_report)
    stop = _tick(config, runtime, session, 11)
    assert stop is not None
    arms = _arms(runtime)
    np.testing.assert_array_equal(stop.qpos[arms], transport.q.astype(np.float32)[arms])


def test_a_last_command_within_noise_below_a_limit_does_not_drop_every_tick(faulty) -> None:
    """2026-11-05: ~200 ticks dropped on "Joint limit: right_arm.joint2/joint3" (path
    not reproduced offline). Any command within feedback noise of a limit is put on it."""
    config, runtime, hand, session = faulty
    transport, state = runtime.transport, runtime.teleop_execution
    _follow(config, runtime, hand, session, 5)
    j3 = 7 + runtime.robot.actuator_groups[1].joint_names.index("joint3")
    state.last_safe_qpos = state.last_safe_qpos.copy()
    state.last_safe_qpos[j3] = -0.003  # what a reading 3 mrad under the 0 stop leaves
    count = len(transport.published)
    for k in range(6, 20):
        _reach(hand, k)
        _tick(config, runtime, session, k)
    assert len(transport.published) > count
    assert all(p[j3] >= 0.0 for p in transport.published[count:])
