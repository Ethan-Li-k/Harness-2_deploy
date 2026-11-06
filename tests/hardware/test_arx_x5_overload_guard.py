"""2026-11-06 01:28-01:30: the right arm pressed into the left during a handover, the VR
stream stopped, and the SDK kept pushing toward the last targets (right J1 ~11.5 A, left
J1 ~7.3 A, still) for 70 s until the right J1 tripped its overheat fault and the arm
dropped into damping. The node now guards currents and motor temperatures on every
read, with or without commands (robot.py OverloadGuard / temperature_problem)."""

from types import SimpleNamespace

import numpy as np
import pytest

from examples.hardware.arx_x5 import robot as robot_mod
from examples.hardware.arx_x5 import sdk as sdk_mod
from examples.hardware.arx_x5.node import arm_fault
from examples.hardware.arx_x5.robot import (
    ARX_X5_OVERLOAD_ESCALATE_S,
    ARX_X5_OVERLOAD_MOTION_RAD,
    ARX_X5_OVERLOAD_WINDOW_S,
    ARX_X5_STALL_HOLD_LEAD_RAD,
    OverloadGuard,
    temperature_problem,
)
from tests.hardware.test_arx_x5_robot import _build_robot
from transport.zmq import WireAction

DT = 1 / 30


class _Clock:
    def __init__(self) -> None:
        self.t = 1000.0
        self.wall = 1.79e9

    def monotonic(self) -> float:
        return self.t

    def time(self) -> float:
        return self.wall

    def advance(self, seconds: float) -> None:
        self.t += seconds
        self.wall += seconds

    def sleep(self, seconds: float) -> None:
        self.advance(seconds)


@pytest.fixture
def clock(monkeypatch) -> _Clock:
    c = _Clock()
    monkeypatch.setattr(robot_mod, "time", SimpleNamespace(monotonic=c.monotonic, time=c.time, sleep=c.sleep))
    return c


def _rows(temps, *, stamp, error=0):
    return [
        {"motor_id": i + 1, "temperature_c": t, "rotor_c": t - 1.0, "timestamp": stamp, "error": error, "error_name": "x" if error else ""}
        for i, t in enumerate(temps)
    ]


def _at_home(arm, index):
    arm.positions = robot_mod.ARX_X5_HOME_QPOS[robot_mod.GROUP_NAMES[index]].copy()


def _read_for(robot, clock, seconds):
    for _ in range(int(round(seconds / DT))):
        clock.advance(DT)
        robot.read_state()


def _action(left, right):
    return WireAction(t=0.0, action=np.asarray([*left, 0.5, *right, 0.5], dtype=np.float32), target="real")


# --- OverloadGuard (pure) -------------------------------------------------------------


def _drive(guard, t0, seconds, q, amps, last):
    new_all = []
    t = t0
    for _ in range(int(round(seconds / DT))):
        t += DT
        new_all.extend(guard.update(t, q, amps, last).tolist())
    return t, new_all


def test_j1_is_relieved_after_the_window_and_only_once() -> None:
    guard = OverloadGuard()
    q = np.zeros(6)
    last = np.zeros(6)
    last[0] = 0.03  # under StallYield's 0.04 lead: it would never have yielded
    amps = np.zeros(6)
    amps[0] = 11.5
    t, new = _drive(guard, 0.0, ARX_X5_OVERLOAD_WINDOW_S - 3 * DT, q, amps, last)
    assert new == []
    t, new = _drive(guard, t, 6 * DT, q, amps, last)
    assert new == [0]
    assert guard.anchor[0] == 0.0 and guard.direction[0] == 1.0
    t, new = _drive(guard, t, 1.0, q, amps, last)
    assert new == []  # no repeated relief while still relieved


def test_gravity_joints_are_never_relieved_only_escalated() -> None:
    guard = OverloadGuard()
    q = np.zeros(6)
    amps = np.zeros(6)
    amps[1] = 12.5
    t, new = _drive(guard, 0.0, ARX_X5_OVERLOAD_ESCALATE_S - 3 * DT, q, amps, q)
    assert new == [] and guard.overloaded_text() == ""
    _drive(guard, t, 6 * DT, q, amps, q)
    assert guard.overloaded_text().startswith("J2 12.5A")


def test_normal_gravity_load_and_moving_joints_are_untouched() -> None:
    guard = OverloadGuard()
    amps = np.asarray([4.5, 10.7, 6.0, 3.0, 3.0, 3.0])  # status-log maxima, J1 under 5 A
    t, new = _drive(guard, 0.0, 10.0, np.zeros(6), amps, np.zeros(6))
    assert new == [] and guard.overloaded_text() == ""
    amps[0] = 9.0  # fast J1 motion draws current but moves
    for k in range(300):
        q = np.zeros(6)
        q[0] = 0.02 * k
        assert guard.update(t + k * DT, q, amps, q + 0.05).size == 0
    assert guard.overloaded_text() == ""


def test_relieved_joint_may_back_off_but_not_push_further() -> None:
    guard = OverloadGuard()
    q = np.zeros(6)
    last = np.zeros(6)
    last[0] = -0.05
    amps = np.zeros(6)
    amps[0] = 8.0
    t, _ = _drive(guard, 0.0, ARX_X5_OVERLOAD_WINDOW_S + 3 * DT, q, amps, last)
    assert guard.relieved[0] and guard.direction[0] == -1.0
    pushed, mask = guard.clamp(np.asarray([-0.2, 0.1, 0, 0, 0, 0]))
    assert mask[0] and pushed[0] == 0.0 and pushed[1] == 0.1
    back, mask = guard.clamp(np.asarray([0.1, 0, 0, 0, 0, 0]))
    assert not mask.any() and back[0] == 0.1
    q2 = q.copy()
    q2[0] = ARX_X5_OVERLOAD_MOTION_RAD + 0.001  # backed off, away from the contact
    guard.update(t + DT, q2, np.zeros(6), q2)
    assert not guard.relieved[0]
    assert not guard.clamp(np.asarray([-0.2, 0, 0, 0, 0, 0]))[1].any()


# --- the node-facing adapter ------------------------------------------------------------


def test_01_30_replay_stale_commands_relieve_j1_without_any_new_action(monkeypatch, clock) -> None:
    robot, arms = _build_robot(monkeypatch, arm_setup=_at_home)
    robot.read_state()
    right = arms[1]
    q = right.positions.copy()
    target = q.copy()
    target[0] += 0.03  # the last VR target, J1 held against the other arm
    robot.apply_action(_action(arms[0].positions, target))
    right.currents[0] = 11.5
    sent_before = len(right.joint_commands)
    _read_for(robot, clock, ARX_X5_OVERLOAD_WINDOW_S + 0.1)  # VR silent: no apply_action
    assert len(right.joint_commands) == sent_before + 1
    relief = np.asarray(right.joint_commands[-1])
    assert relief[0] == pytest.approx(q[0])  # J1 at its measured angle: ~0 torque
    np.testing.assert_allclose(relief[1:], target[1:], atol=1e-6)  # nothing else moves
    _read_for(robot, clock, 0.5)
    assert len(right.joint_commands) == sent_before + 1  # sent once, not every tick
    # The relieved J1 is no longer pushed into the contact by later commands.
    push = target.copy()
    push[0] += 0.1
    robot.apply_action(_action(arms[0].positions, push))
    assert right.joint_commands[-1][0] == pytest.approx(q[0])


def test_lasting_overload_is_reported_as_a_hardware_fault(monkeypatch, clock) -> None:
    robot, arms = _build_robot(monkeypatch, arm_setup=_at_home)
    robot.read_state()
    arms[0].currents[0] = 7.3  # the other arm keeps pushing it: relief cannot help
    _read_for(robot, clock, ARX_X5_OVERLOAD_ESCALATE_S + 0.2)
    status = robot.hardware_status()
    assert status["left_arm"].startswith("overload(J1 7.3A")
    assert "left_arm=overload" in arm_fault(status)
    arms[0].currents[0] = 1.0
    _read_for(robot, clock, 0.1)
    assert robot.hardware_status()["left_arm"].startswith("online(")


def test_stale_target_on_a_blocked_wrist_is_yielded_by_the_node(monkeypatch, clock) -> None:
    robot, arms = _build_robot(monkeypatch, arm_setup=_at_home)
    robot.read_state()
    right = arms[1]
    q = right.positions.copy()
    target = q.copy()
    target[4] -= 0.3  # wrist lead 0.30 rad (x5_vr.py max) against an obstacle
    robot.apply_action(_action(arms[0].positions, target))
    _read_for(robot, clock, 0.6)
    assert right.joint_commands[-1][4] == pytest.approx(q[4] - ARX_X5_STALL_HOLD_LEAD_RAD)


def test_overheat_latches_holds_and_refuses_commands(monkeypatch, clock) -> None:
    temps = {"value": [40.0] * 7}

    def setup(arm, index):
        _at_home(arm, index)
        hot = temps if index == 0 else {"value": [40.0] * 7}
        arm.motor_temperatures = lambda: _rows(hot["value"], stamp=clock.wall)

    robot, arms = _build_robot(monkeypatch, arm_setup=setup)
    robot.read_state()
    assert "temp_max=40.0C@J1" in robot.hardware_status()["left_arm"]
    temps["value"] = [71.0] + [40.0] * 6
    _read_for(robot, clock, 1.2)
    status = robot.hardware_status()
    assert status["left_arm"].startswith("temperature_fault(J1 71.0C")
    assert arm_fault(status)
    sent = len(arms[0].joint_commands)
    target = arms[0].positions.copy()
    target[1] += 0.05
    robot.apply_action(_action(target, arms[1].positions))
    assert len(arms[0].joint_commands) == sent  # latched arm takes no new target
    assert robot.hardware_status()["right_arm"].startswith("online(")
    sent_right = len(arms[1].joint_commands)
    other = arms[1].positions.copy()
    other[1] += 0.05
    robot.apply_action(_action(target, other))
    assert len(arms[1].joint_commands) == sent_right + 1  # the other arm is not latched
    temps["value"] = [30.0] * 7
    _read_for(robot, clock, 2.0)
    assert robot.hardware_status()["left_arm"].startswith("temperature_fault(")  # until restart


def test_stale_or_missing_temperature_feedback_latches(monkeypatch, clock) -> None:
    def setup(arm, index):
        if index == 0:
            arm.motor_temperatures = lambda: _rows([40.0] * 7, stamp=clock.wall - 5.0)
        else:
            arm.motor_temperatures = lambda: _rows([40.0] * 6, stamp=clock.wall)

    robot, _ = _build_robot(monkeypatch, arm_setup=setup)
    robot.read_state()
    status = robot.hardware_status()
    assert "stale" in status["left_arm"] and status["left_arm"].startswith("temperature_fault(")
    assert "6 motors" in status["right_arm"]


def test_temperature_problem_rules() -> None:
    now = 100.0
    assert temperature_problem(_rows([40.0] * 7, stamp=now), now) == ("", "J1", 40.0)
    problem, label, value = temperature_problem(_rows([40.0] * 6 + [70.0], stamp=now), now)
    assert problem.startswith("gripper 70.0C") and label == "gripper"
    rows = _rows([40.0] * 7, stamp=now)
    rows[2]["rotor_c"] = 72.0  # the rotor counts too
    assert temperature_problem(rows, now)[0].startswith("J3 72.0C")
    rows = _rows([40.0] * 7, stamp=now)
    rows[3]["temperature_c"] = 0.0  # zero is not a cool motor
    assert "feedback lost" in temperature_problem(rows, now)[0]
    assert "motor error" in temperature_problem(_rows([40.0] * 7, stamp=now, error=1), now)[0]


def test_sdk_adapter_reads_cached_motor_feedback_only() -> None:
    def motor(i, temp):
        fb = SimpleNamespace(motor_id=i, temperature=temp, temp_rotor=temp + 2, ts=5.0, error=0)
        return SimpleNamespace(feedback=fb, decode_error=lambda e: f"code {e}")

    ctrl = SimpleNamespace(motors=[motor(i + 1, 30.0 + i) for i in range(6)], gripper=motor(8, 33.0))
    adapter = object.__new__(sdk_mod.SingleArm)
    adapter._arm = SimpleNamespace(_ctrl=ctrl)
    rows = adapter.motor_temperatures()
    assert len(rows) == 7 and rows[6]["motor_id"] == 8
    assert rows[0] == {"motor_id": 1, "temperature_c": 30.0, "rotor_c": 32.0, "timestamp": 5.0, "error": 0, "error_name": ""}
    ctrl.gripper = None
    with pytest.raises(RuntimeError):
        adapter.motor_temperatures()
