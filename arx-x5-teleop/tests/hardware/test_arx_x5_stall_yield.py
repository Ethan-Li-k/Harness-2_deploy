"""2026-11-05: the right J1 was blocked twice; the SDK's stall protection (torque near its
limit, ~0 velocity for 0.5 s) locked the arm until the node restarted, the second time
8 s into teleop at 23.76 Nm (88% of 27 Nm) with 0.16 rad of command lead. The node now
holds a blocked joint's command just ahead of it, and teleop no longer drops every tick
on a joint read within feedback noise below its 0 stop."""

import numpy as np
import pytest

from examples.hardware.arx_x5 import robot as robot_mod
from examples.hardware.arx_x5.robot import (
    ARX_X5_STALL_HOLD_LEAD_RAD,
    ARX_X5_STALL_WINDOW_S,
    StallYield,
)
from robots.safety import clip_within_tolerance
from tests.hardware.test_arx_x5_robot import _build_robot
from transport.zmq import WireAction

DT = 1 / 30


def _run(guard, q_of_t, cmd, seconds):
    out = blocked = None
    for k in range(int(seconds / DT) + 1):
        out, blocked = guard.filter(k * DT, q_of_t(k * DT), cmd)
    return out, blocked


def test_a_blocked_joint_is_held_just_ahead_after_the_window() -> None:
    guard = StallYield()
    q = np.zeros(6)
    cmd = q.copy()
    cmd[0] = -0.16  # J1 pushed, does not move
    out, blocked = _run(guard, lambda t: q, cmd, ARX_X5_STALL_WINDOW_S - 2 * DT)
    assert not blocked.any() and out[0] == pytest.approx(-0.16)  # not yet: may still start
    out, blocked = _run(guard, lambda t: q, cmd, ARX_X5_STALL_WINDOW_S + 2 * DT)
    assert list(blocked) == [True] + [False] * 5
    assert out[0] == pytest.approx(-ARX_X5_STALL_HOLD_LEAD_RAD)
    np.testing.assert_array_equal(out[1:], cmd[1:])


def test_a_lagging_but_moving_joint_is_never_held() -> None:
    guard = StallYield()
    cmd = np.zeros(6)
    for k in range(60):  # follows at 1.2 rad/s, 0.12 rad behind
        t = k * DT
        q = np.zeros(6)
        q[0] = -1.2 * t
        cmd[0] = q[0] - 0.12
        _, blocked = guard.filter(t, q, cmd)
        assert not blocked.any()


def test_a_held_joint_is_released_once_it_moves_again() -> None:
    guard = StallYield()
    q = np.zeros(6)
    cmd = np.zeros(6)
    cmd[2] = 0.16
    _run(guard, lambda t: q, cmd, 0.4)
    _, blocked = guard.filter(0.5, q, cmd)
    assert blocked[2]
    q2 = q.copy()
    q2[2] = 0.04  # the obstacle gave way
    out, blocked = guard.filter(0.53, q2, cmd)
    assert not blocked.any() and out[2] == pytest.approx(0.16)


def test_small_leads_and_idle_arms_are_untouched() -> None:
    guard = StallYield()
    q = np.zeros(6)
    cmd = np.full(6, 0.03)  # under the lead threshold, held for a long time
    out, blocked = _run(guard, lambda t: q, cmd, 2.0)
    assert not blocked.any()
    np.testing.assert_array_equal(out, cmd)


def test_the_node_sends_the_held_command_to_a_blocked_arm(monkeypatch) -> None:
    robot, arms = _build_robot(monkeypatch)
    robot.read_state()
    for arm in arms:  # inside the joint limits (the fake default is arange(6))
        arm.positions = np.asarray([0.5, 0.2, 0.3, 0.1, 0.1, 0.1])
    clock = [100.0]
    monkeypatch.setattr(robot_mod.time, "monotonic", lambda: clock[0])
    home = robot.read_state()
    action = np.concatenate([home["left_arm"], home["right_arm"]]).astype(np.float32)
    action[7] -= 0.16  # right J1
    for _ in range(12):  # 0.4 s, the arm never moves (the fake returns fixed joints)
        robot.read_state()
        robot.apply_action(WireAction(t=clock[0], action=action, target="real"))
        clock[0] += DT
    sent = arms[1].joint_commands[-1]
    assert sent[0] == pytest.approx(home["right_arm"][0] - ARX_X5_STALL_HOLD_LEAD_RAD, abs=1e-5)
    np.testing.assert_allclose(arms[0].joint_commands[-1], home["left_arm"][:6], atol=1e-6)


def test_noise_below_a_limit_is_clipped_further_raises() -> None:
    from robots.zoo.arx_x5 import ArxX5

    robot = ArxX5()
    q = np.asarray(robot.initial_qpos, dtype=np.float64).copy()
    j3 = 7 + robot.actuator_groups[1].joint_names.index("joint3")
    q[j3] = -0.003
    assert clip_within_tolerance(robot, q, 0.004)[j3] == 0.0
    q[j3] = -0.01
    with pytest.raises(ValueError, match=r"right_arm.joint3=-0.01000"):
        clip_within_tolerance(robot, q, 0.004)


def test_status_log_carries_measured_joints_and_preflight_still_parses_it(monkeypatch) -> None:
    from tests.hardware.test_robodojo_preflight import preflight

    parse_status = preflight.parse_status

    robot, arms = _build_robot(monkeypatch)
    robot.read_state()
    arms[1].positions = np.deg2rad([-87.2, 0.0, -0.2, -6.0, 0.0, -1.5])
    robot.read_state()
    text = robot.measured_joints_text()
    assert "right_arm=(-87.2,0.0,-0.2,-6.0,0.0,-1.5)" in text
    status = (
        "arms=[left_arm=online right_arm=online] cameras=[cam_high=online(age=0.0s)] "
        f"rates=[obs=30.0Hz actions=30.0Hz] joints_deg=[{text}]"
    )
    parts = parse_status(status)
    assert parts["obs_hz"] == 30.0 and parts["arms"]["right_arm"] == "online"
