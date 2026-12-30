from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from xml.etree import ElementTree

import numpy as np
import pytest

from examples.hardware.arx_x5 import robot as arx_x5_robot
from examples.hardware.arx_x5 import sdk as arx_x5_sdk
from examples.hardware.arx_x5.robot import (
    ARX_X5_ARM_JOINT_LIMITS,
    ARX_X5_HOLD_DURATION_S,
    ARX_X5_HOME_QPOS,
    ArxX5DualArm,
    ManualInterventionRequired,
    limit_arm_command,
    split_dual_action,
)
from robots.zoo.arx_x5 import ArxX5
from transport.zmq import WireAction


class _FakeArm:
    def __init__(self, config: dict) -> None:
        self.config = config
        self.joint_commands: list[list[float]] = []
        self.joint_command_durations: list[float] = []
        self.gripper_commands: list[float] = []
        self.gripper_accepted = True
        self.positions = np.arange(6, dtype=np.float64)
        self.currents = np.zeros(6, dtype=np.float64)
        self.offline_joints: tuple[int, ...] = ()
        self.fault: object | None = None
        self.gripper_error = 0
        self.gripper_error_name = "no fault"
        self.protected = False
        self.disabled = False
        self.closed = False
        # follow: the joints go to each command at once (except blocked joints).
        self.follow = False
        self.blocked_joints: tuple[int, ...] = ()

    def get_joint_positions(self) -> list[float]:
        return self.positions.tolist()

    def set_joint_positions(self, positions: list[float], *, duration: float = 0.0) -> bool:
        self.joint_commands.append(list(positions))
        self.joint_command_durations.append(float(duration))
        if self.follow:
            target = np.asarray(positions, dtype=np.float64)
            for joint in self.blocked_joints:
                target[joint] = self.positions[joint]
            self.positions = target
        return True

    def get_joint_currents(self) -> list[float]:
        return self.currents.tolist()

    def get_gripper_pos(self) -> float:
        return 0.0

    def set_gripper_pos(self, position: float, *, duration: float | None = None) -> bool:
        self.gripper_commands.append(float(position))
        return self.gripper_accepted

    def protect_mode(self) -> None:
        self.protected = True

    def disable(self) -> bool:
        self.disabled = True
        return True

    def get_status(self) -> dict[str, object]:
        return {"offline_joints": self.offline_joints, "fault": self.fault}

    def close(self) -> None:
        self.closed = True


def _config(**overrides: object) -> SimpleNamespace:
    values = dict(
        can_ports={"left_arm": "can0", "right_arm": "can1"},
        arm_type=0,
        gripper_open_pos=None,
        gripper_close_pos=None,
        initial_gripper_scalar=None,
        start_at_zero=False,
        disabled_groups=(),
        publish_rate_hz=100.0,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _build_robot(
    monkeypatch,
    *,
    arm_setup: Callable[[_FakeArm, int], None] | None = None,
    **config_overrides: object,
) -> tuple[ArxX5DualArm, list[_FakeArm]]:
    arms: list[_FakeArm] = []

    def _single_arm(config: dict) -> _FakeArm:
        arm = _FakeArm(config)
        if arm_setup is not None:
            arm_setup(arm, len(arms))
        arms.append(arm)
        return arm

    monkeypatch.setattr(arx_x5_sdk, "SingleArm", _single_arm)
    return ArxX5DualArm(_config(**config_overrides)), arms


def test_split_dual_action_clips_each_arx_x5_gripper() -> None:
    action = np.asarray([*range(6), 2.0, *range(6, 12), -1.0], dtype=np.float32)

    parts = split_dual_action(action)

    np.testing.assert_allclose(parts["left_arm"], [0, 1, 2, 3, 4, 5, 1])
    np.testing.assert_allclose(parts["right_arm"], [6, 7, 8, 9, 10, 11, 0])


def test_limit_arm_command_clips_to_official_arx_x5_software_limits() -> None:
    target = np.asarray([-3.0, -1.0, 4.0, 2.0, -2.0, 3.0])

    limited, was_limited = limit_arm_command(target)

    assert was_limited
    np.testing.assert_allclose(
        limited,
        [np.deg2rad(-150), 0.0, np.pi, np.pi / 2, -np.pi / 2, 2 * np.pi / 3],
    )


def test_arx_x5_kinematics_urdf_uses_the_same_official_joint_limits() -> None:
    root = ElementTree.parse(ArxX5.URDF).getroot()
    joints = {joint.attrib["name"]: joint for joint in root.findall("joint")}
    actual = [
        [
            float(joints[name].find("limit").attrib["lower"]),
            float(joints[name].find("limit").attrib["upper"]),
        ]
        for name in ArxX5.ARM_JOINTS
    ]

    np.testing.assert_allclose(actual, ARX_X5_ARM_JOINT_LIMITS)


def test_arx_x5_action_rejects_nonfinite_values_before_connecting() -> None:
    robot = ArxX5DualArm(_config())
    action = np.zeros(14, dtype=np.float32)
    action[2] = np.nan

    robot.apply_action(WireAction(t=0.0, action=action, target="real"))

    assert robot.hardware_status() == {
        "left_arm": "connecting",
        "right_arm": "connecting",
    }


def test_arx_x5_feedback_keeps_cached_gripper_when_sdk_returns_six_joints(
    monkeypatch,
) -> None:
    robot, arms = _build_robot(monkeypatch, initial_gripper_scalar=0.6)

    first = robot.read_state()
    second = robot.read_state()

    assert len(arms) == 2
    np.testing.assert_allclose(first["left_arm"][6], 0.6)
    np.testing.assert_allclose(second["right_arm"][6], 0.6)
    assert arms[0].config == {"can_port": "can0", "type": 0}
    assert arms[1].config == {"can_port": "can1", "type": 0}


def test_arx_x5_status_reports_peak_joint_current(monkeypatch) -> None:
    robot, arms = _build_robot(monkeypatch)
    robot.read_state()
    arms[0].currents = np.asarray([0.1, -4.2, 0.3, 0.0, 0.0, 0.0])
    arms[1].currents = np.asarray([0.1, 0.2, 0.3, 1.7, 0.0, 0.0])

    robot.read_state()

    assert robot.hardware_status() == {
        "left_arm": "online(current_max=4.20@J2)",
        "right_arm": "online(current_max=1.70@J4)",
    }


def test_arx_x5_status_prioritizes_fault_and_offline_joints(monkeypatch) -> None:
    robot, arms = _build_robot(monkeypatch)
    robot.read_state()
    arms[0].fault = "overcurrent"
    arms[1].offline_joints = (1,)

    assert robot.hardware_status() == {
        "left_arm": "fault(overcurrent)",
        "right_arm": "offline(J2)",
    }


def test_arx_x5_status_reports_gripper_motor_fault(monkeypatch) -> None:
    robot, arms = _build_robot(monkeypatch)
    robot.read_state()
    arms[0].gripper_error = 12
    arms[0].gripper_error_name = "coil overtemperature"

    assert robot.hardware_status()["left_arm"] == ("gripper_fault(12:coil overtemperature)")


def test_arx_x5_does_not_send_gripper_target_while_motor_has_fault(monkeypatch) -> None:
    def configure_faulty_gripper(arm: _FakeArm, _index: int) -> None:
        arm.gripper_error = 12
        arm.gripper_error_name = "coil overtemperature"

    robot, arms = _build_robot(monkeypatch, arm_setup=configure_faulty_gripper)
    action = np.zeros(14, dtype=np.float32)
    action[[6, 13]] = 1.0

    robot.apply_action(WireAction(t=0.0, action=action, target="real"))

    assert all(arm.gripper_commands == [] for arm in arms)


def _at_home(arm: _FakeArm, index: int) -> None:
    arm.positions = ARX_X5_HOME_QPOS[("left_arm", "right_arm")[index]] + 0.01


def test_arx_x5_ensure_home_refuses_arm_with_offline_joint(monkeypatch) -> None:
    def configure_offline_right_arm(arm: _FakeArm, index: int) -> None:
        _at_home(arm, index)
        if index == 1:
            arm.offline_joints = (1,)

    robot, arms = _build_robot(monkeypatch, arm_setup=configure_offline_right_arm)

    with pytest.raises(ManualInterventionRequired, match=r"right_arm: offline_joints=J2"):
        robot.ensure_home(check_path=_path_ok)

    # Startup connects without a hold; no position command reaches either arm.
    assert all(arm.joint_commands == [] for arm in arms)


def test_arx_x5_action_maps_normalized_gripper_to_physical_open_close_direction(
    monkeypatch,
) -> None:
    robot, arms = _build_robot(monkeypatch)
    action = np.zeros(14, dtype=np.float32)
    action[6] = 0.5
    action[13] = 1.0

    robot.apply_action(WireAction(t=0.0, action=action, target="real"))

    np.testing.assert_allclose(arms[0].gripper_commands, [2.0])
    np.testing.assert_allclose(arms[1].gripper_commands, [4.0])


@pytest.mark.parametrize("arm_type", [1, 2])
def test_arx_x5_refuses_non_2023_arm_types(arm_type: int) -> None:
    with pytest.raises(ValueError, match="X5 2023"):
        ArxX5DualArm(_config(arm_type=arm_type))


def test_arx_x5_refuses_start_at_zero() -> None:
    with pytest.raises(ValueError, match="start_at_zero"):
        ArxX5DualArm(_config(start_at_zero=True))


def test_arx_x5_adapter_go_home_is_disabled(monkeypatch) -> None:
    robot, _arms = _build_robot(monkeypatch)
    with pytest.raises(RuntimeError, match="EVA RESET/HOME"):
        robot.go_home()


def test_arx_x5_retries_gripper_target_after_sdk_rejection(monkeypatch) -> None:
    def configure_rejected_gripper(arm: _FakeArm, _index: int) -> None:
        arm.gripper_accepted = False

    robot, arms = _build_robot(monkeypatch, arm_setup=configure_rejected_gripper)
    action = np.zeros(14, dtype=np.float32)
    action[[6, 13]] = 1.0

    robot.apply_action(WireAction(t=0.0, action=action, target="real"))
    for arm in arms:
        arm.gripper_accepted = True
    robot.apply_action(WireAction(t=0.0, action=action, target="real"))

    assert all(arm.gripper_commands == [4.0, 4.0] for arm in arms)


def test_arx_x5_action_clips_arm_qpos_before_calling_native_sdk(monkeypatch) -> None:
    robot, arms = _build_robot(monkeypatch)
    action = np.asarray([*([-20.0] * 6), 1.0, *([20.0] * 6), 1.0], dtype=np.float32)

    robot.apply_action(WireAction(t=0.0, action=action, target="real"))

    np.testing.assert_allclose(arms[0].joint_commands[-1], ARX_X5_ARM_JOINT_LIMITS[:, 0])
    np.testing.assert_allclose(arms[1].joint_commands[-1], ARX_X5_ARM_JOINT_LIMITS[:, 1])


def test_arx_x5_action_uses_one_control_tick_as_official_sdk_duration(monkeypatch) -> None:
    robot, arms = _build_robot(monkeypatch, publish_rate_hz=100.0)

    robot.apply_action(WireAction(t=0.0, action=np.zeros(14), target="real"))

    for arm in arms:
        assert arm.joint_command_durations[-1] == 1.0 / 100.0


def _path_ok(start, goal) -> None:
    return None


@pytest.fixture
def fast_home(monkeypatch):
    """Auto-HOME in a few 10 ms ticks (publish_rate_hz=100 in _config)."""
    monkeypatch.setattr(arx_x5_robot, "ARX_X5_AUTO_HOME_MAX_VELOCITY_RAD_S", 50.0)
    monkeypatch.setattr(arx_x5_robot, "ARX_X5_AUTO_HOME_MIN_DURATION_S", 0.1)
    monkeypatch.setattr(arx_x5_robot, "ARX_X5_AUTO_HOME_SETTLE_S", 0.1)


def _away(index: int, joint: int, degrees: float, follow: bool = True):
    def setup(arm: _FakeArm, arm_index: int) -> None:
        _at_home(arm, arm_index)
        arm.follow = follow
        if arm_index == index:
            arm.positions[joint] += np.deg2rad(degrees)

    return setup


def test_arx_x5_ensure_home_holds_live_joints_without_moving(monkeypatch) -> None:
    robot, arms = _build_robot(monkeypatch, arm_setup=_at_home)
    checked = []

    assert robot.ensure_home(check_path=lambda start, goal: checked.append(1))

    assert checked == []  # already at HOME: no path, no motion
    assert len(arms) == 2
    for arm in arms:
        # Exactly one command: the live joints (not HOME, not zero), never duration 0.
        assert len(arm.joint_commands) == 1
        np.testing.assert_allclose(arm.joint_commands[0], arm.positions, atol=1e-12)
        assert arm.joint_command_durations == [ARX_X5_HOLD_DURATION_S]
    state = robot.read_state()
    np.testing.assert_allclose(state["left_arm"][:6], arms[0].positions, atol=1e-6)


@pytest.mark.parametrize("index,joint,degrees", [(0, 0, 9.2), (1, 1, 4.0), (1, 5, 5.4), (1, 5, -60.0)])
def test_arx_x5_ensure_home_moves_an_arm_away_from_home_back_to_home(
    monkeypatch, fast_home, index, joint, degrees
) -> None:
    robot, arms = _build_robot(monkeypatch, arm_setup=_away(index, joint, degrees))
    names = ("left_arm", "right_arm")
    live = ARX_X5_HOME_QPOS[names[index]] + 0.01
    live[joint] += np.deg2rad(degrees)
    paths = []

    assert robot.ensure_home(check_path=lambda start, goal: paths.append((start, goal)))

    (start, goal), = paths
    np.testing.assert_allclose(start[names[index]], live, atol=1e-12)
    np.testing.assert_allclose(goal[names[index]], ARX_X5_HOME_QPOS[names[index]], atol=1e-12)
    moving = np.asarray(arms[index].joint_commands)
    # First the live hold (1 s), then one-tick steps along the line to HOME.
    np.testing.assert_allclose(moving[0], live, atol=1e-12)
    assert arms[index].joint_command_durations[0] == ARX_X5_HOLD_DURATION_S
    assert set(arms[index].joint_command_durations[1:]) == {1.0 / 100.0}
    np.testing.assert_allclose(moving[-1], ARX_X5_HOME_QPOS[names[index]], atol=1e-12)
    progress = moving[:, joint] - live[joint]
    assert np.all(np.diff(np.abs(progress)) >= -1e-12)  # monotonic, no overshoot
    np.testing.assert_allclose(arms[index].positions, ARX_X5_HOME_QPOS[names[index]], atol=1e-12)
    # The arm already at HOME holds still (goal = its live joints).
    other = arms[1 - index]
    held = np.asarray(other.joint_commands)
    np.testing.assert_allclose(held, np.broadcast_to(other.positions, held.shape), atol=1e-6)


def test_arx_x5_ensure_home_duration_respects_speed_and_three_seconds(monkeypatch) -> None:
    clock = [0.0]
    monkeypatch.setattr(arx_x5_robot.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(arx_x5_robot.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    robot, fake = _build_robot(monkeypatch, arm_setup=_away(1, 0, 90.0))
    assert robot.ensure_home(check_path=_path_ok)
    steps = np.abs(np.diff(np.asarray(fake[1].joint_commands)[1:, 0]))
    assert steps.max() <= 0.15 * 0.01 + 1e-6  # peak 0.15 rad/s at 10 ms ticks
    small, small_fake = _build_robot(monkeypatch, arm_setup=_away(1, 5, 5.4))
    assert small.ensure_home(check_path=_path_ok)
    assert len(small_fake[1].joint_commands) - 1 >= 3.0 / 0.01 - 1  # >= 3 s even for 5 deg


@pytest.mark.parametrize("joint,degrees", [(1, -8.0), (2, 190.0), (3, 95.0), (0, -160.0)])
def test_arx_x5_ensure_home_refuses_arm_beyond_its_limits(monkeypatch, joint, degrees) -> None:
    def beyond(arm: _FakeArm, arm_index: int) -> None:
        _at_home(arm, arm_index)
        if arm_index == 0:
            arm.positions[joint] = np.deg2rad(degrees)

    robot, arms = _build_robot(monkeypatch, arm_setup=beyond)
    paths = []

    with pytest.raises(ManualInterventionRequired, match=rf"left_arm J{joint + 1} = .* beyond its limits"):
        robot.ensure_home(check_path=lambda start, goal: paths.append(1))
    assert paths == []
    assert all(arm.joint_commands == [] for arm in arms)


def test_arx_x5_ensure_home_tolerates_home_reading_just_under_the_j2_stop(monkeypatch, fast_home) -> None:
    def under(arm: _FakeArm, arm_index: int) -> None:
        _at_home(arm, arm_index)
        arm.follow = True
        arm.positions[1] = np.deg2rad(-2.5)  # HOME J2/J3 rest on their 0 stop

    robot, _ = _build_robot(monkeypatch, arm_setup=under)
    assert robot.ensure_home(check_path=_path_ok)


def test_arx_x5_ensure_home_refused_path_holds_arms_in_place(monkeypatch, fast_home) -> None:
    robot, arms = _build_robot(monkeypatch, arm_setup=_away(1, 0, 30.0))

    with pytest.raises(ManualInterventionRequired, match="arms would come closer"):
        robot.ensure_home(check_path=lambda start, goal: "the arms would come closer than 0.10 m")
    for arm in arms:
        assert len(arm.joint_commands) == 1  # the live hold only
        np.testing.assert_allclose(arm.joint_commands[0], arm.positions, atol=1e-12)


def test_arx_x5_ensure_home_without_path_check_never_moves(monkeypatch, fast_home) -> None:
    robot, arms = _build_robot(monkeypatch, arm_setup=_away(0, 5, 10.0))

    with pytest.raises(ManualInterventionRequired, match="no path check"):
        robot.ensure_home()
    assert all(len(arm.joint_commands) == 1 for arm in arms)


def test_arx_x5_ensure_home_stops_and_holds_a_blocked_joint(monkeypatch, fast_home) -> None:
    def blocked(arm: _FakeArm, arm_index: int) -> None:
        _away(1, 0, 60.0)(arm, arm_index)
        if arm_index == 1:
            arm.blocked_joints = (0,)

    robot, arms = _build_robot(monkeypatch, arm_setup=blocked)

    with pytest.raises(ManualInterventionRequired, match=r"right_arm J1 trails its command"):
        robot.ensure_home(check_path=_path_ok)
    # Last command of each arm: hold where it is (1 s), not the next step.
    for arm in arms:
        np.testing.assert_allclose(arm.joint_commands[-1], arm.positions, atol=1e-12)
        assert arm.joint_command_durations[-1] == ARX_X5_HOLD_DURATION_S


def test_arx_x5_ensure_home_stops_on_sdk_fault_midway(monkeypatch, fast_home) -> None:
    def faulting(arm: _FakeArm, arm_index: int) -> None:
        _away(0, 0, 60.0)(arm, arm_index)
        if arm_index == 0:
            original = arm.set_joint_positions

            def fault_after_a_few(positions, *, duration=0.0):
                if len(arm.joint_commands) == 5:
                    arm.fault = "stall"
                return original(positions, duration=duration)

            arm.set_joint_positions = fault_after_a_few

    robot, _ = _build_robot(monkeypatch, arm_setup=faulting)
    with pytest.raises(ManualInterventionRequired, match="fault=stall"):
        robot.ensure_home(check_path=_path_ok)


def test_arx_x5_ensure_home_stop_request_holds_and_returns_false(monkeypatch, fast_home) -> None:
    robot, arms = _build_robot(monkeypatch, arm_setup=_away(1, 0, 60.0))
    calls = []

    def stop_after_connect() -> bool:
        calls.append(1)
        return len(calls) > 4  # two connect checks, then a couple of ticks

    assert not robot.ensure_home(should_stop=stop_after_connect, check_path=_path_ok)
    assert not np.allclose(arms[1].positions, ARX_X5_HOME_QPOS["right_arm"])
    np.testing.assert_allclose(arms[1].joint_commands[-1], arms[1].positions, atol=1e-12)


def test_arx_x5_ensure_home_refuses_when_home_is_missed(monkeypatch, fast_home) -> None:
    def short(arm: _FakeArm, arm_index: int) -> None:
        _at_home(arm, arm_index)
        arm.follow = True
        if arm_index == 0:  # J1 stuck 4 deg off: under the lag limit, over the HOME tolerance
            arm.positions[0] = ARX_X5_HOME_QPOS["left_arm"][0] + np.deg2rad(4.0)
            arm.blocked_joints = (0,)

    robot, _ = _build_robot(monkeypatch, arm_setup=short)
    with pytest.raises(ManualInterventionRequired, match=r"ended \+4\.\d deg off at left_arm J1"):
        robot.ensure_home(check_path=_path_ok)


def test_arx_x5_ensure_home_brings_legacy_all_zero_pose_home(monkeypatch, fast_home) -> None:
    def zero(arm: _FakeArm, _index: int) -> None:
        arm.positions = np.zeros(6)
        arm.follow = True

    robot, arms = _build_robot(monkeypatch, arm_setup=zero)

    assert robot.ensure_home(check_path=_path_ok)
    for name, arm in zip(("left_arm", "right_arm"), arms, strict=True):
        np.testing.assert_allclose(arm.positions, ARX_X5_HOME_QPOS[name], atol=1e-12)


def test_arx_x5_ensure_home_says_whether_the_arms_are_held(monkeypatch, fast_home) -> None:
    """Closing the SDK puts the arms in damping, which does not resist gravity: the node
    keeps them held after a refusal that came after the position hold (holding=True)."""
    robot, _arms = _build_robot(monkeypatch, arm_setup=_away(1, 0, 30.0))
    with pytest.raises(ManualInterventionRequired) as refused:
        robot.ensure_home(check_path=lambda start, goal: "the arms would come closer")
    assert refused.value.holding

    robot, _arms = _build_robot(monkeypatch, arm_setup=_away(0, 1, -40.0))  # J2 beyond 0
    with pytest.raises(ManualInterventionRequired, match="beyond its limits") as beyond:
        robot.ensure_home(check_path=_path_ok)
    assert not beyond.value.holding  # no position command was ever sent
