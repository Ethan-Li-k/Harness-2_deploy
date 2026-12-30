from types import SimpleNamespace
import numpy as np
import pytest
from robots.base import ActuatorGroup
from robots.safety import validate_joint_positions, reset_trajectory_steps
from robots.zoo.arx_x5 import ArxX5
from core.app.handlers import teleop
from core.app.handlers.imaging import build_linear_trajectory
from teleop_client.base import QposCommand, TeleopResult, TeleopResultKind
from tests.teleop_client.test_handler import _runtime, _config, _session, _Client


def test_limits_follow_joint_names_after_reordering():
    robot = SimpleNamespace(actuator_groups=(ActuatorGroup('left', 3, ('b', 'a', 'g'), 2),),
                            joint_position_limits={'left': {'a': (-1, 1), 'b': (-2, 2)}})
    validate_joint_positions(robot, [1.5, .5, 0])
    with pytest.raises(ValueError, match='left.a'):
        validate_joint_positions(robot, [.5, 1.5, 0])


def test_x5_home_and_both_arm_bounds():
    robot = ArxX5()
    validate_joint_positions(robot, robot.initial_qpos)
    for offset, side in [(0, 'left_arm'), (7, 'right_arm')]:
        q = robot.initial_qpos.copy()
        q[offset] = robot.joint_position_limits[side]['joint1'][1] + .1
        with pytest.raises(ValueError, match=side+'.joint1'):
            validate_joint_positions(robot, q)


@pytest.mark.parametrize('bad', [float('nan'), float('inf')])
def test_nonfinite_joint_feedback_is_rejected(bad):
    robot = ArxX5(); q = robot.initial_qpos.copy(); q[0] = bad
    with pytest.raises(ValueError, match='finite'):
        validate_joint_positions(robot, q)


def test_large_reset_uses_more_steps_and_obeys_step_limit():
    start=np.array([-3., 2., 1.]); target=np.array([3., -2., 1.])
    steps=reset_trajectory_steps(start, target, .03)
    path=build_linear_trajectory(start, target, steps)
    assert len(path) > 100
    assert np.max(np.abs(np.diff(np.vstack([start, path]), axis=0))) <= .030001
    np.testing.assert_allclose(path[-1], target)


@pytest.mark.parametrize('limit', [0, -1, float('nan'), float('inf')])
def test_invalid_reset_step_rejected(limit):
    with pytest.raises(ValueError):
        reset_trajectory_steps([0], [1], limit)


def test_unsafe_command_never_reaches_transport(monkeypatch):
    result=TeleopResult(kind=TeleopResultKind.COMMAND, command=QposCommand(np.array([2., 0., 0., 0.])))
    runtime=_runtime(_Client([result]))
    runtime.robot.joint_position_limits={'left_arm': {'l0': (-1,1)}, 'right_arm': {'r0': (-1,1)}}
    monkeypatch.setattr(teleop, 'forward_canonical_eef', lambda *_: np.zeros(16))
    assert teleop.step_teleop(_config(), runtime, _session()) is None
    assert runtime.transport.published == []
    assert 'Joint limit' in runtime.teleop_execution.last_fault
