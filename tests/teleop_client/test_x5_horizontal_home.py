"""Geometric HOME regression: the long black link must lie parallel to the floor."""
from pathlib import Path
import numpy as np
import pytest
from yourdfpy import URDF
from core.config import load_config
from robots.zoo.arx_x5 import ArxX5
from robots.safety import smooth_reset_trajectory, validate_joint_positions


@pytest.mark.parametrize('side', [0,1])
def test_home_black_link_is_horizontal_and_gripper_faces_forward(side):
    robot=ArxX5()
    model=URDF.load(robot.URDF,load_meshes=False)
    q=robot.initial_qpos_by_group()[side]
    model.update_cfg(dict(zip(robot.ARM_JOINTS,q[:6])))
    shoulder=model.get_transform('link2','base_link')
    elbow=model.get_transform('link3','base_link')
    black_link=elbow[:3,3]-shoulder[:3,3]
    assert np.linalg.norm(black_link)==pytest.approx(.264)
    assert abs(black_link[2])<1e-6, 'Black shoulder-to-elbow link is not horizontal'
    np.testing.assert_allclose(model.get_transform('link6','base_link')[:3,:3],np.eye(3),atol=1e-6)


def test_new_home_is_inside_both_configured_workspaces():
    root=Path(__file__).resolve().parents[3]
    cfg=load_config(root/'bounded_x5_vr.py')
    robot=ArxX5();model=URDF.load(robot.URDF,load_meshes=False)
    for group,q in zip(robot.arm_groups,robot.initial_qpos_by_group()):
        model.update_cfg(dict(zip(robot.ARM_JOINTS,q[:6])))
        xyz=model.get_transform('link6','base_link')[:3,3]
        box=cfg.collection.teleop.client.arms[group.name].workspace
        assert np.all(xyz>=box.min) and np.all(xyz<=box.max)
        # The safe commissioning box is intentionally asymmetric around HOME.
        assert box.min[0] > .06
        assert box.min[2] > .13
        assert np.all(np.asarray(box.max)-box.min <= .20001)


def test_hardware_adapter_home_matches_horizontal_console_home():
    from examples.hardware.arx_x5.robot import ARX_X5_INITIAL_ARM_QPOS
    np.testing.assert_array_equal(ARX_X5_INITIAL_ARM_QPOS,np.zeros(6))
    np.testing.assert_array_equal(ARX_X5_INITIAL_ARM_QPOS,ArxX5().initial_qpos[:6])


def test_previous_display_pose_to_horizontal_home_is_bounded_and_holds_grippers():
    robot=ArxX5()
    start=np.tile([0.,1.58,.49,1.15,0.,0.,.25],2)
    target=robot.initial_qpos.copy();target[list(robot.gripper_indices)]=.25
    path=smooth_reset_trajectory(robot,start,target,30,{})
    for q in path:validate_joint_positions(robot,q)
    assert np.max(np.abs(np.diff(path,axis=0)))*30<=.15001
    np.testing.assert_allclose(path[:,list(robot.gripper_indices)],.25)
    np.testing.assert_allclose(path[-1],target)


@pytest.mark.parametrize('feedback,accepted',[(-.003,True),(-.008,False)])
def test_configured_zero_feedback_home_behavior(monkeypatch,feedback,accepted):
    from tests.teleop_client.test_x5_reset_review import reset_fixture
    from core.app import run as app_run
    root=Path(__file__).resolve().parents[3]
    runtime,config,session,actions=reset_fixture(monkeypatch)
    config.collection=load_config(root/'bounded_x5_vr.py').collection
    runtime.transport.qpos[1]=feedback
    app_run.handle_command('web:collect_home',config,runtime,session)
    assert bool(actions)==accepted
    if accepted:
        assert not session.last_error
        assert abs(actions[0][1]-feedback)<=.005
    else:
        assert 'Feedback limit' in session.last_error
    assert runtime.transport.qpos[1]==pytest.approx(feedback)
    assert not runtime.collection_teleop_armed


@pytest.mark.parametrize('feedback,accepted',[(-.003,True),(-.008,False)])
def test_configured_zero_feedback_teleop_behavior(monkeypatch,feedback,accepted):
    from tests.teleop_client.test_handler import _runtime,_config,_session,_Client
    from core.app.handlers import teleop
    from teleop_client.base import QposCommand,TeleopResult
    root=Path(__file__).resolve().parents[3]
    cfg=load_config(root/'bounded_x5_vr.py')
    runtime=_runtime(_Client([TeleopResult.from_command(QposCommand(np.zeros(4)))]))
    runtime.robot.joint_position_limits={'left_arm':{'l0':(0,1)},'right_arm':{'r0':(0,1)}}
    runtime.transport.qpos[0]=feedback
    runtime.teleop_execution.feedback_tolerance_rad=cfg.collection.teleop.safety.feedback_tolerance_rad
    monkeypatch.setattr(teleop,'forward_canonical_eef',lambda *_:np.zeros(16))
    result=teleop.step_teleop(_config(),runtime,_session())
    assert (result is not None)==accepted
    assert bool(runtime.transport.published)==accepted
    assert runtime.transport.qpos[0]==pytest.approx(feedback)
