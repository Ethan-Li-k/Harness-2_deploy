"""Regressions derived from the independent Claude review; no hardware is used."""
import queue
from types import SimpleNamespace
import numpy as np
import pytest
from core.app import run as app_run
from core.app.handlers import control, teleop
from core.app.state import SessionMode, SessionState
from core.config import ConfigDict
from robots.zoo.arx_x5 import ArxX5
from tests.teleop_client.test_handler import _runtime, _config, _Client


def reset_fixture(monkeypatch):
    runtime = _runtime(_Client([]))
    runtime.robot = ArxX5()
    runtime.transport.qpos = runtime.robot.initial_qpos.copy()
    runtime.transport.qpos[[6,13]] = [0.0, 0.25]
    runtime.collection_teleop_armed = False
    runtime.collection_teleop_active = False
    runtime.teleop_execution.active = False
    runtime.command_queue = queue.Queue()
    runtime.transport.is_shutdown = lambda: False
    runtime.transport.create_rate = lambda _hz: SimpleNamespace(sleep=lambda: None)
    actions=[]
    def publish(_config, _runtime, action):
        actions.append(np.asarray(action).copy())
        return True  # published (False: dropped by the hardware-fault interlock)
    monkeypatch.setattr(control, 'publish_real_action_with_preview', publish)
    for name in ['end_episode','reset_session_progress','reset_infer_strategy','reset_ik_solver']:
        monkeypatch.setattr(control,name,lambda *_: None)
    config=_config();config.inference_cfg=ConfigDict(publish_rate=30)
    session=SessionState(mode=SessionMode.SELECT)
    return runtime,config,session,actions


def test_home_with_small_negative_feedback_does_not_crash(monkeypatch):
    runtime,config,session,actions=reset_fixture(monkeypatch)
    runtime.transport.qpos[1]=-.001
    app_run.handle_command('web:collect_home',config,runtime,session)
    assert not session.last_error
    assert actions
    assert all(q[1]>=0 for q in actions)
    assert not runtime.collection_teleop_armed


def test_home_keeps_closed_grippers_for_entire_trajectory(monkeypatch):
    runtime,config,session,actions=reset_fixture(monkeypatch)
    expected=runtime.transport.qpos[[6,13]].copy()
    app_run.handle_command('web:collect_home',config,runtime,session)
    assert actions
    np.testing.assert_allclose(np.asarray(actions)[:,[6,13]],np.tile(expected,(len(actions),1)))


@pytest.mark.parametrize('bad',[float('nan'),-.1])
def test_bad_feedback_home_is_reported_without_publish_or_exit(monkeypatch,bad):
    runtime,config,session,actions=reset_fixture(monkeypatch)
    runtime.transport.qpos[1]=bad
    app_run.handle_command('web:collect_home',config,runtime,session)
    assert actions==[]
    assert session.last_error.startswith('HOME failed:')
    assert not runtime.collection_teleop_armed
    assert not runtime.collection_reset_active
    assert runtime.setup_stage==''


def test_collect_home_preserves_mode_ignores_eval_init_and_holds_grippers(monkeypatch):
    runtime,config,session,actions=reset_fixture(monkeypatch)
    session.mode=SessionMode.SIM
    runtime.init_qpos=runtime.robot.initial_qpos.copy();runtime.init_qpos[0]=1.
    app_run.handle_command('web:collect_home',config,runtime,session)
    assert session.mode is SessionMode.SIM
    expected=runtime.robot.initial_qpos.copy();expected[[6,13]]=[0.,.25]
    np.testing.assert_allclose(actions[-1],expected)
    assert runtime.init_qpos[0]==1.  # EVAL INIT was not destroyed.


@pytest.mark.parametrize('at_last_tick',[False,True])
def test_arm_on_during_home_is_rejected_not_deferred(monkeypatch,at_last_tick):
    runtime,config,session,actions=reset_fixture(monkeypatch)
    # Home-to-home path has the minimum 100 samples.
    sleeps=0
    def sleep():
        nonlocal sleeps
        sleeps+=1
        assert not runtime.collection_teleop_armed
        if sleeps==(100 if at_last_tick else 5):
            runtime.command_queue.put('web:collect_arm:on')
    runtime.transport.create_rate=lambda _hz:SimpleNamespace(sleep=sleep)
    app_run.handle_command('web:collect_home',config,runtime,session)
    assert len(actions)==100
    assert runtime.command_queue.empty()
    assert not runtime.collection_teleop_armed
    assert 'rejected during HOME' in session.last_error


def test_direct_arm_handler_rejects_during_reset(monkeypatch):
    runtime,config,session,actions=reset_fixture(monkeypatch)
    runtime.collection_reset_active=True
    app_run.handle_command('web:collect_arm:on',config,runtime,session)
    assert not runtime.collection_teleop_armed
    assert 'rejected during HOME' in session.last_error


@pytest.mark.parametrize('hz',[10,30,100])
def test_reset_peak_velocity_and_easing(hz):
    from robots.safety import smooth_reset_trajectory
    robot=ArxX5();start=robot.initial_qpos.copy();start[0]=-1.
    path=smooth_reset_trajectory(robot,start,robot.initial_qpos,hz,{})
    velocity=np.diff(path[:,0])*hz
    assert np.max(velocity)<=.15001
    assert np.max(np.abs(np.diff(path,axis=0)))<=.010001
    assert velocity[0] < np.max(velocity)*.02
    assert velocity[-1] < np.max(velocity)*.02


def test_feedback_projection_cannot_jump_past_reset_budget():
    from robots.safety import smooth_reset_trajectory
    robot=ArxX5();start=robot.initial_qpos.copy();start[1]=-.001
    with pytest.raises(ValueError,match='per-tick'):
        smooth_reset_trajectory(robot,start,robot.initial_qpos,1000,{})


def test_noisy_feedback_can_teleop_but_same_out_of_range_command_is_rejected(monkeypatch):
    from teleop_client.base import QposCommand,TeleopResult
    from tests.teleop_client.test_handler import _session
    runtime=_runtime(_Client([TeleopResult.from_command(QposCommand(np.array([0.,0.,0.,0.])))]))
    runtime.robot.joint_position_limits={'left_arm':{'l0':(0,1)},'right_arm':{'r0':(0,1)}}
    runtime.transport.qpos[0]=-.001
    monkeypatch.setattr(teleop,'forward_canonical_eef',lambda *_: np.zeros(16))
    assert teleop.step_teleop(_config(),runtime,_session()) is not None
    assert runtime.transport.published[-1][1][0]>=0
    assert runtime.teleop_execution.feedback_correction_rad==pytest.approx(.001)
    runtime.teleop_client.results=[TeleopResult.from_command(QposCommand(np.array([-.001,0.,0.,0.])))]
    count=len(runtime.transport.published)
    assert teleop.step_teleop(_config(),runtime,_session()) is None
    assert len(runtime.transport.published)==count
    assert 'Joint limit' in runtime.teleop_execution.last_fault


def test_delayed_vr_arm_toggle_received_during_home_is_rejected():
    from tests.teleop_client.test_operator_control import _runtime as op_runtime, _handle
    runtime,session=op_runtime()
    runtime.collection_teleop_armed=False
    runtime.collection_reset_active=False
    runtime.collection_reset_finished_at=10.
    _handle(runtime,session,9,'arm_toggle')
    assert not runtime.collection_teleop_armed
    _handle(runtime,session,11,'arm_toggle')
    assert runtime.collection_teleop_armed
