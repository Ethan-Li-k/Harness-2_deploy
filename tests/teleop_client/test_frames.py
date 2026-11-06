"""Frame consistency (2026-11-06 "检查坐标系,确保手柄系,机械臂系,工位系统是匹配的").

Frames:
* workstation (工位系): x forward (toward the toaster), y left, z up; origin midway between
  the bases (station.py, Robodojo/physrsi_real/config.json).
* arm base_link (机械臂系): workstation rotated by BASE_YAW_DEG (left -90, right +90);
  J1 = +-90 deg points the arm forward; link6 +x is the tool axis (J6 axis).
* XR / controller (手柄系): WebXR local-floor, x right, y up, -z forward for an operator
  standing behind the arms and facing the workstation front (heading="headset" takes the
  operator's facing at each engagement as forward). Grip space: -Z pointing, +X right,
  +Y up.

Every check goes through the real config and code (station.py, x5_vr.py, the VR client
parser and retargeter, the X5 FK, deliver_plug.py). Run with -s to see the numbers.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from core.config import load_config
from robots.zoo.arx_x5 import ArxX5, station
from teleop_client.vr import _parse_client_config
from teleop_client.vr.client import _binding
from teleop_client.vr.retarget import VrControllerState, VrPose
from tests.teleop_client.test_robodojo_station import FAKE_CFG, REAL_CFG, ROBODOJO_CONFIG, SLOW_CFG

GROUPS = ("left_arm", "right_arm")
REPO = Path(__file__).resolve().parents[2]
# Upstream EVA mapping: XR -z forward, +x right, +y up -> workstation x fwd, y left, z up.
WS_FROM_XR = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def _ws_from_base(group: str) -> np.ndarray:
    return station.base_from_workstation(group).T


@pytest.fixture(scope="module")
def x5():
    robot = ArxX5()
    solver = robot.build_kinematics(dt=1 / 30, initial_qpos_groups=[[*station.home_qpos(g), 0.0] for g in GROUPS])
    return robot, solver


def _home_eef(x5, group: str) -> np.ndarray:
    robot, solver = x5
    eef = np.asarray(solver.fk_chunk(np.asarray(robot.initial_qpos, float).reshape(1, -1))[0], float)
    index = GROUPS.index(group)
    return eef[index * 8 : index * 8 + 8]


def _rot(wxyz) -> Rotation:
    w, x, y, z = (float(v) for v in wxyz)
    return Rotation.from_quat([x, y, z, w])


def test_station_base_and_clearance_frames_agree() -> None:
    clearance = load_config(REAL_CFG).collection.teleop.safety.clearance
    for group in GROUPS:
        arm = clearance.arms[group]
        assert tuple(arm.base_xyz_m) == station.BASE_XYZ_M[group], group
        assert arm.base_yaw_deg == station.BASE_YAW_DEG[group], group
    assert station.BASE_XYZ_M["left_arm"][1] > 0 > station.BASE_XYZ_M["right_arm"][1]  # left is +y
    if ROBODOJO_CONFIG.exists():
        cfg = json.loads(ROBODOJO_CONFIG.read_text(encoding="utf-8"))
        for side, group in (("left", "left_arm"), ("right", "right_arm")):
            assert tuple(cfg["arms"][side]["base_xyz_m"]) == station.BASE_XYZ_M[group]
            assert cfg["arms"][side]["base_yaw_deg"] == station.BASE_YAW_DEG[group]
            assert tuple(cfg["arms"][side]["home_q_deg"]) == station.HOME_Q_DEG[group]


@pytest.mark.parametrize("group", GROUPS)
def test_home_points_forward_and_j1_turns_counterclockwise(x5, group) -> None:
    robot, solver = x5
    eef = _home_eef(x5, group)
    ws = _ws_from_base(group)
    tool = ws @ _rot(eef[3:7]).apply([1.0, 0.0, 0.0])
    origin = ws @ eef[:3] + np.asarray(station.BASE_XYZ_M[group])
    print(f"{group} HOME: link6 at station {np.round(origin, 3)}, tool axis {np.round(tool, 3)}")
    assert tool[0] > 0.95, tool  # the gripper points to the workstation front
    assert np.sign(origin[1]) == np.sign(station.BASE_XYZ_M[group][1])  # each arm on its own side
    # J1 + 0.1 rad turns the arm counterclockwise seen from above (+z) in the workstation.
    q = np.asarray(robot.initial_qpos, float).copy()
    q[0 if group == "left_arm" else 7] += 0.1
    turned = np.asarray(solver.fk_chunk(q.reshape(1, -1))[0], float)[GROUPS.index(group) * 8 :][:8]
    after = ws @ _rot(turned[3:7]).apply([1.0, 0.0, 0.0])
    assert np.cross(tool, after)[2] > 0.05, (tool, after)


@pytest.mark.parametrize("path", [REAL_CFG, SLOW_CFG, FAKE_CFG], ids=["real", "slow", "fake"])
def test_base_from_xr_is_base_from_workstation_times_workstation_from_xr(path) -> None:
    client = load_config(path).collection.teleop.client
    for group in GROUPS:
        configured = np.asarray(client.arms[group].base_from_xr_rotation, float)
        expected = station.base_from_workstation(group) @ WS_FROM_XR
        np.testing.assert_allclose(configured, expected, atol=1e-9, err_msg=f"{path.name} {group}")


def _arm(group: str):
    parsed = _parse_client_config(load_config(REAL_CFG).collection.teleop.client, arm_group_names=GROUPS)
    return _binding(next(arm for arm in parsed.arms if arm["group_name"] == group)).retargeter


def _hand(position, rotvec=(0.0, 0.0, 0.0)) -> VrControllerState:
    return VrControllerState(
        hand="left", valid=True, grip_engaged=True,
        pose=VrPose(np.asarray(position, np.float32), Rotation.from_rotvec(rotvec).as_quat().astype(np.float32)),
    )


@pytest.mark.parametrize("group", GROUPS)
@pytest.mark.parametrize(
    "xr_move, ws_expected",
    [([0, 0, -0.05], [0.05, 0, 0]), ([0.05, 0, 0], [0, -0.05, 0]), ([0, 0.05, 0], [0, 0, 0.05])],
    ids=["hand-forward->front", "hand-right->right(-y)", "hand-up->up"],
)
def test_hand_motion_moves_the_tracked_point_the_same_way_in_the_workstation(x5, group, xr_move, ws_expected) -> None:
    arm = _arm(group)
    home = _home_eef(x5, group)
    start = np.asarray([0.0, 1.0, -0.3])
    arm.update(_hand(start), home, now=0.0)
    for k in range(1, 61):  # through the One Euro filter until settled
        target = arm.update(_hand(start + np.asarray(xr_move)), home, now=k / 30).target_eef
    ws = _ws_from_base(group)
    tip = np.asarray(load_config(REAL_CFG).collection.teleop.client.pivot_offset_m, float)
    moved_tip = ws @ ((target[:3] + _rot(target[3:7]).apply(tip)) - (home[:3] + _rot(home[3:7]).apply(tip)))
    print(f"{group} XR {xr_move} -> workstation {np.round(moved_tip, 4)}")
    np.testing.assert_allclose(moved_tip, ws_expected, atol=1e-3)


@pytest.mark.parametrize("group", GROUPS)
def test_hand_rotations_turn_the_gripper_the_same_way(x5, group) -> None:
    """Pitch up -> the tool axis rises; yaw left -> it turns counterclockwise seen from above
    (to the operator's left); roll about the pointing axis -> J6 positive (link6 about +x),
    which, looking along the tool axis, is the same sense as the hand seen from behind."""
    home = _home_eef(x5, group)
    ws = _ws_from_base(group)
    tool0 = ws @ _rot(home[3:7]).apply([1.0, 0.0, 0.0])
    start = np.asarray([0.0, 1.0, -0.3])

    def turned(rotvec):
        arm = _arm(group)
        arm.update(_hand(start), home, now=0.0)
        status = None
        for k in range(1, 91):
            status = arm.update(_hand(start, rotvec), home, now=k / 30)
        return status

    up = turned([0.4, 0.0, 0.0])
    tool_up = ws @ _rot(up.target_eef[3:7]).apply([1.0, 0.0, 0.0])
    left = turned([0.0, 0.4, 0.0])
    tool_left = ws @ _rot(left.target_eef[3:7]).apply([1.0, 0.0, 0.0])
    roll = turned([0.0, 0.0, -0.4])  # about the pointing axis -Z
    print(f"{group}: pitch up tool z {tool0[2]:+.3f} -> {tool_up[2]:+.3f}; yaw left cross_z "
          f"{np.cross(tool0, tool_left)[2]:+.3f}; roll tool_roll {roll.tool_roll:+.3f} rad")
    assert tool_up[2] > tool0[2] + 0.2
    assert np.cross(tool0, tool_left)[2] > 0.2
    assert roll.tool_roll == pytest.approx(0.4, abs=0.02)


def test_delivery_j1_offset_is_the_base_yaw() -> None:
    """Official arx_x5_sim J1 (0 = front) = real J1 + base yaw; HOME maps to ~0."""
    spec = importlib.util.spec_from_file_location("deliver_plug", REPO / "robodojo" / "deliver_plug.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    np.testing.assert_allclose(module.J1_OFFSET[[0, 7]], np.radians([station.BASE_YAW_DEG[g] for g in GROUPS]))
    for group, column in (("left_arm", 0), ("right_arm", 7)):
        official = np.radians(station.HOME_Q_DEG[group][0]) + module.J1_OFFSET[column]
        assert abs(official) < 0.01, (group, official)


def test_tip_v1_preset_reproduces_the_first_fingertip_version() -> None:
    """robodojo/configs/x5_vr_tip_v1.py = the following of tag robodojo-20261106-a."""
    import subprocess

    preset = load_config(REPO / "robodojo" / "configs" / "x5_vr_tip_v1.py").collection.teleop
    current = load_config(REAL_CFG).collection.teleop
    assert preset.client.rotation_mode == "full" and list(preset.client.pivot_offset_m) == [0.12, 0.0, 0.0]
    assert dict(preset.client.one_euro) == dict(min_cutoff_hz=1.0, beta=5.0, rotation_min_cutoff_hz=1.0,
                                                rotation_beta=0.8, d_cutoff_hz=2.0)
    assert preset.safety == current.safety  # same safety / clearance as now
    for group in GROUPS:  # same frames
        np.testing.assert_allclose(preset.client.arms[group].base_from_xr_rotation,
                                   current.client.arms[group].base_from_xr_rotation)
    old = subprocess.run(["git", "-C", str(REPO), "show", "robodojo-20261106-a:robodojo/configs/x5_vr.py"],
                         capture_output=True, text=True)
    if old.returncode == 0:  # the tag is in this checkout: same numbers as there
        assert "pivot_offset_m=[0.12, 0.0, 0.0]" in old.stdout and "min_cutoff_hz=1.0" in old.stdout
        assert "rotation_mode" not in old.stdout  # "full" was the only mode then
