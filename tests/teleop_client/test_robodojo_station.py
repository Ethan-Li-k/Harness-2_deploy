"""Robodojo station regression: HOME, frames, VR mapping and workspaces for the dual X5.

Replaces the r4 horizontal-zero HOME tests (test_x5_horizontal_home.py). The station
values must match Robodojo/physrsi_real/config.json (checked when that file exists).
"""

import json
from pathlib import Path

import numpy as np
import pytest
from yourdfpy import URDF

from core.config import load_config
from robots.safety import smooth_reset_trajectory, validate_joint_positions
from robots.zoo.arx_x5 import ArxX5, station

REPO = Path(__file__).resolve().parents[2]
REAL_CFG = REPO / "robodojo" / "configs" / "x5_vr.py"
FAKE_CFG = REPO / "robodojo" / "configs" / "fake_x5_vr.py"
ROBODOJO_CONFIG = Path.home() / "Robodojo" / "physrsi_real" / "config.json"
GROUPS = ("left_arm", "right_arm")
# Upstream EVA mapping: XR -z forward, +x right, +y up -> workstation x fwd, y left, z up.
UPSTREAM_WS_FROM_XR = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
R4_BOX_MIN = np.array([0.065, -0.1005, 0.1365])
R4_BOX_MAX = np.array([0.1977, 0.0995, 0.2565])


def _model(robot: ArxX5) -> URDF:
    return URDF.load(robot.URDF, load_meshes=False)


def _link6(model: URDF, robot: ArxX5, q: np.ndarray) -> np.ndarray:
    model.update_cfg(dict(zip(robot.ARM_JOINTS, q[:6])))
    return model.get_transform("link6", "base_link")


def _ws_from_base(group: str) -> np.ndarray:
    return station.base_from_workstation(group).T


def _box(cfg, group: str) -> tuple[np.ndarray, np.ndarray]:
    box = cfg.collection.teleop.client.arms[group].workspace
    return np.asarray(box.min, dtype=float), np.asarray(box.max, dtype=float)


def test_station_matches_robodojo_physrsi_config():
    if not ROBODOJO_CONFIG.exists():
        pytest.skip(f"{ROBODOJO_CONFIG} not present")
    cfg = json.loads(ROBODOJO_CONFIG.read_text(encoding="utf-8"))
    for side, group in (("left", "left_arm"), ("right", "right_arm")):
        arm = cfg["arms"][side]
        assert arm["can_port"] == station.CAN_PORTS[group]
        assert tuple(arm["home_q_deg"]) == station.HOME_Q_DEG[group]
        assert arm["base_yaw_deg"] == station.BASE_YAW_DEG[group]
        assert tuple(arm["base_xyz_m"]) == station.BASE_XYZ_M[group]
    assert cfg["gripper"] == {"open": station.GRIPPER_OPEN_POS, "closed": station.GRIPPER_CLOSE_POS}
    assert cfg["safety"]["table_z_m"] == station.TABLE_Z_M
    assert cfg["safety"]["tip_offset_m"] == station.TIP_OFFSET_M
    for key, (kind, serial, rotate) in station.CAMERAS.items():
        camera = cfg["cameras"][key]
        assert (camera["kind"], camera["serial"]) == (kind, serial)
        assert bool(camera.get("rotate_180", False)) == rotate


def test_station_uses_x5_2023_sdk_type_and_gripper_range():
    assert station.ARM_TYPE == 0
    assert 0.0 <= station.GRIPPER_CLOSE_POS < station.GRIPPER_OPEN_POS <= 5.0


def test_console_and_adapter_home_are_station_home():
    from examples.hardware.arx_x5.robot import ARX_X5_HOME_QPOS, initial_qpos

    robot = ArxX5()
    validate_joint_positions(robot, robot.initial_qpos)
    adapter = initial_qpos()
    for index, (group, q) in enumerate(zip(GROUPS, robot.initial_qpos_by_group())):
        np.testing.assert_allclose(q[:6], station.home_qpos(group), atol=1e-6)
        np.testing.assert_allclose(ARX_X5_HOME_QPOS[group], station.home_qpos(group))
        np.testing.assert_allclose(adapter[index * 7 : index * 7 + 6], q[:6], atol=1e-6)


@pytest.mark.parametrize("group", GROUPS)
def test_home_is_folded_and_gripper_faces_workstation_front(group):
    robot = ArxX5()
    model = _model(robot)
    q = station.home_qpos(group)
    model.update_cfg(dict(zip(robot.ARM_JOINTS, q)))
    black_link = (
        model.get_transform("link3", "base_link")[:3, 3]
        - model.get_transform("link2", "base_link")[:3, 3]
    )
    assert abs(black_link[2]) < 0.005, "shoulder-to-elbow link should stay near horizontal"
    gripper_axis_ws = _ws_from_base(group) @ _link6(model, robot, q)[:3, 0]
    assert gripper_axis_ws @ np.array([1.0, 0.0, 0.0]) > np.cos(np.deg2rad(10.0))


@pytest.mark.parametrize("cfg_path", [REAL_CFG, FAKE_CFG])
def test_vr_rotation_maps_operator_directions_to_workstation(cfg_path):
    cfg = load_config(cfg_path)
    for group in GROUPS:
        rotation = np.asarray(cfg.collection.teleop.client.arms[group].base_from_xr_rotation)
        expected = station.base_from_workstation(group) @ UPSTREAM_WS_FROM_XR
        np.testing.assert_allclose(rotation, expected, atol=1e-12)
        ws = _ws_from_base(group) @ rotation
        np.testing.assert_allclose(ws @ [0, 0, -1], [1, 0, 0], atol=1e-12)  # hand forward
        np.testing.assert_allclose(ws @ [1, 0, 0], [0, -1, 0], atol=1e-12)  # hand right
        np.testing.assert_allclose(ws @ [0, 1, 0], [0, 0, 1], atol=1e-12)  # hand up


@pytest.mark.parametrize("cfg_path", [REAL_CFG, FAKE_CFG])
def test_workspace_is_r4_box_rotated_by_home_j1_and_contains_home(cfg_path):
    cfg = load_config(cfg_path)
    robot = ArxX5()
    model = _model(robot)
    corners = np.array(
        [[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=float
    )
    corners = R4_BOX_MIN + corners * (R4_BOX_MAX - R4_BOX_MIN)
    for group in GROUPS:
        lo, hi = _box(cfg, group)
        rotated = corners @ station.rot_z(np.deg2rad(station.HOME_Q_DEG[group][0])).T
        np.testing.assert_allclose(lo, rotated.min(axis=0), atol=1e-12)
        np.testing.assert_allclose(hi, rotated.max(axis=0), atol=1e-12)
        home_xyz = _link6(model, robot, station.home_qpos(group))[:3, 3]
        assert np.all(home_xyz > lo + 0.01) and np.all(home_xyz < hi - 0.01), (group, home_xyz)


def test_workspaces_keep_fingertips_apart_and_above_the_table():
    cfg = load_config(REAL_CFG)
    ws_boxes = {}
    for group in GROUPS:
        lo, hi = _box(cfg, group)
        corners = np.array([[a, b, c] for a in (lo[0], hi[0]) for b in (lo[1], hi[1]) for c in (lo[2], hi[2])])
        ws = np.asarray(station.BASE_XYZ_M[group]) + corners @ _ws_from_base(group).T
        ws_boxes[group] = (ws.min(axis=0), ws.max(axis=0))
        # A fingertip pointing straight down stays above the table plus clearance.
        assert lo[2] - station.TIP_OFFSET_M >= station.TABLE_Z_M + 0.010 - 1e-9
    gap_y = ws_boxes["left_arm"][0][1] - ws_boxes["right_arm"][1][1]
    assert gap_y - 2 * station.TIP_OFFSET_M >= 0.10  # physrsi_real min_arm_distance_m


# Simulation only (user, 2026-11-04): the fake stack may relax how fast teleop moves and
# how loosely it accepts IK; HOME reset, feedback tolerance and the joint margin stay real.
SIM_RELAXED = {"max_qpos_step", "max_position_error_m", "max_orientation_error_rad",
               "ik_limit_tolerance_rad"}


def test_commissioning_step_limits():
    safety = load_config(REAL_CFG).collection.teleop.safety
    assert safety.max_qpos_step <= 0.01 + 1e-12
    assert safety.reset_max_velocity_rad_s <= 0.15 + 1e-12
    assert safety.max_position_error_m <= 0.03 + 1e-12
    assert safety.max_orientation_error_rad <= 0.20 + 1e-12
    assert safety.ik_limit_tolerance_rad <= 0.02 + 1e-12
    fake = load_config(FAKE_CFG).collection.teleop.safety
    assert set(fake) == set(safety)
    assert {k: v for k, v in fake.items() if k not in SIM_RELAXED} == {
        k: v for k, v in safety.items() if k not in SIM_RELAXED
    }
    assert safety.command_limit_margin_rad == pytest.approx(5 * np.pi / 180, abs=1e-6)


def test_reset_from_a_teleop_pose_to_home_is_bounded_and_holds_grippers():
    robot = ArxX5()
    grippers = list(robot.gripper_indices)
    start = robot.initial_qpos.astype(np.float64).copy()
    start[[0, 1, 2, 7, 8, 9]] += [0.3, 0.6, 0.5, -0.3, 0.6, 0.5]
    start[grippers] = 0.25
    target = robot.initial_qpos.astype(np.float64).copy()
    target[grippers] = 0.25
    path = smooth_reset_trajectory(robot, start, target, 30, {})
    for q in path:
        validate_joint_positions(robot, q)
    assert np.max(np.abs(np.diff(path, axis=0))) * 30 <= 0.15001
    np.testing.assert_allclose(path[:, grippers], 0.25)
    np.testing.assert_allclose(path[-1], target, atol=1e-6)


@pytest.mark.parametrize("feedback,accepted", [(-0.003, True), (-0.008, False)])
def test_configured_feedback_tolerance_home_behavior(monkeypatch, feedback, accepted):
    from core.app import run as app_run
    from tests.teleop_client.test_x5_reset_review import reset_fixture

    runtime, config, session, actions = reset_fixture(monkeypatch)
    config.collection = load_config(REAL_CFG).collection
    runtime.transport.qpos[1] = feedback
    app_run.handle_command("web:collect_home", config, runtime, session)
    assert bool(actions) == accepted
    if accepted:
        assert not session.last_error
        assert abs(actions[0][1] - feedback) <= 0.005
    else:
        assert "Feedback limit" in session.last_error
    assert runtime.transport.qpos[1] == pytest.approx(feedback)
    assert not runtime.collection_teleop_armed


@pytest.mark.parametrize("feedback,accepted", [(-0.003, True), (-0.008, False)])
def test_configured_feedback_tolerance_teleop_behavior(monkeypatch, feedback, accepted):
    from core.app.handlers import teleop
    from teleop_client.base import QposCommand, TeleopResult
    from tests.teleop_client.test_handler import _Client, _config, _runtime, _session

    cfg = load_config(REAL_CFG)
    runtime = _runtime(_Client([TeleopResult.from_command(QposCommand(np.zeros(4)))]))
    runtime.robot.joint_position_limits = {"left_arm": {"l0": (0, 1)}, "right_arm": {"r0": (0, 1)}}
    runtime.transport.qpos[0] = feedback
    runtime.teleop_execution.feedback_tolerance_rad = cfg.collection.teleop.safety.feedback_tolerance_rad
    monkeypatch.setattr(teleop, "forward_canonical_eef", lambda *_: np.zeros(16))
    result = teleop.step_teleop(_config(), runtime, _session())
    assert (result is not None) == accepted
    assert bool(runtime.transport.published) == accepted
    assert runtime.transport.qpos[0] == pytest.approx(feedback)


def test_station_cameras_orbbec_high_and_d405_wrists():
    from examples.hardware.arx_x5 import camera

    specs = camera.default_robodojo_camera_specs(resolution=(640, 480), fps=30, timeout_ms=1000)
    by_key = {spec.image_key: spec for spec in specs}
    assert [spec.image_key for spec in specs] == list(camera.ARX_X5_CAMERA_KEYS)
    assert isinstance(by_key["cam_high"], camera.OrbbecCameraSpec)
    assert by_key["cam_high"].serial == "CP28563000VV"
    for key, serial in (("cam_left_wrist", "218622274805"), ("cam_right_wrist", "230322277171")):
        spec = by_key[key]
        assert isinstance(spec, camera.RealSenseCameraSpec)
        assert spec.serial == serial
        assert spec.native_resolution == (848, 480) and spec.resolution == (640, 480)
        assert spec.color_profile is None
    assert by_key["cam_right_wrist"].rotate_180 and not by_key["cam_left_wrist"].rotate_180
    image = np.zeros((480, 848, 3), np.uint8)
    image[0, 0] = 255
    out = camera._finish_image(image, (640, 480), True)
    assert out.shape == (480, 640, 3) and out[-1, -1].max() > 0


@pytest.mark.parametrize("cfg_path", [REAL_CFG, FAKE_CFG])
def test_console_binds_loopback_only(cfg_path):
    assert load_config(cfg_path).console.host == "127.0.0.1"


@pytest.mark.parametrize("path", [REAL_CFG, FAKE_CFG], ids=["real", "sim"])
def test_an_arm_held_at_the_ik_error_limit_can_still_reanchor(path):
    """A re-anchor at the measured pose must not be refused for an arm teleop left
    within max_position_error_m (+ tracking lag) of the box; it would block both arms."""
    teleop_cfg = load_config(path).collection.teleop
    assert teleop_cfg.client.workspace_mode == "clamp"
    slack = teleop_cfg.client.workspace_anchor_tolerance_m - teleop_cfg.safety.max_position_error_m
    assert 0.01 <= slack <= 0.03
