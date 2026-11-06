"""Robodojo station regression: HOME, frames, VR mapping and workspaces for the dual X5.

Replaces the r4 horizontal-zero HOME tests (test_x5_horizontal_home.py). The station
values must match Robodojo/physrsi_real/config.json (checked when that file exists).
"""

import json
from pathlib import Path

import numpy as np
import pytest
from yourdfpy import URDF

from core.app.handlers import teleop
from examples.hardware.arx_x5.robot import ARX_X5_STALL_HOLD_LEAD_RAD, ARX_X5_STALL_WINDOW_S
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
SLOW_CFG = REPO / "robodojo" / "configs" / "x5_vr_slow.py"
ARM_DISTANCE_CFG = REPO / "tests" / "teleop_client" / "configs" / "x5_vr_arm_distance.py"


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
def test_workspace_is_a_reach_box_in_front_of_each_base_and_contains_home(cfg_path):
    cfg = load_config(cfg_path)
    robot = ArxX5()
    model = _model(robot)
    for group in GROUPS:
        lo, hi = _box(cfg, group)
        corners = np.array([[a, b, c] for a in (lo[0], hi[0]) for b in (lo[1], hi[1]) for c in (lo[2], hi[2])])
        relative = corners @ _ws_from_base(group).T  # workstation axes, at the base
        inward = -1.0 if group == "left_arm" else 1.0
        np.testing.assert_allclose(relative.min(axis=0)[[0, 2]], [0.03, 0.05], atol=1e-12)
        np.testing.assert_allclose(relative.max(axis=0)[[0, 2]], [0.55, 0.45], atol=1e-12)
        np.testing.assert_allclose(np.sort(relative[:, 1] * inward)[[0, -1]], [-0.45, 0.45], atol=1e-12)
        # Inward up to 0.15 m past the midline between the bases (handovers, 2026-11-06).
        station_y = station.BASE_XYZ_M[group][1] + relative[:, 1]
        assert np.all(station_y * -inward >= -0.15 - 1e-12), group
        home_xyz = _link6(model, robot, station.home_qpos(group))[:3, 3]
        assert np.all(home_xyz > lo + 0.01) and np.all(home_xyz < hi - 0.01), (group, home_xyz)


def test_clearance_matches_physrsi_safety_and_home_is_clear():
    from core.app.handlers.clearance import StationClearance

    teleop_cfg = load_config(REAL_CFG).collection.teleop
    clearance = teleop_cfg.safety.clearance
    floor = teleop_cfg.client.tool_floor
    table_clearance = 0.010  # physrsi_real safety.table_clearance_m
    assert clearance.tool.length_m == floor.length_m == station.TIP_OFFSET_M
    assert clearance.min_z_m == floor.min_z_m == pytest.approx(station.TABLE_Z_M + table_clearance)
    # Teleop: links 0.08 m, grippers may meet (handovers); node HOME keeps 0.10 everywhere.
    assert clearance.min_arm_distance_m == pytest.approx(0.08)
    assert clearance.min_gripper_distance_m == 0.0
    distance_cfg = load_config(ARM_DISTANCE_CFG).collection.teleop.safety.clearance
    assert distance_cfg.min_arm_distance_m == 0.10 and distance_cfg.min_gripper_distance_m is None
    for key in ("axis", "finger_axis", "half_span_m"):
        assert list(np.ravel(clearance.tool[key])) == list(np.ravel(floor[key])), key
    # Fingers: URDF joint7 origin y 0.0249 plus 0.044 travel.
    assert clearance.tool.half_span_m >= 0.0249 + 0.044
    assert clearance.links == ["link2", "link3", "link4", "link5", "link6"]
    for group in GROUPS:
        arm = clearance.arms[group]
        assert list(arm.base_xyz_m) == list(station.BASE_XYZ_M[group])
        assert arm.base_yaw_deg == station.BASE_YAW_DEG[group]
    if ROBODOJO_CONFIG.exists():
        safety = json.loads(ROBODOJO_CONFIG.read_text())["safety"]
        assert clearance.tool.length_m == safety["tip_offset_m"]
        assert clearance.min_z_m == pytest.approx(safety["table_z_m"] + safety["table_clearance_m"])
        from examples.hardware.arx_x5.node import HOME_PATH_MIN_ARM_DISTANCE_M

        assert HOME_PATH_MIN_ARM_DISTANCE_M == safety["min_arm_distance_m"]
    robot = ArxX5()
    check = StationClearance.from_config(clearance, GROUPS)
    solver = robot.build_kinematics(
        dt=1 / 30, initial_qpos_groups=[[*station.home_qpos(g), 0.0] for g in GROUPS]
    )
    left, right = check.points(solver, np.asarray(robot.initial_qpos, dtype=np.float64))
    assert min(left[:, 2].min(), right[:, 2].min()) >= check.min_z_m + 0.05
    assert np.linalg.norm(left[:, None] - right[None], axis=-1).min() >= 0.30


# Simulation only (user, 2026-11-04): the fake stack may relax how fast teleop moves and
# how loosely it accepts IK; HOME reset, feedback tolerance, clearance and the joint
# margin stay real.
SIM_RELAXED = {
    "max_qpos_step",
    "max_command_lead_rad",
    "max_position_error_m",
    "max_orientation_error_rad",
}


def test_real_teleop_limits():
    """User, 2026-11-06: following first. x5_vr.py is the fastest; x5_vr_slow.py only
    lowers the two speed limits."""
    safety = load_config(REAL_CFG).collection.teleop.safety
    assert safety.max_qpos_step == pytest.approx(0.10)
    assert safety.max_qpos_step <= 0.1 + 1e-12  # CLAUDE.md: a single joint step on the real arm
    assert safety.reset_max_velocity_rad_s <= 0.15 + 1e-12
    assert safety.max_position_error_m == pytest.approx(0.08)
    assert safety.max_orientation_error_rad == pytest.approx(0.5)
    assert safety.command_limit_margin_rad == pytest.approx(5 * np.pi / 180, abs=1e-6)
    assert safety.clearance.min_z_m == 0.0  # CLAUDE.md: key points stay above the table
    assert safety.clearance.min_arm_distance_m == pytest.approx(0.08)  # links vs anything
    assert safety.clearance.min_gripper_distance_m == 0.0  # handovers: grippers may meet
    slow = load_config(SLOW_CFG).collection.teleop.safety
    assert slow.max_qpos_step == pytest.approx(0.05)
    speed_keys = {"max_qpos_step", "max_command_lead_rad"}
    assert {k: v for k, v in slow.items() if k not in speed_keys} == {
        k: v for k, v in safety.items() if k not in speed_keys
    }
    assert list(safety.max_command_lead_rad) == pytest.approx([0.16] * 3 + [0.30] * 3)
    assert list(slow.max_command_lead_rad) == pytest.approx([0.12] * 3 + [0.24] * 3)
    for limits in (safety, slow):
        leads = np.asarray(limits.max_command_lead_rad, dtype=np.float64)
        assert leads.shape == (6,)
        # J1 push of a kept target (lead + hold slack) at least 15% under its limit; J2/J3
        # (the other big motors) are kept at the J1 value.
        held = leads[0] + teleop._HOLD_LEAD_SLACK_RAD
        assert held * 123.0 <= 0.85 * 27.0
        assert np.all(leads[:3] == leads[0])
        # The node yields any blocked joint to this lead before the SDK stall lock.
        assert ARX_X5_STALL_HOLD_LEAD_RAD <= leads.min()
        assert ARX_X5_STALL_WINDOW_S < 0.5
        assert np.all(leads >= limits.max_qpos_step)  # one full step allowed
        # Codex round 12: a lead below the margin can leave limit_toward_measured with an
        # empty range for a joint that sagged out of reach of its last command.
        assert np.all(leads >= limits.command_limit_margin_rad)
    fake = load_config(FAKE_CFG).collection.teleop.safety
    assert set(fake) == set(safety)
    assert {k: v for k, v in fake.items() if k not in SIM_RELAXED} == {
        k: v for k, v in safety.items() if k not in SIM_RELAXED
    }
    real_client = load_config(REAL_CFG).collection.teleop.client
    assert real_client.position_scale == 1.0  # follow the hand 1:1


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


def test_station_cameras_orbbec_high_and_realsense_wrists():
    """Since 2026-11-05: left wrist D435 261922074923, right wrist D435i 243522074886,
    both upright (the D405s they replaced had the right one mounted upside down)."""
    from examples.hardware.arx_x5 import camera

    specs = camera.default_robodojo_camera_specs(resolution=(640, 480), fps=30, timeout_ms=1000)
    by_key = {spec.image_key: spec for spec in specs}
    assert [spec.image_key for spec in specs] == list(camera.ARX_X5_CAMERA_KEYS)
    assert isinstance(by_key["cam_high"], camera.OrbbecCameraSpec)
    assert by_key["cam_high"].serial == "CP28563000VV"
    for key, serial in (("cam_left_wrist", "261922074923"), ("cam_right_wrist", "243522074886")):
        spec = by_key[key]
        assert isinstance(spec, camera.RealSenseCameraSpec)
        assert spec.serial == serial
        assert spec.native_resolution == (848, 480) and spec.resolution == (640, 480)
        assert spec.color_profile is None
        assert not spec.rotate_180
    assert set(station.CAMERA_MODELS) == set(station.CAMERAS)
    assert station.CAMERA_MODELS["cam_left_wrist"][1:] == ("8086", "0b07")  # D435
    assert station.CAMERA_MODELS["cam_right_wrist"][1:] == ("8086", "0b3a")  # D435i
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
