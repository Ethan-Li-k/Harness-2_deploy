"""VR following (2026-11-06 "旋转没对齐, 平移和旋转有问题, 跟随要稳定低延迟且平缓"):
the One Euro filter, the fingertip pivot, rotation_scale, the headset heading and the
grip hold mode. No hardware."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from core.config import load_config
from examples.input_sources.vr_webxr.node import GripToggleEncoder, normalize_browser_frame
from teleop_client import validate_client_config
from teleop_client.base import TeleopContext
from teleop_client.vr.client import VrTeleopClient, headset_yaw
from teleop_client.vr.retarget import (
    ArmRetargeter,
    GripperMapping,
    OneEuroConfig,
    OneEuroEefFilter,
    VrControllerState,
    VrPose,
)
from tests.teleop_client.test_robodojo_station import REAL_CFG

DT = 1.0 / 30.0
HOME = np.asarray([0.3, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0, 1.0])  # link6, identity rotation


def _controller(position, rotvec=(0.0, 0.0, 0.0), engaged=True) -> VrControllerState:
    quat = Rotation.from_rotvec(rotvec).as_quat()
    return VrControllerState(
        hand="left",
        valid=True,
        grip_engaged=engaged,
        pose=VrPose(np.asarray(position, dtype=np.float32), np.asarray(quat, dtype=np.float32)),
    )


def _retargeter(**kwargs) -> ArmRetargeter:
    return ArmRetargeter(
        base_from_xr_rotation=np.eye(3),
        position_scale=1.0,
        gripper=GripperMapping(),
        **kwargs,
    )


def _rotation(target) -> Rotation:
    w, x, y, z = (float(v) for v in target[3:7])
    return Rotation.from_quat([x, y, z, w])


def test_one_euro_is_steady_at_rest_and_quick_in_fast_motion() -> None:
    rng = np.random.default_rng(0)
    pose = HOME.copy()
    still = OneEuroEefFilter(OneEuroConfig(min_cutoff_hz=1.0, beta=5.0))
    out = [still.apply(pose + np.r_[rng.normal(scale=0.001, size=3), np.zeros(5)], DT)[:3] for _ in range(300)]
    jitter = float(np.std(np.asarray(out[30:])[:, 0]))
    assert jitter < 0.0004, jitter  # 1 mm controller jitter -> well under half of it
    # A 1 m/s sweep: the filter trails by a few cm at most, far less than at rest cutoff.
    fast = OneEuroEefFilter(OneEuroConfig(min_cutoff_hz=1.0, beta=5.0))
    rest = OneEuroEefFilter(OneEuroConfig(min_cutoff_hz=1.0, beta=0.0))
    for k in range(30):
        moving = HOME.copy()
        moving[0] += 1.0 * k * DT
        lag_fast = moving[0] - fast.apply(moving, DT)[0]
        lag_rest = moving[0] - rest.apply(moving, DT)[0]
    assert lag_fast < 0.045 and lag_fast < 0.5 * lag_rest, (lag_fast, lag_rest)


def test_one_euro_turns_the_gripper_smoothly_and_settles() -> None:
    f = OneEuroEefFilter(OneEuroConfig())
    f.apply(HOME, DT)
    turned = HOME.copy()
    qx, qy, qz, qw = Rotation.from_rotvec([0, 0, 0.5]).as_quat()
    turned[3:7] = [qw, qx, qy, qz]
    angles = []
    for _ in range(90):
        angles.append(_rotation(f.apply(turned, DT)).as_rotvec()[2])
    assert all(b >= a - 1e-9 for a, b in zip(angles, angles[1:]))  # no overshoot / wobble
    assert angles[0] < 0.5 and abs(angles[-1] - 0.5) < 0.01


def test_wrist_rotation_turns_about_the_fingertip_pivot() -> None:
    pivot = np.asarray([0.12, 0.0, 0.0])
    arm = _retargeter(pivot_offset=pivot)
    arm.update(_controller([0, 1, 0]), HOME)
    target = arm.update(_controller([0, 1, 0], rotvec=(0, 0, 0.6)), HOME).target_eef
    tip = target[:3] + _rotation(target).apply(pivot)
    np.testing.assert_allclose(tip, HOME[:3] + pivot, atol=1e-5)  # the fingertips stay put
    assert np.linalg.norm(target[:3] - HOME[:3]) > 0.03  # link6 swung round them instead
    # The old behaviour (pivot at link6) keeps link6 still and swings the fingertips.
    old = _retargeter()
    old.update(_controller([0, 1, 0]), HOME)
    target = old.update(_controller([0, 1, 0], rotvec=(0, 0, 0.6)), HOME).target_eef
    np.testing.assert_allclose(target[:3], HOME[:3], atol=1e-6)


def test_rotation_scale_scales_the_hand_rotation() -> None:
    arm = _retargeter(rotation_scale=0.5)
    arm.update(_controller([0, 1, 0]), HOME)
    target = arm.update(_controller([0, 1, 0], rotvec=(0.4, 0, 0)), HOME).target_eef
    assert _rotation(target).magnitude() == pytest.approx(0.2, abs=1e-5)


def test_releasing_the_grip_holds_the_last_target() -> None:
    arm = _retargeter(one_euro=OneEuroConfig())
    arm.update(_controller([0, 1, 0]), HOME, now=0.0)
    for k in range(1, 10):
        moving = arm.update(_controller([0.01 * k, 1, 0]), HOME, now=k * DT).target_eef
    held = arm.update(_controller([0.5, 1, 0], engaged=False), HOME, now=0.4).target_eef
    np.testing.assert_allclose(held[:7], moving[:7], atol=1e-6)


def _heading_client(mode: str, offset_deg: float = 0.0) -> VrTeleopClient:
    return VrTeleopClient(
        endpoint="tcp://127.0.0.1:18775",
        ack_endpoint="tcp://127.0.0.1:18776",
        input_timeout_s=10.0,
        heading=dict(mode=mode, average_s=1.0, offset_deg=offset_deg),
        arms=[
            {
                "group_name": "left_arm",
                "controller": "left",
                "base_from_xr_rotation": np.eye(3),
                "position_scale": 1.0,
                "gripper": {"mode": "binary", "threshold": 0.5, "open_value": 1.0, "close_value": 0.0},
            }
        ],
    )


def _frame(seq, position, *, engaged, head_yaw_deg):
    head = Rotation.from_rotvec([0, math.radians(head_yaw_deg), 0]).as_quat()
    return {
        "protocol": "eva.teleop.vr",
        "version": 3,
        "type": "frame",
        "session_id": "s",
        "seq": seq,
        "client_time_ms": float(seq),
        "reference_space": "local-floor",
        "headset": {"valid": True, "position": [0, 1.6, 0], "orientation_xyzw": list(head)},
        "controllers": {
            "left": {
                "valid": True,
                "grip_engaged": engaged,
                "position": list(position),
                "orientation_xyzw": [0, 0, 0, 1],
                "trigger": 0.0,
                "profiles": [],
            },
            "right": {"valid": False, "grip_engaged": False, "trigger": 0.0, "profiles": []},
        },
    }


def _drive(client, head_yaw_deg, step):
    measured = HOME.astype(np.float32)
    seq = 0

    def poll(position, engaged):
        nonlocal seq
        client._ingest(json.dumps(_frame(seq, position, engaged=engaged, head_yaw_deg=head_yaw_deg)).encode())
        seq += 1
        return client.poll(TeleopContext(measured_qpos=np.zeros(7), measured_eef=measured, now=seq * DT))

    for _ in range(5):
        poll([0, 1, 0], False)  # looking around before the squeeze
    poll([0, 1, 0], True)
    return poll(step, True).command.value[:3] - HOME[:3]


def test_headset_heading_maps_the_operators_forward_to_xr_forward() -> None:
    """Entered MR facing 40 deg to the left of the station front: the operator's forward
    (where the headset looks) still drives the arm along XR -z, i.e. the station front."""
    yaw = math.radians(40.0)
    forward = [-math.sin(yaw) * 0.1, 1.0, -math.cos(yaw) * 0.1]  # 10 cm along the gaze
    assert headset_yaw(VrPose(np.zeros(3), Rotation.from_rotvec([0, yaw, 0]).as_quat())) == pytest.approx(yaw)
    moved = _drive(_heading_client("headset"), 40.0, forward)
    np.testing.assert_allclose(moved, [0.0, 0.0, -0.1], atol=1e-5)
    # The old behaviour: the same hand motion goes 40 deg off to the side.
    moved = _drive(_heading_client("session"), 40.0, forward)
    assert abs(moved[0]) > 0.05
    # The manual trim: offset_deg +40 (= forward is 40 deg to the left) with the head
    # looking straight along the MR start forward.
    moved = _drive(_heading_client("headset", offset_deg=40.0), 0.0, forward)
    np.testing.assert_allclose(moved, [0.0, 0.0, -0.1], atol=1e-5)


def test_hold_grip_mode_follows_only_while_squeezed() -> None:
    encoder = GripToggleEncoder(mode="hold")

    def step(t, grip):
        buttons = [{"pressed": False, "value": 0.0}] * 6
        buttons = list(buttons)
        buttons[1] = {"pressed": grip, "value": 1.0 if grip else 0.0}
        hand = {"valid": True, "position": [0, 1, 0], "orientation_xyzw": [0, 0, 0, 1], "buttons": buttons, "profiles": []}
        raw = {"type": "frame", "version": 1, "seq": int(t), "client_time_ms": float(t),
               "reference_space": "local-floor", "controllers": {"left": hand, "right": {"valid": False}}}
        frame, face = normalize_browser_frame(raw, session_id="s")
        return encoder.encode(frame, face)["controllers"]["left"]["grip_engaged"]

    assert step(0, False) is False
    assert step(10, True) is True  # at once, no long press
    assert step(20, True) is True
    assert step(30, False) is False  # released: stops
    assert step(40, True) is True
    encoder.reset_permissions()  # ARM toggled while squeezed
    assert step(50, True) is False  # must release and squeeze again
    assert step(60, False) is False
    assert step(70, True) is True


def test_robodojo_config_enables_the_following_options() -> None:
    client = load_config(REAL_CFG).collection.teleop.client
    validate_client_config(client, arm_group_names=("left_arm", "right_arm"))
    assert client.heading.mode == "headset"
    # 2026-11-06: the tracked point is the J6 origin (link6 origin), roll-only rotation.
    assert list(client.pivot_offset_m) == [0.13, 0.0, 0.0]  # fingertip (vnew)
    assert client.coupling_deadband_deg == 2.0 and client.roll_coupling == 0.5
    assert list(client.yaw_pivot_offset_m) == [0.0, 0.0, 0.0]
    assert client.rotation_mode == "roll_pitch_yaw" and client.roll_sign == 1.0
    assert client.yaw_sign == 1.0 and list(client.yaw_controller_axis) == [0.0, 1.0, 0.0]
    assert client.pitch_sign == 1.0 and client.pitch_scale == 1.0
    assert list(client.pitch_controller_axis) == [1.0, 0.0, 0.0]
    assert list(client.roll_tool_axis) == [1.0, 0.0, 0.0]
    assert client.one_euro.min_cutoff_hz > 0 and client.rotation_scale == 1.0


def _turned(axis, angle):
    return Rotation.from_rotvec(np.asarray(axis, float) * angle).as_rotvec()


def test_roll_only_turns_the_gripper_about_its_axis_by_the_hand_roll() -> None:
    arm = _retargeter(rotation_mode="roll_only")
    arm.update(_controller([0, 1, 0]), HOME)
    # A pure roll about the controller's pointing axis (-Z): the same angle about link6 +x.
    target = arm.update(_controller([0, 1, 0], rotvec=_turned([0, 0, -1], 0.5)), HOME).target_eef
    np.testing.assert_allclose(_rotation(target).as_rotvec(), [0.5, 0.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(target[:3], HOME[:3], atol=1e-6)  # J6 origin stays put
    # Pitch and yaw of the hand are ignored.
    for axis in ([1, 0, 0], [0, 1, 0]):
        held = _retargeter(rotation_mode="roll_only")
        held.update(_controller([0, 1, 0]), HOME)
        target = held.update(_controller([0, 1, 0], rotvec=_turned(axis, 0.6)), HOME).target_eef
        assert _rotation(target).magnitude() < 1e-6, axis
    # Moving the hand keeps the engagement orientation (only J1-J5 follow the position).
    target = arm.update(_controller([0.1, 1, 0], rotvec=_turned([0, 0, -1], 0.5)), HOME).target_eef
    np.testing.assert_allclose(_rotation(target).as_rotvec(), [0.5, 0.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(target[:3], HOME[:3] + [0.1, 0, 0], atol=1e-6)


def test_roll_only_twist_survives_pitch_and_unwraps_past_180_deg() -> None:
    arm = _retargeter(rotation_mode="roll_only", roll_sign=-1.0)
    arm.update(_controller([0, 1, 0]), HOME)
    # Roll 0.4 about the pointing axis, then pitch 0.5: the roll part stays 0.4 (sign -1).
    rolled_then_pitched = (Rotation.from_rotvec(_turned([0, 0, -1], 0.4))
                           * Rotation.from_rotvec(_turned([1, 0, 0], 0.5)))
    target = arm.update(_controller([0, 1, 0], rotvec=rolled_then_pitched.as_rotvec()), HOME).target_eef
    assert _rotation(target).as_rotvec()[0] == pytest.approx(-0.4, abs=0.05)
    # Rolling on in steps past 180 deg keeps counting instead of jumping back.
    unwrapping = _retargeter(rotation_mode="roll_only")
    unwrapping.update(_controller([0, 1, 0]), HOME)
    for k in range(1, 9):
        unwrapping.update(_controller([0, 1, 0], rotvec=_turned([0, 0, -1], 0.4 * k)), HOME)
    assert unwrapping._roll == pytest.approx(3.2, abs=1e-6)


def test_roll_only_end_to_end_j6_is_the_roll_and_j1_j5_the_position() -> None:
    """Through EVA's IK and gating on the real config: a hand roll turns J6 alone; a hand
    move (here sideways, so J1 turns) moves J1-J5 and leaves J6 where the roll put it."""
    import logging

    from tests.teleop_client import test_robodojo_teleop_loop as loop_
    from tests.teleop_client.test_robodojo_station import UPSTREAM_WS_FROM_XR

    config, runtime, hand = loop_._make_loop(REAL_CFG)
    loop_._restart(runtime, hand, "right")
    start = runtime.transport.q.astype(float).copy()
    logging.disable(logging.WARNING)
    try:
        def roll(fraction):  # 0.5 rad about the controller's pointing axis (-Z)
            hand.rotation["right"] = Rotation.from_rotvec([0, 0, -0.5 * min(1.0, fraction * 1.5)])

        loop_._run(config, runtime, hand, 2.0, roll)
        rolled = runtime.transport.q.astype(float).copy()
        sideways = UPSTREAM_WS_FROM_XR.T @ np.asarray([0.08, 0.06, 0.0])

        def move(fraction):
            hand.position["right"] = sideways * min(1.0, fraction * 1.5)

        loop_._run(config, runtime, hand, 2.5, move)
        moved = runtime.transport.q.astype(float).copy()
    finally:
        logging.disable(logging.NOTSET)
    assert rolled[12] - start[12] == pytest.approx(0.5, abs=0.02)  # J6 = the roll
    np.testing.assert_allclose(rolled[7:12], start[7:12], atol=0.01)  # J1-J5 still
    assert np.abs(moved[7:12] - rolled[7:12]).max() > 0.05  # J1-J5 follow the position
    assert abs(moved[7] - rolled[7]) > 0.02  # J1 among them
    assert moved[12] == pytest.approx(rolled[12], abs=0.01)  # J6 keeps the roll


def _tool_direction(target) -> np.ndarray:
    return _rotation(target).apply([1.0, 0.0, 0.0])


def test_roll_pitch_tilts_the_tool_axis_by_the_hand_pitch_and_keeps_the_roll() -> None:
    """2026-11-06: pitch (about the controller's +X) tilts the tool axis up/down about a
    horizontal axis fixed at the engagement; roll stays J6's; yaw is ignored."""
    for pitch in (0.4, -0.4):
        arm = _retargeter(rotation_mode="roll_pitch")
        arm.update(_controller([0, 1, 0]), HOME)  # tool axis = base +x, horizontal
        status = arm.update(_controller([0, 1, 0], rotvec=_turned([1, 0, 0], pitch)), HOME)
        d = _tool_direction(status.target_eef)
        assert np.degrees(np.arcsin(d[2])) == pytest.approx(np.degrees(pitch), abs=0.01)
        assert abs(d[1]) < 1e-6  # tilted straight up/down, no sideways swing
        assert status.tool_roll == pytest.approx(0.0, abs=1e-6)
        np.testing.assert_allclose(status.target_eef[:3], HOME[:3], atol=1e-6)
    # Roll then pitch: the roll is still the J6 roll, the pitch still the tilt.
    arm = _retargeter(rotation_mode="roll_pitch")
    arm.update(_controller([0, 1, 0]), HOME)
    both = Rotation.from_rotvec(_turned([0, 0, -1], 0.3)) * Rotation.from_rotvec(_turned([1, 0, 0], 0.4))
    status = arm.update(_controller([0, 1, 0], rotvec=both.as_rotvec()), HOME)
    assert status.tool_roll == pytest.approx(0.3, abs=0.02)
    assert np.arcsin(_tool_direction(status.target_eef)[2]) == pytest.approx(0.4, abs=0.03)
    # Yaw is ignored.
    arm = _retargeter(rotation_mode="roll_pitch")
    arm.update(_controller([0, 1, 0]), HOME)
    target = arm.update(_controller([0, 1, 0], rotvec=_turned([0, 1, 0], 0.5)), HOME).target_eef
    assert _rotation(target).magnitude() < 1e-6
    # pitch_sign / pitch_scale.
    arm = _retargeter(rotation_mode="roll_pitch", pitch_sign=-1.0, pitch_scale=0.5)
    arm.update(_controller([0, 1, 0]), HOME)
    target = arm.update(_controller([0, 1, 0], rotvec=_turned([1, 0, 0], 0.4)), HOME).target_eef
    assert np.arcsin(_tool_direction(target)[2]) == pytest.approx(-0.2, abs=1e-5)


def _azimuth(target) -> float:
    d = _tool_direction(target)
    return float(np.arctan2(d[1], d[0]))


def test_roll_pitch_yaw_turns_the_tool_axis_left_right_and_keeps_roll_and_pitch() -> None:
    """2026-11-06: the hand's yaw (about the controller's +Y) turns the tool axis about the
    axis perpendicular to it and to the pitch axis (vertical for a level gripper)."""
    arm = _retargeter(rotation_mode="roll_pitch_yaw")
    arm.update(_controller([0, 1, 0]), HOME)
    target = arm.update(_controller([0, 1, 0], rotvec=(0, 0.4, 0)), HOME).target_eef
    assert _azimuth(target) == pytest.approx(0.4, abs=1e-5)  # left seen from above
    assert _tool_direction(target)[2] == pytest.approx(0.0, abs=1e-6)  # stays level
    # Pitch and roll as in roll_pitch, yaw on top.
    combo = Rotation.from_rotvec([0, 0.3, 0]) * Rotation.from_rotvec([0.2, 0, 0]) * Rotation.from_rotvec([0, 0, -0.25])
    target = arm.update(_controller([0, 1, 0], rotvec=combo.as_rotvec()), HOME).target_eef
    assert np.arcsin(_tool_direction(target)[2]) == pytest.approx(0.2, abs=0.02)
    assert _azimuth(target) == pytest.approx(0.3, abs=0.03)
    # Sign and scale; roll_pitch still ignores the yaw.
    signed = _retargeter(rotation_mode="roll_pitch_yaw", yaw_sign=-1.0, yaw_scale=0.5)
    signed.update(_controller([0, 1, 0]), HOME)
    target = signed.update(_controller([0, 1, 0], rotvec=(0, 0.4, 0)), HOME).target_eef
    assert _azimuth(target) == pytest.approx(-0.2, abs=1e-5)
    old = _retargeter(rotation_mode="roll_pitch")
    old.update(_controller([0, 1, 0]), HOME)
    assert _rotation(old.update(_controller([0, 1, 0], rotvec=(0, 0.4, 0)), HOME).target_eef).magnitude() < 1e-6


TIP = np.asarray([0.13, 0.0, 0.0])  # fingertip in link6 (x5_vr.py pivot_offset_m)
DEADBAND = np.radians(2.0)


def _closed_loop(side, rotvec):
    """From a working pose, through EVA on the real config: turn the hand by ``rotvec``
    (controller frame) and return (dJ1..dJ6, tool axis before/after, fingertip moved)."""
    import logging

    from core.app.handlers import teleop
    from tests.teleop_client import test_robodojo_teleop_loop as loop_
    from tests.teleop_client.test_robodojo_station import UPSTREAM_WS_FROM_XR

    config, runtime, hand = loop_._make_loop(REAL_CFG)
    loop_._restart(runtime, hand, side)
    index = 0 if side == "left" else 1
    joints = slice(0, 6) if side == "left" else slice(7, 13)

    def pose():
        eef = teleop.forward_canonical_eef(config, runtime, runtime.transport.q).reshape(-1)
        return eef[index * 8 : index * 8 + 8].astype(float)

    logging.disable(logging.WARNING)
    try:
        reach = UPSTREAM_WS_FROM_XR.T @ np.asarray([0.12, 0.0, 0.10])  # off the folded HOME
        loop_._run(config, runtime, hand, 2.5, lambda f: hand.position.__setitem__(side, reach * min(1.0, f * 1.5)))
        hand.engaged[side] = False
        loop_._run(config, runtime, hand, 0.3, lambda f: None)
        hand.engaged[side] = True
        loop_._run(config, runtime, hand, 0.3, lambda f: None)
        q0, p0 = runtime.transport.q.astype(float).copy(), pose()
        loop_._run(config, runtime, hand, 2.5,
                   lambda f: hand.rotation.__setitem__(side, Rotation.from_rotvec(np.asarray(rotvec) * min(1.0, f * 1.5))))
        q1, p1 = runtime.transport.q.astype(float), pose()
    finally:
        logging.disable(logging.NOTSET)
    tip0 = p0[:3] + _rotation(p0).apply(TIP)
    tip1 = p1[:3] + _rotation(p1).apply(TIP)
    print(f"{side} hand {np.round(rotvec, 2)}: dJ1..J6 deg", np.round(np.degrees((q1 - q0)[joints]), 1),
          f"tip moved {1000 * np.linalg.norm(tip1 - tip0):.1f} mm")
    return (q1 - q0)[joints], _tool_direction(p0), _tool_direction(p1), float(np.linalg.norm(tip1 - tip0))


def _angle(a, b) -> float:
    return float(np.arccos(np.clip(np.dot(a, b), -1.0, 1.0)))


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("pitch", [0.4, -0.4], ids=["up", "down"])
def test_vnew_pitch_tilts_about_the_fingertip_led_by_j4(side, pitch) -> None:
    dq, d0, d1, tip = _closed_loop(side, [pitch, 0, 0])
    elevation = np.arcsin(d1[2]) - np.arcsin(d0[2])
    assert elevation == pytest.approx(np.sign(pitch) * (abs(pitch) - DEADBAND), abs=0.02)
    assert int(np.argmax(np.abs(dq))) == 3  # J4 leads
    assert abs(dq[4]) < 0.01 and abs(dq[5]) < 0.01  # J5, J6 stay
    assert tip < 0.005  # the fingertip stays


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("yaw", [0.4, -0.4], ids=["left", "right"])
def test_vnew_yaw_is_mainly_j5(side, yaw) -> None:
    """Yaw about the J6 origin (yaw_pivot_offset_m [0, 0, 0]): J5 does it, J1 a little."""
    dq, d0, d1, tip = _closed_loop(side, [0, yaw, 0])
    # The preset's yaw_scale (1.2 since 2026-11-07) multiplies the yaw left after the deadband.
    scale = float(load_config(REAL_CFG).collection.teleop.client.get("yaw_scale", 1.0))
    expected = scale * (abs(yaw) - DEADBAND)
    assert _angle(d0, d1) == pytest.approx(expected, abs=0.02)
    assert int(np.argmax(np.abs(dq))) == 4, np.degrees(dq)  # J5 leads
    assert abs(dq[4]) > 5.0 * abs(dq[0]), np.degrees(dq)  # J1 only assists
    assert abs(dq[5]) < 0.01  # J6 keeps the roll
    # The fingertip swings with the yaw like a hand turning at the wrist (~13 cm x angle).
    assert tip == pytest.approx(0.13 * 2 * np.sin(expected / 2), abs=0.01)


@pytest.mark.parametrize("side", ["left", "right"])
def test_vnew_roll_is_j6_only_even_off_the_controller_axis(side) -> None:
    """A 0.8 rad wrist roll about an axis 20 deg off the grip -Z (a real wrist): J6 turns,
    J5 and the rest stay (the leaked pitch/yaw falls in the roll-coupling deadband)."""
    tilted = Rotation.from_rotvec([np.radians(20), 0, 0]).apply([0, 0, -1])
    dq, d0, d1, tip = _closed_loop(side, 0.8 * tilted)
    assert abs(dq[5]) == pytest.approx(0.8 * np.cos(np.radians(20)), abs=0.05)
    assert np.abs(dq[:5]).max() < 0.01, np.degrees(dq)
    assert _angle(d0, d1) < 0.01 and tip < 0.003


def test_roll_coupling_deadband_unit() -> None:
    arm = _retargeter(rotation_mode="roll_pitch_yaw", coupling_deadband_deg=2.0, roll_coupling=0.5)
    arm.update(_controller([0, 1, 0]), HOME)
    tilted = Rotation.from_rotvec([np.radians(20), 0, 0]).apply([0, 0, -1])
    target = arm.update(_controller([0, 1, 0], rotvec=0.8 * tilted), HOME).target_eef
    assert np.abs(_tool_direction(target) - [1, 0, 0]).max() < 1e-6  # tool axis unchanged
    pure = _retargeter(rotation_mode="roll_pitch_yaw", coupling_deadband_deg=2.0, roll_coupling=0.5)
    pure.update(_controller([0, 1, 0]), HOME)
    target = pure.update(_controller([0, 1, 0], rotvec=(0, 0.4, 0)), HOME).target_eef
    assert _azimuth(target) == pytest.approx(0.4 - DEADBAND, abs=1e-5)


def test_hand_pivot_offset_removes_the_translation_of_a_turn_about_the_wrist() -> None:
    wrist = np.asarray([0.0, 0.0, 0.08])  # 8 cm behind the grip origin (controller frame)
    grip0 = np.asarray([0.0, 1.0, 0.0])
    turn = Rotation.from_rotvec([0, 0.4, 0])
    grip1 = grip0 + (wrist - turn.apply(wrist))  # the hand turned about the wrist
    for offset, expect_still in ((wrist, True), (None, False)):
        arm = _retargeter(rotation_mode="roll_pitch_yaw", hand_pivot_offset_m=offset)
        arm.update(_controller(grip0), HOME)
        target = arm.update(_controller(grip1, rotvec=turn.as_rotvec()), HOME).target_eef
        moved = float(np.linalg.norm(target[:3] - HOME[:3]))
        assert (moved < 1e-6) == expect_still, moved
