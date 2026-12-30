import numpy as np
from scipy.spatial.transform import Rotation

from teleop_client.vr.retarget import ArmRetargeter, GripperMapping


def _retargeter(lock=10.0, blend=10.0):
    return ArmRetargeter(
        base_from_xr_rotation=np.eye(3),
        position_scale=1.0,
        gripper=GripperMapping(),
        rotation_mode="roll_pitch_yaw",
        vertical_lock_deg=lock,
        vertical_blend_deg=blend,
    )


def _tilt_deg(rotation):
    tool = rotation @ np.array([1.0, 0.0, 0.0])
    return np.degrees(np.arccos(np.clip(abs(tool[2]), -1, 1)))


def _tilted(tilt_deg, azimuth_deg=30.0, down=True):
    # tool axis (x) tilted `tilt_deg` from the vertical towards `azimuth_deg`
    t = np.radians(tilt_deg)
    a = np.radians(azimuth_deg)
    z = -1.0 if down else 1.0
    tool = np.array([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), z * np.cos(t)])
    return Rotation.align_vectors([tool], [[1.0, 0.0, 0.0]])[0].as_matrix()


def test_inside_band_is_exactly_vertical_both_poles():
    r = _retargeter()
    for down in (True, False):
        for tilt in (0.0, 4.0, 9.9):
            out = r._lock_vertical(_tilted(tilt, down=down))
            assert _tilt_deg(out) < 1e-6


def test_outside_band_is_untouched():
    r = _retargeter()
    rot = _tilted(25.0)
    assert np.allclose(r._lock_vertical(rot), rot)


def test_blend_is_continuous_and_monotonic():
    r = _retargeter()
    tilts = np.linspace(0.0, 30.0, 301)
    out = [_tilt_deg(r._lock_vertical(_tilted(t))) for t in tilts]
    assert np.all(np.diff(out) >= -1e-4)
    assert np.max(np.abs(np.diff(out))) < 0.4  # no jump (hand step 0.1 deg)
    assert out[100] < 1e-6 and abs(out[200] - 20.0) < 1e-6


def test_heading_about_vertical_and_tool_roll_are_preserved():
    r = _retargeter()
    base = _tilted(6.0, azimuth_deg=70.0)
    rolled = base @ Rotation.from_rotvec(np.radians(50) * np.array([1.0, 0.0, 0.0])).as_matrix()
    out = r._lock_vertical(rolled)
    # a pure tilt change: out = R(axis horizontal) @ rolled, so the relative rotation
    # has no component about the vertical axis
    rel = out @ rolled.T
    assert abs(rel @ np.array([0, 0, 1.0]) @ np.array([0, 0, 1.0])) > np.cos(np.radians(10))
    assert abs(rel[2, 2] - 1.0) < 0.02
    # the roll about the tool axis is unchanged to first order
    tool_in = rolled @ np.array([0.0, 1.0, 0.0])
    tool_out = out @ np.array([0.0, 1.0, 0.0])
    assert np.degrees(np.arccos(np.clip(tool_in @ tool_out, -1, 1))) < 7.0


def test_off_by_default():
    r = _retargeter(lock=0.0)
    assert r._vertical_lock == 0.0
