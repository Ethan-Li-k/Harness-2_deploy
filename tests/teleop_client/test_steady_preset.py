from __future__ import annotations

import csv
import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from core.config import load_config
from robots.smoothing import JointSmoother, JointSmoothingConfig
from teleop_client.vr import diag_log
from teleop_client.vr.retarget import ArmRetargeter, GripperMapping, OneEuroConfig, VrControllerState, VrPose

STEADY = "robodojo/configs/x5_vr_steady.py"
DEFAULT = "robodojo/configs/x5_vr.py"


# ------------------------------------------------------------------ arm layer: joint smoothing
def _noisy_ramp(n: int = 400, rate: float = 30.0, sigma: float = 0.004, seed: int = 0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / rate
    clean = 0.3 * np.sin(2 * np.pi * 0.3 * t)  # slow, deliberate motion
    return t, clean, clean + rng.normal(0, sigma, n)


def _run(smoother: JointSmoother, t: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.array([smoother.apply(0, np.array([v]), float(ts))[0] for ts, v in zip(t, x, strict=True)])


def test_smoothing_removes_most_of_the_jitter_of_slow_motion_with_little_delay() -> None:
    t, clean, noisy = _noisy_ramp()
    out = _run(JointSmoother(JointSmoothingConfig(3.0, 3.0, 3.0)), t, noisy)
    accel = lambda v: np.sqrt(np.mean(np.diff(v, 2) ** 2))  # noqa: E731
    assert accel(out) < 0.45 * accel(noisy)
    lag = np.argmin([np.mean((np.roll(clean, k) - out)[60:] ** 2) for k in range(0, 8)]) / 30.0
    assert lag <= 0.07  # a few frames at most for this speed
    assert np.max(np.abs(out - clean)[60:]) < 0.035  # ~35 ms of delay on 0.3 rad at 0.3 Hz


def test_a_step_is_followed_the_smoothing_only_delays_it() -> None:
    smoother = JointSmoother(JointSmoothingConfig(3.0, 3.0, 3.0))
    t = np.arange(120) / 30.0
    out = _run(smoother, t, np.where(t < 1.0, 0.0, 0.5))
    assert out[-1] == pytest.approx(0.5, abs=1e-3)
    assert np.all(np.diff(out) >= -1e-12)  # no overshoot, no reversal


def test_prime_restarts_from_the_given_value_and_a_long_gap_does_not_lag() -> None:
    smoother = JointSmoother(JointSmoothingConfig())
    smoother.prime(0, np.array([1.0, 2.0]), 0.0)
    np.testing.assert_allclose(smoother.apply(0, np.array([1.0, 2.0]), 0.033), [1.0, 2.0])
    out = smoother.apply(0, np.array([3.0, 3.0]), 5.0)  # arm was held for 5 s
    np.testing.assert_allclose(out, [3.0, 3.0])
    smoother.reset(0)
    np.testing.assert_allclose(smoother.apply(0, np.array([7.0, 7.0]), 5.1), [7.0, 7.0])


def test_smoothing_config_validation() -> None:
    assert JointSmoothingConfig.from_config(None) is None and JointSmoothingConfig.from_config({}) is None
    with pytest.raises(ValueError):
        JointSmoothingConfig.from_config({"min_cutoff_hz": 0.0})
    with pytest.raises(ValueError):
        JointSmoothingConfig.from_config({"cutoff": 3.0})
    with pytest.raises(ValueError):
        JointSmoothingConfig(min_cutoff_hz=80.0)


# ------------------------------------------------------------------ PICO layer: swing clamp
HOME_ROT = Rotation.from_euler("z", 90, degrees=True)
HOME = np.r_[0.0, 0.25, 0.20, HOME_ROT.as_quat()[[3, 0, 1, 2]], 1.0]


def _arm(**kw) -> ArmRetargeter:
    args = dict(
        base_from_xr_rotation=np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]]), position_scale=1.0, gripper=GripperMapping(),
        one_euro=OneEuroConfig(1.5, 10.0, 1.5, 2.0, 3.0), rotation_mode="roll_pitch_yaw",
        roll_controller_axis=np.array([0, 0, -1.0]), roll_tool_axis=np.array([1, 0, 0.0]),
        pitch_controller_axis=np.array([1, 0, 0.0]), yaw_controller_axis=np.array([0, 1, 0.0]),
        pivot_offset=np.array([0.13, 0, 0]), label="left",
    )
    args.update(kw)
    return ArmRetargeter(**args)


def _signed_pitch_deg(target: np.ndarray) -> float:
    """Signed angle of the tool axis about the horizontal pitch axis (positive = the way the hand pitched)."""
    home = HOME_ROT.apply([1, 0, 0])
    axis = Rotation.from_quat(target[[4, 5, 6, 3]]).apply([1, 0, 0])
    pitch_axis = np.cross(home, [0, 0, 1.0])
    pitch_axis /= np.linalg.norm(pitch_axis)
    return math.degrees(math.atan2(float(np.dot(np.cross(home, axis), pitch_axis)), float(np.dot(home, axis))))


def _sweep_pitch(arm: ArmRetargeter) -> np.ndarray:
    """The hand's pointing axis pitches 0 -> 140 -> 220 deg (through the +-180 deg wrap)."""
    angles = [0.0] * 20 + list(np.linspace(0, 140, 40)) + list(np.linspace(140, 220, 40)) + [220.0] * 20
    out = []
    for k, a in enumerate(angles):
        pose = VrPose(np.zeros(3), Rotation.from_euler("x", a, degrees=True).as_quat())
        out.append(_signed_pitch_deg(arm.update(VrControllerState("left", True, True, pose), HOME, now=k / 30).target_eef.astype(float)))
    return np.array(out)


def test_without_the_clamp_the_pitch_reverses_after_the_half_turn() -> None:
    pitch = _sweep_pitch(_arm())
    assert pitch.max() > 100.0
    assert pitch[-1] < -100.0  # the hand turned on the same way (220 deg), the gripper is at -140 deg


def test_with_the_clamp_the_pitch_saturates_instead_of_reversing() -> None:
    pitch = _sweep_pitch(_arm(swing_clamp_deg=150.0))
    assert np.all(np.diff(pitch[20:]) > -2.0)  # never turns back (filter ripple only)
    assert pitch[-1] == pytest.approx(150.0, abs=3.0)


def test_swing_clamp_is_a_no_op_inside_its_range() -> None:
    off, on = _arm(), _arm(swing_clamp_deg=150.0)
    for k in range(60):
        pose = VrPose(np.zeros(3), Rotation.from_euler("xy", [min(k, 40), min(k, 25)], degrees=True).as_quat())
        state = VrControllerState("left", True, True, pose)
        a = off.update(state, HOME, now=k / 30).target_eef
        b = on.update(state, HOME, now=k / 30).target_eef
        np.testing.assert_allclose(a, b, atol=1e-7)


def test_swing_clamp_validation() -> None:
    for bad in (10.0, 180.0, float("nan")):
        with pytest.raises(ValueError):
            _arm(swing_clamp_deg=bad)


# ------------------------------------------------------------------ presets
def test_default_preset_is_unchanged_and_steady_adds_exactly_the_two_changes() -> None:
    default = load_config(DEFAULT).collection.teleop
    steady = load_config(STEADY).collection.teleop
    assert default.safety.get("command_smoothing") is None and default.client.get("swing_clamp_deg") is None
    assert dict(steady.safety.command_smoothing) == {"min_cutoff_hz": 3.0, "beta": 3.0, "d_cutoff_hz": 3.0}
    assert steady.client.swing_clamp_deg == 150.0
    assert steady.client.yaw_scale == default.client.yaw_scale == 1.2


# ------------------------------------------------------------------ handler smoke + chain logs
def _follow(path: str, tmp_path, monkeypatch, logged: bool):
    import logging

    from tests.teleop_client import test_robodojo_teleop_loop as loop_
    from tests.teleop_client.test_robodojo_station import UPSTREAM_WS_FROM_XR

    if logged:
        monkeypatch.setenv(diag_log.ENV_DIR, str(tmp_path))
    else:
        monkeypatch.delenv(diag_log.ENV_DIR, raising=False)
    config, runtime, hand = loop_._make_loop(path)
    loop_._restart(runtime, hand, "left")
    reach = UPSTREAM_WS_FROM_XR.T @ np.asarray([0.12, 0.0, 0.10])
    logging.disable(logging.WARNING)
    try:
        loop_._run(config, runtime, hand, 2.5, lambda f: hand.position.__setitem__("left", reach * min(1.0, f * 1.5)))
    finally:
        logging.disable(logging.NOTSET)
    return runtime.transport.q.astype(float).copy(), runtime


def test_steady_preset_follows_the_hand_like_the_default_and_logs_every_stage(tmp_path, monkeypatch) -> None:
    q_default, _ = _follow(DEFAULT, tmp_path, monkeypatch, logged=False)
    q_steady, runtime = _follow(STEADY, tmp_path, monkeypatch, logged=True)
    assert np.max(np.abs((q_steady - q_default)[:6])) < 0.06  # same pose within ~3 deg after the settle time
    assert runtime.teleop_execution.smoother is not None
    for log in runtime.teleop_execution.arm_logs.values():
        if log is not None:
            log.close()
    (path,) = tmp_path.glob("arm_left_arm_*.csv")
    text = path.read_text().splitlines()
    assert text[0].startswith("# mono0=")
    rows = list(csv.DictReader(text[1:]))
    assert tuple(rows[0]) == diag_log.ArmLog.columns and len(rows) > 20
    last = rows[-1]
    for stage in ("ik", "proj", "cand", "act", "meas"):
        assert all(math.isfinite(float(last[f"{stage}{j}"])) for j in range(1, 7)), stage
    # the published command is the follow-capped candidate (no smoothing after the cap)
    assert float(last["act1"]) == pytest.approx(float(last["cand1"]), abs=1e-3)
