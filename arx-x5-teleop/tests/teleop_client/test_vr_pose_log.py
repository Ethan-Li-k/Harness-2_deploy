from __future__ import annotations

import csv
import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from teleop_client.vr import diag_log
from teleop_client.vr.retarget import (
    ArmRetargeter,
    GripperMapping,
    OneEuroConfig,
    VrControllerState,
    VrPose,
)

HOME_ROT = Rotation.from_euler("z", 90, degrees=True)
HOME = np.r_[0.0, 0.25, 0.20, HOME_ROT.as_quat()[[3, 0, 1, 2]], 1.0]


def _retargeter(**overrides) -> ArmRetargeter:
    kwargs = dict(
        base_from_xr_rotation=np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]]),
        position_scale=1.0,
        gripper=GripperMapping(),
        one_euro=OneEuroConfig(1.5, 10.0, 1.5, 2.0, 3.0),
        rotation_mode="roll_pitch_yaw",
        roll_controller_axis=np.array([0, 0, -1.0]),
        roll_tool_axis=np.array([1, 0, 0.0]),
        pitch_controller_axis=np.array([1, 0, 0.0]),
        yaw_controller_axis=np.array([0, 1, 0.0]),
        pivot_offset=np.array([0.13, 0, 0]),
        label="left",
    )
    kwargs.update(overrides)
    return ArmRetargeter(**kwargs)


def _drive(retargeter: ArmRetargeter, yaw_deg: float, ticks: int = 90) -> np.ndarray:
    target = HOME
    for k in range(ticks):
        yaw = yaw_deg * min(1.0, k / 30)
        pose = VrPose(np.zeros(3), Rotation.from_euler("y", yaw, degrees=True).as_quat())
        state = VrControllerState("left", True, True, pose)
        target = retargeter.update(state, HOME, now=k / 30).target_eef.astype(float)
    return target


def _tool_yaw_deg(target: np.ndarray) -> float:
    axis = Rotation.from_quat(target[[4, 5, 6, 3]]).apply([1, 0, 0])
    home_axis = HOME_ROT.apply([1, 0, 0])
    delta = math.atan2(axis[1], axis[0]) - math.atan2(home_axis[1], home_axis[0])
    return math.degrees((delta + math.pi) % (2 * math.pi) - math.pi)


def test_pose_log_is_off_unless_the_env_var_is_set(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv(diag_log.ENV_DIR, raising=False)
    retargeter = _retargeter()
    _drive(retargeter, 10, ticks=5)
    assert retargeter._pose_log is None
    assert list(tmp_path.iterdir()) == []


def test_pose_log_writes_one_row_per_engaged_tick(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv(diag_log.ENV_DIR, str(tmp_path))
    retargeter = _retargeter()
    _drive(retargeter, 20, ticks=40)
    retargeter._pose_log.close()
    (path,) = tmp_path.glob("vr_pose_left_*.csv")
    lines = [line for line in path.open() if not line.startswith("#")]  # first line: clock comment
    assert path.read_text().startswith("# mono0=")
    rows = list(csv.DictReader(lines))
    assert tuple(rows[0]) == diag_log.PoseLog.columns
    assert len(rows) == 40
    assert rows[0]["latched"] == "1" and rows[1]["latched"] == "0"
    # the hand yawed 20 deg about the controller's +Y; no deadband configured, no scale
    assert float(rows[-1]["raw_yaw_deg"]) == pytest.approx(20.0, abs=0.1)
    assert float(rows[-1]["applied_yaw_deg"]) == pytest.approx(20.0, abs=0.1)


def test_pose_log_failure_never_reaches_the_teleop_loop(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv(diag_log.ENV_DIR, str(tmp_path))
    retargeter = _retargeter()
    _drive(retargeter, 10, ticks=3)
    retargeter._pose_log._file.close()  # the next write raises ValueError
    _drive(retargeter, 10, ticks=3)  # must not raise
    diag_log.flush()  # the writer thread notices the closed file
    assert retargeter._pose_log._file is None


def test_yaw_scale_scales_only_the_yaw_channel(monkeypatch) -> None:
    monkeypatch.delenv(diag_log.ENV_DIR, raising=False)
    base = _drive(_retargeter(yaw_scale=1.0), 30)
    more = _drive(_retargeter(yaw_scale=1.2), 30)
    assert _tool_yaw_deg(more) == pytest.approx(1.2 * _tool_yaw_deg(base), rel=0.02)
    # the rotation turns about the fingertip (pivot_offset 0.13 m), so link6 moves with the
    # yaw but the fingertip does not; the tool axis elevation (pitch) is untouched too
    fingertip = lambda t: t[:3] + Rotation.from_quat(t[[4, 5, 6, 3]]).apply([0.13, 0, 0])  # noqa: E731
    np.testing.assert_allclose(fingertip(more), fingertip(base), atol=2e-3)
    elevation = lambda t: Rotation.from_quat(t[[4, 5, 6, 3]]).apply([1, 0, 0])[2]  # noqa: E731
    assert elevation(more) == pytest.approx(elevation(base), abs=1e-6)


def test_a_slow_disk_never_blocks_the_caller_and_a_full_queue_drops_instead_of_waiting(monkeypatch, tmp_path) -> None:
    import time

    from teleop_client import diag

    monkeypatch.setenv(diag_log.ENV_DIR, str(tmp_path))
    log = diag_log.PoseLog.from_env("left")
    real = log._write_line
    monkeypatch.setattr(log, "_write_line", lambda line: (time.sleep(0.05), real(line)))  # every line takes 50 ms
    monkeypatch.setattr(diag, "_QUEUE", diag.queue.Queue(maxsize=20))
    nan = float("nan")
    zeros = np.zeros(8)
    started = time.monotonic()
    for k in range(500):
        log.write(float(k), False, np.zeros(3), np.array([0, 0, 0, 1.0]), zeros, zeros, None, 0.0, None)
    elapsed = time.monotonic() - started
    assert elapsed < 0.5, f"the caller waited for the disk: {elapsed:.2f} s for 500 rows"  # 500 x 50 ms would be 25 s
    assert log._dropped > 400 and nan != nan
