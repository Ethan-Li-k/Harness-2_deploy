"""Arm-to-arm clearance: no deadlock next to a held arm, and grippers may meet (no hardware).

2026-11-06 00:12 (hardware.log, eva.log): the arms stood 9.6 cm apart, inside the 0.10 m
band, and both stayed held for over a minute with the joints frozen. A held arm keeps
its last command, which it rests a few mrad short of; that path, on the side of the
other arm, was charged to the other arm's every new command, pulling back included.

Handovers need the grippers together, so x5_vr.py checks gripper point to gripper point
at min_gripper_distance_m (0) and every pair with a link origin at 0.08 m: at 01:28 the
check was off and the left wrist (link5) pressed into the right fingers.
"""

import numpy as np
import pytest

from core.app.handlers.clearance import StationClearance
from core.config import load_config
from robots.zoo.arx_x5 import ArxX5, station
from tests.teleop_client.test_robodojo_station import ARM_DISTANCE_CFG, REAL_CFG

GROUPS = ("left_arm", "right_arm")
ARMS = [np.arange(0, 6), np.arange(7, 13)]
# hardware.log 2026-11-06 00:12:10, joints_deg, both arms held 9.6 cm apart.
LOCK_LEFT_DEG = (45.1, 34.3, 10.9, 5.5, -30.0, -20.2)
LOCK_RIGHT_DEG = (-7.8, 99.8, 26.5, 82.6, 0.8, 26.7)


@pytest.fixture(scope="module")
def x5():
    # the 2026-11-06 logs were computed with the uncalibrated joint zeros: replay them on that model
    saved = station.JOINT_ZERO_CORRECTION
    station.JOINT_ZERO_CORRECTION = False
    try:
        robot = ArxX5()
        solver = robot.build_kinematics(
            dt=1 / 30, initial_qpos_groups=[[*station.home_qpos(g), 0.0] for g in GROUPS]
        )
    finally:
        station.JOINT_ZERO_CORRECTION = saved
    q = np.asarray(robot.initial_qpos, dtype=np.float64).copy()
    q[0:6] = np.deg2rad(LOCK_LEFT_DEG)
    q[7:13] = np.deg2rad(LOCK_RIGHT_DEG)
    return solver, q


def _check(path):
    return StationClearance.from_config(load_config(path).collection.teleop.safety.clearance, GROUPS)


def _gap(check, solver, q):
    left, right = check.points(solver, q)
    return float(np.linalg.norm(left[:, None] - right[None], axis=-1).min())


def test_the_0012_lock_an_arm_may_pull_back_beside_a_held_arm_resting_short(x5) -> None:
    solver, measured = x5
    check = _check(ARM_DISTANCE_CFG)  # 0.10 m on every pair, as when it locked
    assert 0.095 < _gap(check, solver, measured) < 0.10  # inside the band, as logged
    # The held right arm rests 4 mrad short of its last command on J1, toward the left.
    last = measured.copy()
    last[7] -= 0.004
    assert _gap(check, solver, last) < _gap(check, solver, measured) - 1e-3
    for retreat in (0.01, 0.03, 0.10):  # left J1 back toward HOME, out of the band
        command = last.copy()
        command[0] += retreat
        found = check.violations(solver, command, measured, ARMS, holding=[1], previous=last)
        assert found == [], (retreat, found)
    # Toward the right arm is still refused, and so is closing in on its held path.
    command = last.copy()
    command[0] -= 0.01
    assert [i for i, _ in check.violations(solver, command, measured, ARMS, holding=[1], previous=last)] == [0]


def test_an_arm_cannot_creep_tick_by_tick_toward_a_held_arm(x5) -> None:
    """The baseline is the held arm's path seen from where the moving arm is now, so
    small steps toward it do not each pass on a fresh, deeper baseline."""
    solver, measured = x5
    check = _check(ARM_DISTANCE_CFG)
    last = measured.copy()
    last[7] -= 0.004
    q = measured.copy()
    accepted = 0
    for _ in range(20):
        command = q.copy()
        command[0] -= 0.0005  # 0.5 mrad on left J1 per tick, toward the right arm
        command[7] = last[7]
        if check.violations(solver, command, q, ARMS, holding=[1], previous=q):
            break
        accepted += 1
        q = command.copy()
        q[7] = measured[7]  # the right arm keeps resting short of its command
    held_path_gap = _gap(check, solver, last)
    assert _gap(check, solver, q) >= held_path_gap - 1e-3, accepted


def _head_on(min_gripper):
    """Two point arms whose tool points +x (left) and -x (right, yaw 180): key points are
    the link origin and the fingertip 0.13 m ahead (finger edges on the tip)."""
    return StationClearance.from_config(
        dict(
            links=["a"],
            tool_link="a",
            tool=dict(length_m=0.13, axis=[1, 0, 0], finger_axis=[0, 1, 0], half_span_m=0.0),
            arms=dict(
                left_arm=dict(base_xyz_m=[0, 0.3, 0], base_yaw_deg=0),
                right_arm=dict(base_xyz_m=[0, -0.3, 0], base_yaw_deg=180),
            ),
            min_z_m=0.0,
            min_arm_distance_m=0.08,
            min_gripper_distance_m=min_gripper,
        ),
        GROUPS,
    )


class _PointSolver:
    """Arm i: its tool link at (x, y, z) = qpos[3i : 3i + 3] of its base, no rotation."""

    def arm_link_matrices(self, arm_index, qpos, names):
        qpos = np.asarray(qpos, dtype=float)
        poses = np.repeat(np.eye(4)[None], len(qpos), axis=0)
        poses[:, :3, 3] = qpos[:, 3 * arm_index : 3 * arm_index + 3]
        return np.repeat(poses[:, None], len(names), axis=1)


_POINT_ARMS = [np.arange(0, 3), np.arange(3, 6)]


def _tips_apart(gap):
    """Left tip at station x -gap/2, right tip at +gap/2 (both on y 0, z 0.2)."""
    x = -0.13 - gap / 2
    return np.asarray([x, -0.3, 0.2, x, -0.3, 0.2])  # right base frame is turned 180 deg


def test_grippers_may_meet_for_a_handover_but_links_keep_their_distance() -> None:
    solver = _PointSolver()
    check = _head_on(0.0)
    left, right = check.points(solver, _tips_apart(0.05))
    assert np.linalg.norm(left[1] - right[1]) == pytest.approx(0.05)  # tip to tip
    # Tips 5 cm -> 1 cm apart: only gripper points get close, the links stay 0.27 m apart.
    assert check.violations(solver, _tips_apart(0.01), _tips_apart(0.05), _POINT_ARMS) == []
    # With one distance for every pair (as before), the same handover is refused.
    strict = _head_on(None)
    assert [i for i, _ in strict.violations(solver, _tips_apart(0.01), _tips_apart(0.05), _POINT_ARMS)] == [0, 1]
    # The right link origin swung in to 5 cm of the left tip: refused (link pair, 0.08 m).
    measured = _tips_apart(0.05)  # left tip at station x -0.025
    command = measured.copy()
    command[3] = -0.025  # right base turned 180 deg: right origin at station x +0.025
    left, right = check.points(solver, command)
    assert np.linalg.norm(left[1] - right[0]) < 0.08
    assert [i for i, _ in check.violations(solver, command, measured, _POINT_ARMS)] == [1]


def test_teleop_config_checks_links_at_8_cm_and_lets_grippers_meet(x5) -> None:
    solver, _ = x5
    check = _check(REAL_CFG)
    limits = check.pair_limits()
    count = len(check.links) + 3
    assert limits.shape == (count, count)
    assert (limits[-3:, -3:] == 0.0).all()  # tip and finger edges of both grippers
    mask = np.ones_like(limits, dtype=bool)
    mask[-3:, -3:] = False
    assert (limits[mask] == pytest.approx(0.08))
    # The 01:28 contact: left link5 3.6 cm from a right finger edge, a link pair.
    assert limits[check.links.index("link5"), -2] == pytest.approx(0.08)


# ---------------------------------------------------------------- pair_limits_m (x5_vr_steady.py)
STEADY_CFG = "robodojo/configs/x5_vr_steady.py"


def test_steady_preset_relaxes_only_left_finger_edges_to_the_right_wrist(x5) -> None:
    """2026-11-08: the left finger edges may come to 2 cm of the right link6; every other pair keeps 8 cm."""
    default, steady = _check(REAL_CFG), _check(STEADY_CFG)
    names = [*steady.links, "tip", "edgeA", "edgeB"]
    link6 = names.index("link6")
    a, b = default.pair_limits(), steady.pair_limits()
    changed = np.argwhere(a != b)
    assert sorted(map(tuple, changed.tolist())) == [(names.index("edgeA"), link6), (names.index("edgeB"), link6)]
    assert b[names.index("edgeA"), link6] == pytest.approx(0.02) and b[names.index("edgeB"), link6] == pytest.approx(0.02)
    assert b[link6, names.index("edgeA")] == pytest.approx(0.08)    # the mirror pair (right edge, left link6) is unchanged
    assert b[names.index("tip"), link6] == pytest.approx(0.08)
    assert (b[-3:, -3:] == 0.0).all()                               # the grippers still meet


def test_pair_limits_apply_per_pair_not_to_the_whole_arm() -> None:
    """Head-on point arms: the right link origin swings to 5 cm of the left tip. In this symmetric model the
    right tip is then also 5 cm from the left origin, so two mirrored pairs are involved. Refused at the 8 cm
    link distance; still refused when only one of the two pairs is relaxed to 2 cm; accepted when both are."""
    def build(pairs):
        return StationClearance.from_config(
            dict(links=["a"], tool_link="a", tool=dict(length_m=0.13, axis=[1, 0, 0], finger_axis=[0, 1, 0], half_span_m=0.0),
                 arms=dict(left_arm=dict(base_xyz_m=[0, 0.3, 0], base_yaw_deg=0), right_arm=dict(base_xyz_m=[0, -0.3, 0], base_yaw_deg=180)),
                 min_z_m=0.0, min_arm_distance_m=0.08, min_gripper_distance_m=0.0, pair_limits_m=pairs),
            GROUPS,
        )

    solver = _PointSolver()
    measured = _tips_apart(0.05)
    command = measured.copy()
    command[3] = -0.025  # the right origin swings to 5 cm of the left tip
    left, right = build(None).points(solver, command)
    assert np.linalg.norm(left[1] - right[0]) < 0.08 and np.linalg.norm(left[0] - right[1]) < 0.08
    one_way = [dict(left="tip", right="a", min_m=0.02), dict(left="edge", right="a", min_m=0.02)]
    mirror = [dict(left="a", right="tip", min_m=0.02), dict(left="a", right="edge", min_m=0.02)]
    assert [i for i, _ in build(None).violations(solver, command, measured, _POINT_ARMS)] == [1]
    assert build(one_way).violations(solver, command, measured, _POINT_ARMS) != []   # the mirrored pair still holds
    both = build(one_way + mirror)
    assert both.violations(solver, command, measured, _POINT_ARMS) == []
    # 2 cm is still a limit: the origin 1 cm from the tip is refused.
    too_close = measured.copy()
    too_close[3] = 0.015  # right base is turned 180 deg: its origin at station x -0.015, 1 cm from the left tip
    left, right = both.points(solver, too_close)
    assert np.linalg.norm(left[1] - right[0]) < 0.02
    assert both.violations(solver, too_close, measured, _POINT_ARMS) != []


def test_pair_limits_m_validation() -> None:
    base = dict(links=["a", "b"], tool_link="b", tool=dict(length_m=0.1, axis=[1, 0, 0], finger_axis=[0, 1, 0], half_span_m=0.05),
                arms=dict(left_arm=dict(base_xyz_m=[0, 0.3, 0], base_yaw_deg=0), right_arm=dict(base_xyz_m=[0, -0.3, 0], base_yaw_deg=180)),
                min_z_m=0.0, min_arm_distance_m=0.08)
    ok = StationClearance.from_config({**base, "pair_limits_m": [dict(left="edge", right="b", min_m=0.02)]}, GROUPS)
    assert ok.pair_overrides == (((3, 4), (1,), 0.02),)
    for bad in ([dict(left="elbow", right="b", min_m=0.02)], [dict(left="edge", right="b")],
                [dict(left="edge", right="b", min_m=-1)], [dict(left="edge", right="b", min_m=0.02, extra=1)], "edge"):
        with pytest.raises(ValueError):
            StationClearance.from_config({**base, "pair_limits_m": bad}, GROUPS)
