"""IK solutions are clipped into the teleop command range (soft-limit overshoot, margin)."""

import numpy as np
import pytest

from robots.safety import project_teleop_command, validate_joint_positions
from robots.zoo.arx_x5 import ArxX5

DEG = np.pi / 180.0


def _home() -> np.ndarray:
    return np.asarray(ArxX5().initial_qpos, dtype=np.float64)


def test_small_soft_limit_overshoot_is_projected_onto_the_limit() -> None:
    robot = ArxX5()
    q = _home()
    q[2] = -2e-4  # left J3 just below its 0 lower limit, as the IK returns at HOME
    with pytest.raises(ValueError, match="Joint limit"):
        validate_joint_positions(robot, q)
    out = project_teleop_command(robot, q, solver_tolerance=0.02)
    assert out[2] == 0.0
    validate_joint_positions(robot, out)


def test_overshoot_beyond_the_solver_tolerance_is_rejected() -> None:
    robot = ArxX5()
    q = _home()
    q[1] = -0.03
    with pytest.raises(ValueError, match="IK limit: left_arm.joint2"):
        project_teleop_command(robot, q, solver_tolerance=0.02)


def test_margin_keeps_commands_5deg_inside_limits_but_never_excludes_home() -> None:
    robot = ArxX5()
    home = _home()
    q = home.copy()
    q[3] = 89.0 * DEG  # left J4, limit +-90
    q[8] = -1e-4  # right J2 below its HOME (0.3 deg) and the 0 limit
    out = project_teleop_command(robot, q, solver_tolerance=0.02, margin=5 * DEG)
    assert out[3] == pytest.approx(85.0 * DEG)
    # HOME J2 rests inside the 5 deg margin: the bound widens to HOME, not to 0.
    assert out[8] == pytest.approx(home[8])
    np.testing.assert_allclose(
        project_teleop_command(robot, home, solver_tolerance=0.02, margin=5 * DEG), home
    )


def test_a_joint_in_the_margin_band_may_stay_or_leave_but_never_go_deeper() -> None:
    """Codex round 6: the HOME exemption let teleop put J2/J3 back at ~1 deg forever.
    With the current command as reference (PhysRSI's rule) the band only ratchets out."""
    robot = ArxX5()
    home = _home()

    def project(q, reference):
        return project_teleop_command(
            robot, q, solver_tolerance=0.02, margin=5 * DEG, reference=reference
        )

    deeper = home.copy()
    deeper[1] = 0.1 * DEG  # left J2: HOME rests at 0.2 deg
    assert project(deeper, home)[1] == pytest.approx(home[1])  # stays, not deeper
    out_of_band = home.copy()
    out_of_band[1] = 3.0 * DEG
    back = home.copy()
    back[1] = 1.0 * DEG
    assert project(back, out_of_band)[1] == pytest.approx(3.0 * DEG)
    left_band = home.copy()
    left_band[1] = 6.0 * DEG
    assert project(back, left_band)[1] == pytest.approx(5.0 * DEG)
    np.testing.assert_allclose(project(home, home), home)
