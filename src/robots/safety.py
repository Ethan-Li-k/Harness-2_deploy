"""Separate sensor tolerance from strict commands; bounded smooth HOME trajectories."""
from __future__ import annotations
import numpy as np

DEFAULT_TELEOP_MAX_QPOS_STEP = 0.03
DEFAULT_FEEDBACK_TOLERANCE_RAD = 0.002
DEFAULT_RESET_MAX_QPOS_STEP = 0.01
DEFAULT_RESET_MAX_VELOCITY_RAD_S = 0.15


def _vector(robot, qpos):
    value = np.asarray(qpos, dtype=np.float64).reshape(-1).copy()
    expected = sum(group.dof for group in robot.actuator_groups)
    if value.shape != (expected,) or not np.all(np.isfinite(value)):
        raise ValueError(f"Invalid joint vector: expected {expected} finite values")
    return value


def _bounds(robot):
    limits = getattr(robot, "joint_position_limits", None)
    if limits is None:
        return
    offset = 0
    for group in robot.actuator_groups:
        bounds = limits[group.name]
        for index, name in enumerate(group.joint_names):
            if index == group.gripper_index:
                continue
            lower, upper = bounds[name]
            if not np.isfinite([lower, upper]).all() or lower >= upper:
                raise ValueError(f"Invalid limit for {group.name}.{name}")
            yield offset + index, f"{group.name}.{name}", lower, upper
        offset += group.dof


def validate_joint_positions(robot, qpos) -> None:
    """Command check: only numerical roundoff tolerance, never sensor tolerance."""
    value = _vector(robot, qpos)
    for index, name, lower, upper in _bounds(robot):
        if not lower - 1e-6 <= value[index] <= upper + 1e-6:
            raise ValueError(f"Joint limit: {name} outside [{lower}, {upper}] rad")


def bounded_feedback(robot, qpos, tolerance=DEFAULT_FEEDBACK_TOLERANCE_RAD):
    """Validate raw feedback and project only small encoder excursions to bounds.

    Raw observations stay untouched. This returned vector is a command reference,
    not a replacement for measured FK/observations or permission to move past limits.
    """
    tolerance = float(tolerance)
    if not np.isfinite(tolerance) or not 0 <= tolerance <= 0.02:
        raise ValueError("feedback_tolerance_rad must be finite and within [0, 0.02]")
    value = _vector(robot, qpos)
    for index, name, lower, upper in _bounds(robot):
        if not lower - tolerance <= value[index] <= upper + tolerance:
            raise ValueError(f"Feedback limit: {name} exceeds tolerance {tolerance} rad")
        value[index] = np.clip(value[index], lower, upper)
    return value


def reset_trajectory_steps(current, target, max_step: float) -> int:
    limit = float(max_step)
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError("reset max_qpos_step must be finite and positive")
    current = np.asarray(current, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if current.shape != target.shape or not np.isfinite([current, target]).all():
        raise ValueError("Invalid reset endpoints")
    # Half-cosine peak derivative is pi/2 times that of linear interpolation.
    return max(100, int(np.ceil(np.pi / 2 * np.max(np.abs(target-current)) / limit)) + 1)


def smooth_reset_trajectory(robot, current, target, publish_rate, safety):
    rate = float(publish_rate)
    step = float(safety.get("reset_max_qpos_step", DEFAULT_RESET_MAX_QPOS_STEP))
    velocity = float(safety.get("reset_max_velocity_rad_s", DEFAULT_RESET_MAX_VELOCITY_RAD_S))
    if not np.isfinite([rate, step, velocity]).all() or min(rate, step, velocity) <= 0:
        raise ValueError("Reset rate, step and velocity must be finite and positive")
    step = min(step, velocity / rate)
    raw = _vector(robot, current)
    start = bounded_feedback(robot, raw, safety.get("feedback_tolerance_rad", DEFAULT_FEEDBACK_TOLERANCE_RAD))
    validate_joint_positions(robot, target)
    # A projection must itself fit the per-tick budget, including at high publish rates.
    if np.max(np.abs(start-raw)) > step + 1e-6:
        raise ValueError("Feedback correction exceeds reset per-tick motion budget")
    steps = reset_trajectory_steps(start, target, step)
    blend = (1.0 - np.cos(np.linspace(0.0, np.pi, steps))) / 2.0
    path = start + blend[:,None] * (np.asarray(target)-start)
    path[:,list(robot.gripper_indices)] = raw[list(robot.gripper_indices)]
    return path.astype(np.float32)
