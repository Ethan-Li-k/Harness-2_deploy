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


def _group_bounds(robot):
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
            yield group.name, offset + index, f"{group.name}.{name}", lower, upper
        offset += group.dof


def _bounds(robot):
    for _group, index, name, lower, upper in _group_bounds(robot):
        yield index, name, lower, upper


def clip_within_tolerance(robot, qpos, tolerance, *, what="command"):
    """Arm joints at most ``tolerance`` past a limit are clipped onto it; more raises.

    Teleop builds commands from measured joints, which may read up to the feedback
    tolerance past a limit (J2/J3 rest on their 0 stop at HOME). Such an excursion is
    sensor noise, not a request to move past the limit: clipping only moves the command
    inward, by at most ``tolerance`` (2026-11-05: ~200 teleop ticks dropped on
    "Joint limit: right_arm.joint2/joint3", so the arm stopped responding)."""
    value = _vector(robot, qpos)
    tolerance = float(tolerance)
    for index, name, lower, upper in _bounds(robot):
        if not lower - tolerance - 1e-6 <= value[index] <= upper + tolerance + 1e-6:
            raise ValueError(
                f"Joint limit ({what}): {name}={value[index]:.5f} outside [{lower}, {upper}] rad"
            )
        value[index] = np.clip(value[index], lower, upper)
    return value


def validate_joint_positions(robot, qpos) -> None:
    """Command check: only numerical roundoff tolerance, never sensor tolerance."""
    value = _vector(robot, qpos)
    for index, name, lower, upper in _bounds(robot):
        if not lower - 1e-6 <= value[index] <= upper + 1e-6:
            raise ValueError(
                f"Joint limit: {name}={value[index]:.5f} outside [{lower}, {upper}] rad"
            )


def project_teleop_command(
    robot, qpos, *, solver_tolerance=0.0, margin=0.0, groups=None, reference=None, measured=None
):
    """Clip an IK solution into the teleop command range.

    The IK treats joint limits as a soft (augmented-Lagrangian) constraint, so a
    solution at a limit can overshoot it by ~1e-4 rad, or by much more when the target
    pose needs the joint past its limit. Overshoot past the URDF limits of at most
    ``solver_tolerance`` is projected back; more raises, and the teleop handler then
    holds that arm. Either way the caller still checks the projected pose by FK. The
    command range is the URDF range shrunk by ``margin`` on each side, and every
    solution is clipped into it. A joint already inside that margin band (a folded
    rest pose such as HOME may sit there) may stay or move out but never deeper
    (PhysRSI's rule): the range is widened only up to the shallower of ``reference``
    (the arm's last command, so measurement noise or sag cannot ratchet it deeper) and
    ``measured`` (where the joint really is). Without either, the range is widened to
    contain HOME (``robot.initial_qpos``).
    ``groups`` (actuator group names) limits the check and the clipping to those
    groups, so one arm's overshoot can be handled without touching the other arm.
    """
    tolerance = float(solver_tolerance)
    margin = float(margin)
    if not np.isfinite(tolerance) or not 0 <= tolerance <= np.pi:
        raise ValueError("IK limit tolerance must be finite and within [0, pi] rad")
    if not np.isfinite(margin) or not 0 <= margin <= 0.5:
        raise ValueError("command limit margin must be finite and within [0, 0.5] rad")
    value = _vector(robot, qpos)
    anchors = [_vector(robot, a) for a in (reference, measured) if a is not None]
    if not anchors and margin > 0:
        anchors = [_vector(robot, robot.initial_qpos)]
    selected = None if groups is None else {str(group) for group in groups}
    for group, index, name, lower, upper in _group_bounds(robot):
        if selected is not None and group not in selected:
            continue
        if not lower - tolerance - 1e-6 <= value[index] <= upper + tolerance + 1e-6:
            raise ValueError(
                f"IK limit: {name}={value[index]:.5f} outside [{lower}, {upper}] rad "
                f"by more than {tolerance} rad"
            )
        low, high = lower + margin, upper - margin
        if anchors:
            low = min(low, max(lower, max(anchor[index] for anchor in anchors)))
            high = max(high, min(upper, min(anchor[index] for anchor in anchors)))
        value[index] = np.clip(value[index], low, high)
    return value


def limit_toward_measured(robot, qpos, measured, *, margin=0.0, lead=0.0, reference=None):
    """Final per-joint bounds of a teleop command, relative to the measured joints.

    - Margin band (PhysRSI): a joint may not end deeper inside the ``margin`` band at
      either URDF limit than it is measured now, nor than ``reference`` (the last
      command) if given, so that a sagging joint cannot walk a target into the band.
    - Lead (``lead`` > 0): a joint command stays within ``lead`` rad of the measured
      joint, so a trailing arm is never asked to cover more than that at once. ``lead``
      is one number or one per qpos entry (0 = that joint unbounded).
    The clip only ever moves a command toward the measured joint or the reference.
    Grippers are untouched.
    """
    margin = float(margin)
    if not np.isfinite(margin) or not 0 <= margin <= 0.5:
        raise ValueError("command limit margin must be finite and within [0, 0.5] rad")
    value = _vector(robot, qpos)
    leads = np.asarray(lead, dtype=np.float64)
    if leads.ndim == 0:
        leads = np.full(value.shape, float(leads))
    if leads.shape != value.shape or not np.all(np.isfinite(leads)) or np.any(leads < 0):
        raise ValueError("command lead must be finite and >= 0 rad, one value or one per joint")
    now = _vector(robot, measured)
    anchor = now if reference is None else _vector(robot, reference)
    for index, _name, lower, upper in _bounds(robot):
        here = float(np.clip(now[index], lower, upper))
        last = float(np.clip(anchor[index], lower, upper))
        low = min(lower + margin, max(here, last))
        high = max(upper - margin, min(here, last))
        joint_lead = float(leads[index])
        if joint_lead > 0:
            low, high = max(low, here - joint_lead), min(high, here + joint_lead)
        value[index] = np.clip(value[index], low, high)
    return value


def clip_to_limits(robot, qpos):
    """Arm joints clipped into their limits however far outside (grippers untouched).

    Only for stopping an arm that no longer follows commands (a hardware fault), where
    raising like ``bounded_feedback`` would leave the other arms unstopped.
    """
    value = _vector(robot, qpos)
    for index, _name, lower, upper in _bounds(robot):
        value[index] = np.clip(value[index], lower, upper)
    return value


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
