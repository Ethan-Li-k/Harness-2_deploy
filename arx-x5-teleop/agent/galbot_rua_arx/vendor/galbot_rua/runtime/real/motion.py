"""Pure, non-executable geometric previews. No robot client or time loop."""

import numpy as np
from scipy.spatial.transform import Rotation

from .vision import rigid


def vector(value, size):
    v = np.asarray(value, dtype=float)
    if v.shape != (size,) or not np.isfinite(v).all():
        raise ValueError(f"expected {size} finite values")
    return v


def width_plan(snapshot, arm, gripper, opening=None):
    (descriptor,) = [
        d
        for d in snapshot["endEffectorDescriptors"]
        if d["arm"] == arm + "_arm" and d["kind"] == "width"
    ]
    low, high = vector([descriptor["minWidthM"], descriptor["maxOpenWidthM"]], 2)
    if not 0 <= low < high or gripper not in (-1, 0, 1):
        raise ValueError("invalid gripper request or range")
    if opening is not None and (gripper != -1 or not 0 < opening <= 1):
        raise ValueError("opening is a fraction in (0, 1] for OPEN only")
    target = (
        None
        if gripper == 0
        else low
        if gripper == 1
        else low + (high - low) * (opening or 1)
    )
    return dict(arm=arm, target_width_m=target, executed=False, dry_run=True)


def preview(
    snapshot,
    offsets,
    arm,
    xyz,
    *,
    point="tool_tcp",
    quat_xyzw=None,
    pitch=None,
    yaw=None,
    roll=None,
    path="auto",
    gripper=0,
):
    """Interpolate a straight TCP path and express each step in base_link at the flange."""
    if path not in ("auto", "line") or point not in ("tool_tcp", "flange"):
        raise ValueError("only Cartesian line previews supported")
    (pose,) = [
        p
        for p in snapshot["armCartesianPoses"]
        if p["activeArm"] == arm + "_arm" and p["controlPoint"] == "flange"
    ]
    if pose["controlPoint"] != "flange":
        raise ValueError("require measured flange pose")
    if point == "tool_tcp" and arm not in offsets:
        raise ValueError("missing calibrated flange_from_tcp transform")
    offset = rigid(offsets[arm]) if point == "tool_tcp" else np.eye(4)
    p0 = vector(pose["position"], 3)
    q = vector(pose["orientation"], 4)
    if not np.isclose(np.linalg.norm(q), 1, atol=1e-4):
        raise ValueError("invalid feedback quaternion")
    flange = Rotation.from_quat(q)
    start = p0 + flange.apply(offset[:3, 3])
    mount = Rotation.from_matrix(offset[:3, :3])
    current = flange * mount
    target = vector(xyz, 3)
    goal = current
    if quat_xyzw is not None:
        if any(a is not None for a in (pitch, yaw, roll)):
            raise ValueError("ambiguous orientation")
        goal = Rotation.from_quat(vector(quat_xyzw, 4))
    elif any(a is not None for a in (pitch, yaw, roll)):
        # G1 task convention: tool +X points forward at zero yaw, base +Z up.
        if point != "tool_tcp":
            raise ValueError("use XYZW for flange orientation")
        angles = vector([yaw, pitch, roll], 3)
        goal = Rotation.from_euler("ZYX", angles, degrees=True)
    delta = target - start
    omega = (goal * current.inv()).as_rotvec()
    # Numerical sampling only. These are neither speed nor safety limits.
    length = np.linalg.norm(delta) + np.linalg.norm(omega) * np.linalg.norm(
        offset[:3, 3]
    )
    n = max(1, int(np.ceil(max(length / 0.005, np.linalg.norm(omega) / np.deg2rad(1)))))
    if n > 2000:
        raise ValueError("preview too large")
    steps = []
    prev = p0
    for i in range(1, n + 1):
        t = i / n
        rot = Rotation.from_rotvec(t * omega) * current * mount.inv()
        pos = start + delta * t - rot.apply(offset[:3, 3])
        steps.append(np.r_[pos - prev, omega / n].tolist())
        prev = pos
    # Dimensionless direction hints only. Keep translation and rotation separate
    # so metres and radians are never mixed in a norm.
    groups = np.asarray(steps).reshape(-1, 2, 3)
    norms = np.linalg.norm(groups, axis=2, keepdims=True)
    directions = np.divide(
        groups, norms, out=np.zeros_like(groups), where=norms > 1e-12
    )
    return dict(
        dry_run=True,
        executed=False,
        reached=False,
        arm=arm,
        point=point,
        start_xyz=start.tolist(),
        target_xyz=target.tolist(),
        target_quat_xyzw=goal.as_quat().tolist(),
        target_flange_m=prev.tolist(),
        frame="base_link",
        flange_deltas_m_rad=steps,
        unit_directions=directions.reshape(-1, 6).tolist(),
        gripper=width_plan(snapshot, arm, gripper),
        checks_pending=[
            "IK",
            "collision",
            "hardware limits",
            "feedback",
            "platform safety",
        ],
    )


def both(snapshot, offsets, *, left_xyz=None, right_xyz=None, path="auto", point="tool_tcp", **kwargs):
    if not set(kwargs) <= {
        a + "_" + k
        for a in ("left", "right")
        for k in ("pitch", "yaw", "roll", "gripper", "quat_xyzw", "point")
    }:
        raise ValueError("unsupported dual-arm options")
    plans = {}
    for arm, xyz in (("left", left_xyz), ("right", right_xyz)):
        args = {
            k[len(arm) + 1 :]: v for k, v in kwargs.items() if k.startswith(arm + "_")
        }
        if xyz is None:
            plans[arm] = width_plan(snapshot, arm, **args) if args else None
        else:
            args.setdefault("point", point)
            plans[arm] = preview(snapshot, offsets, arm, xyz, path=path, **args)
    return dict(dry_run=True, executed=False, synchronized=False, arms=plans)
