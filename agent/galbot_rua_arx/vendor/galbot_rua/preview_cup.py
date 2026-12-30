"""Replay-only geometry diagnostic. No robot connection or command output."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp

from .run_g1_agent import replay
from .runtime.real.offline_geometry import (
    ArmCheck,
    cup_geometry,
    estimate_pads,
    mount_pose,
    timing,
)


def path(start, rotation, cup, yaw, pitch):
    center = np.array(cup["center_m"])
    radius = cup["radius_m"]
    target = Rotation.from_euler("ZY", [yaw, pitch], degrees=True).as_matrix()
    offset = 2.5 * radius * target[:, 0]
    pre = center - offset
    pts = np.array(
        [
            start,
            [*pre[:2], max(start[2], cup["rim_z_m"] + radius)],
            pre,
            center,
            center + [0, 0, radius],
        ]
    )
    poses = []
    for i, (p, q) in enumerate(zip(pts, pts[1:])):
        a = rotation if i == 0 else target
        interp = Slerp([0, 1], Rotation.from_matrix([a, target]))
        for t in np.linspace(
            0, 1, max(2, int(np.ceil(np.linalg.norm(q - p) / 0.015)) + 1)
        )[1:]:
            poses.append((p + t * (q - p), interp(t).as_matrix()))
    return pts, poses


def preview(root, folder):
    host = replay(root / "replay", None)
    f = host.frames["cam_left_wrist"]
    conf = json.loads((folder / "regions.json").read_text())
    if f.time_ns != conf["frame_ns"]:
        raise ValueError("regions are specific to a single image")
    plan = json.loads((root / "attempt2/plan.json").read_text())
    if plan["plan"]["arm"] != "left" or plan["can_execute"] or plan["executed"]:
        raise ValueError("expected left dry run")
    mask = np.asarray(Image.open(root / "attempt2/2-cam_left_wrist.png")) > 0
    if mask.shape != f.depth.shape:
        raise ValueError("mask mismatch")
    ctx = json.loads(
        (root / "replay/left_arm_camera/state/capture_context.json").read_text()
    )
    model = json.loads((folder / "model.json").read_text())
    arm = ArmCheck(model, ctx, host.snapshot, "left_arm_end_effector_mount_link")
    mount = mount_pose(f)
    if not np.allclose(mount, arm.fk(arm.q[arm.ids]), atol=1e-5, rtol=0):
        raise ValueError("frame FK mismatch")
    gap = next(
        s["values"][0]
        for s in host.snapshot["endEffectorStatuses"]
        if s["available"] and s["arm"] == "left_arm" and s["kind"] == "width"
    )
    cal = estimate_pads(f, gap, conf["fit"], conf["check"], conf["raw_range"])
    tcp = np.array(cal["midpoint_mount_m"])
    cup = cup_geometry(f, mask, cal["scale_m"], conf["desk"])
    other = cup_geometry(f, mask, 0.0001, conf["desk"])
    start = mount[:3, 3] + mount[:3, :3] @ tcp
    variants = []
    for yaw, pitch in [
        (0, 0),
        (10, 25),
        (15, 10),
        (20, 20),
        (25, 10),
        (30, 0),
        (35, 20),
    ]:
        pts, poses = path(start, mount[:3, :3], cup, yaw, pitch)
        errs = arm.check(poses, tcp)
        variants.append(
            dict(
                yaw_deg=yaw,
                pitch_deg=pitch,
                samples=len(poses),
                points_m=pts.tolist(),
                max_position_mm=1000 * errs[:, 0].max(),
                max_rotation_deg=errs[:, 1].max(),
            )
        )
    return dict(
        can_execute=False,
        frame="base_link",
        frame_ns=f.time_ns,
        timing=timing(host.frames),
        calibration=cal,
        cup=cup,
        alternative_at_100um=other,
        labels=["start", "above_approach", "approach", "center", "hypothetical_lift"],
        variants=variants,
        limitations="Archived left RGBD only. Separate width snapshot, assumed alignment, pad midpoint proxy, hypothetical orientation. No collision or physical validation.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(json.dumps(preview(args.episode, args.folder), allow_nan=False, indent=2))
