"""Offline estimates only. No actuator, joint command export or network dependency."""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .vision import rigid


def timing(frames, limit_ms=20):
    stamps = [f.time_ns for f in frames.values()]
    if not stamps or min(stamps) <= 0 or limit_ms < 0 or not np.isfinite(limit_ms):
        raise ValueError("invalid timestamps or skew bound")
    skew = (max(stamps) - min(stamps)) / 1e6
    return dict(
        skew_ms=skew,
        within_window=skew <= limit_ms,
        rgbd_exact={
            k: bool(f.time_ns == f.depth_time_ns)
            for k, f in frames.items()
            if f.depth is not None
        },
    )


def mount_pose(frame):
    ext = frame.calibration["robotExtrinsics"]
    if (
        ext["status"] != "available"
        or ext["toFrame"] != frame.calibration["frameId"]
        or ext["semantics"] != "robot_mount_to_camera"
    ):
        raise ValueError("optical frame mismatch")
    return rigid(frame.base_from_optical) @ np.linalg.inv(
        rigid(ext["canonicalTransform"])
    )


def region(frame, box):
    x0, y0, x1, y1 = box
    h, w = frame.rgb.shape[:2]
    if not 0 <= x0 < x1 <= w or not 0 <= y0 < y1 <= h:
        raise ValueError("invalid rectangle")
    mask = np.zeros((h, w), dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask


def cloud(frame, mask, scale):
    if frame.depth is None or not frame.time_ns or frame.time_ns != frame.depth_time_ns:
        raise ValueError("require same-frame RGB and depth")
    r, c = np.nonzero(mask & (frame.depth > 0))
    if r.size < 30:
        raise ValueError("sparse depth")
    return frame.project(r, c, scale)[0]


def estimate_pads(frame, width_m, pads, check_pads, raw_range):
    """Fit scale to measured gap. Validate on distinct pixels of the same surfaces."""
    if not 0 < width_m < 1 or len(pads) != 2 or len(check_pads) != 2:
        raise ValueError("need positive width and two pairs of pad regions")
    base = mount_pose(frame)
    regions = [region(frame, b) for b in [*pads, *check_pads]]
    if np.max(np.sum(regions, axis=0)) > 1:
        raise ValueError("overlapping fit and check pixels")

    def centers(group, scale):
        result = []
        for mask in group:
            pts = cloud(
                frame,
                mask & (frame.depth >= raw_range[0]) & (frame.depth <= raw_range[1]),
                scale,
            )
            result.append(np.median((pts - base[:3, 3]) @ base[:3, :3], axis=0))
        return np.array(result)

    def gap(q):
        return abs(q[0, 1] - q[1, 1])

    raw_gap = gap(centers(regions[:2], 1.0))
    if not np.isfinite(raw_gap) or raw_gap < 1:
        raise ValueError("degenerate pad gap")
    scale = width_m / raw_gap
    train = centers(regions[:2], scale)
    check = centers(regions[2:], scale)
    tcp = train.mean(axis=0)
    return dict(
        scale_m=scale,
        observed_width_m=width_m,
        holdout_gap_m=gap(check),
        holdout_error_m=gap(check) - width_m,
        midpoint_mount_m=tcp.tolist(),
        holdout_midpoint_m=check.mean(axis=0).tolist(),
        midpoint_shift_m=float(np.linalg.norm(tcp - check.mean(axis=0))),
        inferred_only=True,
    )


def cup_geometry(frame, mask, scale, desk):
    """Fit an upright cylindrical rim to upper visible surface samples."""
    points = cloud(frame, mask, scale)
    levels = [
        float(np.median(cloud(frame, region(frame, box), scale)[:, 2])) for box in desk
    ]
    bottom = float(np.median(levels))
    rim = float(np.quantile(points[:, 2], 0.95))
    if not 0 < rim - bottom < 0.5:
        raise ValueError("inconsistent table and rim")
    top = points[points[:, 2] >= np.quantile(points[:, 2], 0.55), :2]
    center = np.median(top, axis=0)

    def residual(v):
        return np.linalg.norm(top - v[:2], axis=1) - v[2]

    seed = np.r_[center, np.median(np.linalg.norm(top - center, axis=1))]
    fit = least_squares(residual, seed, loss="soft_l1", f_scale=0.002)
    if not fit.success or not 0 < fit.x[2] < 0.25 or not np.isfinite(fit.x).all():
        raise ValueError("invalid rim")
    return dict(
        center_m=[*fit.x[:2], (rim + bottom) / 2],
        radius_m=fit.x[2],
        rim_z_m=rim,
        desk_z_m=bottom,
        desk_range_m=float(np.ptp(levels)),
        radial_p90_m=float(np.quantile(abs(fit.fun), 0.90)),
    )


class ArmCheck:
    """Numerical consistency against render joints only. Never return IK vectors."""

    def __init__(self, model, context, snapshot, mount):
        js = context["jointState"]
        if any(
            js["modelBinding"][k] != model[k] or snapshot["robot"][k] != model[k]
            for k in ("configRevision", "layoutId")
        ):
            raise ValueError("model revision mismatch")
        self.q = np.array(js["positionsRadians"])
        names = js["orderedJoints"]
        limits = {v["name"]: v for v in snapshot["jointState"]["joints"]}
        edges = {j["childLink"]: j for j in model["joints"]}
        self.chain = []
        self.ids = []
        while mount != "base_link":
            j = edges[mount]
            t = np.eye(4)
            t[:3, :3] = Rotation.from_euler("xyz", j["originRpy"]).as_matrix()
            t[:3, 3] = j["originXyz"]
            idx = j["positionIndex"]
            if idx >= 0:
                if names[idx] != j["name"] or j["jointType"] != "revolute":
                    raise ValueError("unmatched joint")
                if "_arm_" in j["name"]:
                    self.ids.append(idx)
            self.chain.insert(0, (t, idx, np.asarray(j["axis"])))
            mount = j["parentLink"]
        if len(self.ids) != 7:
            raise ValueError("expected seven arm joints")
        self.bounds = np.array(
            [
                [limits[names[i]][k] for i in self.ids]
                for k in ("minPosition", "maxPosition")
            ]
        )

    def fk(self, arm):
        q = self.q.copy()
        q[self.ids] = arm
        m = np.eye(4)
        for t, idx, axis in self.chain:
            m = m @ t
            if idx >= 0:
                m[:3, :3] = m[:3, :3] @ Rotation.from_rotvec(axis * q[idx]).as_matrix()
        return m

    def check(self, poses, tcp):
        arm = self.q[self.ids]
        errors = []
        for pos, rot in poses:

            def error(q):
                m = self.fk(q)
                return np.r_[
                    m[:3, 3] + m[:3, :3] @ tcp - pos,
                    0.1 * Rotation.from_matrix(rot.T @ m[:3, :3]).as_rotvec(),
                ]

            fit = least_squares(
                error, arm, bounds=self.bounds, max_nfev=60, ftol=1e-8, gtol=1e-8
            )
            arm = fit.x
            errors.append(
                [
                    np.linalg.norm(fit.fun[:3]),
                    np.degrees(np.linalg.norm(fit.fun[3:]) / 0.1),
                ]
            )
        return np.asarray(errors)
