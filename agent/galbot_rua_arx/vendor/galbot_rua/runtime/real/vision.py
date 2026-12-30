"""Geometry of a single immutable GUI capture. Optical Z is not ray length."""

from dataclasses import dataclass
import json

import numpy as np


def rigid(values):
    t = np.asarray(values, dtype=float).reshape(4, 4)
    r = t[:3, :3]
    if (
        not np.isfinite(t).all()
        or not np.allclose(t[3], [0, 0, 0, 1])
        or not np.allclose(r.T @ r, np.eye(3), atol=1e-5)
        or np.linalg.det(r) < 0
    ):
        raise ValueError("invalid rigid transform")
    return t


@dataclass
class Frame:
    rgb: np.ndarray
    depth: np.ndarray | None
    calibration: dict
    base_from_optical: np.ndarray
    time_ns: int
    depth_time_ns: int | None
    depth_calibration: dict | None

    @classmethod
    def decode(cls, channel, meta, snapshot, read):
        context = json.loads(read("state/capture_context.json"))
        for doc in (meta, context):
            if any(
                doc[key] != snapshot["robot"][key]
                for key in ("robotId", "configRevision")
            ):
                raise ValueError("capture and snapshot identity mismatch")
        (pose,) = [p for p in context["cameraPoses"] if p["channel"] == channel]
        if pose["fromFrame"] != "base_link":
            raise ValueError("missing base_link pose")
        frames = [f for f in meta["frames"] if f["channel"] == channel]

        def load(kind, encoding):
            (f,) = [f for f in frames if f["modality"] == kind]
            enc = f["encoding"]
            valid_enc = (encoding, "jpeg") if kind == "rgb" else (encoding,)
            if not f["fresh"] or enc not in valid_enc:
                raise ValueError("unsupported or stale capture frame")
            cal = json.loads(read(f"calibration/{channel}.{kind}.json"))
            if (
                cal["channel"] != channel
                or cal["modality"] != kind
                or cal["frameId"] != pose["toFrame"]
                or any(cal[k] != f[k] for k in ("width", "height"))
            ):
                raise ValueError("frame calibration mismatch")
            if kind == "rgb":
                ext = "rgb.jpg" if enc == "jpeg" else "rgb.bgr8"
            else:
                ext = "depth.raw"
            path = f"channels/{channel}/{ext}"
            if f["path"] != path:
                raise ValueError("unexpected frame path")
            raw = read(path)
            hw = (f["height"], f["width"])
            if kind == "rgb" and enc == "jpeg":
                from io import BytesIO
                from PIL import Image
                pixels = np.asarray(Image.open(BytesIO(raw)).convert("RGB"), dtype=np.uint8)
            elif kind == "rgb":
                pixels = np.frombuffer(raw, np.uint8).reshape(*hw, 3)[:, :, ::-1].copy()
            else:
                pixels = np.frombuffer(raw, "<u2").reshape(hw)
            return pixels, cal, int(f["sourceTimestampNanoseconds"])

        rgb, cal, stamp = load("rgb", "bgr")
        depth = dc = ds = None
        if any(f.get("modality") == "depth" for f in frames):
            depth, dc, ds = load("depth", "depth16le")
            if stamp != ds or any(
                dc[k] != cal[k]
                for k in ("width", "height", "K", "D", "distortionModel", "frameId")
            ):
                raise ValueError("require synchronized, registered RGB-D")
        return cls(rgb, depth, cal, rigid(pose["canonicalTransform"]), stamp, ds, dc)

    def verify_scale(self, samples, scale, *, tolerance_m):
        """Compare independent optical-Z references (row, col, metres) to raw depth."""
        if not samples or not np.isfinite(tolerance_m) or tolerance_m <= 0:
            raise ValueError("reference samples and positive tolerance required")
        errors = []
        for row, col, expected in samples:
            if not np.isfinite(expected) or expected <= 0:
                raise ValueError("invalid reference depth")
            errors.append(self.point(row, col, scale)["depth_m"] - expected)
        return dict(errors_m=errors, passed=max(map(abs, errors)) <= tolerance_m)

    def project(self, rows, cols, scale):
        if self.depth is None:
            raise ValueError("RGB only: no registered depth")
        if scale is None or not np.isfinite(scale) or scale <= 0:
            raise ValueError("explicit metres per depth unit required")
        z = self.depth[rows, cols].astype(float) * scale
        if (z <= 0).any() or not np.isfinite(z).all():
            raise ValueError("invalid depth")
        rays = self.rays(rows, cols)
        return rays * z[:, None] + self.base_from_optical[:3, 3], z

    def rays(self, rows, cols):
        k = np.array(self.calibration["K"], float).reshape(3, 3)
        d = np.array(self.calibration["D"], float)
        if (
            not np.isfinite(k).all()
            or not np.isfinite(d).all()
            or min(k[0, 0], k[1, 1]) <= 0
        ):
            raise ValueError("invalid intrinsics")
        x, y = (cols - k[0, 2]) / k[0, 0], (rows - k[1, 2]) / k[1, 1]
        if np.any(d):
            dm = str(self.calibration["distortionModel"])
            if dm == "Inverse Brown Conrady":
                k1, k2, p1, p2, k3 = d
                r2 = x * x + y * y
                radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
                x, y = (
                    x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
                    y * radial + 2 * p2 * x * y + p1 * (r2 + 2 * y * y),
                )
            elif dm.lower() in ("kannala_brandt", "equidistant", "fisheye"):
                import cv2

                pts = np.stack((cols, rows), axis=-1).astype(np.float64).reshape(-1, 1, 2)
                und = cv2.fisheye.undistortPoints(pts, k, d[:4].reshape(4, 1)).reshape(-1, 2)
                x, y = und[:, 0], und[:, 1]
            else:
                raise ValueError("unknown distortion model: " + dm)
        t = self.base_from_optical
        return np.stack((x, y, np.ones_like(x)), axis=-1) @ t[:3, :3].T

    def point(self, row, col, scale):
        if not (0 <= row < self.rgb.shape[0] and 0 <= col < self.rgb.shape[1]):
            raise ValueError("pixel outside image")
        xyz, z = self.project(np.array([row]), np.array([col]), scale)
        return dict(
            pixel=[row, col],
            world_xyz=xyz[0].tolist(),
            depth_m=float(z[0]),
            frame="base_link",
        )

    def locate_mask(self, mask, scale):
        if self.depth is None or mask.shape != self.depth.shape:
            raise ValueError("require wrist depth and matching mask")
        rows, cols = np.nonzero(mask & (self.depth > 0))
        if len(rows) < 3:
            raise ValueError("insufficient valid mask depth")
        points, _ = self.project(rows, cols, scale)
        return dict(
            center_xyz=np.median(points, axis=0).tolist(),
            top_z=float(np.quantile(points[:, 2], 0.95)),
            valid_pixels=len(rows),
            frame="base_link",
            estimate="visible surface median",
        )


def triangulate(a, b, rc_a, rc_b, *, max_skew_ms=20, max_gap_m=0.01):
    """Two observations of the same feature, not arbitrary mask centroids."""
    skew = abs(a.time_ns - b.time_ns) / 1e6
    if (
        not np.isfinite([max_skew_ms, max_gap_m]).all()
        or not 0 <= skew <= max_skew_ms
        or max_gap_m <= 0
    ):
        raise ValueError("unsynchronized frames or invalid tolerance")

    def ray(f, rc):
        row, col = rc
        if not (0 <= row < f.rgb.shape[0] and 0 <= col < f.rgb.shape[1]):
            raise ValueError("invalid feature")
        return f.rays(np.array([row]), np.array([col]))[0]

    da, db = ray(a, rc_a), ray(b, rc_b)
    ma, mb = a.base_from_optical[:3, 3], b.base_from_optical[:3, 3]
    pair = np.stack([da, -db], axis=1)
    if np.linalg.cond(pair) > 1e3:
        raise ValueError("degenerate stereo rays")
    za, zb = np.linalg.lstsq(pair, mb - ma, rcond=None)[0]
    pa, pb = ma + da * za, mb + db * zb
    gap = float(np.linalg.norm(pa - pb))
    if min(za, zb) <= 0 or gap > max_gap_m:
        raise ValueError("inconsistent correspondence")
    return dict(
        world_xyz=((pa + pb) / 2).tolist(),
        depth_m=[float(za), float(zb)],
        frame="base_link",
        gap_m=gap,
        skew_ms=skew,
    )
