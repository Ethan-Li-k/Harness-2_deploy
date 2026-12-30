"""Unified 3D geometry, projection, RGB-D local scene clustering, and stereo triangulation primitives."""
from __future__ import annotations

from base64 import b64encode
import math
import time
from typing import Any, Sequence

import cv2
import numpy as np

from .capabilities import CapabilitySpec, enforce_rgbd_allowed


def pick_not_none(*values: Any) -> Any:
    """Return the first value that is strictly `is not None` (safe for NumPy arrays!).

    Fixes the classic `arr_a or arr_b` NumPy `ValueError: The truth value of an array
    with more than one element is ambiguous` bug.
    """
    for v in values:
        if v is not None:
            return v
    return None


def quat_wxyz_to_rotmat(q: Sequence[float]) -> np.ndarray:
    """Convert `[w, x, y, z]` unit quaternion to a `(3, 3)` float64 rotation matrix."""
    w, x, y, z = [float(v) for v in q[:4]]
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quat_angle_rad(q1: Sequence[float], q2: Sequence[float]) -> float:
    """Geodesic angular distance in radians between two `[w, x, y, z]` quaternions."""
    a = np.asarray([float(v) for v in q1[:4]], dtype=np.float64)
    b = np.asarray([float(v) for v in q2[:4]], dtype=np.float64)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    dot = abs(float(np.dot(a / na, b / nb)))
    dot = max(0.0, min(1.0, dot))
    return 2.0 * math.acos(dot)


def encode_rgb_png_bytes(rgb: np.ndarray, *, max_edge: int = 768) -> bytes:
    arr = np.ascontiguousarray(np.asarray(rgb)[..., :3].astype(np.uint8))
    h, w = arr.shape[:2]
    if max(h, w) > max_edge > 0:
        scale = float(max_edge) / float(max(h, w))
        arr = cv2.resize(
            arr,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    ok, buf = cv2.imencode(".png", cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
    return bytes(buf.tobytes()) if ok else b""


def encode_rgb_jpeg_b64(rgb: np.ndarray, *, max_edge: int = 512, quality: int = 78) -> str:
    arr = np.ascontiguousarray(np.asarray(rgb)[..., :3].astype(np.uint8))
    h, w = arr.shape[:2]
    if max(h, w) > max_edge > 0:
        scale = max_edge / float(max(h, w))
        arr = cv2.resize(
            arr,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return b64encode(bytes(enc)).decode("ascii") if ok else ""


def project_mask_to_xyz(
    mask: np.ndarray,
    world_map: np.ndarray,
    *,
    z_band: tuple[float, float] | None = None,
    erode_px: int = 1,
    capability: CapabilitySpec | None = None,
) -> dict[str, Any]:
    """Project a 2D boolean mask onto a calibrated `(H, W, 3)` world_map with robust outlier rejection."""
    enforce_rgbd_allowed(capability, "project_mask_to_xyz")
    m = np.asarray(mask, dtype=bool)
    wm = np.asarray(world_map, dtype=np.float64)
    if wm.ndim != 3 or wm.shape[2] != 3:
        return {"ok": False, "error": f"invalid world_map shape {wm.shape}"}
    if m.shape != wm.shape[:2]:
        m = cv2.resize(m.astype(np.uint8), (wm.shape[1], wm.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
    if not m.any():
        return {"ok": False, "error": "empty mask"}

    m_work = m
    if erode_px > 0 and int(m.sum()) >= 25:
        k = np.ones((2 * erode_px + 1, 2 * erode_px + 1), dtype=np.uint8)
        eroded = cv2.erode(m.astype(np.uint8), k, iterations=1).astype(bool)
        if int(eroded.sum()) >= 8:
            m_work = eroded

    pts = wm[m_work]
    finite = np.all(np.isfinite(pts), axis=1) & (np.linalg.norm(pts, axis=1) > 1e-4)
    pts = pts[finite]
    if z_band is not None and len(pts) > 0:
        z_lo, z_hi = float(z_band[0]), float(z_band[1])
        pts_z = pts[(pts[:, 2] >= z_lo) & (pts[:, 2] <= z_hi)]
        if len(pts_z) >= 3:
            pts = pts_z

    if len(pts) == 0:
        pts = wm[m]
        finite = np.all(np.isfinite(pts), axis=1) & (np.linalg.norm(pts, axis=1) > 1e-4)
        pts = pts[finite]
    if len(pts) == 0:
        return {"ok": False, "error": "no finite depth points inside mask"}

    med = np.median(pts, axis=0)
    if len(pts) >= 12:
        dists = np.linalg.norm(pts - med, axis=1)
        q75 = float(np.percentile(dists, 75))
        keep = dists <= max(0.08, q75 * 1.8)
        if int(keep.sum()) >= 5:
            pts = pts[keep]
            med = np.median(pts, axis=0)

    ys, xs = np.nonzero(m_work)
    rc = (int(round(float(np.median(ys)))), int(round(float(np.median(xs)))))
    lo = np.percentile(pts, 5, axis=0)
    hi = np.percentile(pts, 95, axis=0)
    return {
        "ok": True,
        "xyz": (float(med[0]), float(med[1]), float(med[2])),
        "top_z": float(hi[2]),
        "min_xyz": (float(lo[0]), float(lo[1]), float(lo[2])),
        "max_xyz": (float(hi[0]), float(hi[1]), float(hi[2])),
        "pixel_rc": rc,
        "n_valid_pixels": int(len(pts)),
    }


def project_mask_opengl(
    mask: np.ndarray,
    depth_m: np.ndarray,
    calibration: dict[str, Any],
    *,
    z_band: tuple[float, float] | None = None,
    capability: CapabilitySpec | None = None,
) -> dict[str, Any] | None:
    """OpenGL RGB-D mask projection (`[x, -y, -z]` camera convention used by Isaac Sim / RUABench)."""
    enforce_rgbd_allowed(capability, "project_mask_opengl")
    if depth_m is None or not isinstance(calibration, dict):
        return None
    K = pick_not_none(
        calibration.get("intrinsic_matrix"),
        calibration.get("intrinsic"),
        calibration.get("K"),
    )
    pose = calibration.get("pose")
    if K is None or pose is None or len(pose) < 7:
        return None
    d = np.asarray(depth_m, dtype=np.float64)
    if d.ndim == 3:
        d = d[..., 0]
    m = np.asarray(mask, dtype=bool)
    if m.shape != d.shape:
        m = cv2.resize(m.astype(np.uint8), (d.shape[1], d.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        return None
    vals = d[ys, xs]
    valid = np.isfinite(vals) & (vals > 0.02) & (vals < 8.0)
    if int(valid.sum()) < 3:
        return None
    ys, xs, vals = ys[valid], xs[valid], vals[valid]
    K_mat = np.asarray(K, dtype=np.float64).reshape(3, 3)
    rays = np.linalg.solve(K_mat, np.stack([xs.astype(np.float64), ys.astype(np.float64), np.ones_like(vals)]))
    cam_pts = (rays * vals).T * np.array([1.0, -1.0, -1.0], dtype=np.float64)
    R = quat_wxyz_to_rotmat(pose[3:7])
    t = np.asarray(pose[:3], dtype=np.float64)
    pts = cam_pts @ R.T + t
    if z_band is not None:
        pts_z = pts[(pts[:, 2] >= float(z_band[0])) & (pts[:, 2] <= float(z_band[1]))]
        if len(pts_z) >= 3:
            pts = pts_z
    med = np.median(pts, axis=0)
    if len(pts) >= 12:
        dists = np.linalg.norm(pts - med, axis=1)
        q75 = float(np.percentile(dists, 75))
        keep = dists <= max(0.08, q75 * 1.8)
        if int(keep.sum()) >= 5:
            pts = pts[keep]
            med = np.median(pts, axis=0)
    lo = np.percentile(pts, 5, axis=0)
    hi = np.percentile(pts, 95, axis=0)
    rc = (int(round(float(np.median(ys)))), int(round(float(np.median(xs)))))
    return {
        "ok": True,
        "xyz": (float(med[0]), float(med[1]), float(med[2])),
        "top_z": float(hi[2]),
        "min_xyz": (float(lo[0]), float(lo[1]), float(lo[2])),
        "max_xyz": (float(hi[0]), float(hi[1]), float(hi[2])),
        "pixel_rc": rc,
        "n_valid_pixels": int(len(pts)),
    }


def classify_rgb_color_tag(rgb_patch: np.ndarray | None) -> str:
    """Fast zero-dependency dominant color name for a masked RGB pixel array `(N, 3)` uint8."""
    if rgb_patch is None or len(rgb_patch) == 0:
        return "obj"
    med = np.median(rgb_patch.astype(np.float32), axis=0) / 255.0
    r, g, b = float(med[0]), float(med[1]), float(med[2])
    mx, mn = max(r, g, b), min(r, g, b)
    d = mx - mn
    sat = (d / mx) if mx > 1e-4 else 0.0
    if mx < 0.22:
        return "black"
    if sat < 0.18:
        return "white" if mx > 0.72 else "gray"
    if d < 1e-5:
        h = 0.0
    elif mx == r:
        h = (60.0 * ((g - b) / d)) % 360.0
    elif mx == g:
        h = (60.0 * ((b - r) / d) + 120.0) % 360.0
    else:
        h = (60.0 * ((r - g) / d) + 240.0) % 360.0
    if h < 18.0 or h >= 340.0:
        return "red"
    if h < 42.0:
        return "brown" if mx < 0.55 else "orange"
    if h < 72.0:
        return "yellow"
    if h < 165.0:
        return "green"
    if h < 205.0:
        return "cyan"
    if h < 260.0:
        return "blue"
    return "purple"


def extract_local_scene_3d_opengl(
    rgb: np.ndarray | None,
    depth_m: np.ndarray | None,
    calibration: dict[str, Any] | None,
    *,
    eef_xyz: Sequence[float] | None = None,
    max_objects: int = 8,
    capability: CapabilitySpec | None = None,
) -> dict[str, Any] | None:
    """<15 ms zero-GPU calibrated RGB-D tabletop 3D clustering for Turn-0 pre-injection.

    Hard boundary: refuses to run on any `rgb_only` platform via `enforce_rgbd_allowed()`.
    """
    enforce_rgbd_allowed(capability, "extract_local_scene_3d_opengl")
    if depth_m is None or not isinstance(calibration, dict):
        return None
    K = pick_not_none(
        calibration.get("intrinsic_matrix"),
        calibration.get("intrinsic"),
        calibration.get("K"),
    )
    pose = calibration.get("pose")
    if K is None or pose is None or len(pose) < 7:
        return None
    t0 = time.monotonic()
    d_full = np.asarray(depth_m, dtype=np.float32)
    if d_full.ndim == 3:
        d_full = d_full[..., 0]
    h_full, w_full = d_full.shape[:2]
    if h_full < 16 or w_full < 16:
        return None
    stride = 2 if min(h_full, w_full) >= 240 else 1
    d = d_full[::stride, ::stride]
    h, w = d.shape[:2]
    valid = np.isfinite(d) & (d > 0.08) & (d < 4.5)
    if int(valid.sum()) < 80:
        return None

    K_mat = np.asarray(K, dtype=np.float64).reshape(3, 3)
    K_inv = np.linalg.inv(K_mat)
    xs = np.arange(w, dtype=np.float64) * stride
    ys = np.arange(h, dtype=np.float64) * stride
    xg, yg = np.meshgrid(xs, ys)
    rx = K_inv[0, 0] * xg + K_inv[0, 1] * yg + K_inv[0, 2]
    ry = K_inv[1, 0] * xg + K_inv[1, 1] * yg + K_inv[1, 2]
    rz = K_inv[2, 0] * xg + K_inv[2, 1] * yg + K_inv[2, 2]
    d64 = d.astype(np.float64)
    cam_x, cam_y, cam_z = rx * d64, -(ry * d64), -(rz * d64)
    R = quat_wxyz_to_rotmat(pose[3:7])
    t = np.asarray(pose[:3], dtype=np.float64)
    wx = R[0, 0] * cam_x + R[0, 1] * cam_y + R[0, 2] * cam_z + t[0]
    wy = R[1, 0] * cam_x + R[1, 1] * cam_y + R[1, 2] * cam_z + t[1]
    wz = R[2, 0] * cam_x + R[2, 1] * cam_y + R[2, 2] * cam_z + t[2]

    z_cand = wz[valid & (wz >= 0.45) & (wz <= 1.25)]
    if len(z_cand) < 80:
        return None
    hist, edges = np.histogram(z_cand, bins=80, range=(0.45, 1.25))
    peak_i = int(np.argmax(hist))
    z_lo, z_hi = float(edges[peak_i]) - 0.015, float(edges[peak_i + 1]) + 0.015
    table_pts = z_cand[(z_cand >= z_lo) & (z_cand <= z_hi)]
    table_z = float(np.median(table_pts)) if len(table_pts) >= 20 else float(0.5 * (edges[peak_i] + edges[peak_i + 1]))

    fg = valid & (wz >= table_z + 0.014) & (wz <= table_z + 0.42)
    fg[: max(1, h // 10), :] = False
    if eef_xyz is not None and len(eef_xyz) >= 3:
        ex, ey, ez = float(eef_xyz[0]), float(eef_xyz[1]), float(eef_xyz[2])
        near_eef = ((wx - ex) ** 2 + (wy - ey) ** 2 + (wz - ez) ** 2) < (0.095 ** 2)
        fg = fg & (~near_eef)

    fg_u8 = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))
    n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)

    rgb_sub = None
    if rgb is not None:
        arr_rgb = np.asarray(rgb)
        if arr_rgb.ndim == 3 and arr_rgb.shape[:2] == (h_full, w_full):
            rgb_sub = arr_rgb[::stride, ::stride, :3]

    min_px = 18 if stride == 2 else 60
    max_px = int(0.18 * h * w)
    objs: list[dict[str, Any]] = []
    for lbl in range(1, int(n_lbl)):
        area = int(stats[lbl, 4])
        if area < min_px or area > max_px:
            continue
        m_lbl = labels == lbl
        px, py, pz = wx[m_lbl], wy[m_lbl], wz[m_lbl]
        med = [float(np.median(px)), float(np.median(py)), float(np.median(pz))]
        lo = [float(np.percentile(px, 5)), float(np.percentile(py, 5)), float(np.percentile(pz, 5))]
        hi = [float(np.percentile(px, 95)), float(np.percentile(py, 95)), float(np.percentile(pz, 95))]
        dx, dy, dz = hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]
        if max(dx, dy) > 0.55 or max(dx, dy, dz) < 0.015:
            continue
        rc = (int(round(float(centroids[lbl][1]) * stride)), int(round(float(centroids[lbl][0]) * stride)))
        color = classify_rgb_color_tag(rgb_sub[m_lbl]) if rgb_sub is not None else "obj"
        score_rank = float(area) / (1.0 + 3.0 * (abs(med[0]) + abs(med[1])))
        objs.append({
            "rc": rc,
            "color": color,
            "xyz": [round(v, 3) for v in med],
            "top_z": round(hi[2], 3),
            "size": [round(dx, 3), round(dy, 3), round(dz, 3)],
            "_rank": score_rank,
        })
    objs.sort(key=lambda o: -o["_rank"])
    objs = objs[: max(1, int(max_objects))]
    objs.sort(key=lambda o: (o["rc"][1], o["rc"][0]))
    for o in objs:
        o.pop("_rank", None)
    return {
        "table_z": round(table_z, 4),
        "objects": objs,
        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
    }


def triangulate_two_rays(
    origin_a: Sequence[float],
    dir_a: Sequence[float],
    origin_b: Sequence[float],
    dir_b: Sequence[float],
    *,
    max_gap_m: float = 0.025,
) -> dict[str, Any]:
    """Pure-RGB stereo ray triangulation for calibrated multi-view cameras (pinhole or fisheye)."""
    ma = np.asarray(origin_a[:3], dtype=np.float64)
    mb = np.asarray(origin_b[:3], dtype=np.float64)
    da = np.asarray(dir_a[:3], dtype=np.float64)
    db = np.asarray(dir_b[:3], dtype=np.float64)
    na, nb = float(np.linalg.norm(da)), float(np.linalg.norm(db))
    if na < 1e-9 or nb < 1e-9:
        raise ValueError("zero-length ray direction")
    da, db = da / na, db / nb
    pair = np.stack([da, -db], axis=1)
    if np.linalg.cond(pair) > 1e3:
        raise ValueError("degenerate stereo rays")
    za, zb = np.linalg.lstsq(pair, mb - ma, rcond=None)[0]
    pa, pb = ma + da * za, mb + db * zb
    gap = float(np.linalg.norm(pa - pb))
    if min(za, zb) <= 0.0 or gap > float(max_gap_m):
        raise ValueError(f"inconsistent stereo correspondence (za={za:.3f}, zb={zb:.3f}, gap={gap:.4f}m)")
    return {
        "world_xyz": ((pa + pb) * 0.5).tolist(),
        "depth_m": [float(za), float(zb)],
        "gap_m": gap,
    }


__all__ = [
    "classify_rgb_color_tag",
    "encode_rgb_jpeg_b64",
    "encode_rgb_png_bytes",
    "extract_local_scene_3d_opengl",
    "pick_not_none",
    "project_mask_opengl",
    "project_mask_to_xyz",
    "quat_angle_rad",
    "quat_wxyz_to_rotmat",
    "triangulate_two_rays",
]
