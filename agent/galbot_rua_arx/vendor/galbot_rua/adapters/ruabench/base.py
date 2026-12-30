"""v3.9-E LiveHostAdapter & Robot API for RUABench (Isaac Sim 5.1.0, 4 embodiments, offline & online modes)."""
from __future__ import annotations

from argparse import Namespace
import contextlib
import inspect
import io
import json
import math
import os
import re
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image

from ...substrate import (
    BaseBenchLiveAdapter,
    CapabilitySpec,
    LocateResult,
    MotionCancelled,
    RemoteSam3Client,
    encode_rgb_png_bytes,
    enforce_rgbd_allowed,
    pick_not_none,
    project_mask_to_xyz,
    ruabench_capability,
)
from .profiles import resolve_ruabench_profile


_ALLOWED_SUBSTEPS = (1, 5, 10, 25)


class _BackProjectDict(dict):
    """Dict returned by `robo.back_project()` that ALSO supports `[0:3]` indexing & `np.array(bp)`."""

    def _xyz(self) -> list[float]:
        for k in ("world_xyz", "xyz", "median_xyz", "center_xyz", "base_xyz"):
            v = dict.get(self, k)
            if isinstance(v, (list, tuple)) and len(v) == 3:
                return [float(x) for x in v]
        raise KeyError("back_project result has no 3D world_xyz")

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, (int, slice)):
            return self._xyz()[key]
        return super().__getitem__(key)

    def __array__(self, dtype: Any = None) -> np.ndarray:
        return np.asarray(self._xyz(), dtype=dtype)


class _HandQuatDict(dict):
    """Dict returned by `robo.hand_quat()` that ALSO supports `[0:4]` indexing & `np.array(hq)`."""

    def _quat(self) -> list[float]:
        for k in ("quat_wxyz", "quat", "quaternion"):
            v = dict.get(self, k)
            if isinstance(v, (list, tuple)) and len(v) == 4:
                return [float(x) for x in v]
        raise KeyError("hand_quat result has no 4-element quat_wxyz")

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, (int, slice)):
            return self._quat()[key]
        return super().__getitem__(key)

    def __array__(self, dtype: Any = None) -> np.ndarray:
        return np.asarray(self._quat(), dtype=dtype)


class _RoiRgbDict(dict):
    """Dict returned by `robo.roi_rgb()` that ALSO supports `.mean(...)`, `[0:3]` indexing & `np.array()`."""

    def _rgb(self) -> np.ndarray:
        v = dict.get(self, "mean_rgb")
        if isinstance(v, (list, tuple)) and len(v) == 3:
            return np.asarray([float(x) for x in v], dtype=np.float64)
        return np.asarray([float(dict.get(self, "r", 0.0)), float(dict.get(self, "g", 0.0)), float(dict.get(self, "b", 0.0))], dtype=np.float64)

    def mean(self, axis: Any = None, *args: Any, **kwargs: Any) -> Any:
        rgb = self._rgb()
        if axis in ((0, 1), (0, 1,)):
            return rgb
        return float(rgb.mean())

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, (int, slice)):
            return self._rgb().tolist()[key]
        return super().__getitem__(key)

    def __array__(self, dtype: Any = None) -> np.ndarray:
        return np.asarray(self._rgb(), dtype=dtype)


def _extract_quat_wxyz(q: Any) -> list[float] | None:
    """Accept either a 4-sequence `[w,x,y,z]` OR a `hand_quat()` dict `{'quat_wxyz': [...]}`."""
    if q is None:
        return None
    if isinstance(q, dict):
        for k in ("quat_wxyz", "quat", "quaternion"):
            v = q.get(k)
            if isinstance(v, (list, tuple)) and len(v) == 4:
                return [float(x) for x in v]
        # Iter 5: gracefully handle episode_ended / interrupted tool dicts instead of crashing with ValueError!
        if q.get("episode_ended") or "error" in q or "environment_status" in q:
            return [1.0, 0.0, 0.0, 0.0]
        raise ValueError(f"quaternion dict missing 'quat_wxyz': {list(q.keys())}")
    return [float(v) for v in q]


_CAMERA_ALIASES = {
    "external": "main",
    "agentview": "main",
    "head": "main",
    "cam_head": "main",
    "front": "main",
}


def _snap_substeps(n: int) -> int:
    val = int(n)
    return min(_ALLOWED_SUBSTEPS, key=lambda x: (abs(x - val), -x))


def _norm_timing_mode(mode: str) -> tuple[str, float | None]:
    """Map RUABench timing mode name -> (prompt_mode, time_scale)."""
    m = str(mode or "offline").strip().lower()
    if m in ("offline", "sync", "pause", "paused"):
        return ("offline", None)
    if m in ("online-slow", "slow", "1/8x", "0.125"):
        return ("realtime", 0.125)
    if m in ("online-medium", "medium", "1/4x", "0.25"):
        return ("realtime", 0.25)
    if m in ("online-real-time", "online-realtime", "realtime", "1x", "1.0"):
        return ("realtime", 1.0)
    try:
        s_val = m.rstrip("x")
        if "/" in s_val:
            num, den = s_val.split("/", 1)
            return ("realtime", float(num) / float(den))
        return ("realtime", float(s_val))
    except Exception:
        return ("realtime", 1.0)


def _quat_wxyz_to_rotmat(q: Sequence[float]) -> np.ndarray:
    w, x, y, z = [float(v) for v in q]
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


def _project_ruabench_mask_opengl(
    mask: np.ndarray,
    depth_m: np.ndarray,
    calibration: dict[str, Any],
    *,
    z_band: tuple[float, float] | None = None,
) -> dict[str, Any] | None:
    """Exact OpenGL RUABench RGB-D mask projection matching `observations.py:144-158`."""
    if depth_m is None or not isinstance(calibration, dict):
        return None
    K = calibration.get("intrinsic_matrix") or calibration.get("intrinsic") or calibration.get("K")
    pose = calibration.get("pose")
    if K is None or pose is None or len(pose) < 7:
        return None
    d = np.asarray(depth_m, dtype=np.float64)
    if d.ndim == 3:
        d = d[..., 0]
    m = np.asarray(mask, dtype=bool)
    if m.shape != d.shape:
        import cv2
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
    R = _quat_wxyz_to_rotmat(pose[3:7])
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


def _classify_rgb_color_tag(rgb_patch: np.ndarray) -> str:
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


def _extract_local_scene_3d_opengl(
    rgb: np.ndarray | None,
    depth_m: np.ndarray | None,
    calibration: dict[str, Any] | None,
    *,
    eef_xyz: Sequence[float] | None = None,
    max_objects: int = 8,
) -> dict[str, Any] | None:
    """<15 ms zero-GPU calibrated RGB-D tabletop 3D pre-injection (Zero-Skill, 0 sim steps)."""
    if depth_m is None or not isinstance(calibration, dict):
        return None
    K = calibration.get("intrinsic_matrix") or calibration.get("intrinsic") or calibration.get("K")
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
    R = _quat_wxyz_to_rotmat(pose[3:7])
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

    try:
        import cv2
        fg_u8 = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))
        n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)
    except Exception:
        return {"table_z": round(table_z, 4), "objects": [], "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1)}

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
        color = _classify_rgb_color_tag(rgb_sub[m_lbl]) if rgb_sub is not None else "obj"
        score_rank = float(area) / (1.0 + 3.0 * (abs(med[0]) + abs(med[1])))
        objs.append({
            "rc": rc, "color": color,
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
    return {"table_z": round(table_z, 4), "objects": objs, "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1)}


def _pixel_grid_world_map(depth_m: np.ndarray, camera_meta: dict[str, Any]) -> np.ndarray | None:
    """Vectorized back-projection of RUABench RGB-D `(H, W)` depth -> `(H, W, 3)` base-frame world map."""
    if depth_m is None or camera_meta is None:
        return None
    d = np.asarray(depth_m, dtype=np.float64)
    if d.ndim == 3:
        d = d[..., 0]
    h, w = d.shape[:2]
    K = camera_meta.get("intrinsic") or camera_meta.get("intrinsic_K") or camera_meta.get("K")
    T = (
        camera_meta.get("cam2base")
        or camera_meta.get("extrinsic_cam2base")
        or camera_meta.get("cam2world")
        or camera_meta.get("extrinsic_cam2world")
        or camera_meta.get("extrinsic")
    )
    if K is None or T is None:
        return None
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    T = np.asarray(T, dtype=np.float64).reshape(4, 4)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    if abs(fx) < 1e-6 or abs(fy) < 1e-6:
        return None
    us, vs = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    valid = np.isfinite(d) & (d > 0.02) & (d < 8.0)
    x_c = (us - cx) * d / fx
    y_c = (vs - cy) * d / fy
    z_c = d
    pts_c = np.stack([x_c, y_c, z_c], axis=-1)
    R = T[:3, :3]
    t = T[:3, 3]
    pts_w = np.einsum("ij,hwj->hwi", R, pts_c) + t
    pts_w[~valid] = np.nan
    return pts_w.astype(np.float32)


class RUABenchRobot:
    """Unified 4-embodiment Python `robo` facade over RUABench's official non-blocking RPC toolkit + SAM 3.1."""

    OPEN: float = -1.0
    CLOSE: float = 1.0
    PANDA_TOP_DOWN_QUAT: tuple[float, float, float, float] = (0.0, 1.0, 0.0, 0.0)
    PANDA_TOP_DOWN_X_QUAT: tuple[float, float, float, float] = (0.0, 0.707107, 0.707107, 0.0)
    ARX5_TOP_DOWN_QUAT: tuple[float, float, float, float] = (0.707107, 0.0, 0.707107, 0.0)

    def _default_top_down_quat(self) -> list[float] | None:
        if self.is_dexterous:
            return None
        if "arx5" in self.embodiment:
            return list(self.ARX5_TOP_DOWN_QUAT)
        return list(self.PANDA_TOP_DOWN_QUAT)

    def __init__(
        self,
        toolkit: Any,
        env_client: Any,
        *,
        embodiment: str,
        timing_mode: str = "offline",
        sam3_client: RemoteSam3Client | None = None,
    ) -> None:
        self._toolkit = toolkit
        self._env = env_client
        self.embodiment = str(embodiment)
        self.timing_mode = str(timing_mode)
        self.is_bimanual = "dual" in self.embodiment
        self.is_dexterous = "sharpa" in self.embodiment
        self._sam3 = sam3_client
        self._cancel_ev: threading.Event | None = None
        self._cell_images: list[tuple[str, bytes]] = []
        self._cell_flags: dict[str, Any] = {}
        self._action_calls = 0
        self._ended = False
        self._success = False
        self._outcome = ""
        self._last_obs: dict[str, Any] = {}
        self._last_state: dict[str, Any] = {}
        self._camera_names: list[str] = []
        self._pre_end_cb: Callable[..., bool] | None = None
        self._pre_end_fired_in_cell: bool = False
        self._enable_pre_approach_lookahead: bool = False
        self._fast_freespace_substeps: bool = False
        self._v7_embodiment_contracts: bool = False
        self._dex_holding: dict[str, bool] = {}
        self._last_hand_geometry: dict[str, dict[str, Any]] = {}
        self._active_moves_lock = threading.Lock()
        self._active_moves: dict[str, dict[str, Any]] = {}
        self._active_move_seq: int = 0
        self._observe_lock = threading.Lock()
        self._just_released_ts: float = 0.0
        # Iter 3 telemetry counters (exported in result.json for 4-question audit!)
        self._ik_escape_attempts: int = 0
        self._ik_escape_successes: int = 0
        self._move_dual_calls: int = 0
        self._bimanual_helper_calls: int = 0
        self._compliant_track_calls: int = 0
        # Iter 4 telemetry counters + cross-stage state board & deadline awareness
        self._grasp_verify_checks: int = 0
        self._empty_grasp_retries: int = 0
        self._empty_grasp_aborts: int = 0
        self._clear_obstacle_calls: int = 0
        self._intercept_place_calls: int = 0
        self._pour_until_calls: int = 0
        self._watch_until_calls: int = 0
        self._vel_outlier_resamples: int = 0
        self._state_board_marks: int = 0
        self._moved_start_retries: int = 0
        self._rim_grasp_offsets: int = 0
        self._rim_place_compensations: int = 0
        self._regrasp_retracks: int = 0
        self._place_reach_guards: int = 0
        self._transit_recoveries: int = 0
        self._landing_clamps: int = 0
        self._zoom_calls: int = 0
        self._place_retracks: int = 0
        self._locate_many_calls: int = 0
        self._fast_online_moves: int = 0
        self._contact_braked_descends: int = 0
        self._max_sim_time_s: float = 0.0
        self._arm_close_cmd: dict[str, bool] = {}
        self.state_board: dict[str, Any] = {}
        self._init_step0()

    def iter3_stats(self) -> dict[str, int]:
        return {
            "ik_escape_attempts": int(self._ik_escape_attempts),
            "ik_escape_successes": int(self._ik_escape_successes),
            "move_dual_calls": int(self._move_dual_calls),
            "bimanual_helper_calls": int(self._bimanual_helper_calls),
            "compliant_track_calls": int(self._compliant_track_calls),
        }

    def iter4_stats(self) -> dict[str, int]:
        return {
            "grasp_verify_checks": int(self._grasp_verify_checks),
            "empty_grasp_retries": int(self._empty_grasp_retries),
            "empty_grasp_aborts": int(self._empty_grasp_aborts),
            "clear_obstacle_calls": int(self._clear_obstacle_calls),
            "intercept_place_calls": int(self._intercept_place_calls),
            "pour_until_calls": int(self._pour_until_calls),
            "watch_until_calls": int(self._watch_until_calls),
            "vel_outlier_resamples": int(self._vel_outlier_resamples),
            "state_board_marks": int(self._state_board_marks),
            "moved_start_retries": int(self._moved_start_retries),
            "rim_grasp_offsets": int(self._rim_grasp_offsets),
            "rim_place_compensations": int(self._rim_place_compensations),
            "regrasp_retracks": int(self._regrasp_retracks),
            "place_reach_guards": int(self._place_reach_guards),
            "transit_recoveries": int(self._transit_recoveries),
            "landing_clamps": int(self._landing_clamps),
            "zoom_calls": int(self._zoom_calls),
            "place_retracks": int(self._place_retracks),
            "locate_many_calls": int(self._locate_many_calls),
            "fast_online_moves": int(self._fast_online_moves),
            "contact_braked_descends": int(self._contact_braked_descends),
            "sam3_cache_hits": int(getattr(self._sam3, "cache_hits", 0) or 0),
        }

    def mark_done(self, label: str, detail: Any = True) -> dict[str, Any]:
        """Record a completed cross-stage sub-goal in the persistent episode state board."""
        key = str(label).strip()
        if key:
            self.state_board[key] = detail
            self._state_board_marks += 1
        return dict(self.state_board)

    def clock_status(self, *, fresh: bool = False) -> dict[str, Any]:
        """Return compact simulation clock & remaining budget + completed state_board keys."""
        sim_t = float(self.sim_time(fresh=fresh))
        max_t = float(self._max_sim_time_s or 0.0)
        rem_t = max(0.0, max_t - sim_t) if max_t > 0.0 else None
        return {
            "sim_time_s": round(sim_t, 2),
            "max_sim_time_s": round(max_t, 1) if max_t > 0.0 else None,
            "rem_s": round(rem_t, 2) if rem_t is not None else None,
            "done_keys": list(self.state_board.keys()),
        }

    def _cell_footer(self) -> str:
        """Compact 0-RPC clock + state-board line appended to cell stdout in online mode."""
        if self.timing_mode == "offline" or self._ended:
            return ""
        try:
            sim_t = float(self.sim_time(fresh=False))
        except Exception:
            return ""
        parts = [f"sim={sim_t:.1f}s"]
        if self._max_sim_time_s > 0.0:
            rem = max(0.0, self._max_sim_time_s - sim_t)
            parts.append(f"rem={rem:.1f}s/{self._max_sim_time_s:.0f}s")
        if self.state_board:
            parts.append(f"done={list(self.state_board.keys())}")
        return f"[CLOCK {' | '.join(parts)}]"

    def _bind_cancel_event(self, ev: threading.Event) -> None:
        self._cancel_ev = ev

    def _check_cancel(self) -> None:
        if self._cancel_ev is not None and self._cancel_ev.is_set():
            raise MotionCancelled("cancelled by runtime")

    def _begin_cell(self) -> None:
        self._cell_images = []
        self._cell_flags = {}
        self._pre_end_fired_in_cell = False

    def _emit_pre_end_lookahead(
        self,
        note: str,
        *,
        kind: str = "pre_end",
        target_xyz: Sequence[float] | None = None,
    ) -> bool:
        """Capture a fresh primary frame and signal Turn t+1 to start IN PARALLEL with ongoing safe flight."""
        if (
            self._pre_end_cb is None
            or self._pre_end_fired_in_cell
            or self.done
            or self.timing_mode == "offline"
        ):
            return False
        rgb: np.ndarray | None = None
        try:
            obs = self.observe()
            rgb = self._obs_frame(obs, self.primary_camera)
        except Exception:
            rgb = self._obs_frame(self._last_obs, self.primary_camera) if self._last_obs else None
        txyz = [round(float(v), 4) for v in target_xyz[:3]] if target_xyz is not None and len(target_xyz) >= 3 else None
        try:
            fired = bool(
                self._pre_end_cb(
                    rgb=rgb,
                    note=note,
                    camera=self.primary_camera,
                    kind=str(kind or "pre_end"),
                    target_xyz=txyz,
                )
            )
        except TypeError:
            try:
                fired = bool(self._pre_end_cb(rgb=rgb, note=note, camera=self.primary_camera))
            except Exception:
                fired = False
        except Exception:
            fired = False
        if fired:
            self._pre_end_fired_in_cell = True
        return fired

    def _drain_cell_images(self) -> list[tuple[str, bytes]]:
        out = list(self._cell_images)
        self._cell_images = []
        return out

    def _drain_cell_flags(self) -> dict[str, Any]:
        out = dict(self._cell_flags)
        self._cell_flags = {}
        return out

    def _steps_counter(self) -> int:
        return int(self._action_calls)

    def _update_status_from_payload(self, payload: dict[str, Any]) -> None:
        status = payload.get("environment_status") or payload.get("status")
        if isinstance(status, dict):
            if status.get("active") is False:
                self._ended = True
                self._outcome = str(status.get("outcome") or "")
                self._success = bool(status.get("success") or self._outcome.lower() == "success")
                self._cell_flags["terminal"] = True
        if payload.get("episode_ended"):
            self._ended = True
            self._cell_flags["terminal"] = True
        if payload.get("error") and not payload.get("episode_ended"):
            self._cell_flags["phys_fail"] = True

    def _exec_tool(self, name: str, kwargs: dict[str, Any], *, stateful: bool = False) -> dict[str, Any]:
        self._check_cancel()
        if stateful:
            self._action_calls += 1
        try:
            res = self._toolkit.execute_tool(name, kwargs)
        except Exception as exc:
            low = str(exc).lower()
            if (
                "action interrupted:" in low
                or "episode is closed" in low
                or "episode has ended" in low
                or "connection refused" in low
            ):
                self._ended = True
                if "success" in low:
                    self._success = True
                    self._outcome = "success"
                elif "failure" in low or "timeout" in low:
                    self._outcome = "failure"
                self._cell_flags["terminal"] = True
                return {
                    "success": bool(self._success),
                    "reached": bool(self._success),
                    "completed": bool(self._success),
                    "plan_status": "episode_ended",
                    "episode_ended": True,
                    "final_eef_pos": list(self.pose(fresh=False).get("pos") or [0.0, 0.0, 0.0]),
                    "interrupted_reason": str(exc),
                }
            raise
        payload = res.result if hasattr(res, "result") else (res.data if hasattr(res, "data") else res)
        if not isinstance(payload, dict):
            payload = {"result": payload}
        err_low = str(payload.get("error") or "").lower()
        if (
            "action interrupted:" in err_low
            or "episode is closed" in err_low
            or "episode has ended" in err_low
        ):
            self._ended = True
            if "success" in err_low:
                self._success = True
                self._outcome = "success"
            elif "failure" in err_low or "timeout" in err_low:
                self._outcome = "failure"
            self._cell_flags["terminal"] = True
            payload = dict(payload)
            payload["episode_ended"] = True
            payload.setdefault("success", bool(self._success))
            payload.setdefault("reached", bool(self._success))
            payload.setdefault("completed", bool(self._success))
            payload.setdefault("plan_status", "episode_ended")
            payload.setdefault("final_eef_pos", list(self.pose(fresh=False).get("pos") or [0.0, 0.0, 0.0]))
            return payload
        self._update_status_from_payload(payload)
        return payload

    def _init_step0(self) -> None:
        st: dict[str, Any] = {}
        try:
            st = self.state(0)
            self._last_state = st
        except Exception:
            pass
        inner = st.get("state") if isinstance(st.get("state"), dict) else st
        order = inner.get("image_order") if isinstance(inner, dict) else None
        if isinstance(order, list) and order:
            self._camera_names = [str(c) for c in order]
            return
        meta = getattr(self._env, "metadata", None) or {}
        cams = meta.get("cameras") or {}
        if isinstance(cams, dict) and cams:
            names: list[str] = []
            for k in cams.keys():
                mapped = "main" if str(k) == "external" else str(k)
                if mapped not in names:
                    names.append(mapped)
            self._camera_names = names
        elif isinstance(cams, list) and cams:
            self._camera_names = ["main" if str(c) == "external" else str(c) for c in cams]
        else:
            self._camera_names = (
                ["main", "wrist_left", "wrist_right"] if self.is_bimanual else ["main", "wrist"]
            )

    def _canon_camera(self, camera: str | None) -> str:
        if not camera:
            return self.primary_camera
        c = str(camera).strip()
        if c in self._camera_names:
            return c
        mapped = _CAMERA_ALIASES.get(c.lower(), c)
        if mapped in self._camera_names:
            return mapped
        return mapped

    @property
    def cameras(self) -> list[str]:
        return list(self._camera_names)

    @property
    def done(self) -> bool:
        if self._ended:
            return True
        try:
            ms = self._env.motion_state()
            st = ms.get("status") if isinstance(ms, dict) else None
            if isinstance(st, dict) and st.get("active") is False:
                self._ended = True
                self._outcome = str(st.get("outcome") or "")
                self._success = bool(st.get("success") or self._outcome.lower() == "success")
                return True
        except Exception:
            pass
        return False

    @property
    def primary_camera(self) -> str:
        return "main" if "main" in self._camera_names else (self._camera_names[0] if self._camera_names else "main")

    def state(self, step: int = -1) -> dict[str, Any]:
        payload = self._exec_tool("view_env_state", {"step": int(step)}, stateful=False)
        if step == -1:
            self._last_state = payload
        return payload

    def _state_inner(self, *, fresh: bool = False) -> dict[str, Any]:
        if fresh:
            obs = self.observe()
            if isinstance(obs, dict) and obs:
                return obs
        st = self.state(-1) if not self._last_state else self._last_state
        if isinstance(st, dict) and isinstance(st.get("state"), dict):
            return st["state"]
        return st if isinstance(st, dict) else {}

    def _motion_state_fresh(self) -> dict[str, Any]:
        """Lightweight RPC state query (0 camera renders, 0 RGB-D image transfer!)."""
        self._check_cancel()
        try:
            ms = self._env.motion_state()
            if isinstance(ms, dict):
                self._update_status_from_payload(ms)
                return ms
        except Exception:
            pass
        return {}

    def sim_time(self, *, fresh: bool | None = None) -> float:
        """Return current simulation time in seconds (uses zero-RGBD `motion_state()` first!)."""
        eff_fresh = (self.timing_mode != "offline") if fresh is None else bool(fresh)
        if eff_fresh:
            ms = self._motion_state_fresh()
            val = ms.get("sim_time_s", ms.get("captured_sim_time_s"))
            if val is not None:
                return float(val)
            obs = self.observe()
            if isinstance(obs, dict):
                val = obs.get("captured_sim_time_s", obs.get("sim_time_s"))
                if val is not None:
                    return float(val)
        if isinstance(self._last_obs, dict) and self._last_obs:
            val = self._last_obs.get("captured_sim_time_s", self._last_obs.get("sim_time_s"))
            if val is not None:
                return float(val)
        inner = self._state_inner(fresh=False)
        val = inner.get("captured_sim_time_s", inner.get("sim_time_s", 0.0))
        return float(val or 0.0)

    def base_pose(self) -> dict[str, Any]:
        """Return robot base world pose `{position_m, orientation_wxyz}`."""
        inner = self._state_inner(fresh=False)
        cm = inner.get("control_metadata") or {}
        bp = cm.get("robot_base_pose")
        if isinstance(bp, dict):
            return dict(bp)
        meta = getattr(self._env, "metadata", None) or {}
        return dict(meta.get("robot_base_pose") or {})

    def pose(self, arm_id: str | None = None, *, fresh: bool | None = None) -> dict[str, Any]:
        """Flat ergonomic EEF pose getter (WORLD frame, zero-RGBD `motion_state()` fast path!)."""
        eff_fresh = (self.timing_mode != "offline") if fresh is None else bool(fresh)
        inner: dict[str, Any] = {}
        if eff_fresh:
            ms = self._motion_state_fresh()
            if isinstance(ms.get("robots"), dict) or isinstance(ms.get("robot_state"), dict):
                inner = ms
        if not inner:
            inner = self._state_inner(fresh=eff_fresh)
        # Iter 4: when fresh=False and cached state already has robots/robot_state, NEVER issue a blocking RPC!
        # (Fixes 1.0-1.6s t=0 latency tax on dual-arm episodes before Turn 0!)
        if (not eff_fresh) and (not isinstance(inner.get("robots"), dict)) and (not isinstance(inner.get("robot_state"), dict)):
            ms = self._motion_state_fresh()
            if isinstance(ms.get("robots"), dict) or isinstance(ms.get("robot_state"), dict):
                inner = ms
            else:
                try:
                    st = self.state(-1)
                    if isinstance(st, dict) and isinstance(st.get("state"), dict):
                        inner = st["state"]
                except Exception:
                    pass
        rs: dict[str, Any] = {}
        robots = inner.get("robots")
        if isinstance(robots, dict) and robots:
            key = str(arm_id) if (arm_id is not None and str(arm_id) in robots) else (
                "right" if "right" in robots else next(iter(robots))
            )
            entry = robots.get(key) or {}
            rs = entry.get("state") if isinstance(entry.get("state"), dict) else entry
            resolved_arm = key
        else:
            rs = inner.get("robot_state") if isinstance(inner.get("robot_state"), dict) else {}
            resolved_arm = str(arm_id or inner.get("robot_id") or "primary")
        pos = rs.get("hand_position") or rs.get("eef_position") or [0.0, 0.0, 0.0]
        quat = rs.get("hand_quaternion") or rs.get("eef_quaternion") or [1.0, 0.0, 0.0, 0.0]
        return {
            "arm_id": resolved_arm,
            "pos": [round(float(v), 5) for v in pos],
            "quat": [round(float(v), 5) for v in quat],
            "finger_gap": rs.get("finger_gap"),
            "joint_pos": list(rs.get("joint_pos") or []),
            "sim_time_s": float(inner.get("sim_time_s", inner.get("captured_sim_time_s", 0.0)) or 0.0),
        }

    def hand_geometry(self, arm_id: str | None = None, *, fresh: bool = False) -> dict[str, Any]:
        """Return Sharpa dexterous hand world-frame axes (`palm_normal_world`, `finger_dir_world`, `thumb_dir_world`)."""
        def _enrich(hg: dict[str, Any], aid: str | None) -> dict[str, Any]:
            d = dict(hg)
            if "pinch_center_m" not in d and isinstance(d.get("pinch_offset_from_tool_m"), (list, tuple)) and len(d["pinch_offset_from_tool_m"]) == 3:
                try:
                    p = self.pose(arm_id=aid, fresh=False).get("pos")
                    if isinstance(p, (list, tuple)) and len(p) == 3:
                        off = d["pinch_offset_from_tool_m"]
                        d["pinch_center_m"] = [round(float(p[i]) + float(off[i]), 5) for i in range(3)]
                except Exception:
                    pass
            return d

        tac = self.tactile(arm_id=arm_id, fresh=fresh)
        cache_key = str(arm_id or "_default").strip().lower()
        if isinstance(tac, dict) and isinstance(tac.get("hand_geometry"), dict):
            res_hg = _enrich(tac["hand_geometry"], arm_id)
            if res_hg:
                self._last_hand_geometry[cache_key] = dict(res_hg)
                return res_hg
        if arm_id is None and isinstance(tac, dict):
            out = {}
            for k, v in tac.items():
                if isinstance(v, dict) and isinstance(v.get("hand_geometry"), dict):
                    out[k] = _enrich(v["hand_geometry"], k)
            if out:
                # Single-arm dexterous (fr3_sharpa): unwrap single-arm dict directly so
                # `robo.hand_geometry()['pinch_offset_from_tool_m']` never raises KeyError!
                if not self.is_bimanual and len(out) == 1:
                    single_hg = next(iter(out.values()))
                    self._last_hand_geometry[cache_key] = dict(single_hg)
                    return single_hg
                self._last_hand_geometry[cache_key] = dict(out)
                return out
        cached = self._last_hand_geometry.get(cache_key)
        if cached:
            return dict(cached)
        return {}

    @staticmethod
    def tilt_quat(base_quat: Sequence[float] | dict[str, Any], axis: Sequence[float] | str, deg: float) -> list[float]:
        """Rotate WORLD `[w, x, y, z]` quaternion `base_quat` by `deg` degrees about WORLD `axis` (vector or 'x'/'y'/'z')."""
        bq = _extract_quat_wxyz(base_quat)
        assert bq is not None
        w1, x1, y1, z1 = bq
        if isinstance(axis, str):
            a_map = {"x": (1.0, 0.0, 0.0), "+x": (1.0, 0.0, 0.0), "-x": (-1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "+y": (0.0, 1.0, 0.0), "-y": (0.0, -1.0, 0.0), "z": (0.0, 0.0, 1.0), "+z": (0.0, 0.0, 1.0), "-z": (0.0, 0.0, -1.0)}
            ax, ay, az = a_map.get(axis.strip().lower(), (0.0, 0.0, 1.0))
        else:
            ax, ay, az = [float(v) for v in axis]
        an = math.sqrt(ax * ax + ay * ay + az * az)
        if an < 1e-12:
            return [w1, x1, y1, z1]
        ax, ay, az = ax / an, ay / an, az / an
        half = math.radians(float(deg)) * 0.5
        w0, s = math.cos(half), math.sin(half)
        x0, y0, z0 = ax * s, ay * s, az * s
        # Hamilton product q0 * q1 (world-frame extrinsic rotation)
        w = w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1
        x = w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1
        y = w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1
        z = w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1
        n = math.sqrt(w * w + x * x + y * y + z * z)
        return [round(v / n, 6) for v in (w, x, y, z)] if n > 1e-12 else [1.0, 0.0, 0.0, 0.0]

    def observe(self) -> dict[str, Any]:
        """Pull a fresh non-blocking live observation snapshot (serialized + pending-retry safe!)."""
        self._check_cancel()
        if self._ended:
            return dict(self._last_obs) if isinstance(self._last_obs, dict) else {}
        with self._observe_lock:
            obs: Any = None
            for attempt in range(5):
                try:
                    obs = self._env.observe()
                    break
                except Exception as exc:
                    low = str(exc).lower()
                    if "already pending" in low and attempt < 4:
                        time.sleep(0.04 * (attempt + 1))
                        continue
                    if "episode is closed" in low or "episode ended" in low or "connection refused" in low or "closed" in low:
                        self._ended = True
                        return dict(self._last_obs) if isinstance(self._last_obs, dict) else {}
                    if "already pending" in low and isinstance(self._last_obs, dict) and self._last_obs:
                        return dict(self._last_obs)
                    raise
            if isinstance(obs, dict):
                self._last_obs = obs
                self._update_status_from_payload(obs)
            return obs if isinstance(obs, dict) else {}

    @staticmethod
    def _normalize_tactile_dict(tac: Any) -> dict[str, Any]:
        """Guarantee `active_fingers` & `peak_n` keys exist so Sharpa LLM scripts never hit KeyError."""
        out = dict(tac) if isinstance(tac, dict) else {"value": tac}
        if "active_fingers" not in out:
            active: list[str] = []
            peak = 0.0
            for k, v in out.items():
                if isinstance(v, dict):
                    f_val = v.get("force_n") or v.get("peak_n") or v.get("normal_force_n")
                    if isinstance(f_val, (int, float)):
                        peak = max(peak, float(f_val))
                        if float(f_val) >= 0.15:
                            active.append(str(k))
                elif isinstance(v, (int, float)) and any(tok in str(k).lower() for tok in ("thumb", "index", "middle", "ring", "pinky", "finger")):
                    peak = max(peak, float(v))
                    if float(v) >= 0.15:
                        active.append(str(k))
            out["active_fingers"] = active
            out.setdefault("peak_n", round(peak, 4))
        else:
            out.setdefault("peak_n", float(out.get("max_force_n") or out.get("total_force_n") or 0.0))
        return out

    def tactile(self, arm_id: str | None = None, *, fresh: bool = False) -> dict[str, Any]:
        """Read latest tactile contact forces (zero-RGBD `motion_state()` fast path!)."""
        obs: dict[str, Any] = {}
        if fresh or not self._last_obs:
            ms = self._motion_state_fresh()
            if isinstance(ms.get("robots"), dict) or isinstance(ms.get("robot_state"), dict):
                obs = ms
        if not obs:
            obs = self.observe() if (fresh or not self._last_obs) else self._last_obs
        robots = obs.get("robots")
        if isinstance(robots, dict) and robots:
            if arm_id is not None:
                entry = robots.get(str(arm_id))
                if isinstance(entry, dict):
                    st = entry.get("state") if isinstance(entry.get("state"), dict) else entry
                    tac = st.get("tactile") or st.get("tactile_feedback") or {}
                    return self._normalize_tactile_dict(tac)
                return self._normalize_tactile_dict({})
            out: dict[str, Any] = {}
            for k, entry in robots.items():
                if isinstance(entry, dict):
                    st = entry.get("state") if isinstance(entry.get("state"), dict) else entry
                    if "tactile" in st:
                        out[str(k)] = self._normalize_tactile_dict(st["tactile"])
            if out:
                # Single-arm dexterous (fr3_sharpa): unwrap single-arm dict directly so
                # `robo.tactile()['active_fingers']` never raises KeyError!
                if not self.is_bimanual and len(out) == 1:
                    return next(iter(out.values()))
                return out
        rs = obs.get("robot_state") if isinstance(obs.get("robot_state"), dict) else {}
        tac = rs.get("tactile") or obs.get("tactile") or obs.get("tactile_feedback") or {}
        return self._normalize_tactile_dict(tac)

    def camera_meta(self, camera: str | None = None, *, step: int = -1) -> dict[str, Any]:
        cam = self._canon_camera(camera)
        payload = self._exec_tool("view_camera_meta", {"camera": cam, "step": int(step)}, stateful=False)
        return dict(payload.get("camera_meta") or payload)

    def _obs_frame(self, obs: dict[str, Any], cam: str) -> np.ndarray | None:
        if not isinstance(obs, dict):
            return None
        key_cands = [cam]
        if cam == "main":
            key_cands.append("external")
        elif cam == "external":
            key_cands.append("main")
        for container_key in ("frames", "cameras", "images"):
            cams = obs.get(container_key)
            if not isinstance(cams, dict):
                continue
            for kc in key_cands:
                if kc in cams:
                    entry = cams[kc]
                    if isinstance(entry, dict) and "rgb" in entry:
                        return np.asarray(entry["rgb"], dtype=np.uint8)[..., :3]
                    if isinstance(entry, np.ndarray):
                        return np.asarray(entry[..., :3], dtype=np.uint8)
        return None

    def _recorded_image(self, camera: str, step: int = -1) -> np.ndarray | None:
        cam = self._canon_camera(camera)
        state_obj = getattr(self._toolkit, "state", None)
        if state_obj is not None:
            for cand in (f"{cam}.png", f"{cam}_rgb.png", f"rgb_{cam}.png"):
                try:
                    p = state_obj.artifact_path(cand, step=int(step))
                    if Path(p).is_file():
                        with Image.open(p) as im:
                            return np.asarray(im.convert("RGB"), dtype=np.uint8)
                except Exception:
                    continue
        obs = self._last_obs if self._last_obs else self.observe()
        return self._obs_frame(obs, cam)

    def image(self, camera: str | None = None, *, step: int = -1, fresh: bool | None = None) -> np.ndarray:
        cam = self._canon_camera(camera)
        eff_fresh = (self.timing_mode != "offline" and int(step) == -1) if fresh is None else bool(fresh)
        if eff_fresh:
            obs = self.observe()
            img = self._obs_frame(obs, cam)
            if img is not None:
                return img
        img = self._recorded_image(cam, step=step)
        if img is None:
            raise FileNotFoundError(f"No image found for camera={cam!r} (available={self._camera_names}), step={step}")
        return img

    def show(self, camera: str | None = None, *, fresh: bool | None = None) -> None:
        cam = self._canon_camera(camera)
        rgb = self.image(cam, step=-1, fresh=fresh)
        png = encode_rgb_png_bytes(rgb, max_edge=640)
        if png:
            self._cell_images.append((f"{cam}.png", png))

    def back_project(
        self,
        row: int | None = None,
        col: int | None = None,
        camera: str | None = None,
        *,
        step: int = -1,
        row_range: Sequence[int] | None = None,
        col_range: Sequence[int] | None = None,
        z_min: float | None = None,
        z_max: float | None = None,
        fresh: bool = False,
    ) -> dict[str, Any]:
        cam = self._canon_camera(camera)
        # In online real-time modes, `step=-1` on the saved-step tool reads STALE disk depth from an earlier
        # step rather than the live `self._last_obs` frame that `robo.show()` just displayed!
        # Project directly against the live cached observation whenever available so pixels & depth are 100% synced.
        if fresh:
            self.observe()
        use_live = (fresh or (self.timing_mode != "offline" and int(step) == -1)) and isinstance(self._last_obs, dict) and bool(self._last_obs)
        if use_live:
            obs_cam_key = "external" if cam == "main" else cam
            df = self._last_obs.get("depth_frames") or {}
            depth_arr = (df.get(obs_cam_key) if isinstance(df, dict) else None)
            if depth_arr is None and isinstance(df, dict):
                depth_arr = df.get(cam)
            cams_meta = self._last_obs.get("cameras") or {}
            calib = (cams_meta.get(obs_cam_key) if isinstance(cams_meta, dict) else None)
            if calib is None and isinstance(cams_meta, dict):
                calib = cams_meta.get(cam)
            if depth_arr is not None and isinstance(calib, dict):
                d_mat = np.asarray(depth_arr, dtype=np.float64)
                if d_mat.ndim == 3:
                    d_mat = d_mat[..., 0]
                h_d, w_d = d_mat.shape[:2]
                K = calib.get("intrinsic_matrix") or calib.get("intrinsic") or calib.get("K")
                pose = calib.get("pose")
                if K is not None and pose is not None and len(pose) >= 7:
                    if row_range is not None or col_range is not None:
                        r0 = max(0, int(row_range[0])) if row_range is not None else 0
                        r1 = min(h_d, int(row_range[1])) if row_range is not None else h_d
                        c0 = max(0, int(col_range[0])) if col_range is not None else 0
                        c1 = min(w_d, int(col_range[1])) if col_range is not None else w_d
                        if r1 > r0 and c1 > c0:
                            mask = np.zeros((h_d, w_d), dtype=bool)
                            mask[r0:r1, c0:c1] = True
                            zb = (z_min, z_max) if (z_min is not None and z_max is not None) else None
                            proj = _project_ruabench_mask_opengl(mask, d_mat, calib, z_band=zb)
                            if proj and proj.get("ok"):
                                xyz_l = list(proj["xyz"])
                                return _BackProjectDict({
                                    "camera": cam,
                                    "median_xyz": xyz_l,
                                    "world_xyz": xyz_l,
                                    "xyz": xyz_l,
                                    "top_z": proj["top_z"],
                                    "n_valid": proj["n_valid_pixels"],
                                    "captured_sim_time_s": self._last_obs.get("captured_sim_time_s"),
                                    "frame_id": self._last_obs.get("frame_id"),
                                    "source": "live_obs",
                                })
                    elif row is not None and col is not None:
                        rr, cc = int(row), int(col)
                        if 0 <= rr < h_d and 0 <= cc < w_d:
                            z_val = float(d_mat[rr, cc])
                            if math.isfinite(z_val) and 0.02 < z_val < 8.0:
                                K_mat = np.asarray(K, dtype=np.float64).reshape(3, 3)
                                ray = np.linalg.solve(K_mat, np.array([float(cc), float(rr), 1.0], dtype=np.float64))
                                cam_pt = ray * z_val * np.array([1.0, -1.0, -1.0], dtype=np.float64)
                                R = _quat_wxyz_to_rotmat(pose[3:7])
                                t = np.asarray(pose[:3], dtype=np.float64)
                                wpt = (R @ cam_pt + t).tolist()
                                return _BackProjectDict({
                                    "camera": cam,
                                    "row": rr,
                                    "col": cc,
                                    "depth_m": round(z_val, 5),
                                    "world_xyz": wpt,
                                    "xyz": wpt,
                                    "captured_sim_time_s": self._last_obs.get("captured_sim_time_s"),
                                    "frame_id": self._last_obs.get("frame_id"),
                                    "source": "live_obs",
                                })

        kw: dict[str, Any] = {"camera": cam, "step": int(step)}
        if row_range is not None or col_range is not None:
            # RUABench `back_project` forbids passing row/col alongside row_range/col_range!
            if row_range is not None:
                kw["row_range"] = [int(row_range[0]), int(row_range[1])]
            if col_range is not None:
                kw["col_range"] = [int(col_range[0]), int(col_range[1])]
            if z_min is not None:
                kw["z_min"] = float(z_min)
            if z_max is not None:
                kw["z_max"] = float(z_max)
        else:
            if row is not None:
                kw["row"] = int(row)
            if col is not None:
                kw["col"] = int(col)
        raw = self._exec_tool("back_project", kw, stateful=False)
        out = _BackProjectDict(raw)
        xyz_found = None
        for k in ("world_xyz", "median_xyz", "center_xyz", "base_xyz", "xyz"):
            v = out.get(k)
            if isinstance(v, (list, tuple)) and len(v) == 3:
                xyz_found = [float(x) for x in v]
                break
        if xyz_found is not None:
            out.setdefault("world_xyz", xyz_found)
            out.setdefault("xyz", xyz_found)
        return out

    def locate(
        self,
        prompt: str,
        camera: str | None = None,
        *,
        min_score: float = 0.2,
        z_band: tuple[float, float] | None = None,
        step: int = -1,
        fresh: bool | None = None,
    ) -> LocateResult:
        """0-LLM-turn SAM 3.1 + RUABench calibrated RGB-D back-projection localization (WORLD frame)."""
        self._check_cancel()
        cam = self._canon_camera(camera)
        eff_fresh = (self.timing_mode != "offline" and int(step) == -1) if fresh is None else bool(fresh)
        if self._sam3 is None or not self._sam3.available:
            return LocateResult(found=False, prompt=prompt, camera=cam, error="SAM3 client not configured")
        rgb = self.image(cam, step=step, fresh=eff_fresh)
        seg = self._sam3.segment(rgb, text_prompt=prompt, min_score=min_score)
        if not seg.found or seg.mask is None:
            # Iter 3: retry with lower threshold + simplified core noun phrase on verbose prompts
            low_thr = min(float(min_score), 0.12)
            if low_thr < float(min_score):
                seg = self._sam3.segment(rgb, text_prompt=prompt, min_score=low_thr)
            if not seg.found or seg.mask is None:
                _stop = {
                    "the", "a", "an", "on", "in", "of", "at", "to", "for", "with", "near", "by",
                    "moving", "rotating", "spinning", "turntable", "conveyor", "table", "tabletop",
                    "left", "right", "upper", "lower", "top", "bottom", "front", "back", "target",
                    "first", "second", "third", "small", "large", "big", "little", "standing", "lying",
                }
                words = [w for w in re.findall(r"[a-zA-Z0-9_-]+", str(prompt or "").lower()) if w not in _stop]
                cands: list[str] = []
                if len(words) >= 2:
                    cands.append(" ".join(words[-2:]))
                if words:
                    cands.append(words[-1])
                for cand in cands:
                    if cand and cand != str(prompt or "").strip().lower():
                        seg2 = self._sam3.segment(rgb, text_prompt=cand, min_score=low_thr)
                        if seg2.found and seg2.mask is not None:
                            seg = seg2
                            break
        if not seg.found or seg.mask is None:
            return LocateResult(found=False, prompt=prompt, camera=cam, score=seg.score, error=seg.reason or "not found")

        ys, xs = np.nonzero(seg.mask)
        if len(ys) == 0:
            return LocateResult(found=False, prompt=prompt, camera=cam, score=seg.score, error="empty mask")
        h_img, w_img = rgb.shape[:2]
        r0, r1 = int(ys.min()), min(h_img, int(ys.max()) + 1)
        c0, c1 = int(xs.min()), min(w_img, int(xs.max()) + 1)
        rc = (int(round(float(np.median(ys)))), int(round(float(np.median(xs)))))
        obs_cam_key = "external" if cam == "main" else cam

        # 1. Exact mask-only OpenGL projection on live observation (especially critical when `eff_fresh=True`!)
        if eff_fresh and isinstance(self._last_obs, dict):
            df = self._last_obs.get("depth_frames") or {}
            depth_arr = df.get(obs_cam_key) if isinstance(df, dict) else None
            if depth_arr is None and isinstance(df, dict):
                depth_arr = df.get(cam)
            cams_meta = self._last_obs.get("cameras") or {}
            calib = cams_meta.get(obs_cam_key) if isinstance(cams_meta, dict) else None
            if calib is None and isinstance(cams_meta, dict):
                calib = cams_meta.get(cam)
            if depth_arr is not None and isinstance(calib, dict):
                proj = _project_ruabench_mask_opengl(seg.mask, depth_arr, calib, z_band=z_band)
                if proj and proj.get("ok"):
                    return LocateResult(
                        found=True,
                        prompt=prompt,
                        camera=cam,
                        xyz=proj["xyz"],
                        top_z=proj["top_z"],
                        min_xyz=proj["min_xyz"],
                        max_xyz=proj["max_xyz"],
                        pixel_rc=proj["pixel_rc"],
                        score=seg.score,
                        box=seg.box,
                        n_valid_pixels=proj["n_valid_pixels"],
                    )

        # 2. Exact mask-only OpenGL projection on recorded step depth (avoids bounding-box background bleed!)
        state_obj = getattr(self._toolkit, "state", None)
        if state_obj is not None and not eff_fresh:
            try:
                rec = state_obj.get(int(step))
                depth_arr = state_obj.load(f"{cam}-depth.npy", step=rec.step_idx)
                cams_meta = (rec.state or {}).get("cameras") or {}
                calib = cams_meta.get(obs_cam_key) or cams_meta.get(cam)
                if depth_arr is not None and isinstance(calib, dict):
                    proj = _project_ruabench_mask_opengl(seg.mask, depth_arr, calib, z_band=z_band)
                    if proj and proj.get("ok"):
                        return LocateResult(
                            found=True,
                            prompt=prompt,
                            camera=cam,
                            xyz=proj["xyz"],
                            top_z=proj["top_z"],
                            min_xyz=proj["min_xyz"],
                            max_xyz=proj["max_xyz"],
                            pixel_rc=proj["pixel_rc"],
                            score=seg.score,
                            box=seg.box,
                            n_valid_pixels=proj["n_valid_pixels"],
                        )
            except Exception:
                pass

        # 3. Official RUABench `back_project` region mode (exclusive upper bounds, NO row/col!) -> fallback single pixel
        try:
            if (r1 - r0) >= 2 and (c1 - c0) >= 2:
                bp = self.back_project(
                    camera=cam,
                    step=step,
                    row_range=[r0, r1],
                    col_range=[c0, c1],
                    z_min=(z_band[0] if z_band else None),
                    z_max=(z_band[1] if z_band else None),
                )
            else:
                bp = self.back_project(rc[0], rc[1], camera=cam, step=step)
            xyz = bp.get("median_xyz") or bp.get("world_xyz") or bp.get("center_xyz") or bp.get("base_xyz")
            if not isinstance(xyz, (list, tuple)):
                bp = self.back_project(rc[0], rc[1], camera=cam, step=step)
                xyz = bp.get("world_xyz") or bp.get("median_xyz") or bp.get("center_xyz") or bp.get("base_xyz")
            if isinstance(xyz, (list, tuple)) and len(xyz) == 3 and all(math.isfinite(float(v)) for v in xyz):
                xyz_t = (float(xyz[0]), float(xyz[1]), float(xyz[2]))
                return LocateResult(
                    found=True,
                    prompt=prompt,
                    camera=cam,
                    xyz=xyz_t,
                    top_z=float(bp.get("top_z", xyz_t[2])),
                    pixel_rc=rc,
                    score=seg.score,
                    box=seg.box,
                    n_valid_pixels=int(bp.get("n_valid", len(ys))),
                )
        except Exception:
            pass

        # 4. Final fallback: live observation depth_frames + OpenGL/pinhole projection
        obs = self._last_obs if fresh else (self._last_obs or self.observe())
        df = obs.get("depth_frames") or {}
        depth_arr = (df.get(obs_cam_key) if isinstance(df, dict) else None) or (df.get(cam) if isinstance(df, dict) else None)
        cams_meta = obs.get("cameras") or {}
        calib = (cams_meta.get(obs_cam_key) if isinstance(cams_meta, dict) else None) or (cams_meta.get(cam) if isinstance(cams_meta, dict) else None)
        if depth_arr is not None and isinstance(calib, dict):
            proj = _project_ruabench_mask_opengl(seg.mask, depth_arr, calib, z_band=z_band)
            if proj and proj.get("ok"):
                return LocateResult(
                    found=True,
                    prompt=prompt,
                    camera=cam,
                    xyz=proj["xyz"],
                    top_z=proj["top_z"],
                    min_xyz=proj["min_xyz"],
                    max_xyz=proj["max_xyz"],
                    pixel_rc=proj["pixel_rc"],
                    score=seg.score,
                    box=seg.box,
                    n_valid_pixels=proj["n_valid_pixels"],
                )
        return LocateResult(found=False, prompt=prompt, camera=cam, score=seg.score, pixel_rc=rc, error="back_project failed")

    def locate_many(
        self,
        prompts: Sequence[str],
        camera: str | None = None,
        *,
        min_score: float = 0.2,
        z_band: tuple[float, float] | None = None,
        fresh: bool | None = True,
    ) -> dict[str, LocateResult]:
        """Batch-locate multiple objects against ONE fresh observation snapshot (saves sim-time on Turn 0!)."""
        self._locate_many_calls += 1
        out: dict[str, LocateResult] = {}
        first = True
        for p in prompts:
            ps = str(p).strip()
            if not ps:
                continue
            out[ps] = self.locate(ps, camera=camera, min_score=min_score, z_band=z_band, fresh=(fresh if first else False))
            first = False
        return out

    def track_velocity(
        self,
        prompt: str,
        *,
        dt_s: float = 0.4,
        camera: str | None = None,
        min_score: float = 0.2,
        z_band: tuple[float, float] | None = (0.45, 2.2),
        max_speed_mps: float = 1.2,
    ) -> dict[str, Any]:
        """Local-Python 2-sample velocity estimator with tabletop z_band, noun-retry, RGB-D motion-diff fallback & outlier-jump resampling!"""
        t0 = time.monotonic()
        eff_prompt = str(prompt or "").strip()
        r0 = self.locate(eff_prompt, camera=camera, min_score=min_score, z_band=z_band, fresh=True)
        sim0 = float(self.sim_time(fresh=False))
        # Iter 2 Lever 3A: if verbose prompt fails SAM3 (e.g. 'white sheet on conveyor'), retry with concise noun phrase & looser score!
        if (not r0.found or r0.xyz is None) and eff_prompt:
            _stop = {"on", "in", "the", "a", "an", "of", "at", "near", "conveyor", "belt", "table", "moving", "rolling", "spinning"}
            _toks = [w for w in re.split(r"[^a-zA-Z0-9_-]+", eff_prompt.lower()) if w and w not in _stop]
            for cand in (
                (" ".join(_toks[-2:]) if len(_toks) >= 2 else ""),
                (_toks[-1] if _toks else ""),
            ):
                if cand and cand != eff_prompt.lower():
                    r_try = self.locate(cand, camera=camera, min_score=min(0.12, float(min_score)), z_band=z_band, fresh=False)
                    if r_try.found and r_try.xyz is not None:
                        r0 = r_try
                        eff_prompt = cand
                        break
        # Iter 4 Lever 3B: zero-GPU <25ms RGB-D 2-frame foreground motion-diff fallback when SAM3 misses a moving target!
        if not r0.found or r0.xyz is None:
            try:
                cam_k = self._canon_camera(camera)
                rgb0 = self.image(cam_k, step=-1, fresh=False)
                d0_arr = None
                try:
                    d0_arr = self.depth(cam_k, step=-1, fresh=False)
                except Exception:
                    d0_arr = None
                if self.timing_mode == "offline":
                    self.wait(float(dt_s))
                else:
                    time.sleep(max(0.10, float(dt_s)))
                rgb1 = self.image(cam_k, step=-1, fresh=True)
                d1_arr = None
                try:
                    d1_arr = self.depth(cam_k, step=-1, fresh=False)
                except Exception:
                    d1_arr = None
                t1_fb = time.monotonic()
                sim1_fb = float(self.sim_time(fresh=False))
                if rgb0 is not None and rgb1 is not None and rgb0.shape == rgb1.shape:
                    diff = np.max(np.abs(rgb1.astype(np.int16) - rgb0.astype(np.int16)), axis=2)
                    mask = diff >= 22
                    if int(np.count_nonzero(mask)) >= 25:
                        ys, xs = np.nonzero(mask)
                        step_s = max(1, len(ys) // 80)
                        pts_all: list[list[float]] = []
                        pts_prev: list[list[float]] = []
                        pts_curr: list[list[float]] = []
                        pts_lum_prev: list[list[float]] = []
                        pts_lum_curr: list[list[float]] = []
                        cur_arm_pts: list[list[float]] = []
                        try:
                            st_p = self.state(fresh=False)
                            for _ai in (st_p.get("arms") or {}).values():
                                if isinstance(_ai, dict) and isinstance(_ai.get("pos"), list) and len(_ai["pos"]) == 3:
                                    cur_arm_pts.append([float(v) for v in _ai["pos"]])
                        except Exception:
                            pass
                        z_lo, z_hi = (float(z_band[0]), float(z_band[1])) if z_band else (0.45, 2.0)
                        has_dd = (
                            d0_arr is not None
                            and d1_arr is not None
                            and getattr(d0_arr, "shape", None) == getattr(d1_arr, "shape", None)
                            and len(d0_arr.shape) >= 2
                        )
                        for k_i in range(0, len(ys), step_s):
                            ry, cx = int(ys[k_i]), int(xs[k_i])
                            bp = self.back_project(ry, cx, camera=cam_k, fresh=False)
                            xyz_p = bp.get("xyz") if isinstance(bp, dict) else None
                            if not isinstance(xyz_p, list) or len(xyz_p) != 3:
                                continue
                            if not (z_lo <= float(xyz_p[2]) <= z_hi):
                                continue
                            if any(math.dist(xyz_p, ap) < 0.14 for ap in cur_arm_pts):
                                continue
                            pt = [float(v) for v in xyz_p]
                            pts_all.append(pt)
                            if has_dd:
                                try:
                                    v0 = float(d0_arr[ry, cx])
                                    v1 = float(d1_arr[ry, cx])
                                    if math.isfinite(v0) and math.isfinite(v1) and v0 > 0.05 and v1 > 0.05:
                                        if v1 < v0 - 0.004:
                                            pts_curr.append(pt)
                                        elif v0 < v1 - 0.004:
                                            pts_prev.append(pt)
                                except Exception:
                                    pass
                            # Iter 5: luminance-shift fallback for flat thin objects (1mm paper sheets / flat tiles)
                            l0 = float(np.mean(rgb0[ry, cx, :3]))
                            l1 = float(np.mean(rgb1[ry, cx, :3]))
                            if l1 > l0 + 18.0:
                                pts_lum_curr.append(pt)
                            elif l0 > l1 + 18.0:
                                pts_lum_prev.append(pt)
                        if len(pts_all) >= 4:
                            eff_dt = max(1e-3, sim1_fb - sim0)
                            vel_pair = None
                            vel_src = "rgbd_motion_diff_vel"
                            if len(pts_curr) >= 3 and len(pts_prev) >= 3:
                                vel_pair = (pts_curr, pts_prev)
                            elif len(pts_lum_curr) >= 3 and len(pts_lum_prev) >= 3:
                                vel_pair = (pts_lum_curr, pts_lum_prev)
                                vel_src = "rgbd_luma_diff_vel"
                            if vel_pair is not None:
                                med_curr = np.median(np.asarray(vel_pair[0], dtype=np.float64), axis=0)
                                med_prev = np.median(np.asarray(vel_pair[1], dtype=np.float64), axis=0)
                                vel_v = (med_curr - med_prev) / eff_dt
                                spd = float(np.linalg.norm(vel_v))
                                if spd <= float(max_speed_mps):
                                    return {
                                        "found": True,
                                        "xyz": [round(float(v), 4) for v in med_curr],
                                        "prev_xyz": [round(float(v), 4) for v in med_prev],
                                        "vel": [round(float(v), 4) for v in vel_v],
                                        "speed_mps": round(spd, 4),
                                        "dt_s": round(eff_dt, 3),
                                        "sim_time_s": round(float(sim1_fb), 3),
                                        "measured_at": t1_fb,
                                        "source": vel_src,
                                    }
                            med = np.median(np.asarray(pts_all, dtype=np.float64), axis=0)
                            return {
                                "found": True,
                                "xyz": [round(float(v), 4) for v in med],
                                "prev_xyz": [round(float(v), 4) for v in med],
                                "vel": [0.0, 0.0, 0.0],
                                "speed_mps": 0.0,
                                "dt_s": round(eff_dt, 3),
                                "sim_time_s": round(float(sim1_fb), 3),
                                "measured_at": t1_fb,
                                "source": "rgbd_motion_diff",
                                "note": "SAM3 missed target; returned 3D centroid of moving tabletop foreground.",
                            }
            except Exception:
                pass
            return {"found": False, "error": r0.error}
        if self.timing_mode == "offline":
            self.wait(float(dt_s))
        else:
            time.sleep(max(0.05, float(dt_s)))
        r1 = self.locate(eff_prompt, camera=camera, min_score=min(0.12 if eff_prompt != str(prompt or "").strip() else float(min_score), float(min_score)), z_band=z_band, fresh=True)
        t1 = time.monotonic()
        sim1 = float(self.sim_time(fresh=False))
        if not r1.found or r1.xyz is None:
            fb = {"found": True, "xyz": list(r0.xyz), "vel": [0.0, 0.0, 0.0], "dt_s": 0.0, "sim_time_s": sim0, "measured_at": t0}
            if r0.top_z is not None:
                fb["top_z"] = round(float(r0.top_z), 4)
            if r0.min_xyz is not None and r0.max_xyz is not None:
                fb["min_xyz"] = [round(float(v), 4) for v in r0.min_xyz]
                fb["max_xyz"] = [round(float(v), 4) for v in r0.max_xyz]
                fb["width_xy"] = [round(float(r0.max_xyz[0] - r0.min_xyz[0]), 4), round(float(r0.max_xyz[1] - r0.min_xyz[1]), 4)]
            return fb

        def _calc_vel(p0: Sequence[float], p1: Sequence[float], s0: float, s1: float, mt0: float, mt1: float) -> tuple[list[float], float, float]:
            d_sim = s1 - s0
            if d_sim > 1e-3:
                dt_v = d_sim
            elif self.timing_mode == "offline":
                dt_v = max(1e-3, float(dt_s))
            else:
                _pm, _ts = _norm_timing_mode(self.timing_mode)
                dt_v = max(1e-3, (mt1 - mt0) * float(_ts or 1.0))
            vv = [(float(p1[i]) - float(p0[i])) / dt_v for i in range(3)]
            return vv, math.sqrt(sum(v * v for v in vv)), dt_v

        vel, spd, dt = _calc_vel(r0.xyz, r1.xyz, sim0, sim1, t0, t1)
        outlier_rejected = False
        # Guard against floor/wall background-bleed spikes (e.g. z jumping to 0.003m -> speed > 1.2 m/s or |dz| > 0.25m)
        if spd > float(max_speed_mps) or abs(float(r1.xyz[2]) - float(r0.xyz[2])) > 0.25:
            self._vel_outlier_resamples += 1
            if self.timing_mode == "offline":
                self.wait(0.15)
            else:
                time.sleep(0.12)
            r2 = self.locate(prompt, camera=camera, min_score=min_score, z_band=z_band, fresh=True)
            t2 = time.monotonic()
            sim2 = float(self.sim_time(fresh=False))
            if r2.found and r2.xyz is not None:
                vel2, spd2, dt2 = _calc_vel(r0.xyz, r2.xyz, sim0, sim2, t0, t2)
                if spd2 <= float(max_speed_mps) and abs(float(r2.xyz[2]) - float(r0.xyz[2])) <= 0.25:
                    r1, t1, sim1, vel, spd, dt = r2, t2, sim2, vel2, spd2, dt2
                else:
                    outlier_rejected = True
                    r1, t1, sim1, vel, spd = r0, t0, sim0, [0.0, 0.0, 0.0], 0.0
            else:
                outlier_rejected = True
                r1, t1, sim1, vel, spd = r0, t0, sim0, [0.0, 0.0, 0.0], 0.0
        out = {
            "found": True,
            "xyz": [round(float(v), 4) for v in r1.xyz],
            "prev_xyz": [round(float(v), 4) for v in r0.xyz],
            "vel": [round(float(v), 4) for v in vel],
            "speed_mps": round(float(spd), 4),
            "dt_s": round(float(dt), 3),
            "sim_time_s": round(float(sim1), 3),
            "measured_at": t1,
        }
        if r1.top_z is not None:
            out["top_z"] = round(float(r1.top_z), 4)
        if r1.min_xyz is not None and r1.max_xyz is not None:
            out["min_xyz"] = [round(float(v), 4) for v in r1.min_xyz]
            out["max_xyz"] = [round(float(v), 4) for v in r1.max_xyz]
            out["width_xy"] = [
                round(float(r1.max_xyz[0] - r1.min_xyz[0]), 4),
                round(float(r1.max_xyz[1] - r1.min_xyz[1]), 4),
            ]
        if outlier_rejected:
            out["outlier_rejected"] = True
        return out

    def roi_rgb(
        self,
        r0: int,
        r1: int,
        c0: int,
        c1: int,
        *,
        camera: str | None = None,
        fresh: bool = True,
    ) -> dict[str, Any]:
        """Fast 0-cloud local ROI mean RGB/brightness reader for titration/color-change/liquid monitoring!"""
        rgb = self.image(camera, step=-1, fresh=fresh)
        h, w = rgb.shape[:2]
        rr0, rr1 = max(0, min(h - 1, int(r0))), max(1, min(h, int(r1)))
        cc0, cc1 = max(0, min(w - 1, int(c0))), max(1, min(w, int(c1)))
        if rr1 <= rr0:
            rr1 = min(h, rr0 + 1)
        if cc1 <= cc0:
            cc1 = min(w, cc0 + 1)
        patch = rgb[rr0:rr1, cc0:cc1].astype(np.float64)
        mean = patch.reshape(-1, 3).mean(axis=0)
        r_m, g_m, b_m = float(mean[0]), float(mean[1]), float(mean[2])
        return _RoiRgbDict({
            "mean_rgb": [round(r_m, 2), round(g_m, 2), round(b_m, 2)],
            "r": round(r_m, 2),
            "g": round(g_m, 2),
            "b": round(b_m, 2),
            "g_minus_r": round(g_m - r_m, 2),
            "g_minus_b": round(g_m - b_m, 2),
            "b_minus_r": round(b_m - r_m, 2),
            "brightness": round(0.299 * r_m + 0.587 * g_m + 0.114 * b_m, 2),
            "sim_time_s": round(float(self.sim_time(fresh=False)), 3),
        })

    def watch_color_shift(
        self,
        r0: int,
        r1: int,
        c0: int,
        c1: int,
        *,
        delta: float = 5.5,
        timeout_s: float = 8.0,
        poll_s: float = 0.08,
        camera: str | None = None,
    ) -> dict[str, Any]:
        """Zero-cloud 7Hz local color-change detector for burette/stopcock titration & chemical indicator endpoints!"""
        self._watch_until_calls += 1
        base = self.roi_rgb(r0, r1, c0, c1, camera=camera, fresh=True)
        b_rgb = base["mean_rgb"]
        b_gr = float(base["g"]) - float(base["r"])
        t0 = time.monotonic()
        ticks = 0
        while (time.monotonic() - t0) < float(timeout_s):
            self._check_cancel()
            if self.done:
                return {"triggered": False, "episode_ended": True, "baseline": base, "ticks": ticks}
            ticks += 1
            cur = self.roi_rgb(r0, r1, c0, c1, camera=camera, fresh=True)
            c_rgb = cur["mean_rgb"]
            dist = math.sqrt(sum((float(c_rgb[i]) - float(b_rgb[i])) ** 2 for i in range(3)))
            d_gr = abs((float(cur["g"]) - float(cur["r"])) - b_gr)
            if dist >= float(delta) or d_gr >= float(delta):
                return {
                    "triggered": True,
                    "dist": round(dist, 2),
                    "delta_gr": round(d_gr, 2),
                    "baseline_rgb": b_rgb,
                    "current_rgb": c_rgb,
                    "g_minus_r": cur["g_minus_r"],
                    "g_minus_b": cur["g_minus_b"],
                    "elapsed_s": round(time.monotonic() - t0, 3),
                    "ticks": ticks,
                }
            if self.timing_mode == "offline":
                self.wait(float(poll_s))
            else:
                time.sleep(max(0.05, float(poll_s)))
        return {"triggered": False, "timeout": True, "baseline_rgb": b_rgb, "elapsed_s": round(time.monotonic() - t0, 3), "ticks": ticks}

    def titrate_pulse(
        self,
        open_fn: Callable[[], Any],
        close_fn: Callable[[], Any],
        r0: int,
        r1: int,
        c0: int,
        c1: int,
        *,
        target_fn: Callable[[dict[str, Any]], bool] | None = None,
        delta: float = 5.5,
        pulse_s: float = 0.8,
        settle_s: float = 1.0,
        max_pulses: int = 10,
        camera: str | None = None,
    ) -> dict[str, Any]:
        """Zero-cloud closed-loop pulsed valve/titration controller: opens -> monitors ROI at 7Hz -> closes -> settles -> checks target!
        Guarantees `close_fn()` is called on exit (prevents both titration overdose & unclosed-valve timeouts!)."""
        history: list[dict[str, Any]] = []
        reached = False
        cur = self.roi_rgb(r0, r1, c0, c1, camera=camera, fresh=True)
        for pulse_i in range(max(1, min(int(max_pulses), 20))):
            self._check_cancel()
            if self.done:
                reached = True
                break
            if callable(target_fn):
                try:
                    if bool(target_fn(cur)):
                        reached = True
                        break
                except Exception:
                    pass
            try:
                open_fn()
                ev = self.watch_color_shift(r0, r1, c0, c1, delta=delta, timeout_s=pulse_s, camera=camera)
            finally:
                try:
                    close_fn()
                except Exception:
                    pass
            if not self.done and float(settle_s) > 0:
                if self.timing_mode == "offline":
                    self.wait(float(settle_s))
                else:
                    time.sleep(float(settle_s))
            cur = self.roi_rgb(r0, r1, c0, c1, camera=camera, fresh=True)
            history.append({"pulse": pulse_i + 1, "triggered": bool(ev.get("triggered")), "rgb": cur["mean_rgb"], "g_minus_r": cur["g_minus_r"], "g_minus_b": cur["g_minus_b"]})
            if self.done:
                reached = True
                break
            if callable(target_fn):
                try:
                    if bool(target_fn(cur)):
                        reached = True
                        break
                except Exception:
                    pass
            elif ev.get("triggered"):
                reached = True
                break
        return {
            "ok": reached or self.done,
            "pulses": len(history),
            "final_rgb": cur,
            "history": history[-5:],
            "done": self.done,
        }

    def track_turntable(
        self,
        prompt: str,
        *,
        center_xy: Sequence[float] | None = None,
        dt_s: float = 0.45,
        camera: str | None = None,
        min_score: float = 0.2,
    ) -> dict[str, Any]:
        """Measure circular angular velocity `omega_rad_s` of a target on a rotating turntable/carousel!"""
        if center_xy is not None:
            c_xy = [float(center_xy[0]), float(center_xy[1])]
        else:
            cached_c = getattr(self, "_cached_turntable_center_xy", None)
            if cached_c is not None:
                c_xy = list(cached_c)
            else:
                c_xy = [0.0, 0.0]
                try:
                    t_loc = self.locate("turntable", camera=camera, min_score=0.25, fresh=False)
                    if t_loc.found and t_loc.xyz:
                        c_xy = [float(t_loc.xyz[0]), float(t_loc.xyz[1])]
                        self._cached_turntable_center_xy = list(c_xy)
                except Exception:
                    pass
        r0 = self.locate(prompt, camera=camera, min_score=min_score, fresh=True)
        t0 = time.monotonic()
        s0 = self.sim_time(fresh=True)
        if not r0.found or not r0.xyz:
            return {"found": False, "prompt": prompt, "error": r0.error or "not found"}
        if self.timing_mode == "offline":
            self.wait(float(dt_s))
        else:
            time.sleep(max(0.15, float(dt_s)))
        r1 = self.locate(prompt, camera=camera, min_score=min_score, fresh=True)
        t1 = time.monotonic()
        s1 = self.sim_time(fresh=True)
        if not r1.found or not r1.xyz:
            return {"found": False, "prompt": prompt, "error": r1.error or "lost on sample 2"}
        dt_sim = max(0.05, (s1 - s0) if (s1 - s0) > 0.04 else (t1 - t0))
        dx0, dy0 = float(r0.xyz[0]) - c_xy[0], float(r0.xyz[1]) - c_xy[1]
        dx1, dy1 = float(r1.xyz[0]) - c_xy[0], float(r1.xyz[1]) - c_xy[1]
        rad0, rad1 = math.hypot(dx0, dy0), math.hypot(dx1, dy1)
        ang0, ang1 = math.atan2(dy0, dx0), math.atan2(dy1, dx1)
        dang = math.atan2(math.sin(ang1 - ang0), math.cos(ang1 - ang0))
        omega = dang / dt_sim
        return {
            "found": True,
            "prompt": prompt,
            "center_xy": [round(c_xy[0], 4), round(c_xy[1], 4)],
            "xyz": [round(float(v), 4) for v in r1.xyz],
            "top_z": round(float(r1.top_z), 4) if r1.top_z is not None else round(float(r1.xyz[2]), 4),
            "radius_m": round(0.5 * (rad0 + rad1), 4),
            "angle_rad": round(ang1, 4),
            "omega_rad_s": round(omega, 4),
            "dt_s": round(dt_sim, 3),
            "measured_at": t1,
        }

    def predict_circular(self, track: dict[str, Any], lead_s: float = 1.0) -> list[float]:
        """Predict future 3D arc coordinate from `track_turntable()` output (sim-time aligned)."""
        if not isinstance(track, dict) or not track.get("found") or not track.get("xyz"):
            raise ValueError(f"predict_circular requires valid track_turntable dict; got {track!r}")
        cx, cy = float(track["center_xy"][0]), float(track["center_xy"][1])
        x1, y1, z1 = [float(v) for v in track["xyz"][:3]]
        omega = float(track.get("omega_rad_s", 0.0))
        if self.timing_mode == "offline":
            elapsed = 0.0
        else:
            _pm, _ts = _norm_timing_mode(self.timing_mode)
            t_scale = float(_ts or 1.0)
            elapsed = max(0.0, (time.monotonic() - float(track.get("measured_at", time.monotonic()))) * t_scale)
        dtheta = omega * (elapsed + float(lead_s))
        rx, ry = x1 - cx, y1 - cy
        ct, st = math.cos(dtheta), math.sin(dtheta)
        nx = cx + ct * rx - st * ry
        ny = cy + st * rx + ct * ry
        return [round(nx, 4), round(ny, 4), round(z1, 4)]

    def predict_intercept(self, track: dict[str, Any], lead_s: float = 1.0) -> list[float]:
        """Predict future 3D intercept coordinate from `track_velocity()` output (sim-time aligned)."""
        if not isinstance(track, dict) or track.get("found") is False or not track.get("xyz"):
            raise ValueError(f"predict_intercept requires valid track with xyz; got {track!r}")
        xyz = track["xyz"]
        vel = track.get("vel") or [0.0, 0.0, 0.0]
        if self.timing_mode == "offline":
            elapsed = 0.0
        else:
            _pm, _ts = _norm_timing_mode(self.timing_mode)
            t_scale = float(_ts or 1.0)
            elapsed = max(0.0, (time.monotonic() - float(track.get("measured_at", time.monotonic()))) * t_scale)
        dt = elapsed + float(lead_s)
        return [round(float(xyz[i]) + float(vel[i]) * dt, 4) for i in range(3)]

    def move_intercept(
        self,
        prompt: str,
        *,
        z_offset: float = 0.0,
        quat: Sequence[float] | dict[str, Any] | None = None,
        gripper: float | None = None,
        arm_id: str | None = None,
        dt_s: float = 0.28,
        extra_lead_s: float = 0.30,
        camera: str | None = None,
        min_score: float = 0.2,
    ) -> dict[str, Any]:
        """0-LLM local predictive velocity-lead intercept: track_velocity -> predict_intercept -> move_pose in ONE call."""
        tr = self.track_velocity(prompt, dt_s=dt_s, camera=camera, min_score=min_score)
        if not tr.get("found") or not tr.get("xyz"):
            return {"ok": False, "stage": "track_velocity", "track": tr, "error": tr.get("error") or f"not found: {prompt}"}
        eff_arm = arm_id or (self.best_arm(tr["xyz"]) if self.is_bimanual else None)
        cur_pos = self.pose(arm_id=eff_arm, fresh=False).get("pos") or [0.0, 0.0, 1.0]
        dist_p = math.sqrt(sum((float(tr["xyz"][i]) - float(cur_pos[i])) ** 2 for i in range(3)))
        lead_s = max(0.45, min(2.6, 0.45 + dist_p / 0.35 + float(extra_lead_s)))
        p_lead = self.predict_intercept(tr, lead_s=lead_s)
        tgt = [float(p_lead[0]), float(p_lead[1]), float(p_lead[2]) + float(z_offset)]
        res = self.move_pose(tgt, quat, arm_id=eff_arm, gripper=gripper)
        return {
            "ok": bool(res.get("ok", True)) and str(res.get("plan_status", "Success")) == "Success",
            "arm_id": eff_arm,
            "lead_s": round(float(lead_s), 3),
            "target_xyz": [round(v, 4) for v in tgt],
            "track": tr,
            "move": res,
        }

    def watch_until(
        self,
        predicate: Callable[..., bool] | str,
        *,
        timeout_s: float = 8.0,
        poll_s: float = 0.25,
        camera: str | None = None,
        min_score: float = 0.25,
    ) -> dict[str, Any]:
        """Local-Python 20Hz-capable event monitor (supports callable `lambda obs:` / `lambda:` OR str object prompt!)."""
        self._watch_until_calls += 1
        if isinstance(predicate, str):
            prompt_str = str(predicate)
            t0 = time.monotonic()
            ticks = 0
            while (time.monotonic() - t0) < float(timeout_s):
                self._check_cancel()
                if self.done:
                    return {"triggered": False, "episode_ended": True, "ticks": ticks}
                ticks += 1
                loc = self.locate(prompt_str, camera=camera, min_score=min_score, fresh=True)
                if loc.found and loc.xyz is not None:
                    return {
                        "triggered": True,
                        "xyz": list(loc.xyz),
                        "top_z": loc.top_z,
                        "score": loc.score,
                        "elapsed_s": round(time.monotonic() - t0, 3),
                        "ticks": ticks,
                    }
                if self.timing_mode == "offline":
                    self.wait(float(poll_s))
                else:
                    time.sleep(max(0.05, float(poll_s)))
            return {"triggered": False, "timeout": True, "elapsed_s": round(time.monotonic() - t0, 3), "ticks": ticks}

        takes_obs = True
        try:
            sig = inspect.signature(predicate)
            pos_params = [
                p for p in sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
            if not has_varargs and len(pos_params) == 0:
                takes_obs = False
        except Exception:
            takes_obs = True
        t0 = time.monotonic()
        ticks = 0
        while (time.monotonic() - t0) < float(timeout_s):
            self._check_cancel()
            if self.done:
                return {"triggered": False, "episode_ended": True, "ticks": ticks}
            ticks += 1
            if takes_obs:
                obs = self.observe()
                fired = bool(predicate(obs))
            else:
                fired = bool(predicate())
            if fired:
                return {"triggered": True, "elapsed_s": round(time.monotonic() - t0, 3), "ticks": ticks}
            if self.timing_mode == "offline":
                self.wait(float(poll_s))
            else:
                time.sleep(max(0.05, float(poll_s)))
        return {"triggered": False, "timeout": True, "elapsed_s": round(time.monotonic() - t0, 3), "ticks": ticks}

    def wait(self, seconds: float) -> dict[str, Any]:
        self._check_cancel()
        if self.done:
            return {"waited_s": 0.0, "episode_ended": True}
        self._action_calls += 1
        try:
            res = self._env.wait(float(seconds))
        except Exception as exc:
            low = str(exc).lower()
            if "episode is closed" in low or "episode ended" in low or "episode has ended" in low or "closed" in low:
                self._ended = True
                return {"waited_s": 0.0, "episode_ended": True}
            raise
        if isinstance(res, dict):
            self._update_status_from_payload(res)
            return res
        return {"waited_s": float(seconds)}

    def _finalize_move_res(
        self,
        res: Any,
        kw: dict[str, Any],
        cur_p: dict[str, Any],
        arm_id: str | None = None,
    ) -> dict[str, Any]:
        """Iter 4: guarantee `plan_status`, `success`, `final_eef_pos`, and (on Sharpa) `tactile` exist on ALL move_pose return paths."""
        out = dict(res) if isinstance(res, dict) else {"value": res}
        out.setdefault("plan_status", "Success" if out.get("success", True) else "failed")
        out.setdefault("success", (out.get("plan_status") == "Success") and not bool(out.get("error")))
        if "final_eef_pos" not in out or not (isinstance(out.get("final_eef_pos"), (list, tuple)) and len(out["final_eef_pos"]) >= 3):
            ep = (
                out.get("eef_position")
                or out.get("hand_position")
                or out.get("pos")
                or (cur_p.get("pos") if isinstance(cur_p, dict) else None)
                or kw.get("xyz")
                or [0.0, 0.0, 0.0]
            )
            if isinstance(ep, (list, tuple)) and len(ep) >= 3:
                out["final_eef_pos"] = [float(v) for v in ep[:3]]
            else:
                out["final_eef_pos"] = [0.0, 0.0, 0.0]
        if self.is_dexterous and not isinstance(out.get("tactile"), dict):
            out["tactile"] = {"active_fingers": [], "total_force_n": 0.0, "peak_n": 0.0}
        return out

    def move_pose(
        self,
        xyz: Sequence[float],
        target_quaternion: Sequence[float] | None = None,
        *,
        gripper: float | None = None,
        substeps: int | None = None,
        tol: float = 0.015,
        ori_tol: float = 0.1,
        stop_on_contact_n: float | None = None,
        arm_id: str | None = None,
        auto_escape: bool = True,
    ) -> dict[str, Any]:
        if self.done:
            cur_end: dict[str, Any] = {}
            try:
                cur_end = self.pose(arm_id=arm_id, fresh=False)
            except Exception:
                cur_end = {}
            return self._finalize_move_res(
                {"success": True, "reached": True, "completed": True, "plan_status": "episode_ended", "episode_ended": True},
                {"xyz": [float(v) for v in xyz[:3]]},
                cur_end,
                arm_id=arm_id,
            )
        cur_p: dict[str, Any] = {}
        if substeps is None or target_quaternion is None:
            try:
                cur_p = self.pose(arm_id=arm_id)
            except Exception:
                cur_p = {}
        if substeps is None:
            if self.timing_mode == "offline":
                eff_sub = 25
            else:
                # Iter 4r:
                # - Panda (`not is_bimanual`): 100% LOCKED to proven 4p (25/10/5 @ >0.16/>0.06m -> 5/11 = 45.5% PASS!)
                # - Dual-arm (`is_bimanual`): 4q 2.5x long-transit speedup (25/10/5 @ >0.30/>=0.075m -> B-WORD-ASSEMBLY 100.0 PASS!)
                pos = cur_p.get("pos") if isinstance(cur_p, dict) else None
                if isinstance(pos, list) and len(pos) == 3:
                    d_m = math.sqrt(sum((float(xyz[i]) - float(pos[i])) ** 2 for i in range(3)))
                    if self._fast_freespace_substeps and self.timing_mode != "offline":
                        cur_fg_s = cur_p.get("finger_gap") if isinstance(cur_p, dict) else None
                        is_arx5_e = "arx5" in self.embodiment
                        open_fg_thr = 0.032 if (self._v7_embodiment_contracts and is_arx5_e) else 0.045
                        arm_k_sub = str(arm_id or ("right" if self.is_bimanual else "primary"))
                        dex_empty = self.is_dexterous and self._v7_embodiment_contracts and (not self._dex_holding.get(arm_k_sub, False))
                        is_empty_free = (
                            dex_empty
                            or (
                                (not self.is_dexterous)
                                and (
                                    (gripper is not None and float(gripper) <= 0.0)
                                    or (gripper is None and (cur_fg_s is None or float(cur_fg_s) >= open_fg_thr or float(cur_fg_s) <= 0.0025))
                                )
                            )
                        )
                        if is_empty_free:
                            # Iter 4: fast empty free-space transits across ALL 4 embodiments (never snap to 25!)
                            eff_sub = 10 if d_m > 0.30 else 5
                        elif self.is_dexterous:
                            eff_sub = 25 if d_m > 0.65 else (10 if d_m > 0.22 else 5)
                        elif self.is_bimanual:
                            eff_sub = 25 if d_m > 0.65 else (10 if d_m > 0.22 else 5)
                        else:
                            eff_sub = 25 if d_m > 0.65 else (10 if d_m > 0.22 else 5)
                    elif self.is_bimanual:
                        eff_sub = 25 if d_m > 0.30 else (10 if d_m >= 0.075 else 5)
                    else:
                        eff_sub = 25 if d_m > 0.16 else (10 if d_m > 0.06 else 5)
                else:
                    eff_sub = 10 if (self.is_bimanual or self._fast_freespace_substeps) else 25
        else:
            eff_sub = int(substeps)
        quat = _extract_quat_wxyz(target_quaternion)
        if quat is None:
            # RUABench `move_pose` requires `target_quaternion`; preserve current arm orientation automatically!
            cur_q = cur_p.get("quat") if isinstance(cur_p, dict) else None
            if isinstance(cur_q, list) and len(cur_q) == 4 and sum(v * v for v in cur_q) > 0.1:
                quat = cur_q
        xyz_cmd = [float(v) for v in xyz[:3]]
        # V7 ARX5 Embodiment Contract: prevent guaranteed wrist-pitch IK failures (>1.14m top-down) BEFORE burning CuRobo retries!
        if self._v7_embodiment_contracts and ("arx5" in self.embodiment) and (not self.is_dexterous) and quat is not None:
            dot_td = abs(sum(float(quat[i]) * float(self.ARX5_TOP_DOWN_QUAT[i]) for i in range(4)))
            if dot_td >= 0.88 and xyz_cmd[2] > 1.14:
                xyz_cmd[2] = 1.14
        kw: dict[str, Any] = {"xyz": xyz_cmd, "substeps": _snap_substeps(eff_sub), "tol": float(tol), "ori_tol": float(ori_tol)}
        if quat is not None:
            kw["target_quaternion"] = [float(v) for v in quat]
        if gripper is not None:
            kw["gripper"] = float(gripper)
            if not self.is_dexterous:
                ak_g = "left" if "left" in str(arm_id or "").lower() else ("right" if "right" in str(arm_id or "").lower() else "primary")
                self.__dict__.setdefault("_arm_close_cmd", {})[ak_g] = bool(float(gripper) > 0.0)
        if stop_on_contact_n is not None and (self.is_bimanual or self.is_dexterous):
            kw["stop_on_contact_n"] = float(stop_on_contact_n)
        if arm_id is not None and (self.is_bimanual or self.is_dexterous):
            kw["arm_id"] = str(arm_id)
        if self._just_released_ts > 0.0 and (time.monotonic() - self._just_released_ts) <= 4.0:
            p0 = cur_p.get("pos") if isinstance(cur_p, dict) else None
            if not (isinstance(p0, list) and len(p0) == 3):
                try:
                    p0 = self.pose(arm_id=arm_id, fresh=False).get("pos")
                except Exception:
                    p0 = None
            if isinstance(p0, list) and len(p0) == 3:
                dz = float(xyz[2]) - float(p0[2])
                dist = math.sqrt(sum((float(xyz[i]) - float(p0[i])) ** 2 for i in range(3)))
                if dz >= 0.04 or dist >= 0.14:
                    self._just_released_ts = 0.0
                    self._emit_pre_end_lookahead("retracting clear after release")
        elif (
            self._enable_pre_approach_lookahead
            and not self._pre_end_fired_in_cell
            and self.timing_mode != "offline"
        ):
            p0 = cur_p.get("pos") if isinstance(cur_p, dict) else None
            if not (isinstance(p0, list) and len(p0) == 3):
                try:
                    cur_p = self.pose(arm_id=arm_id, fresh=False)
                    p0 = cur_p.get("pos") if isinstance(cur_p, dict) else None
                except Exception:
                    p0 = None
            if isinstance(p0, list) and len(p0) == 3:
                dist = math.sqrt(sum((float(xyz[i]) - float(p0[i])) ** 2 for i in range(3)))
                cur_fg = cur_p.get("finger_gap") if isinstance(cur_p, dict) else None
                open_or_empty = (
                    self.is_dexterous
                    or (gripper is not None and float(gripper) <= 0.0)
                    or (gripper is None and (cur_fg is None or float(cur_fg) >= 0.045 or float(cur_fg) <= 0.0025))
                )
                if dist >= 0.10 and open_or_empty:
                    self._emit_pre_end_lookahead(
                        f"in-flight safe pre-approach (d={dist:.2f}m)",
                        kind="pre_approach",
                        target_xyz=xyz,
                    )
        arm_key_mv = str(arm_id or ("right" if self.is_bimanual else "primary"))
        _was_hold_mv = False
        if not self.is_dexterous:
            _fg_mv = cur_p.get("finger_gap") if isinstance(cur_p, dict) else None
            if _fg_mv is not None:
                try:
                    _was_hold_mv = 0.0030 <= float(_fg_mv) <= 0.068
                except (TypeError, ValueError):
                    _was_hold_mv = False
        with self._active_moves_lock:
            self._active_move_seq += 1
            _mv_id = self._active_move_seq
            self._active_moves[arm_key_mv] = {
                "move_id": _mv_id,
                "target_xyz": [float(v) for v in xyz[:3]],
                "was_holding": _was_hold_mv,
                "started_at": time.monotonic(),
            }
        try:
            res = self._exec_tool("move_pose", kw, stateful=True)
        finally:
            with self._active_moves_lock:
                cur_am = self._active_moves.get(arm_key_mv)
                if cur_am is not None and cur_am.get("move_id") == _mv_id:
                    self._active_moves.pop(arm_key_mv, None)
        res = self._finalize_move_res(res, kw, cur_p, arm_id=arm_id)
        # Instant same-target retry on transient cuRobo 'robot moved away from planned start'
        if self._is_moved_from_planned_start(res) and not self.done:
            self._moved_start_retries += 1
            if self.timing_mode != "offline":
                time.sleep(0.06)
            res_ms = self._finalize_move_res(self._exec_tool("move_pose", kw, stateful=True), kw, cur_p, arm_id=arm_id)
            if not self._move_plan_failed(res_ms):
                self._cell_flags.pop("phys_fail", None)
                res_ms["moved_start_retried"] = True
                return res_ms
            res = res_ms
        # Local zero-cloud-latency cuRobo plan_failed auto-escape (Iter 3d: STRICTLY <= 1 fast retry in online mode,
        # and ALWAYS changes (xyz, quat) because RUABench `env.plan_path` ignores tol/ori_tol!)
        if auto_escape and self._move_plan_failed(res) and not self.done:
            cand, hint = self._build_ik_escape_target(
                kw["xyz"],
                kw.get("target_quaternion"),
                arm_id=arm_id,
            )
            if cand is None:
                if hint and isinstance(res, dict):
                    res["hint"] = hint
                return res
            self._ik_escape_attempts += 1
            new_xyz, new_quat, tag_c = cand
            kw_try = dict(kw)
            kw_try["xyz"] = new_xyz
            if new_quat is not None:
                kw_try["target_quaternion"] = new_quat
            kw_try["ori_tol"] = max(float(ori_tol), 0.35 if ("arx5" in self.embodiment) else 0.25)
            kw_try["tol"] = max(float(tol), 0.025)
            kw_try["substeps"] = 5 if tag_c == "table_clear_z+28mm" else 10
            res2 = self._finalize_move_res(self._exec_tool("move_pose", kw_try, stateful=True), kw_try, cur_p, arm_id=arm_id)
            if not self._move_plan_failed(res2):
                self._ik_escape_successes += 1
                self._cell_flags.pop("phys_fail", None)
                res2["ik_escaped"] = tag_c
                return res2
            # Iter 4r (from 4q): Zero-sim-cost (~40ms) ARX5 pitch-relaxation IK escape in BOTH 1x and offline!
            if "arx5" in self.embodiment and quat is not None and not self.done:
                kw_try2 = dict(kw_try)
                kw_try2["target_quaternion"] = self.tilt_quat(quat, [0.0, 1.0, 0.0], -18.0)
                res3 = self._finalize_move_res(self._exec_tool("move_pose", kw_try2, stateful=True), kw_try2, cur_p, arm_id=arm_id)
                if not self._move_plan_failed(res3):
                    self._ik_escape_successes += 1
                    self._cell_flags.pop("phys_fail", None)
                    res3["ik_escaped"] = "arx5_pitch-18"
                    return res3
            if self._move_plan_failed(res2):
                res2.setdefault(
                    "hint",
                    f"IK failed even after escape ({tag_c}) for target={[round(float(v), 3) for v in kw['xyz']]}. "
                    "Pull closer to robot base/shoulder, relax tilt toward top-down/horizontal, or adjust Z.",
                )
            return res2
        return res

    def _pull_xy_toward_anchor(
        self,
        xyz: Sequence[float],
        *,
        step_m: float = 0.03,
        arm_id: str | None = None,
    ) -> list[float]:
        """Pull an unreachable target XY gently toward a guaranteed-reachable anchor (current EEF or base)."""
        x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
        anchor: list[float] | None = None
        try:
            cp = self.pose(arm_id=arm_id, fresh=False).get("pos")
            if isinstance(cp, (list, tuple)) and len(cp) >= 2:
                anchor = [float(cp[0]), float(cp[1])]
        except Exception:
            anchor = None
        if anchor is None:
            try:
                bp = self.base_pose().get("position_m")
                if isinstance(bp, (list, tuple)) and len(bp) >= 2:
                    anchor = [float(bp[0]), float(bp[1])]
            except Exception:
                anchor = None
        if anchor is None:
            return [x, y, z]
        dx = anchor[0] - x
        dy = anchor[1] - y
        d_xy = math.hypot(dx, dy)
        if d_xy <= 0.05:
            return [x, y, z]
        move_d = min(float(step_m), d_xy * 0.35)
        return [round(x + dx / d_xy * move_d, 4), round(y + dy / d_xy * move_d, 4), z]

    def _check_xy_reach(
        self,
        xyz: Sequence[float],
        *,
        arm_id: str | None = None,
    ) -> tuple[bool, float, str]:
        """Fast pre-pick XY reachability guard using live `base_pose()` (prevents picking up bowls for unreachable trays!)."""
        x, y = float(xyz[0]), float(xyz[1])
        base_p = None
        try:
            bp = self.base_pose()
            cand_bp = bp.get("position_m") if isinstance(bp, dict) else None
            if isinstance(cand_bp, (list, tuple)) and len(cand_bp) >= 2:
                base_p = [float(cand_bp[0]), float(cand_bp[1])]
        except Exception:
            base_p = None

        if self.is_bimanual:
            aid = str(arm_id or self.best_arm(xyz)).strip().lower()
            if (aid == "left" and y < -0.10) or (aid == "right" and y > 0.10):
                return False, abs(y), f"cross_midline({aid}, y={y:.3f})"
            if base_p is not None:
                sy = base_p[1] + (0.25 if aid == "left" else -0.25)
                rad = math.hypot(x - base_p[0], y - sy)
                if rad > 0.78:
                    return False, rad, f"arx5_reach({aid}, r={rad:.3f}m > 0.78m)"
                return True, rad, "ok"
            return (abs(y) <= 0.72), abs(y), ("ok" if abs(y) <= 0.72 else f"arx5_y({y:.3f})")

        max_rad = 0.82 if self.is_dexterous else 0.80
        max_dy = 0.54 if self.is_dexterous else 0.52
        if base_p is not None:
            dx = x - base_p[0]
            dy = y - base_p[1]
            rad = math.hypot(dx, dy)
            if rad > max_rad or abs(dy) > max_dy:
                return False, max(rad, abs(dy)), f"single_arm_reach(r={rad:.3f}m, |dy|={abs(dy):.3f}m)"
            return True, rad, "ok"
        if abs(y) > max_dy:
            return False, abs(y), f"lateral_y(|y|={abs(y):.3f}m > {max_dy:.2f}m)"
        return True, abs(y), "ok"

    def _build_ik_escape_target(
        self,
        xyz: Sequence[float],
        quat: Sequence[float] | None,
        *,
        arm_id: str | None = None,
    ) -> tuple[tuple[list[float], list[float] | None, str] | None, str | None]:
        """Compute 1 kinematically distinct escape (xyz, quat, tag) because `env.plan_path` ignores tol/ori_tol!"""
        x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
        is_arx5 = "arx5" in self.embodiment
        q = [float(v) for v in quat[:4]] if (quat is not None and len(quat) >= 4) else None

        # 0. Fast-abort cross-midline on dual-arm platforms (physically impossible; never burn a doomed retry!)
        if self.is_bimanual and arm_id is not None:
            aid = str(arm_id).strip().lower()
            if (aid == "left" and y < -0.10) or (aid == "right" and y > 0.10):
                want = self.best_arm([x, y, z])
                return None, f"Cross-midline IK fail: arm_id='{aid}' cannot reach y={y:.3f}; use arm_id='{want}' (robo.best_arm)!"

        if is_arx5 and not self.is_dexterous:
            # 1. Wrong Panda upside-down quat (e.g. [0,1,0,0], w≈0) -> rescue to true ARX5 top-down!
            #    NEVER overwrite intentional horizontal forward [1,0,0,0] (w≈1)!
            if q is not None and abs(q[0]) < 0.25:
                z_safe = min(z, 1.14) if z > 1.16 else z
                return ([x, y, z_safe], list(self.ARX5_TOP_DOWN_QUAT), "arx5_top_down"), None
            # 2. High/outer ARX5 steep top-down (z >= 1.13m hits ARX5 wrist-pitch joint limit!)
            #    Relax pitch back toward horizontal (-25° / -42° around Y) & keep hover z within envelope!
            dot_td = abs(sum(q[i] * self.ARX5_TOP_DOWN_QUAT[i] for i in range(4))) if q is not None else 0.0
            if z >= 1.13 and dot_td >= 0.88 and q is not None:
                if z >= 1.24:
                    q_rel = self.tilt_quat(q, [0.0, 1.0, 0.0], -42.0)
                    return ([x, y, z], q_rel, "arx5_pitch_relax_high"), None
                q_rel = self.tilt_quat(q, [0.0, 1.0, 0.0], -25.0)
                z_rel = min(z, 1.14) if z > 1.15 else z
                return ([x, y, z_rel], q_rel, "arx5_pitch_relax"), None
            # 3. Low table-clearance collision (z < 0.99m) -> lift +2.8cm
            if z < 0.99:
                return ([x, y, z + 0.028], q, "table_clear_z+28mm"), None
            # 4. Mid-height / tilted ARX5 pose (Iter 4h): pull XY 3cm toward reachable anchor AND relax pitch
            #    toward horizontal (never tilt an already-pitched pose steeper into 6-DoF wrist limit!).
            p_in = self._pull_xy_toward_anchor([x, y, z], step_m=0.03, arm_id=arm_id)
            if q is not None:
                dot_fwd = abs(q[0])
                d_pitch = 18.0 if dot_fwd >= 0.98 else -22.0
                q_rel = self.tilt_quat(q, [0.0, 1.0, 0.0], d_pitch)
                z_rel = z + (0.018 if z < 1.06 else -0.018)
                return ([p_in[0], p_in[1], z_rel], q_rel, "arx5_pose_nudge"), None
            return ([p_in[0], p_in[1], z + 0.02], None, "arx5_z+20mm"), None

        # Iter 5: Dual-ARX5 + Sharpa 6-DoF IK escape — NEVER push Z above 1.135m ceiling or spin yaw;
        # relax wrist pitch -20 deg toward horizontal [1,0,0,0] and keep Z within envelope!
        if is_arx5 and self.is_dexterous:
            if z < 0.99:
                return ([x, y, z + 0.025], q, "arx5_dex_table_clear_z+25mm"), None
            z_safe = min(z, 1.135) if z >= 1.11 else z
            p_in = self._pull_xy_toward_anchor([x, y, z_safe], step_m=0.025, arm_id=arm_id)
            if q is not None:
                q_rel = self.tilt_quat(q, [0.0, 1.0, 0.0], -20.0)
                return ([p_in[0], p_in[1], z_safe], q_rel, "arx5_dex_pitch_relax"), None
            return ([p_in[0], p_in[1], z_safe], None, "arx5_dex_pull_xy"), None

        # Non-ARX5 (Panda / FR3-Sharpa): also ensure actual (xyz, quat) change so `plan_path` sees a fresh problem!
        if z < 0.90:
            return ([x, y, z + 0.025], q, "table_clear_z+25mm"), None
        if not self.is_dexterous and z < 0.95 and q is not None:
            # Tabletop grasp height (0.90-0.95m, e.g. 2.5cm balls/bowls on 0.80m table):
            # NEVER lift +2.8cm (lifts right over the ball!) — nudge +8mm + yaw+20° instead!
            return ([x, y, z + 0.008], self.tilt_quat(q, [0.0, 0.0, 1.0], 20.0), "table_clear_z+8mm_yaw+20"), None
        if not self.is_dexterous and q is not None:
            p_in = self._pull_xy_toward_anchor([x, y, z], step_m=0.035, arm_id=arm_id)
            return ([p_in[0], p_in[1], z], self.tilt_quat(q, [0.0, 0.0, 1.0], 25.0), "pull_xy_yaw+25"), None
        # Sharpa dexterous hand (FR3 / Dual-ARX5, Iter 4h): pull XY 3cm toward reachable anchor + yaw+25° around Z!
        if self.is_dexterous and q is not None:
            p_in = self._pull_xy_toward_anchor([x, y, z], step_m=0.03, arm_id=arm_id)
            return ([p_in[0], p_in[1], z + 0.020], self.tilt_quat(q, [0.0, 0.0, 1.0], 25.0), "dex_pull_yaw+25"), None
        return ([x, y, z + 0.025], q, "z_nudge+25mm"), None

    def move_delta(
        self,
        dxyz: Sequence[float],
        *,
        delta_yaw: float | None = None,
        delta_pitch: float | None = None,
        gripper: float | None = None,
        substeps: int | None = None,
        tol: float = 0.015,
        ori_tol: float = 0.1,
        stop_on_contact_n: float | None = None,
        arm_id: str | None = None,
    ) -> dict[str, Any]:
        if self.done:
            return {"success": True, "reached": True, "completed": True, "plan_status": "episode_ended", "episode_ended": True}
        eff_sub = (5 if self.timing_mode != "offline" else 10) if substeps is None else substeps
        kw: dict[str, Any] = {"dxyz": [float(v) for v in dxyz], "substeps": _snap_substeps(eff_sub), "tol": float(tol), "ori_tol": float(ori_tol)}
        if delta_yaw is not None:
            kw["delta_yaw"] = float(delta_yaw)
        if delta_pitch is not None:
            kw["delta_pitch"] = float(delta_pitch)
        if gripper is not None:
            kw["gripper"] = float(gripper)
            if not self.is_dexterous:
                ak_g = "left" if "left" in str(arm_id or "").lower() else ("right" if "right" in str(arm_id or "").lower() else "primary")
                self.__dict__.setdefault("_arm_close_cmd", {})[ak_g] = bool(float(gripper) > 0.0)
        if stop_on_contact_n is not None and (self.is_bimanual or self.is_dexterous):
            kw["stop_on_contact_n"] = float(stop_on_contact_n)
        if arm_id is not None and (self.is_bimanual or self.is_dexterous):
            kw["arm_id"] = str(arm_id)
        if self._just_released_ts > 0.0 and (time.monotonic() - self._just_released_ts) <= 4.0:
            if float(dxyz[2]) >= 0.04 or math.sqrt(sum(float(v) ** 2 for v in dxyz[:3])) >= 0.14:
                self._just_released_ts = 0.0
                self._emit_pre_end_lookahead("delta-retracting clear after release")
        res = self._exec_tool("move_delta", kw, stateful=True)
        if isinstance(res, dict):
            res.setdefault("plan_status", "Success" if res.get("success", True) else "failed")
            res.setdefault("success", (res.get("plan_status") == "Success") and not bool(res.get("error")))
        return res

    def move_dual(
        self,
        left_xyz: Sequence[float] | None = None,
        left_quat: Sequence[float] | None = None,
        right_xyz: Sequence[float] | None = None,
        right_quat: Sequence[float] | None = None,
        *,
        left_gripper: float | None = None,
        left_arm_id: str | None = None,
        right_gripper: float | None = None,
        right_arm_id: str | None = None,
        substeps: int | None = None,
        tol: float = 0.015,
        ori_tol: float = 0.12,
        auto_escape: bool = True,
    ) -> dict[str, Any]:
        # Ergonomic positional support: handle BOTH `move_dual(l_xyz, l_quat, r_xyz, r_quat)`
        # AND `move_dual(l_xyz, r_xyz)` (when 2nd positional arg is a 3-vector and right_xyz is omitted)!
        if (
            left_xyz is not None
            and left_quat is not None
            and right_xyz is None
            and right_quat is None
            and not isinstance(left_quat, dict)
            and hasattr(left_quat, "__len__")
            and len(left_quat) == 3
        ):
            right_xyz = left_quat
            left_quat = None
        if self.done:
            return {"success": True, "reached": True, "completed": True, "plan_status": "episode_ended", "episode_ended": True}
        self._move_dual_calls += 1
        eff_sub = (10 if self.timing_mode != "offline" else 25) if substeps is None else substeps
        kw: dict[str, Any] = {"substeps": max(1, min(25, int(eff_sub))), "tol": float(tol), "ori_tol": float(ori_tol)}
        if left_xyz is not None:
            kw["left_xyz"] = [float(v) for v in left_xyz]
        if left_quat is not None:
            kw["left_quat"] = _extract_quat_wxyz(left_quat)
        if left_gripper is not None:
            kw["left_gripper"] = float(left_gripper)
            if not self.is_dexterous:
                self.__dict__.setdefault("_arm_close_cmd", {})["left"] = bool(float(left_gripper) > 0.0)
        if left_arm_id is not None:
            kw["left_arm_id"] = str(left_arm_id)
        if right_xyz is not None:
            kw["right_xyz"] = [float(v) for v in right_xyz]
        if right_quat is not None:
            kw["right_quat"] = _extract_quat_wxyz(right_quat)
        if right_gripper is not None:
            kw["right_gripper"] = float(right_gripper)
            if not self.is_dexterous:
                self.__dict__.setdefault("_arm_close_cmd", {})["right"] = bool(float(right_gripper) > 0.0)
        if right_arm_id is not None:
            kw["right_arm_id"] = str(right_arm_id)
        if self._just_released_ts > 0.0 and (time.monotonic() - self._just_released_ts) <= 4.0:
            self._just_released_ts = 0.0
            self._emit_pre_end_lookahead("bimanual retracting clear after release")
        elif (
            self._enable_pre_approach_lookahead
            and not self._pre_end_fired_in_cell
            and self.timing_mode != "offline"
            and (left_xyz is not None or right_xyz is not None)
        ):
            l_open = self.is_dexterous or left_gripper is None or float(left_gripper) <= 0.0
            r_open = self.is_dexterous or right_gripper is None or float(right_gripper) <= 0.0
            if l_open and r_open:
                self._emit_pre_end_lookahead(
                    "in-flight bimanual safe pre-approach",
                    kind="pre_approach",
                    target_xyz=(left_xyz if left_xyz is not None else right_xyz),
                )
        res = self._exec_tool("move_dual", kw, stateful=True)
        if isinstance(res, dict):
            res.setdefault("plan_status", "Success" if res.get("success", True) else "failed")
            res.setdefault("success", (res.get("plan_status") == "Success") and not bool(res.get("error")))
        if self._is_moved_from_planned_start(res) and not self.done:
            self._moved_start_retries += 1
            if self.timing_mode != "offline":
                time.sleep(0.06)
            res_ms = self._exec_tool("move_dual", kw, stateful=True)
            if isinstance(res_ms, dict):
                res_ms.setdefault("plan_status", "Success" if res_ms.get("success", True) else "failed")
                res_ms.setdefault("success", (res_ms.get("plan_status") == "Success") and not bool(res_ms.get("error")))
            if not self._move_plan_failed(res_ms):
                self._cell_flags.pop("phys_fail", None)
                if isinstance(res_ms, dict):
                    res_ms["moved_start_retried"] = True
                return res_ms
            res = res_ms
        if auto_escape and self._move_plan_failed(res) and not self.done:
            # Guard crossed arms (left_xyz.y < -0.05 and right_xyz.y > 0.05) -> fast abort with clear hint!
            l_p0 = kw.get("left_xyz")
            r_p0 = kw.get("right_xyz")
            if isinstance(l_p0, list) and isinstance(r_p0, list) and l_p0[1] < -0.05 and r_p0[1] > 0.05:
                if isinstance(res, dict):
                    res["hint"] = (
                        f"Arms crossed midline (left_xyz.y={l_p0[1]:.3f} < 0, right_xyz.y={r_p0[1]:.3f} > 0)! "
                        "Left arm owns +Y, Right arm owns -Y — swap left_xyz/right_xyz!"
                    )
                return res
            # Iter 3d: Target ONLY the failing arm (`failed_arm_id`) with a true kinematic (xyz, quat) escape!
            failed_arm = str(res.get("failed_arm_id") or "").strip().lower() if isinstance(res, dict) else ""
            arms_to_fix = [failed_arm] if failed_arm in ("left", "right") else [
                side for side in ("left", "right") if kw.get(f"{side}_xyz") is not None
            ]
            kw_relax = dict(kw)
            kw_relax["ori_tol"] = max(float(ori_tol), 0.35)
            kw_relax["tol"] = max(float(tol), 0.025)
            kw_relax["substeps"] = min(15, max(5, int(eff_sub)))
            changed = False
            tags: list[str] = []
            for side in arms_to_fix:
                p_cur = kw.get(f"{side}_xyz")
                if not (isinstance(p_cur, list) and len(p_cur) == 3):
                    continue
                q_cur = kw.get(f"{side}_quat")
                cand, hint = self._build_ik_escape_target(p_cur, q_cur, arm_id=side)
                if cand is None:
                    if hint and isinstance(res, dict):
                        res["hint"] = hint
                    return res
                new_xyz, new_quat, tag_c = cand
                kw_relax[f"{side}_xyz"] = new_xyz
                if new_quat is not None:
                    kw_relax[f"{side}_quat"] = new_quat
                tags.append(f"{side}:{tag_c}")
                changed = True
            if not changed:
                return res
            self._ik_escape_attempts += 1
            res2 = self._exec_tool("move_dual", kw_relax, stateful=True)
            if isinstance(res2, dict):
                res2.setdefault("plan_status", "Success" if res2.get("success", True) else "failed")
                res2.setdefault("success", (res2.get("plan_status") == "Success") and not bool(res2.get("error")))
            if not self._move_plan_failed(res2):
                self._ik_escape_successes += 1
                self._cell_flags.pop("phys_fail", None)
                if isinstance(res2, dict):
                    res2["ik_escaped"] = ",".join(tags)
            return res2
        return res

    @staticmethod
    def _extract_xyz_any(val: Any) -> list[float] | None:
        if val is None:
            return None
        if isinstance(val, LocateResult):
            return [float(v) for v in val.xyz[:3]] if val.xyz is not None else None
        if isinstance(val, dict):
            for k in ("world_xyz", "xyz", "pos", "center", "median_xyz", "center_xyz", "base_xyz"):
                v = val.get(k)
                if isinstance(v, (list, tuple, np.ndarray)) and len(v) >= 3:
                    return [float(v[0]), float(v[1]), float(v[2])]
            return None
        if isinstance(val, (list, tuple, np.ndarray)) and len(val) >= 3:
            return [float(val[0]), float(val[1]), float(val[2])]
        return None

    def best_arm(self, xyz: Any) -> str:
        """Select the natural workspace arm ('left' owns +Y side, 'right' owns -Y side) on dual-arm platforms."""
        if not self.is_bimanual:
            return "primary"
        pt = self._extract_xyz_any(xyz)
        if pt is None:
            return "right"
        y = float(pt[1])
        try:
            pl = self.pose("left", fresh=False).get("pos")
            pr = self.pose("right", fresh=False).get("pos")
            if isinstance(pl, list) and isinstance(pr, list) and len(pl) == 3 and len(pr) == 3:
                # Prefer side ownership (+Y = left if left sits at larger Y than right)
                if pl[1] >= pr[1]:
                    return "left" if y >= 0.0 else "right"
                return "right" if y >= 0.0 else "left"
        except Exception:
            pass
        return "left" if y >= 0.0 else "right"

    def dual_pick_and_place(
        self,
        left_pick: Sequence[float],
        left_place: Sequence[float],
        right_pick: Sequence[float],
        right_place: Sequence[float],
        *,
        left_quat: Sequence[float] | None = None,
        right_quat: Sequence[float] | None = None,
        approach_dz: float = 0.12,
        lift_dz: float = 0.14,
        grasp_dz: float = -0.01,
        release_dz: float = 0.04,
        substeps: int = 12,
    ) -> dict[str, Any]:
        """Synchronized lockstep bimanual pick->lift->transport->place->retract via `move_dual` (halves sim time!)."""
        self._bimanual_helper_calls += 1
        lq = _extract_quat_wxyz(left_quat) if left_quat is not None else self._default_top_down_quat()
        rq = _extract_quat_wxyz(right_quat) if right_quat is not None else self._default_top_down_quat()
        og = None if self.is_dexterous else self.OPEN
        cg = None if self.is_dexterous else self.CLOSE
        is_arx5_td = ("arx5" in self.embodiment) and not self.is_dexterous
        eff_app = min(float(approach_dz), 0.09) if is_arx5_td else float(approach_dz)
        eff_lft = min(float(lift_dz), 0.10) if is_arx5_td else float(lift_dz)
        eff_rel = min(float(release_dz), 0.025) if is_arx5_td else float(release_dz)
        def _clamp_arx5_z(pt: list[float], min_z: float) -> list[float]:
            if is_arx5_td:
                return [pt[0], pt[1], max(min_z, min(pt[2], 1.135))]
            return pt
        lp_grp = self._surface_to_tool_xyz(left_pick, dz_extra=grasp_dz, arm_id="left")
        rp_grp = self._surface_to_tool_xyz(right_pick, dz_extra=grasp_dz, arm_id="right")
        lp_app = _clamp_arx5_z(self._surface_to_tool_xyz(left_pick, dz_extra=eff_app, arm_id="left"), lp_grp[2] + 0.03)
        rp_app = _clamp_arx5_z(self._surface_to_tool_xyz(right_pick, dz_extra=eff_app, arm_id="right"), rp_grp[2] + 0.03)
        lp_lft = _clamp_arx5_z(self._surface_to_tool_xyz(left_pick, dz_extra=eff_lft, arm_id="left"), lp_grp[2] + 0.04)
        rp_lft = _clamp_arx5_z(self._surface_to_tool_xyz(right_pick, dz_extra=eff_lft, arm_id="right"), rp_grp[2] + 0.04)
        ld_plc = self._surface_to_tool_xyz(left_place, dz_extra=eff_rel, arm_id="left")
        rd_plc = self._surface_to_tool_xyz(right_place, dz_extra=eff_rel, arm_id="right")
        ld_ret = _clamp_arx5_z(self._surface_to_tool_xyz(left_place, dz_extra=eff_app, arm_id="left"), ld_plc[2] + 0.02)
        rd_ret = _clamp_arx5_z(self._surface_to_tool_xyz(right_place, dz_extra=eff_app, arm_id="right"), rd_plc[2] + 0.02)
        ld_trn = _clamp_arx5_z([ld_plc[0], ld_plc[1], max(lp_lft[2], ld_ret[2])], max(lp_grp[2], ld_plc[2]) + 0.025)
        rd_trn = _clamp_arx5_z([rd_plc[0], rd_plc[1], max(rp_lft[2], rd_ret[2])], max(rp_grp[2], rd_plc[2]) + 0.025)

        r1 = self.move_dual(left_xyz=lp_app, left_quat=lq, left_gripper=og, right_xyz=rp_app, right_quat=rq, right_gripper=og, substeps=substeps)
        if self.done or self._move_plan_failed(r1):
            return {"ok": self.done, "stage": "approach", "last": r1}
        r2 = self.move_dual(left_xyz=lp_grp, left_quat=lq, left_gripper=og, right_xyz=rp_grp, right_quat=rq, right_gripper=og, substeps=8)
        if self.done or self._move_plan_failed(r2):
            return {"ok": self.done, "stage": "descend", "last": r2}
        if self.is_dexterous:
            self.grasp_hand("power", max_contact_force_n=6.0, steps=10, arm_id="left")
            self.grasp_hand("power", max_contact_force_n=6.0, steps=10, arm_id="right")
        else:
            self.set_gripper(self.CLOSE, steps=8, arm_id="left")
            self.set_gripper(self.CLOSE, steps=8, arm_id="right")
        r3 = self.move_dual(left_xyz=lp_lft, left_quat=lq, left_gripper=cg, right_xyz=rp_lft, right_quat=rq, right_gripper=cg, substeps=8)
        if self.done or self._move_plan_failed(r3):
            return {"ok": self.done, "stage": "lift", "last": r3}
        r4 = self.move_dual(left_xyz=ld_trn, left_quat=lq, left_gripper=cg, right_xyz=rd_trn, right_quat=rq, right_gripper=cg, substeps=substeps)
        if self.done or self._move_plan_failed(r4):
            return {"ok": self.done, "stage": "transit", "last": r4}
        r5 = self.move_dual(left_xyz=ld_plc, left_quat=lq, left_gripper=cg, right_xyz=rd_plc, right_quat=rq, right_gripper=cg, substeps=8)
        if self.done:
            return {"ok": True, "stage": "place", "last": r5}
        if self.is_dexterous:
            self.grasp_hand("open", steps=8, arm_id="left")
            self.grasp_hand("open", steps=8, arm_id="right")
        else:
            self.set_gripper(self.OPEN, steps=6, arm_id="left")
            self.set_gripper(self.OPEN, steps=6, arm_id="right")
        self._just_released_ts = 0.0
        self._emit_pre_end_lookahead("dual_pick_and_place retracting after release")
        r6 = self.move_dual(left_xyz=ld_ret, left_quat=lq, left_gripper=og, right_xyz=rd_ret, right_quat=rq, right_gripper=og, substeps=8)
        return {"ok": bool(r5.get("success", True)) and not self._move_plan_failed(r5), "sim_time_s": self.sim_time(), "done": self.done, "last": r6}

    def stabilize_and_act(
        self,
        hold_arm: str,
        hold_xyz: Sequence[float],
        act_arm: str,
        act_waypoints: Sequence[Sequence[float]],
        *,
        hold_quat: Sequence[float] | None = None,
        act_quat: Sequence[float] | None = None,
        hold_close: bool = False,
        act_close_idx: int | None = None,
        approach_dz: float = 0.10,
        retract_dz: float = 0.12,
        substeps: int = 10,
    ) -> dict[str, Any]:
        """Synchronized stabilize-with-one-arm + act-with-other-arm primitive via `move_dual` (e.g. pull book / open lid!)."""
        self._bimanual_helper_calls += 1
        ha = str(hold_arm).strip().lower()
        aa = str(act_arm).strip().lower()
        if not act_waypoints:
            return {"ok": False, "error": "act_waypoints must be non-empty"}
        hq = _extract_quat_wxyz(hold_quat) if hold_quat is not None else self._default_top_down_quat()
        aq = _extract_quat_wxyz(act_quat) if act_quat is not None else self._default_top_down_quat()
        h_app = self._surface_to_tool_xyz(hold_xyz, dz_extra=approach_dz, arm_id=ha)
        h_pin = self._surface_to_tool_xyz(hold_xyz, dz_extra=0.0, arm_id=ha)
        a_pts = [self._surface_to_tool_xyz(wp, dz_extra=0.0, arm_id=aa) for wp in act_waypoints]
        a_app = [a_pts[0][0], a_pts[0][1], a_pts[0][2] + float(approach_dz)]

        def _dual_kw(h_p: list[float], a_p: list[float], h_g: float | None = None, a_g: float | None = None) -> dict[str, Any]:
            if ha == "left":
                return dict(left_xyz=h_p, left_quat=hq, left_gripper=h_g, right_xyz=a_p, right_quat=aq, right_gripper=a_g)
            return dict(left_xyz=a_p, left_quat=aq, left_gripper=a_g, right_xyz=h_p, right_quat=hq, right_gripper=h_g)

        og = None if self.is_dexterous else self.OPEN
        hg_pin = (None if self.is_dexterous else (self.CLOSE if hold_close else self.OPEN))
        # 1. Both arms move to approach poses simultaneously
        r0 = self.move_dual(**_dual_kw(h_app, a_app, og, og), substeps=substeps)
        if self.done or self._move_plan_failed(r0):
            return {"ok": self.done, "stage": "approach", "last": r0}
        # 2. Hold arm descends to stabilize while act arm descends to waypoint 0
        r1 = self.move_dual(**_dual_kw(h_pin, a_pts[0], hg_pin, og), substeps=8)
        if self.done or self._move_plan_failed(r1):
            return {"ok": self.done, "stage": "engage", "last": r1}
        if hold_close and not self.is_dexterous:
            self.set_gripper(self.CLOSE, steps=6, arm_id=ha)
        cur_ag = og
        if act_close_idx == 0 and not self.is_dexterous:
            self.set_gripper(self.CLOSE, steps=8, arm_id=aa)
            cur_ag = self.CLOSE
        # 3. Act arm traverses remaining waypoints while hold arm actively holds pose
        last_r = r1
        for idx, pt in enumerate(a_pts[1:], start=1):
            if self.done:
                break
            last_r = self.move_dual(**_dual_kw(h_pin, pt, hg_pin, cur_ag), substeps=8)
            if self._move_plan_failed(last_r):
                return {"ok": False, "stage": f"act_{idx}", "last": last_r}
            if act_close_idx == idx and not self.is_dexterous:
                self.set_gripper(self.CLOSE, steps=8, arm_id=aa)
                cur_ag = self.CLOSE
        # 4. Release hold arm and retract both clear simultaneously
        if hold_close and not self.is_dexterous and not self.done:
            self.set_gripper(self.OPEN, steps=6, arm_id=ha)
        h_ret = [h_pin[0], h_pin[1], h_pin[2] + float(retract_dz)]
        a_ret = [a_pts[-1][0], a_pts[-1][1], a_pts[-1][2] + float(retract_dz)]
        self._just_released_ts = 0.0
        self._emit_pre_end_lookahead("stabilize_and_act retracting clear")
        r_end = self.move_dual(**_dual_kw(h_ret, a_ret, og, cur_ag), substeps=8)
        return {"ok": not self._move_plan_failed(last_r), "sim_time_s": self.sim_time(), "done": self.done, "last": r_end}

    def move_dual_tracking(
        self,
        hold_arm: str,
        act_arm: str,
        vel_xyz: Sequence[float],
        act_delta_xyz: Sequence[float],
        *,
        steps_n: int = 4,
        step_dt_s: float = 0.35,
        hold_gripper: float | None = None,
        act_gripper: float | None = None,
        substeps: int = 5,
    ) -> dict[str, Any]:
        """Compliant moving-frame bimanual tracking (Paper E.1): hold_arm rides along `vel_xyz` while act_arm moves
        `act_delta_xyz` in the moving object's frame via lockstep `move_dual` chunks — prevents static-hold shear tears!"""
        self._compliant_track_calls += 1
        ha = str(hold_arm).strip().lower()
        aa = str(act_arm).strip().lower()
        n = max(1, min(12, int(steps_n)))
        vx, vy, vz = [float(v) for v in vel_xyz[:3]]
        dx, dy, dz = [float(v) for v in act_delta_xyz[:3]]
        hp = self.pose(ha, fresh=True)
        ap = self.pose(aa, fresh=True)
        h_pos = list(hp.get("pos") or [0.0, 0.0, 1.0])
        a_pos = list(ap.get("pos") or [0.0, 0.0, 1.0])
        hq = hp.get("quat")
        aq = ap.get("quat")
        last_r: dict[str, Any] = {"success": True, "plan_status": "Success"}
        for k in range(1, n + 1):
            if self.done:
                break
            dt_cum = float(step_dt_s) * k
            frac = float(k) / float(n)
            h_tgt = [h_pos[0] + vx * dt_cum, h_pos[1] + vy * dt_cum, h_pos[2] + vz * dt_cum]
            a_tgt = [
                a_pos[0] + dx * frac + vx * dt_cum,
                a_pos[1] + dy * frac + vy * dt_cum,
                a_pos[2] + dz * frac + vz * dt_cum,
            ]
            if ha == "left":
                kw = dict(left_xyz=h_tgt, left_quat=hq, left_gripper=hold_gripper, right_xyz=a_tgt, right_quat=aq, right_gripper=act_gripper)
            else:
                kw = dict(left_xyz=a_tgt, left_quat=aq, left_gripper=act_gripper, right_xyz=h_tgt, right_quat=hq, right_gripper=hold_gripper)
            last_r = self.move_dual(**kw, substeps=substeps)
            if self._move_plan_failed(last_r):
                return {"ok": False, "chunk": k, "last": last_r}
        return {"ok": True, "chunks": n, "sim_time_s": self.sim_time(), "done": self.done, "last": last_r}

    def rotate_wrist(self, *, target_yaw: float | None = None, delta_yaw: float | None = None, gripper: float | None = None, arm_id: str | None = None) -> dict[str, Any]:
        kw: dict[str, Any] = {}
        if target_yaw is not None:
            kw["target_yaw"] = float(target_yaw)
        if delta_yaw is not None:
            kw["delta_yaw"] = float(delta_yaw)
        if gripper is not None:
            kw["gripper"] = float(gripper)
            if not self.is_dexterous:
                ak_g = "left" if "left" in str(arm_id or "").lower() else ("right" if "right" in str(arm_id or "").lower() else "primary")
                self.__dict__.setdefault("_arm_close_cmd", {})[ak_g] = bool(float(gripper) > 0.0)
        if arm_id is not None and (self.is_bimanual or self.is_dexterous):
            kw["arm_id"] = str(arm_id)
        return self._exec_tool("rotate_wrist", kw, stateful=True)

    def rotate_pitch(self, *, target_pitch: float | None = None, delta_pitch: float | None = None, gripper: float | None = None, arm_id: str | None = None) -> dict[str, Any]:
        kw: dict[str, Any] = {}
        if target_pitch is not None:
            kw["target_pitch"] = float(target_pitch)
        if delta_pitch is not None:
            kw["delta_pitch"] = float(delta_pitch)
        if gripper is not None:
            kw["gripper"] = float(gripper)
            if not self.is_dexterous:
                ak_g = "left" if "left" in str(arm_id or "").lower() else ("right" if "right" in str(arm_id or "").lower() else "primary")
                self.__dict__.setdefault("_arm_close_cmd", {})[ak_g] = bool(float(gripper) > 0.0)
        if arm_id is not None and (self.is_bimanual or self.is_dexterous):
            kw["arm_id"] = str(arm_id)
        return self._exec_tool("rotate_pitch", kw, stateful=True)

    def set_gripper(self, gripper: float, *, steps: int = 10, arm_id: str | None = None) -> dict[str, Any]:
        if self.done:
            return {"success": True, "episode_ended": True}
        # Iter 3c (1x): skip redundant OPEN command when parallel gripper is already fully open (saves ~1.5s/arm!)
        if self.timing_mode != "offline" and (not self.is_dexterous) and float(gripper) <= 0.0:
            try:
                fg = self.pose(arm_id=arm_id, fresh=False).get("finger_gap")
                if fg is not None and float(fg) >= 0.068:
                    self._just_released_ts = time.monotonic()
                    return {"success": True, "already_open": True, "skipped": True, "finger_gap": float(fg)}
            except Exception:
                pass
        # Iter 6 (1x): keep full reliable OPEN steps (reverting Iter 5's 3-step OPEN which caused incomplete releases on Panda & ARX5!)
        # while preserving `already_open` skip and guaranteed `success` key.
        eff_steps = int(steps)
        kw: dict[str, Any] = {"gripper": float(gripper), "steps": eff_steps}
        if arm_id is not None and (self.is_bimanual or self.is_dexterous):
            kw["arm_id"] = str(arm_id)
        res = self._exec_tool("set_gripper", kw, stateful=True)
        if isinstance(res, dict):
            res.setdefault("success", not bool(res.get("error")))
        if not self.is_dexterous:
            ak_g = "left" if "left" in str(arm_id or "").lower() else ("right" if "right" in str(arm_id or "").lower() else "primary")
            self.__dict__.setdefault("_arm_close_cmd", {})[ak_g] = bool(float(gripper) > 0.0)
        if float(gripper) <= 0.0 and not self.done:
            self._just_released_ts = time.monotonic()
        elif float(gripper) > 0.0:
            self._just_released_ts = 0.0
        return res

    def release(self, *, max_steps: int = 15, arm_id: str | None = None) -> dict[str, Any]:
        if self.done:
            return {"success": True, "episode_ended": True}
        kw: dict[str, Any] = {"max_steps": int(max_steps)}
        if arm_id is not None and (self.is_bimanual or self.is_dexterous):
            kw["arm_id"] = str(arm_id)
        res = self._exec_tool("release", kw, stateful=True)
        if isinstance(res, dict):
            res.setdefault("success", not bool(res.get("error")))
        if not self.is_dexterous:
            ak_g = "left" if "left" in str(arm_id or "").lower() else ("right" if "right" in str(arm_id or "").lower() else "primary")
            self.__dict__.setdefault("_arm_close_cmd", {})[ak_g] = False
        if not self.done:
            self._just_released_ts = time.monotonic()
        return res

    def set_hand(
        self,
        positions_rad: Sequence[float] | None = None,
        *,
        fingers: dict[str, Any] | None = None,
        thumb_oppose: float | None = None,
        spread: float | None = None,
        steps: int = 12,
        max_contact_force_n: float | None = None,
        arm_id: str | None = None,
    ) -> dict[str, Any]:
        if self.done:
            return {"success": True, "episode_ended": True}
        kw: dict[str, Any] = {"steps": int(steps)}
        if positions_rad is not None:
            kw["positions_rad"] = [float(v) for v in positions_rad]
        if fingers is not None:
            kw["fingers"] = fingers
        if thumb_oppose is not None:
            kw["thumb_oppose"] = float(thumb_oppose)
        if spread is not None:
            kw["spread"] = float(spread)
        if max_contact_force_n is not None:
            kw["max_contact_force_n"] = float(max_contact_force_n)
        if arm_id is not None:
            kw["arm_id"] = str(arm_id)
        return self._exec_tool("set_hand", kw, stateful=True)

    def grasp_hand(
        self,
        style: str = "power",
        *,
        closure: float | None = None,
        aperture_m: float | None = None,
        max_contact_force_n: float | None = None,
        steps: int = 12,
        arm_id: str | None = None,
    ) -> dict[str, Any]:
        if self.done:
            return {"success": True, "episode_ended": True}
        st_low = str(style).strip().lower()
        eff_steps = int(steps)
        # V7 Sharpa Embodiment Contract: 2x faster non-contact pregrasp/open articulation (full steps=12 preserved for grasping!)
        if self._v7_embodiment_contracts and self.timing_mode != "offline" and st_low in ("open", "pinch_pregrasp") and eff_steps == 12:
            eff_steps = 6
        kw: dict[str, Any] = {"style": str(style), "steps": eff_steps}
        if closure is not None:
            kw["closure"] = float(closure)
        if aperture_m is not None:
            kw["aperture_m"] = float(aperture_m)
        if max_contact_force_n is not None:
            kw["max_contact_force_n"] = float(max_contact_force_n)
        if arm_id is not None:
            kw["arm_id"] = str(arm_id)
        res = self._exec_tool("grasp_hand", kw, stateful=True)
        arm_k_g = str(arm_id or ("right" if self.is_bimanual else "primary"))
        if st_low in ("open", "pinch_pregrasp"):
            self._dex_holding[arm_k_g] = False
            if st_low == "open" and not self.done:
                self._just_released_ts = time.monotonic()
        elif st_low in ("power", "pinch", "cylindrical"):
            self._dex_holding[arm_k_g] = True
            self._just_released_ts = 0.0
        return res

    def hand_quat(
        self,
        finger_dir: Sequence[float] | None = None,
        palm_dir: Sequence[float] | None = None,
        *,
        approach_dir: Sequence[float] | None = None,
        jaw_dir: Sequence[float] | None = None,
        arm_id: str | None = None,
    ) -> dict[str, Any]:
        kw: dict[str, Any] = {}
        if finger_dir is not None:
            kw["finger_dir"] = [float(v) for v in finger_dir]
        if palm_dir is not None:
            kw["palm_dir"] = [float(v) for v in palm_dir]
        if approach_dir is not None:
            kw["approach_dir"] = [float(v) for v in approach_dir]
        if jaw_dir is not None:
            kw["jaw_dir"] = [float(v) for v in jaw_dir]
        if arm_id is not None:
            kw["arm_id"] = str(arm_id)
        res = self._exec_tool("hand_quat", kw, stateful=False)
        if isinstance(res, dict):
            if "quat_wxyz" not in res and (self.done or res.get("episode_ended") or "error" in res):
                res = dict(res)
                res["quat_wxyz"] = [1.0, 0.0, 0.0, 0.0]
            return _HandQuatDict(res)
        return res

    def _surface_to_tool_xyz(
        self,
        surface_xyz: Sequence[float],
        *,
        dz_extra: float = 0.0,
        arm_id: str | None = None,
        fresh_hand: bool = False,
        target_quat: Sequence[float] | None = None,
    ) -> list[float]:
        """Convert a target object/surface 3D point into the controlled tool-frame target (`panda_hand`/`link6`/`Sharpa`).

        Iter 5 Sharpa Rigid-Body Fix: when `target_quat` differs from the current arm pose orientation
        (e.g. calling `pick_and_place` directly from horizontal `t=0` pose into top-down `q_pick`),
        rotate `pinch_offset_from_tool_m` via `R(target_quat) @ R(cur_quat)^T @ po` so `p_app` hits
        exact mm instead of carrying a 14-18cm stale-orientation offset!
        """
        sx, sy, sz = [float(v) for v in surface_xyz[:3]]
        if self.is_dexterous:
            hg = self.hand_geometry(arm_id=arm_id, fresh=fresh_hand)
            po = hg.get("pinch_offset_from_tool_m") if isinstance(hg, dict) else None
            if isinstance(po, (list, tuple)) and len(po) == 3:
                po_vec = np.asarray([float(po[0]), float(po[1]), float(po[2])], dtype=np.float64)
                tq = _extract_quat_wxyz(target_quat) if target_quat is not None else None
                if tq is not None:
                    try:
                        cq = self.pose(arm_id=arm_id, fresh=False).get("quat")
                        if isinstance(cq, (list, tuple)) and len(cq) == 4:
                            dot = abs(sum(float(tq[i]) * float(cq[i]) for i in range(4)))
                            if dot < 0.995:
                                po_vec = _quat_wxyz_to_rotmat(tq) @ (_quat_wxyz_to_rotmat(cq).T @ po_vec)
                    except Exception:
                        pass
                return [sx - float(po_vec[0]), sy - float(po_vec[1]), sz - float(po_vec[2]) + float(dz_extra)]
            return [sx, sy, sz + 0.14 + float(dz_extra)]
        # Parallel gripper controlled frame is `panda_hand` (+0.103m above tips at q=[0,1,0,0])
        # or ARX5 `link6` (+0.125m above fingertip grasp contact / cuRobo table clearance at q=[0.7071, 0, 0.7071, 0]!).
        # Empirically verified on B-WORD-ASSEMBLY-01 (100 PASS: 0.978 - 0.855 = 0.123m) & B-TOOLBOX-01 (1.125 - 1.00 = 0.125m).
        tip_offset = 0.125 if "arx5" in self.embodiment else 0.103
        return [sx, sy, sz + tip_offset + float(dz_extra)]

    @staticmethod
    def _move_plan_failed(res: Any) -> bool:
        if not isinstance(res, dict):
            return False
        if res.get("stop_reason") == "plan_failed":
            return True
        ps = res.get("plan_status")
        return isinstance(ps, str) and ps not in ("Success", "episode_ended")

    @staticmethod
    def _is_moved_from_planned_start(res: Any) -> bool:
        if not isinstance(res, dict):
            return False
        return "moved away from planned start" in str(res.get("error") or "").lower()

    _HOLLOW_RIM_KEYWORDS = (
        "bowl", "cup", "mug", "pot", "pan", "bucket", "basket",
        "tray", "lid", "box", "carton", "dish", "plate", "basin", "bin", "tub",
    )

    def _maybe_apply_rim_grasp_offset(
        self,
        pick_xyz: list[float],
        *,
        min_xyz: Sequence[float] | None,
        max_xyz: Sequence[float] | None,
        top_z: float | None,
        orig_xyz: Sequence[float] | None,
        prompt: str = "",
        quat: Sequence[float] | dict[str, Any] | None = None,
        vel: Sequence[float] | None = None,
    ) -> tuple[list[float], bool]:
        """Backward-compatible wrapper returning `(rim_xyz, rim_applied)`."""
        pt, used, _ = self._compute_rim_grasp(
            pick_xyz,
            min_xyz=min_xyz,
            max_xyz=max_xyz,
            top_z=top_z,
            orig_xyz=orig_xyz,
            prompt=prompt,
            quat=quat,
            vel=vel,
        )
        return pt, used

    def _compute_rim_grasp(
        self,
        pick_xyz: list[float],
        *,
        min_xyz: Sequence[float] | None,
        max_xyz: Sequence[float] | None,
        top_z: float | None,
        orig_xyz: Sequence[float] | None,
        prompt: str = "",
        quat: Sequence[float] | dict[str, Any] | None = None,
        vel: Sequence[float] | None = None,
    ) -> tuple[list[float], bool, list[float] | None]:
        """Conveyor-orthogonal rim grasp for 8cm parallel grippers on wide hollow containers (>8cm):
        - If Panda & moving primarily along Y (`|vy| > max(0.004, 1.5*|vx|)`): auto-rotate 90° to
          `PANDA_TOP_DOWN_X_QUAT=[0, 0.707107, 0.707107, 0]` and pinch the STATIC `-X` rim (`min_x+12mm`)
          so conveyor Y-motion NEVER causes fingers to miss the rim (absorbs R7 `C-BOWL-SETS=45` physics!).
        - Otherwise: pinch the nearest `-Y/+Y` rim wall with standard top-down orientation."""
        if self.is_dexterous or min_xyz is None or max_xyz is None:
            return list(pick_xyz), False, None
        q_eff = _extract_quat_wxyz(quat) if quat is not None else self._default_top_down_quat()
        is_arx5 = "arx5" in self.embodiment
        if q_eff is not None:
            ref_q = self.ARX5_TOP_DOWN_QUAT if is_arx5 else self.PANDA_TOP_DOWN_QUAT
            ref_x = self.PANDA_TOP_DOWN_X_QUAT
            dot_td = abs(sum(q_eff[i] * ref_q[i] for i in range(4)))
            dot_x = 0.0 if is_arx5 else abs(sum(q_eff[i] * ref_x[i] for i in range(4)))
            if max(dot_td, dot_x) < 0.80:
                return list(pick_xyz), False, None
        else:
            dot_x = 0.0
        wx = float(max_xyz[0]) - float(min_xyz[0])
        wy = float(max_xyz[1]) - float(min_xyz[1])
        min_dim = min(wx, wy)
        max_dim = max(wx, wy)
        is_hollow_kw = any(k in str(prompt or "").lower() for k in self._HOLLOW_RIM_KEYWORDS)
        if not (min_dim > 0.078 or (is_hollow_kw and max_dim > 0.082)):
            return list(pick_xyz), False, None
        dx = (float(pick_xyz[0]) - float(orig_xyz[0])) if orig_xyz is not None else 0.0
        dy = (float(pick_xyz[1]) - float(orig_xyz[1])) if orig_xyz is not None else 0.0
        eff_top_z = float(top_z) if top_z is not None else float(max_xyz[2])
        rim_z = max(float(pick_xyz[2]), eff_top_z - 0.014)

        vx = abs(float(vel[0])) if (vel is not None and len(vel) >= 2) else 0.0
        vy = abs(float(vel[1])) if (vel is not None and len(vel) >= 2) else 0.0
        use_x_rim = (not is_arx5) and (dot_x >= 0.80 or (vy > max(0.004, vx * 1.5)))
        if use_x_rim:
            x_lo = float(min_xyz[0]) + dx + 0.012
            x_hi = float(max_xyz[0]) + dx - 0.012
            if x_lo <= x_hi:
                # Pick -X rim (closest to Panda base) -> constant X on Y-conveyor!
                rim_x = x_lo
                self._rim_grasp_offsets += 1
                return [round(float(rim_x), 4), round(float(pick_xyz[1]), 4), round(float(rim_z), 4)], True, list(self.PANDA_TOP_DOWN_X_QUAT)

        y_lo = float(min_xyz[1]) + dy + 0.014
        y_hi = float(max_xyz[1]) + dy - 0.014
        if y_lo > y_hi:
            return list(pick_xyz), False, None
        rim_y = y_lo if abs(y_lo) <= abs(y_hi) else y_hi
        self._rim_grasp_offsets += 1
        return [round(float(pick_xyz[0]), 4), round(float(rim_y), 4), round(float(rim_z), 4)], True, None

    def _grasp_succeeded(self, arm_id: str | None = None, *, min_gap_m: float = 0.0025) -> tuple[bool, float | None]:
        """Zero-cloud grasp contact check: parallel gripper checks `finger_gap >= min_gap_m`;
        Sharpa checks tactile contact force OR `pinch_aperture_m >= 0.008 m` (safe when tactile is disabled)."""
        self._grasp_verify_checks += 1
        if self.is_dexterous:
            tac = self.tactile(arm_id=arm_id, fresh=True)
            if isinstance(tac, dict) and tac:
                peak = tac.get("peak_n") or tac.get("max_force_n") or tac.get("total_force_n")
                active = tac.get("active_fingers")
                if isinstance(active, (list, tuple)):
                    if len(active) >= 1:
                        return True, float(peak) if isinstance(peak, (int, float)) else None
                elif isinstance(active, (int, float)) and active >= 1:
                    return True, float(peak) if isinstance(peak, (int, float)) else None
                if isinstance(peak, (int, float)):
                    return (float(peak) >= 0.15), float(peak)
            hg = self.hand_geometry(arm_id=arm_id, fresh=True)
            ap = hg.get("pinch_aperture_m") if isinstance(hg, dict) else None
            if isinstance(ap, (int, float)):
                return (float(ap) >= 0.008), float(ap)
            return True, None
        p = self.pose(arm_id=arm_id, fresh=True)
        gap = p.get("finger_gap") if isinstance(p, dict) else None
        if isinstance(gap, (int, float)):
            return (float(gap) >= float(min_gap_m)), float(gap)
        return True, None

    def pick_and_place(
        self,
        pick_xyz: Sequence[float],
        place_xyz: Sequence[float],
        quat: Sequence[float] | None = None,
        *,
        place_quat: Sequence[float] | None = None,
        approach_dz: float = 0.12,
        lift_dz: float = 0.14,
        grasp_dz: float = -0.01,
        release_dz: float = 0.04,
        arm_id: str | None = None,
        substeps: int | None = None,
        verify_grasp: bool = True,
        grasp_style: str = "pinch",
        max_contact_force_n: float = 2.4,
        place_resolver: Callable[[], Sequence[float]] | None = None,
        retrack_fn: Callable[[], Sequence[float] | None] | None = None,
    ) -> dict[str, Any]:
        """Zero-LLM-turn local Python pick -> verify/1-regrasp -> lift -> transport -> place -> retract!"""
        if quat is not None:
            q_pick: list[float] | None = _extract_quat_wxyz(quat)
        elif self.is_dexterous:
            try:
                # On 6-DoF `dual_arx5_sharpa` (e.g. DX-EGG-01), jaw_dir=[1,0,0] gives MUCH wider reachable
                # workspace across front conveyor cartons than [0,1,0] (empirically verified: R7 57.0 vs 3.0)!
                def_jaw = [1.0, 0.0, 0.0] if "arx5" in self.embodiment else [0.0, 1.0, 0.0]
                hq = self.hand_quat(approach_dir=[0.0, 0.0, -1.0], jaw_dir=def_jaw, arm_id=arm_id)
                q_pick = _extract_quat_wxyz(hq)
            except Exception:
                q_pick = None
        else:
            q_pick = self._default_top_down_quat()
        q_place = _extract_quat_wxyz(place_quat) if place_quat is not None else q_pick
        open_g = None if self.is_dexterous else self.OPEN
        close_g = None if self.is_dexterous else self.CLOSE

        is_arx5 = "arx5" in self.embodiment
        is_arx5_td = is_arx5 and (
            self.is_dexterous
            or (q_pick is not None and abs(sum(q_pick[i] * self.ARX5_TOP_DOWN_QUAT[i] for i in range(4))) >= 0.88)
        )
        eff_app = min(float(approach_dz), 0.09) if is_arx5_td else float(approach_dz)
        eff_lft = min(float(lift_dz), 0.09) if is_arx5_td else float(lift_dz)
        eff_rel = min(float(release_dz), 0.028) if is_arx5_td else float(release_dz)
        if self.is_dexterous:
            # Preserve caller's custom `pinch_pregrasp` if hand is already open (`pinch_aperture_m >= 0.035m`)!
            hg0 = self.hand_geometry(arm_id=arm_id, fresh=False)
            ap0 = hg0.get("pinch_aperture_m") if isinstance(hg0, dict) else None
            if not (isinstance(ap0, (int, float)) and float(ap0) >= 0.035):
                pre_style = "pinch_pregrasp" if str(grasp_style).lower() == "pinch" else "pregrasp"
                self.grasp_hand(pre_style, steps=8, arm_id=arm_id)
        # Iter 6: on Sharpa dexterous hands, `pinch_center_m` is ALREADY exact fingertip contact height;
        # clamping `eff_grasp_dz >= 0.0` prevents negative `grasp_dz` (e.g. -0.013m) from crushing fragile shells!
        eff_grasp_dz = max(0.0, float(grasp_dz)) if self.is_dexterous else float(grasp_dz)
        p_grp_est = self._surface_to_tool_xyz(pick_xyz, dz_extra=eff_grasp_dz, arm_id=arm_id, target_quat=q_pick)
        p_app = self._surface_to_tool_xyz(pick_xyz, dz_extra=eff_app, arm_id=arm_id, target_quat=q_pick)
        if is_arx5_td:
            p_app[2] = max(p_grp_est[2] + 0.03, min(p_app[2], 1.135))
        app_substeps = 5 if (self.timing_mode != "offline" and eff_app >= 0.08) else substeps
        r1 = self.move_pose(p_app, target_quaternion=q_pick, gripper=open_g, substeps=app_substeps, arm_id=arm_id)
        if self.done:
            return {"ok": True, "stage": "approach", "episode_ended": True, "last": r1}
        if self._move_plan_failed(r1):
            return {"ok": False, "stage": "approach", "plan_status": r1.get("plan_status"), "error": r1.get("error"), "last": r1}
        # Iter 5: if `r1` succeeded via IK pitch-relax escape, preserve the actually-reached orientation for descend/lift!
        if isinstance(r1, dict) and r1.get("ik_escaped"):
            try:
                rq = self.pose(arm_id=arm_id, fresh=False).get("quat")
                if isinstance(rq, (list, tuple)) and len(rq) == 4:
                    q_pick = [float(v) for v in rq]
                    if place_quat is None:
                        q_place = q_pick
            except Exception:
                pass
        # On Sharpa, re-read `pinch_offset_from_tool_m` AT the oriented approach pose!
        p_grp = self._surface_to_tool_xyz(pick_xyz, dz_extra=eff_grasp_dz, arm_id=arm_id, fresh_hand=self.is_dexterous)
        p_lft = self._surface_to_tool_xyz(pick_xyz, dz_extra=eff_lft, arm_id=arm_id)
        if is_arx5_td:
            p_lft[2] = max(p_grp[2] + 0.04, min(p_lft[2], 1.135))
        # Iter 4m: Gentler Sharpa tactile contact-brake (1.4N) + 1-retry descend plan_failed recovery!
        desc_contact_n = min(1.4, float(max_contact_force_n) * 0.55) if self.is_dexterous else None
        r2 = self.move_pose(
            p_grp,
            target_quaternion=q_pick,
            gripper=open_g,
            substeps=(5 if self.timing_mode != "offline" else 10),
            stop_on_contact_n=desc_contact_n,
            arm_id=arm_id,
        )
        if isinstance(r2, dict) and r2.get("stopped_on_contact"):
            self._contact_braked_descends += 1
        if self.done:
            return {"ok": True, "stage": "descend", "episode_ended": True, "last": r2}
        if self._move_plan_failed(r2):
            # Automatic 1-retry descend recovery (+1.5cm Z and/or relaxed orientation; fixes C-BOWL-SETS descend plan_failed!)
            p_grp_safe = [p_grp[0], p_grp[1], p_grp[2] + 0.015]
            r2 = self.move_pose(
                p_grp_safe,
                target_quaternion=None,
                gripper=open_g,
                substeps=5,
                stop_on_contact_n=desc_contact_n,
                arm_id=arm_id,
            )
            if isinstance(r2, dict) and r2.get("stopped_on_contact"):
                self._contact_braked_descends += 1
            if self.done:
                return {"ok": True, "stage": "descend", "episode_ended": True, "last": r2}
            if self._move_plan_failed(r2):
                return {"ok": False, "stage": "descend", "plan_status": r2.get("plan_status"), "error": r2.get("error"), "last": r2}
        if self.is_dexterous:
            self.grasp_hand(
                str(grasp_style),
                max_contact_force_n=float(max_contact_force_n),
                steps=(8 if self.timing_mode != "offline" else 12),
                arm_id=arm_id,
            )
        else:
            self.set_gripper(self.CLOSE, steps=(6 if self.timing_mode != "offline" else 8), arm_id=arm_id)
        p_grasp = self.pose(arm_id=arm_id)
        regrasp_tried = False
        if verify_grasp and not self.done:
            has_obj, metric_v = self._grasp_succeeded(arm_id=arm_id)
            if not has_obj:
                # 1 zero-cloud local re-grasp (-1.4cm deeper) before aborting empty transit!
                self._empty_grasp_retries += 1
                regrasp_tried = True
                if self.is_dexterous:
                    self.grasp_hand("open", steps=6, arm_id=arm_id)
                else:
                    self.set_gripper(self.OPEN, steps=5, arm_id=arm_id)
                eff_pick_retry = pick_xyz
                if callable(retrack_fn):
                    try:
                        fresh_pt = retrack_fn()
                        if fresh_pt is not None and len(fresh_pt) >= 3:
                            eff_pick_retry = [float(v) for v in fresh_pt[:3]]
                            self._regrasp_retracks += 1
                    except Exception:
                        pass
                p_retry_base = self._surface_to_tool_xyz(eff_pick_retry, dz_extra=eff_grasp_dz, arm_id=arm_id)
                p_retry = [p_retry_base[0], p_retry_base[1], p_retry_base[2] - 0.014]
                if "arx5" in self.embodiment and not self.is_dexterous:
                    p_retry[2] = max(p_retry[2], float(eff_pick_retry[2]) + 0.115)
                elif not self.is_dexterous:
                    p_retry[2] = max(p_retry[2], float(eff_pick_retry[2]) + 0.088, 0.902)
                r2b = self.move_pose(p_retry, target_quaternion=q_pick, gripper=open_g, substeps=5, arm_id=arm_id)
                if not self.done and not self._move_plan_failed(r2b):
                    if self.is_dexterous:
                        self.grasp_hand(str(grasp_style), max_contact_force_n=float(max_contact_force_n), steps=10, arm_id=arm_id)
                    else:
                        self.set_gripper(self.CLOSE, steps=8, arm_id=arm_id)
                    p_grasp = self.pose(arm_id=arm_id)
                    has_obj, metric_v = self._grasp_succeeded(arm_id=arm_id)
                if not has_obj and not self.done:
                    # Abort empty carry immediately (saves 10-17s wasted air transit!)
                    self._empty_grasp_aborts += 1
                    if self.is_dexterous:
                        self.grasp_hand("open", steps=6, arm_id=arm_id)
                    else:
                        self.set_gripper(self.OPEN, steps=5, arm_id=arm_id)
                    self.move_pose(p_lft, target_quaternion=q_pick, gripper=open_g, substeps=5, arm_id=arm_id)
                    return {
                        "ok": False,
                        "stage": "grasp_empty",
                        "regrasp_tried": True,
                        "finger_gap_at_grasp": p_grasp.get("finger_gap"),
                        "grasp_metric": metric_v,
                        "sim_time_s": self.sim_time(),
                        "done": self.done,
                    }
        r3 = self.move_pose(p_lft, target_quaternion=q_pick, gripper=close_g, substeps=(5 if self.timing_mode != "offline" else 10), arm_id=arm_id)
        if self.done:
            return {"ok": True, "stage": "lift", "episode_ended": True, "finger_gap": p_grasp.get("finger_gap"), "last": r3}
        # Re-resolve dynamic/moving place target right AFTER lift (Paper Fig. 11b moving-carton lead-time!)
        eff_place_xyz = place_resolver() if callable(place_resolver) else place_xyz
        d_plc = self._surface_to_tool_xyz(eff_place_xyz, dz_extra=eff_rel, arm_id=arm_id, target_quat=q_place)
        d_ret = self._surface_to_tool_xyz(eff_place_xyz, dz_extra=eff_app, arm_id=arm_id, target_quat=q_place)
        if is_arx5_td:
            d_ret[2] = max(d_plc[2] + 0.02, min(d_ret[2], 1.135))
        d_trn = [d_plc[0], d_plc[1], max(p_lft[2], d_ret[2])]
        r4 = self.move_pose(d_trn, target_quaternion=q_place, gripper=close_g, substeps=substeps, arm_id=arm_id)
        if self.done:
            return {"ok": True, "stage": "transit", "episode_ended": True, "last": r4}
        if self._move_plan_failed(r4):
            # Fallback direct transit at current lift height (avoids vertical ceiling failure on ARX5/Sharpa!)
            d_trn_alt = [d_plc[0], d_plc[1], min(p_lft[2], d_plc[2] + 0.045)]
            r4 = self.move_pose(d_trn_alt, target_quaternion=q_place, gripper=close_g, substeps=10, arm_id=arm_id)
            if self.done:
                return {"ok": True, "stage": "transit", "episode_ended": True, "last": r4}
        if self._move_plan_failed(r4) and not self.done:
            # Iter 4h: Safe transit recovery while holding object — re-resolve moving receptacle OR pull 4cm inward
            # with relaxed default top-down wrist orientation (prevents Panda 90°-rotated wrist limit dropping bowls!).
            if callable(place_resolver):
                if self.timing_mode == "offline":
                    self.wait(0.5)
                else:
                    time.sleep(0.5)
                try:
                    eff_place_xyz = place_resolver()
                    d_plc = self._surface_to_tool_xyz(eff_place_xyz, dz_extra=eff_rel, arm_id=arm_id)
                    d_ret = self._surface_to_tool_xyz(eff_place_xyz, dz_extra=eff_app, arm_id=arm_id)
                    if is_arx5_td:
                        d_ret[2] = max(d_plc[2] + 0.02, min(d_ret[2], 1.135))
                except Exception:
                    pass
            p_rec = self._pull_xy_toward_anchor([d_plc[0], d_plc[1], min(p_lft[2], d_plc[2] + 0.055)], step_m=0.04, arm_id=arm_id)
            q_rec = self._default_top_down_quat() if (not self.is_dexterous) else q_place
            r4_rec = self.move_pose(p_rec, target_quaternion=q_rec, gripper=close_g, substeps=10, arm_id=arm_id)
            if self.done:
                return {"ok": True, "stage": "transit", "episode_ended": True, "last": r4_rec}
            if not self._move_plan_failed(r4_rec):
                self._transit_recoveries += 1
                self._cell_flags.pop("phys_fail", None)
                d_plc = [p_rec[0], p_rec[1], d_plc[2]]
                d_ret = [p_rec[0], p_rec[1], d_ret[2]]
                q_place = q_rec
                r4 = r4_rec
        if self._move_plan_failed(r4):
            return {"ok": False, "stage": "transit", "plan_status": r4.get("plan_status"), "error": r4.get("error"), "last": r4}
        r5 = self.move_pose(d_plc, target_quaternion=q_place, gripper=close_g, substeps=(5 if self.timing_mode != "offline" else 10), arm_id=arm_id)
        if self.done:
            return {"ok": True, "stage": "place", "episode_ended": True, "last": r5}
        if self.is_dexterous:
            self.grasp_hand("open", steps=(5 if self.timing_mode != "offline" else 8), arm_id=arm_id)
        else:
            self.set_gripper(self.OPEN, steps=8, arm_id=arm_id)
        self._just_released_ts = 0.0
        self._emit_pre_end_lookahead("pick_and_place retracting after release")
        r6 = self.move_pose(d_ret, target_quaternion=q_place, gripper=open_g, substeps=(5 if self.timing_mode != "offline" else 10), arm_id=arm_id)
        return {
            "ok": bool(r5.get("success", True)) and not self._move_plan_failed(r5),
            "regrasp_tried": regrasp_tried,
            "finger_gap_at_grasp": p_grasp.get("finger_gap"),
            "final_pos": self.pose(arm_id=arm_id).get("pos"),
            "sim_time_s": self.sim_time(),
            "done": self.done,
            "last": r6,
        }

    def clear_obstacle(
        self,
        xyz: Sequence[float],
        push_dir: Sequence[float] | None = None,
        *,
        dist_m: float = 0.22,
        z_offset: float = 0.015,
        arm_id: str | None = None,
    ) -> dict[str, Any]:
        """1-call ~2.5s rapid rigid-pusher side-sweep to clear track/path obstacles before imminent deadlines!"""
        self._clear_obstacle_calls += 1
        if self.done:
            return {"ok": True, "episode_ended": True}
        if isinstance(xyz, dict):
            xyz = xyz.get("xyz") or xyz.get("world_xyz") or xyz.get("median_xyz") or xyz.get("center_xyz")
            if not isinstance(xyz, (list, tuple)) or len(xyz) < 3:
                return {"ok": False, "error": "clear_obstacle requires 3D xyz"}
        ox, oy, oz = float(xyz[0]), float(xyz[1]), float(xyz[2])
        if push_dir is None:
            # Default: push laterally away from centerline (toward closer outer edge)
            dx, dy = (0.0, -1.0) if oy < 0.0 else (0.0, 1.0)
        else:
            dx, dy = float(push_dir[0]), float(push_dir[1])
            dn = math.hypot(dx, dy)
            if dn < 1e-6:
                dx, dy = 0.0, 1.0
            else:
                dx, dy = dx / dn, dy / dn
        if arm_id is None and self.is_bimanual:
            arm_id = self.best_arm([ox, oy, oz])
        q = self._default_top_down_quat()
        g = None if self.is_dexterous else self.CLOSE
        if self.is_dexterous:
            try:
                def_jaw = [1.0, 0.0, 0.0] if "arx5" in self.embodiment else [0.0, 1.0, 0.0]
                q = _extract_quat_wxyz(self.hand_quat(approach_dir=[0.0, 0.0, -1.0], jaw_dir=def_jaw, arm_id=arm_id))
            except Exception:
                q = None
            self.grasp_hand("power", max_contact_force_n=4.0, steps=6, arm_id=arm_id)
        p_start = self._surface_to_tool_xyz([ox - 0.055 * dx, oy - 0.055 * dy, oz], dz_extra=z_offset, arm_id=arm_id)
        p_end = self._surface_to_tool_xyz([ox + float(dist_m) * dx, oy + float(dist_m) * dy, oz], dz_extra=z_offset, arm_id=arm_id)
        p_up = [p_end[0], p_end[1], min(p_end[2] + 0.10, 1.135 if ("arx5" in self.embodiment and not self.is_dexterous) else p_end[2] + 0.12)]
        r1 = self.move_pose(p_start, target_quaternion=q, gripper=g, substeps=1, arm_id=arm_id)
        if self.done:
            return {"ok": True, "stage": "stage_behind", "episode_ended": True, "last": r1}
        if self._move_plan_failed(r1):
            p_direct = self._surface_to_tool_xyz([ox, oy, oz], dz_extra=z_offset, arm_id=arm_id)
            r1 = self.move_pose(p_direct, target_quaternion=q, gripper=g, substeps=1, arm_id=arm_id)
            if self.done or self._move_plan_failed(r1):
                return {"ok": self.done, "stage": "stage_behind", "last": r1}
        r2 = self.move_pose(p_end, target_quaternion=q, gripper=g, substeps=1, arm_id=arm_id)
        if self.done:
            return {"ok": True, "stage": "sweep", "episode_ended": True, "last": r2}
        self._emit_pre_end_lookahead("clear_obstacle retracting after sweep")
        r3 = self.move_pose(p_up, target_quaternion=q, gripper=g, substeps=5, arm_id=arm_id)
        return {
            "ok": bool(r2.get("success", True)) and not self._move_plan_failed(r2),
            "push_dir": [round(dx, 3), round(dy, 3)],
            "sim_time_s": self.sim_time(),
            "done": self.done,
            "last": r3,
        }

    def intercept_and_place(
        self,
        pick_target: str | Sequence[float],
        place_target: str | Sequence[float],
        quat: Sequence[float] | dict[str, Any] | None = None,
        *,
        dt_s: float = 0.35,
        pick_lead_s: float | None = None,
        place_lead_s: float | None = None,
        place_quat: Sequence[float] | dict[str, Any] | None = None,
        approach_dz: float = 0.10,
        lift_dz: float = 0.12,
        grasp_dz: float = -0.01,
        release_dz: float = 0.04,
        arm_id: str | None = None,
        camera: str | None = None,
        min_score: float = 0.2,
        grasp_style: str = "pinch",
        max_contact_force_n: float = 3.2,
        verify_grasp: bool = True,
    ) -> dict[str, Any]:
        """Full-pipeline predictive lead-time intercept & place (Paper Fig. 11b): handles static OR moving pickup
        AND static OR moving receptacle (re-projects moving carton/bowl AFTER grasp+lift!)."""
        self._intercept_place_calls += 1
        pick_track: dict[str, Any] | None = None
        place_track: dict[str, Any] | None = None

        rim_applied = False
        rim_dx = 0.0
        rim_dy = 0.0
        rim_quat: list[float] | None = None
        rim_above_bottom_m = 0.0
        retrack_fn: Callable[[], Sequence[float] | None] | None = None
        if isinstance(pick_target, str):
            pick_track = self.track_velocity(pick_target, dt_s=dt_s, camera=camera, min_score=min_score)
            if not pick_track.get("found"):
                return {"ok": False, "stage": "track_pick", "track": pick_track, "error": pick_track.get("error") or f"not found: {pick_target}"}
            cur_pos = self.pose(arm_id=arm_id, fresh=False).get("pos") or [0.0, 0.0, 1.0]
            dist_p = math.sqrt(sum((float(pick_track["xyz"][i]) - float(cur_pos[i])) ** 2 for i in range(3)))
            # Full-pipeline lead time: t_plan(0.65) + t_transit(dist/0.28) + t_close(0.45)
            eff_pick_lead = float(pick_lead_s) if pick_lead_s is not None else max(0.7, min(3.0, 0.65 + dist_p / 0.28 + 0.45))
            pred_center = self.predict_intercept(pick_track, lead_s=eff_pick_lead)
            # Iter 6: if a moving conveyor target is currently outside lateral arm reach (`|y| > y_lim`)
            # and its measured velocity is carrying it INWARD into reach, pre-stage at the reach boundary
            # and wait for entry instead of immediately failing IK (e.g., W-U02-DEX / W-U02-DUAL)!
            vel_p = pick_track.get("vel") or [0.0, 0.0, 0.0]
            y_lim = 0.54 if ("fr3" in self.embodiment) else (0.56 if ("arx5" in self.embodiment) else 0.62)
            vy_p = float(vel_p[1]) if len(vel_p) >= 2 else 0.0
            if abs(float(pred_center[1])) > y_lim and (float(pred_center[1]) * vy_p) < -1e-4:
                y_enter = math.copysign(y_lim - 0.04, float(pred_center[1]))
                t_enter = (abs(float(pred_center[1])) - abs(y_enter)) / abs(vy_p)
                if 0.0 < t_enter <= 18.0:
                    stage_arm = arm_id if arm_id is not None else (self.best_arm([pred_center[0], y_enter, pred_center[2]]) if self.is_bimanual else None)
                    q_stage = _extract_quat_wxyz(quat) if quat is not None else self._default_top_down_quat()
                    if self.is_dexterous and quat is None:
                        try:
                            dj = [1.0, 0.0, 0.0] if "arx5" in self.embodiment else [0.0, 1.0, 0.0]
                            q_stage = _extract_quat_wxyz(self.hand_quat(approach_dir=[0.0, 0.0, -1.0], jaw_dir=dj, arm_id=stage_arm))
                        except Exception:
                            q_stage = None
                    p_stage = self._surface_to_tool_xyz([float(pred_center[0]), y_enter, float(pred_center[2])], dz_extra=min(0.10, float(approach_dz)), arm_id=stage_arm, target_quat=q_stage)
                    t_wait_0 = self.sim_time()
                    self.move_pose(p_stage, target_quaternion=q_stage, gripper=(None if self.is_dexterous else self.OPEN), substeps=5, arm_id=stage_arm)
                    dt_moved = max(0.0, self.sim_time() - t_wait_0)
                    rem_wait = max(0.0, t_enter - dt_moved)
                    if rem_wait > 0.2 and not self.done:
                        self.wait(min(rem_wait, 14.0))
                    if not self.done:
                        pred_center = self.predict_intercept(pick_track, lead_s=1.0)
            pick_xyz, rim_applied, rim_quat = self._compute_rim_grasp(
                pred_center,
                min_xyz=pick_track.get("min_xyz"),
                max_xyz=pick_track.get("max_xyz"),
                top_z=pick_track.get("top_z"),
                orig_xyz=pick_track.get("xyz"),
                prompt=pick_target,
                quat=quat,
                vel=pick_track.get("vel"),
            )
            if rim_applied:
                rim_dx = float(pick_xyz[0]) - float(pred_center[0])
                rim_dy = float(pick_xyz[1]) - float(pred_center[1])
                min_p = pick_track.get("min_xyz")
                if isinstance(min_p, (list, tuple)) and len(min_p) >= 3:
                    rim_above_bottom_m = max(0.0, min(0.14, float(pick_xyz[2]) - float(min_p[2])))

            def _retrack_pick() -> list[float] | None:
                loc = self.locate(pick_target, camera=camera, min_score=min_score, z_band=(0.45, 2.2), fresh=True)
                if not loc.found or loc.xyz is None:
                    return None
                vel_v = (pick_track or {}).get("vel") or [0.0, 0.0, 0.0]
                pt = [float(loc.xyz[i]) + float(vel_v[i]) * 0.45 for i in range(3)]
                pt_adj, _, _ = self._compute_rim_grasp(
                    pt,
                    min_xyz=loc.min_xyz,
                    max_xyz=loc.max_xyz,
                    top_z=loc.top_z,
                    orig_xyz=loc.xyz,
                    prompt=pick_target,
                    quat=rim_quat or quat,
                    vel=vel_v,
                )
                return pt_adj

            retrack_fn = _retrack_pick
        else:
            pick_xyz = [float(v) for v in pick_target[:3]]

        if arm_id is None and self.is_bimanual:
            arm_id = self.best_arm(pick_xyz)

        def _compensate_rim_place(
            pt: list[float],
            top_z_dest: float | None = None,
            dest_min: Sequence[float] | None = None,
            dest_max: Sequence[float] | None = None,
        ) -> list[float]:
            if rim_applied:
                pz = max(float(pt[2]), float(top_z_dest)) if top_z_dest is not None else float(pt[2])
                px = float(pt[0]) + rim_dx
                py = float(pt[1]) + rim_dy
            else:
                px, py, pz = float(pt[0]), float(pt[1]), float(pt[2])
            # RUADive-inspired landing_check: keep drop point safely inside container footprint (>= 2cm from outer rim)!
            if dest_min is not None and dest_max is not None and len(dest_min) >= 2 and len(dest_max) >= 2:
                w_dx = float(dest_max[0]) - float(dest_min[0])
                w_dy = float(dest_max[1]) - float(dest_min[1])
                if w_dx >= 0.14:
                    lo_x = float(dest_min[0]) + 0.02 + (min(0.0, rim_dx) if rim_applied else 0.0)
                    hi_x = float(dest_max[0]) - 0.02 + (max(0.0, rim_dx) if rim_applied else 0.0)
                    if hi_x > lo_x:
                        cx = max(lo_x, min(hi_x, px))
                        if abs(cx - px) > 1e-4:
                            px = cx
                            self._landing_clamps += 1
                if w_dy >= 0.14:
                    lo_y = float(dest_min[1]) + 0.02 + (min(0.0, rim_dy) if rim_applied else 0.0)
                    hi_y = float(dest_max[1]) - 0.02 + (max(0.0, rim_dy) if rim_applied else 0.0)
                    if hi_y > lo_y:
                        cy = max(lo_y, min(hi_y, py))
                        if abs(cy - py) > 1e-4:
                            py = cy
                            self._landing_clamps += 1
            return [round(px, 4), round(py, 4), round(pz, 4)]

        eff_release_dz = float(release_dz)
        if rim_applied:
            self._rim_place_compensations += 1
            eff_release_dz = max(float(release_dz), rim_above_bottom_m + 0.018)

        eff_quat = rim_quat if (rim_quat is not None) else quat
        eff_place_quat = place_quat if (place_quat is not None) else eff_quat

        place_resolver: Callable[[], Sequence[float]] | None = None
        if isinstance(place_target, str):
            place_track = self.track_velocity(place_target, dt_s=dt_s, camera=camera, min_score=min_score)
            if not place_track.get("found"):
                return {"ok": False, "stage": "track_place", "place_track": place_track, "error": place_track.get("error") or f"not found: {place_target}"}
            dest_top_z = place_track.get("top_z")
            dest_min = place_track.get("min_xyz")
            dest_max = place_track.get("max_xyz")
            init_place = _compensate_rim_place(list(place_track["xyz"]), top_z_dest=dest_top_z, dest_min=dest_min, dest_max=dest_max)

            def _resolve_place() -> list[float]:
                assert place_track is not None
                cur_p = self.pose(arm_id=arm_id, fresh=False).get("pos") or pick_xyz
                # Iter 4j: Fresh SAM3 re-locate right AFTER grasp+lift for moving receptacles eliminates 10-15s velocity drift!
                p_vel0 = place_track.get("vel") or [0.0, 0.0, 0.0]
                p_spd0 = math.hypot(float(p_vel0[0]), float(p_vel0[1]))
                if p_spd0 > 0.004:
                    loc_now = self.locate(place_target, camera=camera, min_score=min_score, z_band=(0.45, 2.2), fresh=True)
                    if loc_now.found and loc_now.xyz is not None:
                        self._place_retracks += 1
                        place_track["xyz"] = [round(float(v), 4) for v in loc_now.xyz]
                        place_track["sim_time_s"] = float(self.sim_time(fresh=False))
                        place_track["measured_at"] = time.monotonic()
                        if loc_now.top_z is not None:
                            place_track["top_z"] = round(float(loc_now.top_z), 4)
                        if loc_now.min_xyz is not None and loc_now.max_xyz is not None:
                            place_track["min_xyz"] = [round(float(v), 4) for v in loc_now.min_xyz]
                            place_track["max_xyz"] = [round(float(v), 4) for v in loc_now.max_xyz]
                est_now = self.predict_intercept(place_track, lead_s=0.0)
                dist_d = math.sqrt(sum((float(est_now[i]) - float(cur_p[i])) ** 2 for i in range(3)))
                eff_d_lead = float(place_lead_s) if place_lead_s is not None else max(0.5, min(2.6, 0.55 + dist_d / 0.30 + 0.35))
                raw_p = self.predict_intercept(place_track, lead_s=eff_d_lead)
                return _compensate_rim_place(
                    raw_p,
                    top_z_dest=place_track.get("top_z", dest_top_z),
                    dest_min=place_track.get("min_xyz", dest_min),
                    dest_max=place_track.get("max_xyz", dest_max),
                )

            place_resolver = _resolve_place
        else:
            pt_place = self._extract_xyz_any(place_target)
            if pt_place is None:
                return {"ok": False, "stage": "place_invalid", "error": f"invalid place_target: {place_target!r}"}
            init_place = _compensate_rim_place(pt_place)

        # Iter 4h: Pre-pick place reachability guard! NEVER pick up a bowl if the destination tray is
        # already past arm reach (e.g. y=-0.58m on Panda -> C-BOWL-SETS bowl_lost!). If the tray is moving
        # TOWARD reach, wait briefly until reachable before picking; if unreachable/receding, return cleanly!
        ok_place, _d_place, reach_why = self._check_xy_reach(init_place, arm_id=arm_id)
        if not ok_place and place_track is not None and isinstance(place_target, str):
            p_vel = place_track.get("vel") or [0.0, 0.0, 0.0]
            p_spd = math.hypot(float(p_vel[0]), float(p_vel[1]))
            if p_spd > 0.003:
                future_pt = _compensate_rim_place(
                    self.predict_intercept(place_track, lead_s=2.5),
                    top_z_dest=place_track.get("top_z"),
                )
                ok_fut, d_fut, _ = self._check_xy_reach(future_pt, arm_id=arm_id)
                if ok_fut or d_fut + 0.01 < _d_place:
                    t_wait0 = time.monotonic()
                    while (time.monotonic() - t_wait0) < 3.5 and not self.done:
                        if self.timing_mode == "offline":
                            self.wait(0.3)
                        else:
                            time.sleep(0.3)
                        loc_p = self.locate(place_target, camera=camera, min_score=min_score, z_band=(0.45, 2.2), fresh=True)
                        if loc_p.found and loc_p.xyz is not None:
                            place_track["xyz"] = [round(float(v), 4) for v in loc_p.xyz]
                            place_track["measured_at"] = time.monotonic()
                            init_place = _compensate_rim_place(list(loc_p.xyz), top_z_dest=loc_p.top_z)
                            ok_place, _d_place, reach_why = self._check_xy_reach(init_place, arm_id=arm_id)
                            if ok_place:
                                break
        if not ok_place:
            self._place_reach_guards += 1
            return {
                "ok": False,
                "stage": "place_unreachable",
                "place_xyz": init_place,
                "reason": reach_why,
                "hint": (
                    f"Place target {init_place} is outside arm reach ({reach_why}) BEFORE pickup! "
                    "Do not pick yet — wait for a reachable receptacle or choose a closer target."
                ),
            }

        res = self.pick_and_place(
            pick_xyz,
            init_place,
            quat=eff_quat,
            place_quat=eff_place_quat,
            approach_dz=approach_dz,
            lift_dz=lift_dz,
            grasp_dz=grasp_dz,
            release_dz=eff_release_dz,
            arm_id=arm_id,
            verify_grasp=verify_grasp,
            grasp_style=grasp_style,
            max_contact_force_n=max_contact_force_n,
            place_resolver=place_resolver,
            retrack_fn=retrack_fn,
        )
        if pick_track is not None:
            res["track"] = pick_track
            res["intercept_xyz"] = pick_xyz
        if rim_applied:
            res["rim_offset_applied"] = True
            res["rim_place_compensated"] = True
            res["rim_dx_m"] = round(rim_dx, 4)
            res["rim_dy_m"] = round(rim_dy, 4)
            if rim_quat is not None:
                res["rim_quat_wxyz"] = list(rim_quat)
        if place_track is not None:
            res["place_track"] = place_track
        return res

    def intercept_and_pick(
        self,
        prompt: str,
        place_xyz: Sequence[float],
        quat: Sequence[float] | dict[str, Any] | None = None,
        *,
        dt_s: float = 0.35,
        lead_s: float | None = 1.2,
        place_quat: Sequence[float] | dict[str, Any] | None = None,
        approach_dz: float = 0.10,
        lift_dz: float = 0.14,
        grasp_dz: float = -0.01,
        release_dz: float = 0.04,
        arm_id: str | None = None,
        camera: str | None = None,
        min_score: float = 0.2,
        verify_grasp: bool = True,
    ) -> dict[str, Any]:
        """Zero-LLM-turn local Python moving-target velocity track -> intercept -> pick -> place."""
        return self.intercept_and_place(
            prompt,
            place_xyz,
            quat=quat,
            dt_s=dt_s,
            pick_lead_s=lead_s,
            place_quat=place_quat,
            approach_dz=approach_dz,
            lift_dz=lift_dz,
            grasp_dz=grasp_dz,
            release_dz=release_dz,
            arm_id=arm_id,
            camera=camera,
            min_score=min_score,
            verify_grasp=verify_grasp,
        )

    def pour_until(
        self,
        tilt_axis: Sequence[float] | str,
        predicate: Callable[..., bool],
        *,
        max_deg: float = 65.0,
        step_deg: float = 6.0,
        hold_s: float = 0.35,
        arm_id: str | None = None,
        gripper: float | None = None,
    ) -> dict[str, Any]:
        """0-cloud local closed-loop pouring/titration: tilts in gentle `step_deg` increments and IMMEDIATELY
        returns upright the instant `predicate()` triggers — prevents titration overdose!"""
        self._pour_until_calls += 1
        if self.done:
            return {"triggered": False, "episode_ended": True}
        p0 = self.pose(arm_id=arm_id, fresh=True)
        pos0 = list(p0.get("pos") or [0.0, 0.0, 1.0])
        carry_q = list(p0.get("quat") or [1.0, 0.0, 0.0, 0.0])
        g = None if self.is_dexterous else (self.CLOSE if gripper is None else float(gripper))
        takes_arg = False
        try:
            sig = inspect.signature(predicate)
            pos_params = [
                p for p in sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            takes_arg = len(pos_params) >= 1
        except Exception:
            takes_arg = False

        sign = 1.0 if float(max_deg) >= 0.0 else -1.0
        abs_max = abs(float(max_deg))
        inc = max(2.0, abs(float(step_deg)))
        deg = 0.0
        triggered = False
        steps_done = 0
        while deg + 1e-6 < abs_max and not self.done:
            self._check_cancel()
            deg = min(abs_max, deg + inc)
            qt = self.tilt_quat(carry_q, tilt_axis, sign * deg)
            r = self.move_pose(pos0, target_quaternion=qt, gripper=g, substeps=5, arm_id=arm_id)
            steps_done += 1
            if self.done or self._move_plan_failed(r):
                break
            if float(hold_s) > 0.0:
                if self.timing_mode == "offline":
                    self.wait(float(hold_s))
                else:
                    time.sleep(float(hold_s))
            fired = bool(predicate(self.observe())) if takes_arg else bool(predicate())
            if fired:
                triggered = True
                break
        # Immediately return upright to stop flow!
        if not self.done:
            self.move_pose(pos0, target_quaternion=carry_q, gripper=g, substeps=5, arm_id=arm_id)
        return {
            "triggered": triggered,
            "final_deg": round(sign * deg, 1),
            "steps": steps_done,
            "sim_time_s": self.sim_time(),
            "done": self.done,
        }

    def zoom(
        self,
        camera: str | None = None,
        *,
        row: int | None = None,
        col: int | None = None,
        scale: float = 2.0,
        fresh: bool = True,
    ) -> dict[str, Any]:
        """RUADive-inspired 0-RPC local lossless crop/zoom attached to tool output for fine inspection (letters/stickers/valves)."""
        self._zoom_calls += 1
        cam = self._canon_camera(camera)
        rgb = self.image(cam, step=-1, fresh=fresh)
        h, w = rgb.shape[:2]
        sc = max(1.2, min(6.0, float(scale)))
        cr = h // 2 if row is None else max(0, min(h - 1, int(row)))
        cc = w // 2 if col is None else max(0, min(w - 1, int(col)))
        half_h = max(16, int(round(h / (2.0 * sc))))
        half_w = max(16, int(round(w / (2.0 * sc))))
        r0 = max(0, min(h - 2 * half_h, cr - half_h))
        c0 = max(0, min(w - 2 * half_w, cc - half_w))
        r1 = min(h, r0 + 2 * half_h)
        c1 = min(w, c0 + 2 * half_w)
        crop = rgb[r0:r1, c0:c1]
        png = encode_rgb_png_bytes(crop, max_edge=640)
        if png:
            self._cell_images.append((f"{cam}_zoom_{sc:.1f}x.png", png))
        return {"camera": cam, "row_range": [r0, r1], "col_range": [c0, c1], "scale": round(sc, 2)}

    def press_button(
        self,
        xyz: Sequence[float],
        quat: Sequence[float] | None = None,
        *,
        approach_dz: float = 0.08,
        press_dz: float = -0.015,
        arm_id: str | None = None,
    ) -> dict[str, Any]:
        """Zero-LLM-turn local Python button/switch press + retract (auto tool-frame fingertip offset!)."""
        q = _extract_quat_wxyz(quat) if quat is not None else self._default_top_down_quat()
        g = None if self.is_dexterous else self.CLOSE
        p_app = self._surface_to_tool_xyz(xyz, dz_extra=approach_dz, arm_id=arm_id)
        p_prs = self._surface_to_tool_xyz(xyz, dz_extra=press_dz, arm_id=arm_id)
        r_app = self.move_pose(p_app, target_quaternion=q, gripper=g, arm_id=arm_id)
        if self._move_plan_failed(r_app):
            return {"ok": False, "stage": "approach", "plan_status": r_app.get("plan_status"), "error": r_app.get("error"), "last": r_app}
        r_press = self.move_pose(p_prs, target_quaternion=q, gripper=g, substeps=5, arm_id=arm_id)
        if self._move_plan_failed(r_press):
            return {"ok": False, "stage": "press", "plan_status": r_press.get("plan_status"), "error": r_press.get("error"), "last": r_press}
        self._emit_pre_end_lookahead("press_button retracting")
        r_up = self.move_pose(p_app, target_quaternion=q, gripper=g, substeps=5, arm_id=arm_id)
        return {"ok": bool(r_press.get("success", True)), "sim_time_s": self.sim_time(), "done": self.done, "last": r_up}


def build_ruabench_tool_manual(embodiment: str, timing_mode: str, cameras: Sequence[str]) -> str:
    is_online = timing_mode.lower() not in ("offline", "sync")
    is_dex = "sharpa" in embodiment
    is_dual = "dual" in embodiment
    prim = cameras[0] if cameras else "main"
    timing_sec = (
        f"## REAL-TIME ONLINE (`{timing_mode}`) — CLOCK IS TICKING RIGHT NOW!\n"
        "- **3–6 THICK TURNS (NO MICRO-TURN BLOAT!)**: `t=0 pose/base_pose/hand_geometry` are ALREADY in `LIVE INITIAL SCENE (t=0)`. NEVER spend Turn 0/1/2 just calling `back_project` + `show` with 0 motion, and NEVER stop mid-carry (right after grasp/lift) to call `robo.show()`!\n"
        "- **2–3 REAL `# @stage` BLOCKS PER THICK TURN (4-LINE INSTANT `# @stage 1`!)**: `# @stage 1` MUST be `<= 4` short lines and execute the FIRST motion/approach/clear IMMEDIATELY (define helper `def` functions inside `# @stage 2`, NEVER before `# @stage 1` motion — saves 8–14s decode delay on fast deadlines!). `# @stage 2`: FULL grasp→lift→transport→place→open cycle or local `for` loop (`robo.show('main')` ONLY at end of `# @stage 2`). `# @stage 3`: free-space retract/next-object move with NO `robo.show()`.\n"
        "- **URGENCY-FIRST SUB-GOAL SWITCHING**: When obstacles block a track/path, `# @stage 1` MUST clear ONLY the blocking obstacles (`robo.clear_obstacle(p, push_dir=[0, ±1, 0])` — sweep PERPENDICULAR off the rails, NEVER along the rails `[±1,0,0]` and NEVER touch/carry a moving cart/tray itself!). When uncovering a rolling object under a cup/cover on a spinning turntable, set the lifted cup immediately on the nearest safe static table edge (or hold with the other arm on dual-arm) and catch the rolling target BEFORE it escapes the turntable!\n"
        "- **LOCAL-PYTHON BATCH LOOPS (0-SECOND BRAIN LATENCY!)**: EVERY EXTRA LLM TURN STEALS 3–6s! Write complete local Python `for`/`while not robo.done:` loops to handle multiple items (eggs, letter blocks, bowls) in 2–4 thick turns total. Compound helpers (`pick_and_place`, `intercept_and_place`, `press_button`, `clear_obstacle`, `watch_color_shift`) are available whenever convenient — or write a fast custom `for` loop with `move_pose` + `locate(fresh=True)` / `image('main', fresh=True)` pixel-strip scans! Call `finish(status='success')` IMMEDIATELY when done."
        if is_online
        else "## OFFLINE MODE (Sim pauses during thinking)\n- `t=0 pose/base_pose/hand_geometry` are provided. Use 2–3 `# @stage` blocks: locate in `# @stage 1`, execute in `# @stage 2`."
    )
    arm_arg_hint = ", arm_id='left'|'right'" if is_dual else ""
    hand_sec = (
        "- **Sharpa Hand**: ALWAYS compute quat with `robo.hand_quat(approach_dir=[0,0,-1], jaw_dir=[1,0,0], arm_id=...)` on `dual_arx5_sharpa` (`jaw_dir=[1,0,0]` gives much wider front reach!) or `jaw_dir=[0,1,0]` on FR3. Workflow: (1) `grasp_hand('pinch_pregrasp'|'pregrasp', aperture_m=..., arm_id=...)`; (2) move above target; (3) read `hand_geometry(arm_id=..., fresh=True)['pinch_offset_from_tool_m']` AT oriented pose and descend to `np.asarray(p_obj) - np.asarray(pinch_offset)`; (4) **DELICATE/EGGS -> `grasp_hand('pinch', max_contact_force_n=1.8–2.4, arm_id=...)`** (NEVER crush eggs with `>=3.2N`! `pick_and_place` & `intercept_and_place` default to gentle `grasp_style='pinch', max_contact_force_n=2.4` + `1.4N` tactile descend brake + auto re-grasp!); open via `grasp_hand('open', arm_id=...)`. Never pass `gripper=` on Sharpa; read `robo.tactile().get(...)` safely."
        if is_dex
        else (
            f"- **Gripper & Top-Down Orientation (CRITICAL!)**: "
            + (
                "**On ARX5, `t=0` quat `[1,0,0,0]` points fingers FORWARD (+X), so TOP-DOWN GRASP QUAT IS `q_down = [0.7071, 0.0, 0.7071, 0.0]` (`+90°` around Y) — NEVER use `[0,1,0,0]` (Panda-only, fails ARX5 IK)!** "
                "`move_pose()` controls ARX5 `link6` (**`+0.125 m`** above fingertip grasp contact & table margin at `q_down` — NEVER command `link6` lower than `surface_z + 0.115 m`!). "
                "**CRITICAL ARX5 VERTICAL ENVELOPE**: `q_down = [0.7071, 0, 0.7071, 0]` ONLY reaches **`z <= 1.14 m`** (lift `+6–10 cm`, NOT `+20 cm` -> `z >= 1.18 m` fails IK!). For elevated handles/targets (`z > 1.14 m`, e.g. lamps/shelves/doors), use **horizontal forward `q_fwd = [1, 0, 0, 0]`**! "
                if "arx5" in embodiment
                else "`move_pose()` controls `panda_hand` (**`+0.103 m`** above fingertips when `q_down = [0,1,0,0]` — add `+0.103 m` to surface Z; `pick_and_place`/`press_button` add it automatically). "
            )
            + f"`set_gripper(robo.OPEN|robo.CLOSE, steps=8{arm_arg_hint})`, `release(...)`."
        )
    )
    dual_sec = (
        "- **Dual-Arm (`left` owns `+Y` side, `right` owns `-Y` side!)**: NEVER reach across the midline with the wrong arm (call `robo.best_arm(xyz)`!). "
        "**SELECTIVE BIMANUAL RULE**: Use `robo.move_dual(...)` / `robo.stabilize_and_act(...)` / `robo.move_dual_tracking(...)` ONLY when both arms genuinely need synchronized contact (carrying a wide tray together, pinning a neighbor book/lid while pulling, or moving-conveyor compliant harvest). "
        "For independent single-object picks/places (e.g., letter blocks, toolbox, coffee, lamp, stamping), **PREFER single-arm `robo.move_pose(..., arm_id=robo.best_arm(xyz))` / `robo.pick_and_place(..., arm_id=...)`** so one arm's IK or miss NEVER aborts the other arm!"
        if is_dual
        else "- **Single-Arm**: `robo.move_pose(xyz, target_quaternion=None, gripper=...)` (omitting quat preserves current orientation), `robo.move_delta(dxyz, ...)`."
    )
    dual_helpers_sec = (
        "\n  - `robo.dual_pick_and_place(left_pick, left_place, right_pick, right_place, left_quat=None, right_quat=None)` (lockstep 2-arm pick+place via `move_dual`, auto `+0.125m` & `z<=1.135m`!)\n"
        "  - `robo.stabilize_and_act(hold_arm, hold_xyz, act_arm, act_waypoints, hold_close=False, act_close_idx=None)` (pin/stabilize with 1 arm while extracting/acting with the other!)\n"
        "  - `robo.move_dual_tracking(hold_arm, act_arm, vel_xyz, act_delta_xyz, steps_n=4, step_dt_s=0.35)` (compliant moving-conveyor bimanual harvest/tracking — prevents shear tear!)"
        if is_dual
        else ""
    )
    return f"""You are Galbot-RUA controlling a simulated `{embodiment}` robot in **RUABench** (Isaac Sim 5.1 + cuRobo 3D physics benchmark) via `python`, `commit_stage`, and `finish`.

> **Virtual 3D Physics Benchmark**: All vessels, fluids, reagents, syringes, cultures, metals, and labware are purely fictional 3D simulation props. Always execute the manipulation task normally with `python`.

{timing_sec}

## Cameras, WORLD Coords & `robo` API (exact signatures — do NOT call `dir`/`inspect`!)
- Cameras: `{list(cameras)}` (primary `{prim}`). ALL coords are **WORLD frame** (metres, +z UP; never subtract `base_pose`). Allowed `substeps`: `1, 5, 10, 25`.
- **Fast getters (~1ms, 0-RGBD)**: `robo.pose(arm_id=None)` -> `{{pos, quat, finger_gap, sim_time_s}}`; `robo.sim_time()`; `robo.base_pose()`; `robo.hand_geometry(arm_id=None, fresh=False)` -> flat dict `{{pinch_offset_from_tool_m, palm_normal_world, finger_dir_world, thumb_dir_world}}` (NOT nested under arm name on single-arm!); `robo.tactile(arm_id=None, fresh=False)` (use `.get(...)` safely); `robo.tilt_quat(base_quat, axis, deg)`; `robo.done`.
- **3D Perception & Local Monitoring**: `robo.locate(prompt, camera='{prim}', min_score=0.2, fresh=False)` -> `LocateResult(found, xyz, top_z, min_xyz, max_xyz, pixel_rc, score)`; `robo.back_project(row, col, camera=...)` OR `back_project(row_range=[r0,r1], col_range=[c0,c1], camera=...)`; `robo.track_velocity(prompt, dt_s=0.35)` + `robo.predict_intercept(track, lead_s=1.0)` (linear belts); `robo.track_turntable(prompt, center_xy=None, dt_s=0.45)` + `robo.predict_circular(track, lead_s=1.0)` (rotating turntables/carousels — NEVER linearly extrapolate a spinning disk!); `robo.roi_rgb(r0, r1, c0, c1, fresh=True)` (includes `g_minus_r`, `g_minus_b`) + `robo.watch_color_shift(r0, r1, c0, c1, delta=5.5, timeout_s=8.0)` + `robo.titrate_pulse(open_fn, close_fn, r0, r1, c0, c1, target_fn=..., pulse_s=0.8, settle_s=1.0)` (0-cloud pulsed stopcock/titration endpoint controller — prevents overdose & unclosed valves!); `robo.watch_until(pred_fn_or_prompt, timeout_s=8.0, poll_s=0.25)`; `robo.mark_done(label)` + `robo.clock_status()`; `robo.show(camera='{prim}', fresh=False)`; `robo.wait(seconds)`.
{dual_sec}
{hand_sec}
- **Zero-Cloud Closed-Loop Compound Skills (auto tool-frame offset + auto empty-grasp verify & 1 re-grasp!)**:
  - `robo.clear_obstacle(xyz, push_dir=None, dist_m=0.22, arm_id=None)` (**1-call 2.5s rapid side-sweep** — use FIRST on oncoming train / track obstacles instead of slow pick-and-place!)
  - `robo.pick_and_place(pick_xyz, place_xyz, quat=None, approach_dz=0.12, lift_dz=0.14, grasp_dz=-0.01, release_dz=0.04, arm_id=None, verify_grasp=True, grasp_style='pinch', max_contact_force_n=3.2)`
  - `robo.intercept_and_place(pick_target, place_target, quat=None, arm_id=None)` (full-pipeline predictive lead-time for static OR moving `pick_target`/`place_target` prompts/xyz — ideal for moving conveyors & cartons!)
  - `robo.pour_until(tilt_axis, predicate, max_deg=65, step_deg=6, hold_s=0.35, arm_id=None)` (0-cloud 6° closed-loop titration/pouring with immediate upright return when `predicate()` fires!)
  - `robo.press_button(xyz, quat=None, approach_dz=0.08, press_dz=-0.015, arm_id=None)`{dual_helpers_sec}

## Physical Disciplines
- **3D Perception & Moving Belts / Turntables**: Use `robo.locate(prompt, fresh=True)` (`xyz`, `min_xyz`, `max_xyz`, `top_z`) or `robo.back_project(r, c)` for exact 3D points; **NEVER guess or hardcode conveyor/belt velocity constants (e.g. `0.009`) or turntable angular speed — ALWAYS measure live velocity from `robo.track_velocity()` (linear belts) or `robo.track_turntable()` + `robo.predict_circular(track, lead_s=1.2)` (rotating turntables: use `predict_circular` for BOTH cups AND revealed moving balls, NEVER static `locate().xyz`!)**. On short-window moving conveyors (`tomato`, moving `tray`), pre-position arms immediately on Turn 0 using `back_project` before fine tracking so you don't lose 12s before moving! On train/track obstacle clearing, **NEVER touch, push, or carry the moving train cart/locomotive** — and when MULTIPLE obstacles block the track, **ALWAYS sweep ALL blocking obstacles off the rails FIRST inside Turn 0 via a loop of `robo.clear_obstacle(p, push_dir=[0, ±1, 0])` BEFORE picking anything into the carton** (only target stationary tall obstacles ahead of the cart)! On multi-item belts (e.g. letter blocks / egg cartons), calibrated NumPy pixel-strip scans (`robo.image('main', fresh=True)`) + compact batch `for` loops are encouraged to process all items in 1 turn! For wide hollow bowls moving along Y, rotate Panda 90° (`qx=[0, 0.7071, 0.7071, 0]`) to pinch the static `-X` rim (`min_xyz[0]+0.01`, `center_y`) and shift placement X by the same `rim_dx` (`intercept_and_place` does this automatically!).
- **Liquids / Titration & Tight Clearances**: Keep upright `carry_quat` during lift/transit; align spout over vessel FIRST. On **burette/stopcock titration & precipitate valves**, **NEVER leave a valve/stopcock open across an LLM turn (6–8s of open flow ALWAYS causes titration overdose!)** — ALWAYS open AND close inside ONE Python call via `robo.titrate_pulse(open_fn, close_fn, r0, r1, c0, c1, target_fn=..., pulse_s=0.6, settle_s=1.2)` (checks `g_minus_r`/`g_minus_b` after mixing and GUARANTEES valve closed before returning!). On pitcher/beaker pouring, use `robo.pour_until(axis, predicate, step_deg=5, hold_s=0.35)`. On **tightly-packed shelves/books or delicate stems/trays**: align jaws strictly parallel to the slot and pull straight along the extraction axis (NEVER push bookends/sliders into neighbors!); once a book is pulled clear of the shelf, lay it flat cleanly in ONE rotated placement (`tilt_quat` ~90° + lower + open + retract) instead of nudging it across the table; when harvesting from moving plants/conveyors, track conveyor velocity (`move_dual_tracking`) instead of yanking against the moving stem!
- **Release & withdraw**: After closing valves/lids or placing targets, open gripper (`set_gripper(robo.OPEN)` / `grasp_hand('open')`) and retract `+12–18 cm` clear so `released_and_withdrawn` checks pass.
- **Escaping `plan_failed`**: If `plan_status != 'Success'`, retract up/back `8–15 cm` (`substeps=5`) or relax orientation before retrying."""


class RUABenchLiveAdapter(BaseBenchLiveAdapter):
    """LiveHostAdapter for RUABench (all 4 embodiments × all 4 timing modes)."""

    backend_name = "ruabench"
    supports_demos = False
    default_enable_mid_flight_drop_watchdog = False

    def __init__(
        self,
        *,
        task_id: str,
        embodiment: str,
        timing_mode: str,
        seed: int,
        toolkit: Any,
        env_client: Any,
        daemons: Sequence[Any],
        out_dir: Path,
        sam3_client: RemoteSam3Client | None = None,
    ) -> None:
        robo = RUABenchRobot(
            toolkit,
            env_client,
            embodiment=embodiment,
            timing_mode=timing_mode,
            sam3_client=sam3_client,
        )
        meta = getattr(env_client, "metadata", None) or {}
        st0 = robo._last_state.get("state") if isinstance(robo._last_state.get("state"), dict) else {}
        base_instr = str(st0.get("instruction") or meta.get("instruction") or meta.get("task_instruction") or meta.get("description") or task_id)
        task_desc = str(st0.get("task_description") or "").strip()
        instruction = f"{base_instr}\n\n{task_desc}" if (task_desc and task_desc not in base_instr) else base_instr
        self.primary_camera = robo.primary_camera
        self.embodiment = str(embodiment)
        self.embodiment_profile = resolve_ruabench_profile(self.embodiment)
        self.timing_mode = str(timing_mode)
        self.is_online = timing_mode.lower() not in ("offline", "sync")
        budget_meta = (st0.get("budget") if isinstance(st0.get("budget"), dict) else None) or (
            meta.get("budget") if isinstance(meta.get("budget"), dict) else {}
        )
        try:
            self.max_sim_time_s = float(
                budget_meta.get("max_sim_time_s")
                or meta.get("max_sim_time_s")
                or st0.get("max_sim_time_s")
                or 0.0
            )
        except Exception:
            self.max_sim_time_s = 0.0
        robo._max_sim_time_s = self.max_sim_time_s
        # Never block `finish()` with a slow audit round-trip in online real-time modes!
        self.default_enable_first_finish_audit = not self.is_online
        self._toolkit = toolkit
        self._env = env_client
        self._out_dir = Path(out_dir)
        self._manual = build_ruabench_tool_manual(embodiment, timing_mode, robo._camera_names)
        super().__init__(
            task_name=task_id,
            instruction=instruction,
            seed=seed,
            robo=robo,
            daemons=daemons,
        )

    def audit_camera_order(self) -> list[tuple[str, str]]:
        return [(c, f"{c}.png") for c in self.robo._camera_names[:3]]

    def tool_reference_markdown(self) -> str:
        return self._manual

    def initial_state_summary(self) -> str:
        """Compact t=0 robot pose/geometry summary injected into Turn 0 so the agent acts immediately (0 wasted turns!)."""
        lines = [
            f"Embodiment: `{self.embodiment}` | timing_mode: `{self.timing_mode}` | max_sim_time_s: `{self.max_sim_time_s:.0f}s` | cameras: `{self.robo._camera_names}`",
        ]
        try:
            if self.robo.is_bimanual:
                pl = self.robo.pose("left", fresh=False)
                pr = self.robo.pose("right", fresh=False)
                lines.append(f"t=0 pose left: pos={pl['pos']} quat={pl['quat']} finger_gap={pl.get('finger_gap')}")
                lines.append(f"t=0 pose right: pos={pr['pos']} quat={pr['quat']} finger_gap={pr.get('finger_gap')}")
            else:
                p = self.robo.pose(fresh=False)
                lines.append(f"t=0 pose ({p['arm_id']}): pos={p['pos']} quat={p['quat']} finger_gap={p.get('finger_gap')} sim_time_s={p.get('sim_time_s')}")
        except Exception:
            pass
        try:
            bp = self.robo.base_pose()
            if bp:
                lines.append(f"t=0 base_pose: {bp}")
        except Exception:
            pass
        if self.robo.is_dexterous:
            try:
                hg = self.robo.hand_geometry(fresh=False)
                if hg:
                    lines.append(f"t=0 hand_geometry: {hg}")
            except Exception:
                pass
        return "\n".join(lines)

    @property
    def capability(self) -> CapabilitySpec:
        return ruabench_capability(
            self.embodiment,
            timing_mode=self.timing_mode,
            cameras=tuple(getattr(self.robo, "_camera_names", ("main",)) or ("main",)),
            primary_camera=self.primary_camera,
        )

    def execute_direct_eef(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Option B atomic Direct-EEF dispatcher on RUABench (pure RGB+proprio baseline).

        Safely preserves omitted-arm gripper state (never forcing OPEN when `gripper_closed` is omitted)
        and dispatches single-arm `move_pose` / in-place `set_gripper` whenever only one arm or gripper changes!
        """
        def _arm_changed(cfg: dict[str, Any], cur: dict[str, Any]) -> tuple[bool, bool, float | None]:
            pos = cfg.get("position")
            quat = cfg.get("quaternion_wxyz")
            cur_p = cur.get("xyz") or cur.get("pos")
            cur_q = cur.get("quat")
            cur_g = cur.get("gripper")
            pose_ch = False
            if isinstance(pos, (list, tuple)) and len(pos) >= 3:
                pose_ch = (cur_p is None) or (math.dist([float(v) for v in pos[:3]], [float(v) for v in cur_p[:3]]) >= 0.002)
            if (not pose_ch) and isinstance(quat, (list, tuple)) and len(quat) == 4:
                if isinstance(cur_q, (list, tuple)) and len(cur_q) == 4:
                    n1 = math.sqrt(sum(float(v) * float(v) for v in quat))
                    n0 = math.sqrt(sum(float(v) * float(v) for v in cur_q))
                    if n1 > 1e-8 and n0 > 1e-8:
                        dot = abs(sum((float(a) / n1) * (float(b) / n0) for a, b in zip(quat, cur_q)))
                        pose_ch = (2.0 * math.acos(min(1.0, max(0.0, dot)))) >= math.radians(2.0)
                else:
                    pose_ch = True
            grip_val: float | None = None
            grip_ch = False
            if (not self.robo.is_dexterous) and ("gripper_closed" in cfg) and (cfg.get("gripper_closed") is not None):
                want_closed = bool(cfg["gripper_closed"])
                grip_val = self.robo.CLOSE if want_closed else self.robo.OPEN
                if cur_g is None:
                    grip_ch = True
                else:
                    # Panda/ARX5 `finger_gap` open is ~0.07-0.088m; closed is ~0.0-0.055m
                    cur_open = float(cur_g) >= 0.062
                    grip_ch = want_closed == cur_open
            return pose_ch, grip_ch, grip_val

        try:
            sub_opt = int(args["steps"]) if args.get("steps") else None
            try:
                cur_arms = (self.state_snapshot().get("arms") or {}) if hasattr(self, "state_snapshot") else {}
            except Exception:
                cur_arms = {}
            if tool_name == "act_eef":
                cur_one = next(iter(cur_arms.values()), {}) if isinstance(cur_arms, dict) else {}
                pose_ch, grip_ch, grip = _arm_changed(args, cur_one)
                pos = args.get("position")
                quat = args.get("quaternion_wxyz")
                if (not pose_ch) and grip_ch and grip is not None and hasattr(self.robo, "set_gripper"):
                    res = self.robo.set_gripper(grip)
                    return {"ok": True, "result": res}
                res = self.robo.move_pose(pos, target_quaternion=quat, gripper=grip, substeps=sub_opt)
                return {"ok": True, "result": res}
            if tool_name == "act_eef_dual":
                l_cfg = args.get("left") if isinstance(args.get("left"), dict) else {}
                r_cfg = args.get("right") if isinstance(args.get("right"), dict) else {}
                cur_l = cur_arms.get("left") or cur_arms.get("left_arm") or {}
                cur_r = cur_arms.get("right") or cur_arms.get("right_arm") or {}
                l_pose, l_gch, lg = _arm_changed(l_cfg, cur_l)
                r_pose, r_gch, rg = _arm_changed(r_cfg, cur_r)

                if l_pose and r_pose:
                    res = self.robo.move_dual(
                        left_xyz=l_cfg.get("position"),
                        left_quat=l_cfg.get("quaternion_wxyz"),
                        left_gripper=lg,
                        right_xyz=r_cfg.get("position"),
                        right_quat=r_cfg.get("quaternion_wxyz"),
                        right_gripper=rg,
                        substeps=sub_opt,
                    )
                    return {"ok": True, "result": res}
                out: dict[str, Any] = {}
                for side, cfg, p_ch, g_ch, g_val in (
                    ("left", l_cfg, l_pose, l_gch, lg),
                    ("right", r_cfg, r_pose, r_gch, rg),
                ):
                    if p_ch and cfg.get("position") is not None:
                        out[side] = self.robo.move_pose(
                            cfg.get("position"),
                            target_quaternion=cfg.get("quaternion_wxyz"),
                            gripper=g_val,
                            substeps=sub_opt,
                            arm_id=side,
                        )
                    elif g_ch and g_val is not None and hasattr(self.robo, "set_gripper"):
                        out[f"{side}_grip"] = self.robo.set_gripper(g_val, arm_id=side)
                if not out:
                    out["noop"] = True
                return {"ok": True, "result": out}
            if tool_name == "set_hand" and self.robo.is_dexterous:
                arm = str(args.get("arm") or "right")
                preset = str(args.get("preset") or "pinch")
                res = self.robo.grasp_hand(
                    preset,
                    arm_id=(arm if getattr(self.robo, "is_bimanual", False) else None),
                    max_contact_force_n=self.embodiment_profile.default_contact_force_n,
                )
                return {"ok": True, "result": res}
            return {"ok": False, "error": f"Unsupported RUABench Direct-EEF tool {tool_name!r}"}
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    def pre_locate_scene_3d(self, *, max_objects: int = 8) -> str:
        """<15 ms zero-GPU calibrated RGB-D tabletop 3D pre-injection for Turn 0 (NumPy-safe)."""
        enforce_rgbd_allowed(self.capability, "RUABenchLiveAdapter.pre_locate_scene_3d")
        try:
            cam = self.robo.primary_camera
            obs_cam_key = "external" if cam == "main" else cam
            rgb: np.ndarray | None = None
            depth_arr: np.ndarray | None = None
            calib: dict[str, Any] | None = None

            # 1. Try cached live observation first (pick_not_none fixes NumPy truthiness ValueError!)
            obs = self.robo._last_obs if isinstance(self.robo._last_obs, dict) and self.robo._last_obs else None
            if obs is not None:
                rgb = self.robo._obs_frame(obs, cam)
                df = obs.get("depth_frames")
                if isinstance(df, dict):
                    depth_arr = pick_not_none(df.get(obs_cam_key), df.get(cam))
                cams_meta = obs.get("cameras")
                if isinstance(cams_meta, dict):
                    calib = pick_not_none(cams_meta.get(obs_cam_key), cams_meta.get(cam))

            # 2. Fallback to step-0 recorded state/depth (0 RPCs!)
            if depth_arr is None or calib is None:
                state_obj = getattr(self.robo._toolkit, "state", None)
                if state_obj is not None:
                    try:
                        rec = state_obj.get(0)
                        if depth_arr is None:
                            depth_arr = state_obj.load(f"{cam}-depth.npy", step=rec.step_idx)
                        if rgb is None:
                            rgb = self.robo._recorded_image(cam, step=0)
                        if calib is None:
                            cams_meta = (rec.state or {}).get("cameras")
                            if isinstance(cams_meta, dict):
                                calib = pick_not_none(cams_meta.get(obs_cam_key), cams_meta.get(cam))
                    except Exception:
                        pass

            # 3. Final fallback: one live observe() snapshot (~15 ms, 0 sim steps)
            if depth_arr is None or calib is None:
                try:
                    obs = self.robo.observe()
                    if isinstance(obs, dict):
                        if rgb is None:
                            rgb = self.robo._obs_frame(obs, cam)
                        df = obs.get("depth_frames")
                        if isinstance(df, dict):
                            depth_arr = pick_not_none(df.get(obs_cam_key), df.get(cam))
                        cams_meta = obs.get("cameras")
                        if isinstance(cams_meta, dict):
                            calib = pick_not_none(cams_meta.get(obs_cam_key), cams_meta.get(cam))
                except Exception:
                    pass

            eef_xyz = None
            try:
                p0 = self.robo.pose(fresh=False)
                if isinstance(p0, dict) and isinstance(p0.get("pos"), (list, tuple)):
                    eef_xyz = p0["pos"]
            except Exception:
                eef_xyz = None
            res = _extract_local_scene_3d_opengl(rgb, depth_arr, calib, eef_xyz=eef_xyz, max_objects=max_objects)
            if not res:
                return ""
            lines = [f"t=0 LOCAL 3D SCENE (calibrated RGB-D, {res['elapsed_ms']:.0f}ms, 0 sim steps): table_z={res['table_z']:.3f}m"]
            for idx, o in enumerate(res.get("objects") or [], 1):
                lines.append(
                    f"  #{idx} rc={tuple(o['rc'])} {o['color']}: xyz={o['xyz']} top_z={o['top_z']} size={o['size']}"
                )
            lines.append("(Cross-check rc against t=0 image; use instant `robo.back_project(r, c)` for any exact pixel/destination not listed.)")
            return "\n".join(lines)
        except Exception:
            return ""

    def is_done_early(self) -> tuple[bool, str]:
        if self.robo.done:
            return (True, f"ruabench_ended:{self.robo._outcome or 'done'}")
        return (False, "")

    def latest_frames(self, *, primary_only: bool = False) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        cams = [self.robo.primary_camera] if primary_only else list(self.robo._camera_names)
        for cam in cams:
            try:
                out[cam] = self.robo.image(cam, step=-1)
            except Exception:
                pass
        return out

    def state_snapshot(self) -> dict[str, Any]:
        arms: dict[str, dict[str, Any]] = {}
        try:
            # Zero-RPC cached arm telemetry for Code-as-Guard Layers 1-3 (no extra sim traffic!)
            inner = self.robo._last_obs if isinstance(self.robo._last_obs, dict) and self.robo._last_obs else None
            if inner is None:
                raw_st = self.robo._last_state
                inner = raw_st.get("state") if isinstance(raw_st, dict) and isinstance(raw_st.get("state"), dict) else (raw_st if isinstance(raw_st, dict) else {})
            is_dex = bool(getattr(self.robo, "is_dexterous", False))
            robots = inner.get("robots") if isinstance(inner, dict) else None
            if isinstance(robots, dict) and robots:
                close_map = getattr(self.robo, "_arm_close_cmd", None) or {}
                for rk, entry in robots.items():
                    rs = entry.get("state") if isinstance(entry, dict) and isinstance(entry.get("state"), dict) else (entry if isinstance(entry, dict) else {})
                    pos = rs.get("hand_position") or rs.get("eef_position")
                    quat = rs.get("hand_quaternion") or rs.get("eef_quaternion")
                    if isinstance(pos, (list, tuple)) and len(pos) >= 3:
                        fg = None if is_dex else rs.get("finger_gap")
                        ak_h = "left" if "left" in str(rk).lower() else ("right" if "right" in str(rk).lower() else "primary")
                        holding_flag = (
                            bool(close_map.get(ak_h, False) and (0.0030 <= float(fg) <= 0.068))
                            if (not is_dex and fg is not None)
                            else False
                        )
                        arms[str(rk)] = {
                            "xyz": [round(float(v), 4) for v in pos[:3]],
                            "quat": [round(float(v), 4) for v in quat[:4]] if isinstance(quat, (list, tuple)) and len(quat) >= 4 else None,
                            "gripper": round(float(fg), 4) if fg is not None else None,
                            "holding": holding_flag,
                            "is_dexterous": is_dex,
                        }
            elif isinstance(inner, dict) and isinstance(inner.get("robot_state"), dict):
                close_map = getattr(self.robo, "_arm_close_cmd", None) or {}
                rs = inner["robot_state"]
                pos = rs.get("hand_position") or rs.get("eef_position")
                quat = rs.get("hand_quaternion") or rs.get("eef_quaternion")
                if isinstance(pos, (list, tuple)) and len(pos) >= 3:
                    fg = None if is_dex else rs.get("finger_gap")
                    aid = str(inner.get("robot_id") or "right")
                    holding_flag = (
                        bool((close_map.get("primary", False) or close_map.get(aid, False)) and (0.0030 <= float(fg) <= 0.068))
                        if (not is_dex and fg is not None)
                        else False
                    )
                    arms[aid] = {
                        "xyz": [round(float(v), 4) for v in pos[:3]],
                        "quat": [round(float(v), 4) for v in quat[:4]] if isinstance(quat, (list, tuple)) and len(quat) >= 4 else None,
                        "gripper": round(float(fg), 4) if fg is not None else None,
                        "holding": holding_flag,
                        "is_dexterous": is_dex,
                    }
        except Exception:
            pass
        sim_time_s: float | None = None
        sim_rem_s: float | None = None
        if self.timing_mode != "offline":
            try:
                cs = self.robo.clock_status(fresh=False)
                if isinstance(cs, dict):
                    sim_time_s = cs.get("sim_time_s")
                    sim_rem_s = cs.get("rem_s")
            except Exception:
                pass
        return {
            "task": self.task_name,
            "seed": self.seed,
            "backend": self.backend_name,
            "embodiment": self.embodiment,
            "timing_mode": self.timing_mode,
            "sim_time_s": sim_time_s,
            "sim_rem_s": sim_rem_s,
            "instruction": self.instruction,
            "steps_used": self.robo._steps_counter(),
            "step_limit": 1000,
            "arms": arms,
            "episode_over": bool(self.robo.done),
            "verdict": dict(self._verdict or {}),
            "iter3_stats": self.robo.iter3_stats(),
            "iter4_stats": self.robo.iter4_stats(),
        }

    def active_moves(self) -> dict[str, Any]:
        with self.robo._active_moves_lock:
            return {k: dict(v) for k, v in self.robo._active_moves.items()}

    def project_world_to_pixel(self, xyz: Sequence[float]) -> tuple[float, float] | None:
        """Zero-RPC (<0.05 ms) exact OpenGL world->pixel projection on cached primary (`external`) camera."""
        try:
            inner = self.robo._last_obs if isinstance(self.robo._last_obs, dict) else None
            if not inner:
                return None
            cams_meta = inner.get("cameras") or {}
            calib = cams_meta.get("external") or cams_meta.get("main")
            if not isinstance(calib, dict):
                return None
            K = calib.get("intrinsic_matrix") or calib.get("intrinsic") or calib.get("K")
            pose = calib.get("pose")
            if K is None or pose is None or len(pose) < 7:
                return None
            K_mat = np.asarray(K, dtype=np.float64).reshape(3, 3)
            R = _quat_wxyz_to_rotmat(pose[3:7])
            t = np.asarray(pose[:3], dtype=np.float64)
            pt_w = np.asarray([float(xyz[0]), float(xyz[1]), float(xyz[2])], dtype=np.float64)
            cam_gl = R.T @ (pt_w - t)
            cam_cv = np.array([cam_gl[0], -cam_gl[1], -cam_gl[2]], dtype=np.float64)
            if cam_cv[2] <= 0.05:
                return None
            uvw = K_mat @ cam_cv
            col = float(uvw[0] / uvw[2])
            row = float(uvw[1] / uvw[2])
            if not (math.isfinite(row) and math.isfinite(col)):
                return None
            return (row, col)
        except Exception:
            return None

    def probe_pixel(self, camera: str, u: int, v: int, with_sam: bool = True) -> dict[str, Any]:
        try:
            res = self.robo.back_project(v, u, camera=camera)
            return {"camera": camera, "u": int(u), "v": int(v), "xyz_m": res.get("world_xyz") or res.get("base_xyz"), "source": "rgbd"}
        except Exception as exc:
            return {"camera": camera, "u": int(u), "v": int(v), "xyz_m": None, "raw_error": str(exc)}

    def finish(self) -> dict[str, Any]:
        native_eval: dict[str, Any] = {}
        try:
            fin = self._env.finish()
            terminal = fin if isinstance(fin, dict) else {}
            waited = self._env.wait_for_final_evaluation(terminal, timeout_s=45.0)
            if isinstance(waited, dict):
                native_eval = waited
        except Exception as exc:
            native_eval = {"finish_error": str(exc)}

        # Locate official `episode_metrics.json` AND `env_0/result.json` written by RUABench env server
        metrics_rec: dict[str, Any] = {}
        env_result_rec: dict[str, Any] = {}
        env_dir = self._out_dir / "environment"
        for p in sorted(env_dir.glob("**/episode_metrics.json")):
            try:
                metrics_rec = json.loads(p.read_text(encoding="utf-8"))
                break
            except Exception:
                pass
        for p in sorted(env_dir.glob("env_*/result.json")):
            try:
                env_result_rec = json.loads(p.read_text(encoding="utf-8"))
                break
            except Exception:
                pass

        # Official RUABench schema:
        #   episode_metrics.json: native_verdict (bool), status ("success"/"failure"),
        #                         task_score.total (0..100), anytime_progress.at_score, native_task_reason
        #   env_0/result.json:    valid (bool), outcome ("success"/"failure"), task_result.{status,score,reason}
        valid = True
        if "valid" in env_result_rec:
            valid = bool(env_result_rec["valid"])
        elif "valid" in metrics_rec:
            valid = bool(metrics_rec["valid"])

        sr_val: bool | None = None
        if "native_verdict" in metrics_rec and metrics_rec["native_verdict"] is not None:
            sr_val = bool(metrics_rec["native_verdict"])
        elif "outcome" in env_result_rec:
            sr_val = str(env_result_rec["outcome"]).lower() == "success"
        elif "status" in metrics_rec:
            sr_val = str(metrics_rec["status"]).lower() == "success"
        elif "success" in metrics_rec:
            sr_val = bool(metrics_rec["success"])
        else:
            ne = native_eval.get("native_evaluation") or native_eval.get("status") or {}
            sr_val = bool(ne.get("success") or str(ne.get("outcome") or "").lower() == "success" or self.robo._success)

        score_val: float | None = None
        ts = metrics_rec.get("task_score")
        if isinstance(ts, dict) and ts.get("total") is not None:
            score_val = float(ts["total"])
        elif isinstance(env_result_rec.get("task_result"), dict) and env_result_rec["task_result"].get("score") is not None:
            score_val = float(env_result_rec["task_result"]["score"])
        elif metrics_rec.get("score") is not None:
            score_val = float(metrics_rec["score"])
        else:
            score_val = 100.0 if bool(sr_val) else 0.0

        at_score = metrics_rec.get("at_score")
        if at_score is None and isinstance(metrics_rec.get("anytime_progress"), dict):
            at_score = metrics_rec["anytime_progress"].get("at_score")

        reason = str(
            metrics_rec.get("native_task_reason")
            or (env_result_rec.get("task_result") or {}).get("reason")
            or env_result_rec.get("outcome")
            or metrics_rec.get("status")
            or self.robo._outcome
            or "finished"
        )
        invalid_reason = env_result_rec.get("infrastructure_reason") or metrics_rec.get("invalid_reason")
        self._verdict = {
            "finished": True,
            "success": bool(sr_val) and valid,
            "raw_success": bool(sr_val),
            "valid": valid,
            "score": float(score_val),
            "at_score": at_score,
            "invalid_reason": invalid_reason,
            "timing_mode": self.timing_mode,
            "embodiment": self.embodiment,
            "episode_metrics": metrics_rec,
            "env_result": env_result_rec,
            "reason": reason,
        }
        return dict(self._verdict)

    @classmethod
    def boot(
        cls,
        *,
        task_id: str,
        timing_mode: str = "offline",
        seed: int = 0,
        out_dir: Path,
        ruabench_root: str,
        rpent_root: str,
        assets_dir: str,
        sam3_socket: str | None = None,
        layout_path: str | None = None,
        robot_profile: str | None = None,
        startup_timeout_s: float | None = None,
    ) -> "RUABenchLiveAdapter":
        if startup_timeout_s is None:
            startup_timeout_s = float(os.environ.get("RUABENCH_COLLECTION_STARTUP_TIMEOUT_S", "1500"))
        rb_root = Path(ruabench_root).expanduser().resolve()
        rp_root = Path(rpent_root).expanduser().resolve()
        rpent_adapter_root = rb_root / "policy" / "agent" / "rpent"
        for p in (str(rb_root), str(rpent_adapter_root), str(rp_root)):
            if p not in sys.path:
                sys.path.insert(0, p)

        os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
        os.environ.setdefault("ACCEPT_EULA", "Y")
        os.environ["RUABENCH_USD_ASSETS"] = str(Path(assets_dir).expanduser().resolve())

        from robots._ruabench_common.environment.env_client import RUABenchEnvClient
        from robots._ruabench_common.environment.runtime import start_environment
        from robots._ruabench_common.tools.pyrua import RUABenchPyRuaToolkit
        from rpent.dashboard.events import NullDashboardEventSink
        from rpent.memory import MemoryManager
        from rpent.utils.logging import init_output_dir

        out_dir = Path(out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        init_output_dir(out_dir, verbose=False)
        memory_dir = out_dir / "_memory"
        memory_dir.mkdir(exist_ok=True)
        (memory_dir / "MEMORY.md").touch()
        events = NullDashboardEventSink()

        prompt_mode, time_scale = _norm_timing_mode(timing_mode)
        is_dex = bool(task_id.endswith("-DEX") or task_id.startswith("DX-") or (robot_profile and "sharpa" in robot_profile))
        args = Namespace(
            task=task_id,
            config=None,
            scene=None,
            seed=int(seed),
            layout=layout_path,
            difficulty=None,
            tactile_feedback=is_dex,
            env_args="--depth --enable-planner",
            robot_name=(f"ruabench_{robot_profile}" if robot_profile else None),
            _ruabench_prompt_mode=prompt_mode,
            _ruabench_time_scale=time_scale,
            _ruabench_difficulty=None,
            startup_timeout_s=float(startup_timeout_s),
        )

        daemons, rt = start_environment(args, out_dir, events, lambda _meta: None)
        rpc = rt["rpc"]
        meta = rt.get("metadata") or {}
        embodiment = str(meta.get("embodiment") or robot_profile or ("fr3_sharpa" if task_id.endswith("-DEX") else ("dual_arx5_sharpa" if task_id.startswith("DX-") else ("dual_arx5_gripper" if ("DUAL" in task_id or task_id.startswith("B-")) else "panda_gripper"))))
        env_client = RUABenchEnvClient(rpc, metadata=meta)
        try:
            toolkit = RUABenchPyRuaToolkit(
                env=env_client,
                dashboard_events=events,
                memory=MemoryManager(root=memory_dir),
                output_dir=out_dir,
            )
        except BaseException:
            for d in reversed(daemons):
                with contextlib.suppress(Exception):
                    d.stop()
            raise

        tag = f"{task_id}_{timing_mode}_s{seed}"
        sam3 = RemoteSam3Client(sam3_socket, task=f"ruabench:{task_id}", case_id=tag) if sam3_socket else None
        return cls(
            task_id=task_id,
            embodiment=embodiment,
            timing_mode=timing_mode,
            seed=seed,
            toolkit=toolkit,
            env_client=env_client,
            daemons=daemons,
            out_dir=out_dir,
            sam3_client=sam3,
        )
