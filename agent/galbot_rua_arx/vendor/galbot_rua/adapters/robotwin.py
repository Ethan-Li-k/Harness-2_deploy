"""v3.9-E LiveHostAdapter & Robot API for RoboTwin 2.0 (RPent env_only=True + Remote SAM 3.1, 0 VLA)."""
from __future__ import annotations

from argparse import Namespace
import contextlib
import io
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Sequence

import numpy as np
from PIL import Image

from ..substrate import (
    BaseBenchLiveAdapter,
    CapabilitySpec,
    LocateResult,
    MotionCancelled,
    RemoteSam3Client,
    encode_rgb_png_bytes,
    extract_rpc_base_url,
    project_mask_to_xyz,
    robotwin_capability,
)

EEF_TO_TCP_M = 0.12  # Exact distance from wrist EEF link to gripper TCP centre along approach axis
_REACH_TOL_M = 0.015


def _quat_wxyz_to_rot(q: Sequence[float]) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-9:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _rot_to_quat_wxyz(R: np.ndarray) -> tuple[float, float, float, float]:
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    n = math.sqrt(w * w + x * x + y * y + z * z)
    return (float(w / n), float(x / n), float(y / n), float(z / n))


def quat_from_euler_wxyz(pitch_deg: float = 0.0, yaw_deg: float = 0.0, roll_deg: float = 0.0) -> list[float]:
    """Intrinsic Z(yaw)-Y(pitch)-X(roll) Euler angles (deg) -> unit quaternion [w, x, y, z]."""
    rz = math.radians(float(yaw_deg))
    ry = math.radians(float(pitch_deg))
    rx = math.radians(float(roll_deg))
    cz, sz = math.cos(rz), math.sin(rz)
    cy, sy = math.cos(ry), math.sin(ry)
    cx, sx = math.cos(rx), math.sin(rx)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    return [round(v, 5) for v in _rot_to_quat_wxyz(Rz @ Ry @ Rx)]


def _pose7(val: Any) -> tuple[list[float], list[float]]:
    try:
        arr = [float(v) for v in val] if val is not None else []
    except Exception:
        arr = []
    if len(arr) != 7:
        return [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]
    return arr[:3], arr[3:]


def _approach_unit(eef_pos: Sequence[float], tcp_pos: Sequence[float]) -> list[float]:
    d = [float(t) - float(e) for t, e in zip(tcp_pos, eef_pos)]
    n = math.sqrt(sum(v * v for v in d))
    if n < 1e-6:
        return [0.0, 0.0, -1.0]
    return [v / n for v in d]


class RoboTwinRobot:
    """Dual-arm Python `robo` facade over RPent `RoboTwinToolkit` + shared SAM 3.1 (0 VLA)."""

    LEFT: str = "left"
    RIGHT: str = "right"
    OPEN: float = 1.0
    CLOSE: float = 0.0
    EEF_TO_TCP_M: float = EEF_TO_TCP_M

    def __init__(
        self,
        toolkit: Any,
        *,
        sam3_client: RemoteSam3Client | None = None,
        step_limit: int = 10000,
    ) -> None:
        self._toolkit = toolkit
        self._sam3 = sam3_client
        self._step_limit = int(step_limit)
        self._cancel_ev: threading.Event | None = None
        self._cell_images: list[tuple[str, bytes]] = []
        self._cell_flags: dict[str, Any] = {}
        self._terminated = False
        self._truncated = False
        self._last_state: dict[str, Any] = {}
        self._table_z: float | None = None
        self._local_approach_axis: dict[str, np.ndarray] = {}
        self._home_pose: dict[str, tuple[list[float], list[float]]] = {}
        # Iter T1 telemetry (verified in 6-question audit!)
        self._ik_escape_attempts: int = 0
        self._ik_escape_successes: int = 0
        self._cross_midline_blocks: int = 0
        self._pull_articulated_calls: int = 0
        self._ik_escape_skipped_slow: int = 0
        self._pre_end_cb: Any = None
        self._pre_end_fired_in_cell: bool = False
        self._pre_end_emits: int = 0
        self._locate_many_calls: int = 0
        self._zoom_calls: int = 0
        self._frame_cache: dict[tuple[str, int], np.ndarray] = {}
        self._wm_cache: dict[tuple[str, int], np.ndarray] = {}
        self._active_move_lock = threading.Lock()
        self._active_moves: dict[str, dict[str, Any]] = {}
        self._recent_located_xyzs: list[list[float]] = []
        self._move_seq: int = 0
        self._init_step0()

    def get_active_moves(self) -> dict[str, dict[str, Any]]:
        with self._active_move_lock:
            return {k: dict(v) for k, v in self._active_moves.items()}

    def _set_active_move(self, arm: str, target_xyz: Sequence[float], *, was_holding: bool = False) -> int:
        with self._active_move_lock:
            self._move_seq += 1
            mid = self._move_seq
            self._active_moves[str(arm)] = {
                "move_id": mid,
                "target_xyz": [float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])],
                "was_holding": bool(was_holding),
            }
            return mid

    def _clear_active_move(self, arm: str, mid: int) -> None:
        with self._active_move_lock:
            cur = self._active_moves.get(str(arm))
            if cur is not None and cur.get("move_id") == mid:
                self._active_moves.pop(str(arm), None)

    def rt_stats(self) -> dict[str, int]:
        return {
            "ik_escape_attempts": int(self._ik_escape_attempts),
            "ik_escape_successes": int(self._ik_escape_successes),
            "ik_escape_skipped_slow": int(self._ik_escape_skipped_slow),
            "cross_midline_blocks": int(self._cross_midline_blocks),
            "pull_articulated_calls": int(self._pull_articulated_calls),
            "pre_end_emits": int(self._pre_end_emits),
            "locate_many_calls": int(self._locate_many_calls),
            "zoom_calls": int(self._zoom_calls),
            "sam3_cache_hits": int(getattr(self._sam3, "cache_hits", 0) or 0),
            "sam3_rpc_calls": int(getattr(self._sam3, "rpc_calls", 0) or 0),
        }

    def _emit_pre_end_lookahead(self, note: str = "retracting clear") -> None:
        if self._pre_end_fired_in_cell or self.done or not callable(self._pre_end_cb):
            return
        try:
            rgb = self.image("head", step=-1)
            if self._pre_end_cb(rgb=rgb, camera="head", note=note):
                self._pre_end_fired_in_cell = True
                self._pre_end_emits += 1
        except Exception:
            pass

    def best_arm(self, xyz: Sequence[float]) -> str:
        """Select the natural x-side arm (`left` owns x < 0, `right` owns x >= 0)."""
        return "left" if float(xyz[0]) < 0.0 else "right"

    def _bind_cancel_event(self, ev: threading.Event) -> None:
        self._cancel_ev = ev

    def _check_cancel(self) -> None:
        if self._cancel_ev is not None and self._cancel_ev.is_set():
            raise MotionCancelled("cancelled by runtime")

    def _begin_cell(self) -> None:
        self._cell_images = []
        self._cell_flags = {}
        self._pre_end_fired_in_cell = False

    def _drain_cell_images(self) -> list[tuple[str, bytes]]:
        out = list(self._cell_images)
        self._cell_images = []
        return out

    def _drain_cell_flags(self) -> dict[str, Any]:
        out = dict(self._cell_flags)
        self._cell_flags = {}
        return out

    def _eval_success(self) -> bool:
        try:
            return bool(self._toolkit._primitives.status().get("eval_success"))
        except Exception:
            return bool((getattr(self._toolkit, "_latest_status", None) or {}).get("eval_success"))

    def _steps_counter(self) -> int:
        try:
            return int(self._toolkit._primitives.native_actions)
        except Exception:
            return int((self._last_state or {}).get("take_action_cnt", 0))

    @staticmethod
    def _step_result(payload: dict[str, Any]) -> dict[str, Any]:
        log = payload.get("log")
        if isinstance(log, dict) and isinstance(log.get("result"), dict):
            return log["result"]
        return payload

    def _exec_tool(self, name: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        self._check_cancel()
        res = self._toolkit.execute_tool(name, kwargs)
        payload = res.result if hasattr(res, "result") else res
        if not isinstance(payload, dict):
            payload = {"result": payload}
        sr = self._step_result(payload)
        if self._eval_success() or payload.get("terminated") or sr.get("stop_reason") == "native_success":
            self._terminated = True
            self._cell_flags["terminal"] = True
        if sr.get("stop_reason") == "budget_exhausted" or payload.get("truncated") or sr.get("truncated"):
            self._truncated = True
        return payload

    def _init_step0(self) -> None:
        st = self.state(0)
        self._last_state = st
        # Calibrate each arm's body-frame EEF->TCP approach axis & home pose directly from step-0!
        for arm in ("left", "right"):
            a = st[arm]
            self._home_pose[arm] = (list(a["eef_pos"]), list(a["eef_quat"]))
            app_w = np.asarray(a["approach"], dtype=np.float64)
            R = _quat_wxyz_to_rot(a["eef_quat"])
            local_axis = R.T @ app_w
            n = float(np.linalg.norm(local_axis))
            self._local_approach_axis[arm] = (local_axis / n) if n > 1e-6 else np.array([1.0, 0.0, 0.0])
        try:
            wm = self.world_map("head", step=0)
            zs = wm[..., 2]
            finite = zs[np.isfinite(zs)]
            if len(finite) > 100:
                self._table_z = float(np.nanmedian(finite))
        except Exception:
            self._table_z = None

    @property
    def done(self) -> bool:
        return bool(self._terminated or self._eval_success())

    @property
    def table_z(self) -> float | None:
        return self._table_z

    def state(self, step: int = -1) -> dict[str, Any]:
        payload = self._exec_tool("view_env_state", {"step": int(step)})
        raw = payload.get("state") or {}
        robot = raw.get("robot_state") or {}
        status = raw.get("episode_status") or {}
        out: dict[str, Any] = {
            "step": int(payload.get("step", step if step >= 0 else 0)),
            "task": str(payload.get("task_language") or status.get("instruction") or ""),
            "table_z": round(self._table_z, 4) if self._table_z is not None else None,
        }
        for arm in ("left", "right"):
            eef_pos, eef_quat = _pose7(robot.get(f"{arm}_eef_pose"))
            tcp_pos, tcp_quat = _pose7(robot.get(f"{arm}_tcp_pose"))
            app = _approach_unit(eef_pos, tcp_pos)
            w, x, y, z = eef_quat
            yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
            out[arm] = {
                "eef_pos": [round(v, 4) for v in eef_pos],
                "eef_quat": [round(v, 4) for v in eef_quat],
                "tcp_pos": [round(v, 4) for v in tcp_pos],
                "tcp_quat": [round(v, 4) for v in tcp_quat],
                "approach": [round(v, 4) for v in app],
                "eef_yaw_deg": round(math.degrees(yaw), 1),
                "gripper": round(float(robot.get(f"{arm}_gripper", 1.0)), 3),
            }
        eval_ok = bool(status.get("eval_success") or self._eval_success())
        cnt = int(status.get("take_action_cnt", 0) or 0)
        lim = int(status.get("step_lim") or self._step_limit)
        trunc = bool(payload.get("truncated") or (lim > 0 and cnt >= lim))
        if eval_ok:
            self._terminated = True
        if trunc:
            self._truncated = True
        out["eval_success"] = eval_ok
        out["terminated"] = eval_ok
        out["truncated"] = trunc
        out["take_action_cnt"] = cnt
        out["step_lim"] = lim
        out["actions_left"] = max(0, lim - cnt)
        if step == -1:
            self._last_state = out
        return out

    def _artifact_bytes(self, name: str, step: int = -1) -> bytes:
        path = self._toolkit.state.artifact_path(name, step=int(step))
        return Path(path).read_bytes()

    def image(self, camera: str = "head", *, step: int = -1) -> np.ndarray:
        with Image.open(io.BytesIO(self._artifact_bytes(f"{camera}_rgb.png", step=step))) as img:
            return np.asarray(img.convert("RGB"), dtype=np.uint8)

    def world_map(self, camera: str = "head", *, step: int = -1) -> np.ndarray:
        name = f"{camera}_world_xyz.npy"
        if hasattr(self._toolkit.state, "load"):
            try:
                return np.asarray(self._toolkit.state.load(name, step=int(step)))
            except Exception:
                pass
        return np.load(io.BytesIO(self._artifact_bytes(name, step=step)))

    def depth(self, camera: str = "head", *, step: int = -1) -> np.ndarray:
        name = f"{camera}_depth.npy"
        if hasattr(self._toolkit.state, "load"):
            try:
                return np.asarray(self._toolkit.state.load(name, step=int(step)))
            except Exception:
                pass
        return np.load(io.BytesIO(self._artifact_bytes(name, step=step)))

    def render(self) -> dict[str, Any]:
        self._exec_tool("render", {})
        return self.state(-1)

    def show(self, camera: str = "head") -> None:
        rgb = self.image(camera, step=-1)
        png = encode_rgb_png_bytes(rgb, max_edge=640)
        if png:
            self._cell_images.append((f"{camera}.png", png))

    def sample_world_xyz(self, view: str, pixels: Sequence[Sequence[int]], *, step: int = -1, neighborhood: int = 1) -> dict[str, Any]:
        if len(pixels) == 2 and all(isinstance(v, (int, float)) for v in pixels):
            pixels = [pixels]
        rows_cols = [[int(p[0]), int(p[1])] for p in pixels]
        return self._exec_tool("sample_world_xyz", {"view": view, "pixels": rows_cols, "step": int(step), "neighborhood": int(neighborhood)})

    def query_world_map(self, view: str, bbox: Sequence[int], *, step: int = -1, max_points: int = 256) -> dict[str, Any]:
        return self._exec_tool("query_world_map", {"view": view, "bbox": [int(v) for v in bbox], "step": int(step), "max_points": int(max_points)})

    def locate(
        self,
        prompt: str,
        camera: str = "head",
        *,
        min_score: float = 0.2,
        z_band: tuple[float, float] | None = None,
        step: int = -1,
    ) -> LocateResult:
        """0-step SAM 3.1 segmentation + RoboTwin calibrated metric world_map 3D localization (cached per step)."""
        self._check_cancel()
        if self._sam3 is None or not self._sam3.available:
            return LocateResult(found=False, prompt=prompt, camera=camera, error="SAM3 client not configured")
        cur_step = self._steps_counter() if step < 0 else int(step)
        ck = (camera, cur_step)
        rgb = self._frame_cache.get(ck)
        if rgb is None:
            rgb = self.image(camera, step=step)
            if len(self._frame_cache) > 8:
                self._frame_cache.clear()
            self._frame_cache[ck] = rgb
        wm = self._wm_cache.get(ck)
        if wm is None:
            wm = self.world_map(camera, step=step)
            if len(self._wm_cache) > 8:
                self._wm_cache.clear()
            self._wm_cache[ck] = wm
        seg = self._sam3.segment(rgb, text_prompt=prompt, min_score=min_score)
        if not seg.found or seg.mask is None:
            return LocateResult(found=False, prompt=prompt, camera=camera, score=seg.score, error=seg.reason or "not found")
        proj = project_mask_to_xyz(seg.mask, wm, z_band=z_band)
        if not proj.get("ok"):
            return LocateResult(found=False, prompt=prompt, camera=camera, score=seg.score, box=seg.box, error=str(proj.get("error")))
        xyz = proj["xyz"]
        if isinstance(xyz, (list, tuple)) and len(xyz) >= 3:
            self._recent_located_xyzs.append([float(xyz[0]), float(xyz[1]), float(xyz[2])])
            if len(self._recent_located_xyzs) > 16:
                self._recent_located_xyzs = self._recent_located_xyzs[-16:]
        return LocateResult(
            found=True,
            prompt=prompt,
            camera=camera,
            xyz=xyz,
            top_z=proj["top_z"],
            min_xyz=proj["min_xyz"],
            max_xyz=proj["max_xyz"],
            pixel_rc=proj["pixel_rc"],
            score=seg.score,
            box=seg.box,
            n_valid_pixels=proj["n_valid_pixels"],
        )

    def locate_many(
        self,
        prompts: Sequence[str],
        camera: str = "head",
        *,
        min_score: float = 0.2,
        z_band: tuple[float, float] | None = None,
        step: int = -1,
    ) -> dict[str, LocateResult]:
        """Batch-locate multiple objects against ONE cached RGB + world_map snapshot."""
        self._locate_many_calls += 1
        out: dict[str, LocateResult] = {}
        for p in prompts:
            ps = str(p).strip()
            if not ps:
                continue
            out[ps] = self.locate(ps, camera=camera, min_score=min_score, z_band=z_band, step=step)
        return out

    def zoom(
        self,
        camera: str = "head",
        row: int = 120,
        col: int = 160,
        scale: float = 2.5,
        *,
        step: int = -1,
    ) -> None:
        """RUADive-inspired zoomed crop centered at `(row, col)` attached to tool output (0 sim steps)."""
        self._zoom_calls += 1
        rgb = self.image(camera, step=step)
        h, w = rgb.shape[:2]
        sc = max(1.2, min(float(scale), 5.0))
        ch, cw = max(32, int(round(h / sc))), max(32, int(round(w / sc)))
        r0 = max(0, min(h - ch, int(row) - ch // 2))
        c0 = max(0, min(w - cw, int(col) - cw // 2))
        crop = np.ascontiguousarray(rgb[r0 : r0 + ch, c0 : c0 + cw])
        png = encode_rgb_png_bytes(crop, max_edge=512)
        if png:
            self._cell_images.append((f"{camera}_zoom_r{int(row)}_c{int(col)}.png", png))

    def quat_from_euler(self, pitch_deg: float = 0.0, yaw_deg: float = 0.0, roll_deg: float = 0.0) -> list[float]:
        return quat_from_euler_wxyz(pitch_deg=pitch_deg, yaw_deg=yaw_deg, roll_deg=roll_deg)

    def top_down_quat(self, arm: str = "right", yaw_deg: float = 0.0) -> list[float]:
        """Return a clean top-down [w, x, y, z] quaternion calibrated to this arm's EEF->TCP approach axis."""
        local_app = self._local_approach_axis.get(arm, np.array([1.0, 0.0, 0.0]))
        target_app = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        # Build rotation aligning local_app -> [0, 0, -1], then spin about world z by yaw_deg
        v = np.cross(local_app, target_app)
        c = float(np.dot(local_app, target_app))
        if np.linalg.norm(v) < 1e-6:
            R0 = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
        else:
            s = float(np.linalg.norm(v))
            vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], dtype=np.float64)
            R0 = np.eye(3) + vx + (vx @ vx) * ((1.0 - c) / (s * s))
        rz = math.radians(float(yaw_deg))
        cz, sz = math.cos(rz), math.sin(rz)
        Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
        return [round(val, 5) for val in _rot_to_quat_wxyz(Rz @ R0)]

    def tcp_to_eef(self, arm: str, tcp_xyz: Sequence[float], quat: Sequence[float] | None = None) -> list[float]:
        """Convert desired gripper-centre TCP xyz -> wrist EEF xyz automatically (`tcp - 0.12 * approach`)."""
        if quat is not None:
            R = _quat_wxyz_to_rot(quat)
            local_app = self._local_approach_axis.get(arm, np.array([1.0, 0.0, 0.0]))
            app = R @ local_app
        else:
            st = self._last_state or self.state()
            app = np.asarray(st[arm]["approach"], dtype=np.float64)
        n = float(np.linalg.norm(app))
        if n > 1e-6:
            app = app / n
        return [float(tcp_xyz[i]) - EEF_TO_TCP_M * float(app[i]) for i in range(3)]

    def _build_ik_escape(
        self,
        arm: str,
        xyz: Sequence[float],
        quat: Sequence[float] | None,
    ) -> tuple[tuple[list[float], list[float] | None, str] | None, str | None]:
        """Compute 1 kinematically distinct cuRobo escape (inward pull + +3cm Z + yaw+18°), or fast-reject cross-midline."""
        x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
        a = str(arm).strip().lower()
        if (a == "left" and x > 0.18) or (a == "right" and x < -0.18):
            self._cross_midline_blocks += 1
            other = "right" if a == "left" else "left"
            return None, (
                f"Cross-midline IK fail: arm='{a}' cannot reach x={x:.3f}; "
                f"use arm='{other}' (robo.best_arm) or hand over near x=0!"
            )
        # Pull XY 3cm toward guaranteed-reachable current/home pose
        anchor = None
        if self._last_state and a in self._last_state:
            anchor = self._last_state[a].get("eef_pos")
        if anchor is None and a in self._home_pose:
            anchor = self._home_pose[a][0]
        nx, ny = x, y
        if anchor is not None and len(anchor) >= 2:
            dx = float(anchor[0]) - x
            dy = float(anchor[1]) - y
            d_xy = math.hypot(dx, dy)
            if d_xy > 0.05:
                step = min(0.03, d_xy * 0.30)
                nx = round(x + dx / d_xy * step, 4)
                ny = round(y + dy / d_xy * step, 4)
        nz = round(z + 0.03, 4)
        new_q = None
        if quat is not None and len(quat) == 4:
            R = _quat_wxyz_to_rot(quat)
            rz = math.radians(18.0)
            cz, sz = math.cos(rz), math.sin(rz)
            Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
            new_q = [round(v, 5) for v in _rot_to_quat_wxyz(Rz @ R)]
        return ([nx, ny, nz], new_q, "pull_xy_z+30mm_yaw+18"), None

    def move_to(
        self,
        arm: str,
        xyz: Sequence[float],
        *,
        quat: Sequence[float] | None = None,
        gripper: float | None = None,
        substeps: int = 20,
        speed: float | None = None,
        path: str | None = None,
        auto_escape: bool = True,
    ) -> dict[str, Any]:
        """Move wrist EEF directly to `xyz` (metres). Prefer `move_tcp()` unless commanding wrist EEF explicitly."""
        del speed, path
        if self.done:
            return {"arm": arm, "planned": True, "reached": True, "terminated": True}
        clamped_sub = max(1, min(int(substeps), 40))
        kw: dict[str, Any] = {"arm": str(arm), "xyz": [float(v) for v in xyz], "substeps": clamped_sub}
        if quat is not None:
            kw["quat"] = [float(v) for v in quat]
        if gripper is not None:
            kw["gripper"] = float(gripper)
        t_plan0 = time.monotonic()
        raw_p = self._exec_tool("move_to", kw)
        t_plan_s = time.monotonic() - t_plan0
        p = self._step_result(raw_p)
        planned = str(p.get("plan_status", "")) == "Success" and p.get("success") is not False
        ik_escaped: str | None = None
        hint_msg: str | None = None
        if (not planned) and auto_escape and not self.done:
            if t_plan_s >= 6.0:
                # Anti-hang guard: if primary cuRobo already stalled >= 6s (e.g. handover_mic collision),
                # DO NOT stack another slow cuRobo call! Return fast with actionable escape hint.
                self._ik_escape_skipped_slow += 1
                hint_msg = (
                    f"cuRobo plan_failed slowly ({t_plan_s:.1f}s) for arm='{arm}' target={[round(float(v), 3) for v in xyz]}; "
                    "skipped escape to prevent timeout. Raise z +0.05m, pull closer to arm's x-side, call robo.home(other_arm), or relax yaw!"
                )
            else:
                cand, hint_msg = self._build_ik_escape(str(arm), xyz, quat)
                if cand is not None:
                    self._ik_escape_attempts += 1
                    esc_xyz, esc_q, tag_c = cand
                    kw_esc = dict(kw)
                    kw_esc["xyz"] = esc_xyz
                    if esc_q is not None:
                        kw_esc["quat"] = esc_q
                    raw_e = self._exec_tool("move_to", kw_esc)
                    pe = self._step_result(raw_e)
                    if str(pe.get("plan_status", "")) == "Success" and pe.get("success") is not False:
                        p = pe
                        planned = True
                        ik_escaped = tag_c
                        self._ik_escape_successes += 1
                        self._cell_flags.pop("phys_fail", None)
                    else:
                        hint_msg = (
                            f"cuRobo plan_failed even after escape ({tag_c}) for arm='{arm}' target={[round(float(v), 3) for v in xyz]}. "
                            "Raise z +0.05m, pull closer to arm's x-side, call robo.home(other_arm) to clear collisions, or adjust yaw."
                        )
        dist = float(p.get("final_dist_m", math.inf))
        st = self.state()
        if not math.isfinite(dist):
            eef_now = st[str(arm)]["eef_pos"]
            dist = math.sqrt(sum((float(eef_now[i]) - float(xyz[i])) ** 2 for i in range(3)))
        reached = bool((planned and dist <= _REACH_TOL_M) or self.done)
        # Never re-flag `phys_fail` when `ik_escape` already succeeded (shifted target is expected >8cm from unescaped xyz)!
        if (not planned) or ((not reached) and (not ik_escaped) and dist > 0.08):
            self._cell_flags["phys_fail"] = True
        out_d: dict[str, Any] = {
            "arm": str(arm),
            "target_eef_xyz": [round(float(v), 4) for v in xyz],
            "final_eef_pos": st[str(arm)]["eef_pos"],
            "final_tcp_pos": st[str(arm)]["tcp_pos"],
            "final_dist_m": round(dist, 4) if math.isfinite(dist) else None,
            "planned": planned,
            "reached": reached,
            "stop_reason": str(p.get("stop_reason") or ("plan_failed" if not planned else "completed")),
            "terminated": bool(self.done),
            "truncated": bool(self._truncated),
        }
        if ik_escaped:
            out_d["ik_escaped"] = ik_escaped
        if hint_msg:
            out_d["hint"] = hint_msg
        return out_d

    def move_tcp(
        self,
        arm: str,
        tcp_xyz: Sequence[float],
        *,
        quat: Sequence[float] | None = None,
        gripper: float | None = None,
        substeps: int = 20,
        speed: float | None = None,
        path: str | None = None,
    ) -> dict[str, Any]:
        """Move gripper TCP centre to `tcp_xyz` (automatically applies `EEF_TO_TCP_M = 0.12m` offset!)."""
        eef_xyz = self.tcp_to_eef(arm, tcp_xyz, quat=quat)
        # If open-gripper move_tcp targets directly above/onto a recently located tabletop object,
        # bind that exact tabletop surface point into Layer 3 NCC (with 3D EEF cone self-occlusion freeze!).
        mid = 0
        cur_g = float((self._last_state.get(str(arm)) or {}).get("gripper", 0.0))
        eff_g = float(gripper) if gripper is not None else cur_g
        g_open = eff_g >= 0.45
        best_obj: list[float] | None = None
        if g_open and self._recent_located_xyzs and not self.done:
            tx, ty = float(tcp_xyz[0]), float(tcp_xyz[1])
            best_dxy = 0.085
            for ox, oy, oz in reversed(self._recent_located_xyzs):
                dxy = math.hypot(tx - ox, ty - oy)
                if dxy < best_dxy:
                    best_dxy = dxy
                    best_obj = [ox, oy, oz]
            if best_obj is not None:
                mid = self._set_active_move(arm, best_obj, was_holding=False)
        try:
            # For long open-gripper approaches (>18cm) toward a bound tabletop object, split into
            # 2 smooth segments so the 10 Hz Code-as-Guard thread gets an unoccluded mid-approach
            # RGB frame while sub_env.lock is released (before entering the 16cm self-occlusion cone)!
            cur_tcp = (self._last_state.get(str(arm)) or {}).get("tcp_pos")
            did_split = False
            if mid and cur_tcp is not None and len(cur_tcp) >= 3 and not self.done:
                cur_d = math.sqrt(sum((float(tcp_xyz[i]) - float(cur_tcp[i])) ** 2 for i in range(3)))
                if cur_d >= 0.18:
                    did_split = True
                    mid_tcp = [
                        float(cur_tcp[i]) + 0.50 * (float(tcp_xyz[i]) - float(cur_tcp[i]))
                        for i in range(3)
                    ]
                    mid_eef = self.tcp_to_eef(arm, mid_tcp, quat=quat)
                    sub1 = max(6, int(substeps) // 2)
                    sub2 = max(6, int(substeps) - sub1)
                    self.move_to(arm, mid_eef, quat=quat, gripper=gripper, substeps=sub1, speed=speed, path=path)
                    # Briefly yield sub_env.lock so 10 Hz Code-as-Guard inspects the fresh midpoint frame
                    time.sleep(0.16)
                    self._check_cancel()
                    res = self.move_to(arm, eef_xyz, quat=quat, gripper=gripper, substeps=sub2, speed=speed, path=path)
            if not did_split:
                res = self.move_to(arm, eef_xyz, quat=quat, gripper=gripper, substeps=substeps, speed=speed, path=path)
        finally:
            if mid:
                self._clear_active_move(arm, mid)
        res["target_tcp_xyz"] = [round(float(v), 4) for v in tcp_xyz]
        return res

    def home(
        self,
        arm: str | None = None,
        *,
        gripper: float | None = None,
        substeps: int = 20,
        speed: float | None = None,
        path: str | None = None,
    ) -> dict[str, Any]:
        """Return one arm (`'left'` or `'right'`) or both arms (`arm=None`) to their step-0 home pose."""
        del speed, path
        if not self.done:
            self._emit_pre_end_lookahead(f"home({arm or 'both'}) retracting clear")
        if arm is None:
            out: dict[str, Any] = {}
            for a in ("left", "right"):
                if not self.done and a in self._home_pose:
                    pos, quat = self._home_pose[a]
                    out[a] = self.move_to(a, pos, quat=quat, gripper=gripper, substeps=substeps)
            out["terminated"] = bool(self.done)
            return out
        a = str(arm)
        if a not in self._home_pose:
            return {"arm": a, "planned": False, "reached": False, "error": f"unknown arm {a!r}"}
        pos, quat = self._home_pose[a]
        return self.move_to(a, pos, quat=quat, gripper=gripper, substeps=substeps)

    def move_both(
        self,
        *,
        left_tcp: Sequence[float] | None = None,
        right_tcp: Sequence[float] | None = None,
        left_quat: Sequence[float] | None = None,
        right_quat: Sequence[float] | None = None,
        left_gripper: float | None = None,
        right_gripper: float | None = None,
        substeps: int = 18,
        speed: float | None = None,
        path: str | None = None,
    ) -> dict[str, Any]:
        """Convenience wrapper moving left and right TCPs sequentially with collision-aware cuRobo."""
        del speed, path
        out: dict[str, Any] = {}
        if left_tcp is not None and not self.done:
            out["left"] = self.move_tcp("left", left_tcp, quat=left_quat, gripper=left_gripper, substeps=substeps)
        if right_tcp is not None and not self.done:
            out["right"] = self.move_tcp("right", right_tcp, quat=right_quat, gripper=right_gripper, substeps=substeps)
        out["terminated"] = bool(self.done)
        return out

    def rotate_wrist(self, arm: str, delta_yaw_deg: float, *, gripper: float | None = None, substeps: int = 20) -> dict[str, Any]:
        kw: dict[str, Any] = {"arm": str(arm), "delta_yaw_deg": float(delta_yaw_deg), "substeps": max(1, min(int(substeps), 40))}
        if gripper is not None:
            kw["gripper"] = float(gripper)
        raw_p = self._exec_tool("rotate_wrist", kw)
        p = self._step_result(raw_p)
        planned = str(p.get("plan_status", "")) == "Success" and p.get("success") is not False
        if not planned:
            self._cell_flags["phys_fail"] = True
        return {"arm": str(arm), "planned": planned, "stop_reason": p.get("stop_reason"), "terminated": bool(self.done)}

    def set_gripper(self, arm: str, val: float, steps: int = 10) -> dict[str, Any]:
        p = self._exec_tool("set_gripper", {"arm": str(arm), "val": float(val), "steps": max(1, min(int(steps), 40))})
        return {"arm": str(arm), "val": float(val), "stop_reason": p.get("stop_reason"), "terminated": bool(self.done)}

    def release(self, arm: str, val: float = 1.0, steps: int = 10) -> dict[str, Any]:
        p = self._exec_tool("release", {"arm": str(arm), "val": float(val), "steps": max(1, min(int(steps), 40))})
        if not self.done:
            self._emit_pre_end_lookahead(f"release({arm}) completed")
        return {"arm": str(arm), "val": float(val), "stop_reason": p.get("stop_reason"), "terminated": bool(self.done)}

    def pick_and_lift(
        self,
        arm: str,
        obj_xyz: Sequence[float],
        *,
        quat: Sequence[float] | None = None,
        yaw_deg: float = 0.0,
        hover_dz: float = 0.12,
        lift_dz: float = 0.14,
        grasp_dz: float = 0.0,
    ) -> dict[str, Any]:
        """Compound TCP pick: open -> top-down hover -> descend -> close -> Pre-End -> lift."""
        q = list(quat) if quat is not None else self.top_down_quat(arm, yaw_deg=yaw_deg)
        x, y, z = float(obj_xyz[0]), float(obj_xyz[1]), float(obj_xyz[2]) + float(grasp_dz)
        if self._table_z is not None:
            z = max(z, self._table_z + 0.012)
        self.set_gripper(arm, self.OPEN, steps=8)
        mid = self._set_active_move(arm, [x, y, z], was_holding=False)
        try:
            r_hov = self.move_tcp(arm, [x, y, z + float(hover_dz)], quat=q, gripper=self.OPEN, substeps=16)
            if not r_hov.get("planned") or self.done:
                return {"arm": arm, "planned": bool(r_hov.get("planned")), "stage": "hover", "hint": r_hov.get("hint"), "terminated": bool(self.done)}
            r_desc = self.move_tcp(arm, [x, y, z], quat=q, gripper=self.OPEN, substeps=10)
            if not r_desc.get("planned"):
                return {"arm": arm, "planned": False, "stage": "descend", "hint": r_desc.get("hint"), "terminated": bool(self.done)}
        finally:
            self._clear_active_move(arm, mid)
        self.set_gripper(arm, self.CLOSE, steps=10)
        if not self.done:
            self._emit_pre_end_lookahead(f"pick_and_lift({arm}) lifting clear")
        r_lift = self.move_tcp(arm, [x, y, z + float(lift_dz)], quat=q, gripper=self.CLOSE, substeps=14)
        return {
            "arm": arm,
            "planned": bool(r_lift.get("planned")),
            "reached": bool(r_lift.get("reached")),
            "tcp_pos": r_lift.get("final_tcp_pos"),
            "terminated": bool(self.done),
            "note": "RoboTwin gripper is command-only; visually confirm hold with wrist/head image if unsure.",
        }

    def place_and_retract(
        self,
        arm: str,
        target_xyz: Sequence[float],
        *,
        quat: Sequence[float] | None = None,
        hover_dz: float = 0.12,
        retract_dz: float = 0.12,
    ) -> dict[str, Any]:
        x, y, z = float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])
        q = list(quat) if quat is not None else self.state()[arm]["eef_quat"]
        r_hov = self.move_tcp(arm, [x, y, z + float(hover_dz)], quat=q, gripper=self.CLOSE, substeps=16)
        if not r_hov.get("planned") or self.done:
            return {"arm": arm, "planned": bool(r_hov.get("planned")), "stage": "hover", "hint": r_hov.get("hint"), "terminated": bool(self.done)}
        r_desc = self.move_tcp(arm, [x, y, z], quat=q, gripper=self.CLOSE, substeps=10)
        self.release(arm, val=self.OPEN, steps=8)
        if not self.done:
            self._emit_pre_end_lookahead(f"place_and_retract({arm}) retracting clear")
            self.move_tcp(arm, [x, y, z + float(retract_dz)], quat=q, gripper=self.OPEN, substeps=14)
        return {"arm": arm, "planned": bool(r_desc.get("planned")), "terminated": bool(self.done)}

    def pull_articulated(
        self,
        arm: str,
        handle_xyz: Sequence[float],
        pull_dir: Sequence[float],
        *,
        dist_m: float = 0.18,
        steps_n: int = 4,
        quat: Sequence[float] | None = None,
        approach_m: float = 0.06,
        grip_close: bool = True,
    ) -> dict[str, Any]:
        """Incremental linear pull along `pull_dir` for cabinet drawers/doors (prevents single-shot cuRobo stall!)."""
        self._pull_articulated_calls += 1
        hx, hy, hz = [float(v) for v in handle_xyz[:3]]
        dx, dy, dz = [float(v) for v in pull_dir[:3]]
        dn = math.sqrt(dx * dx + dy * dy + dz * dz)
        if dn < 1e-6:
            return {"ok": False, "error": "pull_dir must be non-zero"}
        ux, uy, uz = dx / dn, dy / dn, dz / dn
        q = list(quat) if quat is not None else self.state()[arm]["eef_quat"]
        pre = [hx + ux * float(approach_m), hy + uy * float(approach_m), hz + uz * float(approach_m)]
        self.set_gripper(arm, self.OPEN, steps=6)
        r0 = self.move_tcp(arm, pre, quat=q, gripper=self.OPEN, substeps=14)
        if not r0.get("planned") or self.done:
            return {"ok": bool(self.done), "stage": "approach", "pulled_m": 0.0, "last": r0}
        r1 = self.move_tcp(arm, [hx, hy, hz], quat=q, gripper=self.OPEN, substeps=10)
        if not r1.get("planned") or self.done:
            return {"ok": bool(self.done), "stage": "engage", "pulled_m": 0.0, "last": r1}
        if grip_close:
            self.set_gripper(arm, self.CLOSE, steps=10)
        start_tcp = list(self.state()[arm]["tcp_pos"])
        n = max(1, min(10, int(steps_n)))
        stalled = 0
        prev_tcp = start_tcp
        last_r = r1
        g_cmd = self.CLOSE if grip_close else self.OPEN
        for k in range(1, n + 1):
            if self.done:
                break
            d_k = float(dist_m) * (float(k) / float(n))
            tgt = [hx + ux * d_k, hy + uy * d_k, hz + uz * d_k]
            last_r = self.move_tcp(arm, tgt, quat=q, gripper=g_cmd, substeps=10)
            cur_tcp = list(last_r.get("final_tcp_pos") or self.state()[arm]["tcp_pos"])
            prog = math.sqrt(sum((cur_tcp[i] - prev_tcp[i]) ** 2 for i in range(3)))
            prev_tcp = cur_tcp
            if not last_r.get("planned") or prog < 0.004:
                stalled += 1
                if stalled >= 2:
                    break
            else:
                stalled = 0
        total_pulled = math.sqrt(sum((prev_tcp[i] - start_tcp[i]) ** 2 for i in range(3)))
        if grip_close and not self.done:
            self.release(arm, val=self.OPEN, steps=8)
        return {
            "ok": bool(total_pulled >= 0.04 or self.done),
            "pulled_m": round(total_pulled, 4),
            "final_tcp_pos": prev_tcp,
            "stalled": stalled >= 2,
            "terminated": bool(self.done),
        }


ROBOTWIN_TOOL_MANUAL = """You are Galbot-RUA controlling a dual-arm Aloha-Agilex robot in RoboTwin 2.0 (SAPIEN + cuRobo) via the `python`, `commit_stage`, and `finish` tools.

## Environment & Coordinate Conventions
- World frame: x runs across the table (`left` arm at negative x, appears LEFT in `head`; `right` arm at positive x, appears RIGHT in `head`), +y points away from the robot toward the far edge of the table, +z UP. Units: metres & degrees/radians.
- Orientations: unit quaternions **`[w, x, y, z]`**. Use `robo.top_down_quat(arm, yaw_deg=...)` or `robo.quat_from_euler(pitch_deg, yaw_deg, roll_deg)`.
- **EEF vs TCP (CRITICAL!)**: `move_to(arm, eef_xyz)` targets the wrist link, whereas the gripper centre (TCP) sits `0.12 m` ahead along `approach`. **ALWAYS prefer `robo.move_tcp(arm, tcp_xyz, quat=...)`** (or `pick_and_lift` / `place_and_retract`), which automatically converts TCP -> EEF for you!
- Gripper: `robo.OPEN = 1.0`, `robo.CLOSE = 0.0`. Note: RoboTwin's gripper value is a commanded position, NOT a force/contact sensor — confirm grasps via `robo.show("left_wrist")` / `robo.show("right_wrist")` or `robo.show("head")` after lifting!
- Cameras: `head` (320x240 global view — primary), `left_wrist` (320x240), `right_wrist` (320x240).

## `robo` Python API (persistent namespace with `np`, `math`, `cv2`, `json`)
- `robo.state(step=-1)` -> dict `{task, table_z, left: {eef_pos, eef_quat, tcp_pos, approach, eef_yaw_deg, gripper}, right: {...}, eval_success, actions_left, terminated, truncated}`.
- `robo.locate(prompt, camera='head', min_score=0.2, z_band=None)` -> `LocateResult(found, xyz, top_z, min_xyz, max_xyz, pixel_rc, score)` via SAM 3.1 + native calibrated metric depth!
- `robo.sample_world_xyz(view, pixels)` / `robo.query_world_map(view, bbox)` -> direct calibrated 3D queries on `head`/`left_wrist`/`right_wrist`.
- `robo.image(camera='head')` / `robo.world_map(camera='head')` / `robo.depth(camera='head')` / `robo.render()`.
- `robo.show(camera='head')` -> attach `head`, `left_wrist`, or `right_wrist` image to tool output.
- `robo.top_down_quat(arm, yaw_deg=0.0)` / `robo.quat_from_euler(pitch_deg, yaw_deg, roll_deg)` -> `[w, x, y, z]`.
- `robo.move_tcp(arm, tcp_xyz, quat=None, gripper=None, substeps=20)` -> collision-aware cuRobo TCP motion (`gripper=None` keeps current hold). Check `res["planned"]` and `res["reached"]` — if `planned=False`, adjust height/approach/other arm; never repeat an identical failed target!
- `robo.move_to(arm, eef_xyz, quat=None, gripper=None, substeps=20)` / `robo.move_both(left_tcp=..., right_tcp=...)` / `robo.home(arm=None, gripper=None, substeps=20)` (park one or both arms back to step-0 clearance).
- `robo.rotate_wrist(arm, delta_yaw_deg, gripper=None, substeps=20)` -> rotate wrist with clearance.
- `robo.set_gripper(arm, robo.OPEN | robo.CLOSE, steps=10)` / `robo.release(arm, val=1.0, steps=10)`.
- `robo.locate_many([p1, p2, ...], camera='head')` -> batch-locate multiple objects against ONE cached RGB + world_map snapshot (fast Turn 0 localization!).
- `robo.zoom(camera='head', row=120, col=160, scale=2.5)` -> attach zoomed high-res crop around `(row, col)` to tool output (0 sim steps).
- `robo.pick_and_lift(arm, obj_xyz, quat=None, yaw_deg=0.0, hover_dz=0.12, lift_dz=0.14, grasp_dz=0.0)`.
- `robo.place_and_retract(arm, target_xyz, quat=None, hover_dz=0.12, retract_dz=0.12)`.
- `robo.pull_articulated(arm, handle_xyz, pull_dir, dist_m=0.18, steps_n=4, quat=None)` -> smooth multi-chunk cabinet/drawer pull with stall detection (use on cabinet drawers/doors instead of single long pulls!).
- `robo.best_arm(xyz)` -> `'left'` if `x < 0` else `'right'` (never cross midline!).
- `robo.done` -> True immediately once RoboTwin's native `eval_success` predicate fires.

## High-SR Execution Strategy
1. Choose the arm on the same x-side as the object (`x < 0` -> `left`, `x > 0` -> `right`) unless the instruction requires a specific arm or handover. Keep the inactive arm clear of the workspace to avoid cuRobo collisions.
2. On Turn 0, locate all relevant objects (`robo.locate(...)` + `world_map` fallback) in `# @stage 1` and immediately execute your first pick/approach in `# @stage 2`.
3. `locate().xyz` is the visible top surface — for grasping, target `z = max(table_z + 0.015, obj.xyz[2] - 0.01)` (or object mid-height) with `top_down_quat(arm, yaw_deg=...)` aligned to the object's narrow axis!
4. If cuRobo returns `planned=False`, raise `z` by `+0.04..0.08m`, move the other arm clear (`robo.home(other_arm)`), or adjust orientation slightly before retrying.
5. For multi-object tasks (3+ objects) or transparent/low-contrast objects where `locate()` returns `found=False`, extract non-table clusters directly from `world_map[..., 2] > table_z + 0.015`, align the gripper jaws perpendicular to the object's long axis, and budget ~10–15 turns per object so all objects complete well within the turn limit.
6. Once `robo.done` is True, stop immediately (or call `finish(status="success")`).
"""


class RoboTwinLiveAdapter(BaseBenchLiveAdapter):
    """LiveHostAdapter for RoboTwin 2.0 via RPent `env_only=True` + shared SAM 3.1 socket."""

    backend_name = "robotwin"
    primary_camera = "head"
    supports_demos = False
    default_enable_mid_flight_drop_watchdog = False  # RoboTwin gripper is command-only

    def __init__(
        self,
        *,
        task: str,
        suite: str,
        seed: int,
        toolkit: Any,
        daemons: Sequence[Any],
        sam3_client: RemoteSam3Client | None = None,
        step_limit: int = 10000,
    ) -> None:
        robo = RoboTwinRobot(toolkit, sam3_client=sam3_client, step_limit=step_limit)
        st0 = robo.state(0)
        instruction = st0.get("task") or f"{task} ({suite})"
        super().__init__(
            task_name=task,
            instruction=instruction,
            seed=seed,
            robo=robo,
            daemons=daemons,
        )
        self.suite = str(suite)
        self._toolkit = toolkit

    @property
    def capability(self) -> CapabilitySpec:
        base = robotwin_capability()
        return CapabilitySpec(**{**base.__dict__, "primary_camera": "head", "cameras": ("head", "left_wrist", "right_wrist")})

    def audit_camera_order(self) -> list[tuple[str, str]]:
        return [("head", "head.png"), ("left_wrist", "left_wrist.png"), ("right_wrist", "right_wrist.png")]

    def execute_direct_eef(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        if tool_name != "act_eef_dual":
            return {"ok": False, "error": f"RoboTwin Direct-EEF only supports 'act_eef_dual', got {tool_name!r}"}
        l_cfg = args.get("left") or {}
        r_cfg = args.get("right") or {}
        explicit_steps = int(args["steps"]) if args.get("steps") else None
        try:
            st = getattr(self.robo, "_last_state", None) or (self.robo.state() if hasattr(self.robo, "state") else {})
            out: dict[str, Any] = {}
            moved_any = False
            for side, cfg in (("left", l_cfg), ("right", r_cfg)):
                pos = cfg.get("position")
                quat = cfg.get("quaternion_wxyz")
                grip = 0.0 if bool(cfg.get("gripper_closed")) else 1.0
                cur = st.get(side) or {}
                cur_p = cur.get("tcp_pos")
                cur_q = cur.get("tcp_quat")
                cur_g = cur.get("gripper")
                dist_m = (
                    math.dist([float(v) for v in pos[:3]], [float(v) for v in cur_p[:3]])
                    if (pos is not None and cur_p is not None)
                    else 0.15
                )
                rot_rad = 0.0
                if isinstance(quat, (list, tuple)) and len(quat) == 4 and isinstance(cur_q, (list, tuple)) and len(cur_q) == 4:
                    q1 = [float(v) for v in quat]
                    q0 = [float(v) for v in cur_q]
                    n1 = math.sqrt(sum(v * v for v in q1))
                    n0 = math.sqrt(sum(v * v for v in q0))
                    if n1 > 1e-8 and n0 > 1e-8:
                        dot = abs(sum((a / n1) * (b / n0) for a, b in zip(q1, q0)))
                        rot_rad = 2.0 * math.acos(min(1.0, max(0.0, dot)))
                pos_changed = (pos is not None) and (cur_p is None or dist_m >= 0.0025)
                quat_changed = (isinstance(quat, (list, tuple)) and len(quat) == 4) and (cur_q is None or rot_rad >= math.radians(3.0))
                grip_changed = cur_g is None or abs(float(grip) - float(cur_g)) >= 0.15
                if pos_changed or quat_changed or grip_changed:
                    sub = explicit_steps if explicit_steps is not None else max(5, int(round(max(dist_m * 40.0, rot_rad * 12.0))))
                    out[side] = self.robo.move_tcp(side, pos, quat=quat, gripper=grip, substeps=sub)
                    moved_any = True
            if not moved_any:
                out["right"] = self.robo.move_tcp(
                    "right", r_cfg.get("position"), quat=r_cfg.get("quaternion_wxyz"),
                    gripper=(0.0 if bool(r_cfg.get("gripper_closed")) else 1.0),
                    substeps=(explicit_steps if explicit_steps is not None else 2),
                )
            return {"ok": True, "result": out}
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    def tool_reference_markdown(self) -> str:
        return ROBOTWIN_TOOL_MANUAL

    def is_done_early(self) -> tuple[bool, str]:
        if self.robo.done:
            return (True, "robotwin_eval_success")
        if self.robo._truncated:
            return (True, "robotwin_budget_exhausted")
        return (False, "")

    def latest_frames(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for cam in ("head", "left_wrist", "right_wrist"):
            try:
                out[cam] = self.robo.image(cam, step=-1)
            except Exception:
                pass
        return out

    def state_snapshot(self) -> dict[str, Any]:
        st = self.robo._last_state or self.robo.state()
        return {
            "task": self.task_name,
            "seed": self.seed,
            "backend": self.backend_name,
            "instruction": self.instruction,
            "steps_used": self.robo._steps_counter(),
            "step_limit": self.robo._step_limit,
            "table_z": st.get("table_z"),
            "actions_left": st.get("actions_left"),
            "arms": {
                "left": {
                    "xyz": st["left"]["tcp_pos"],
                    "quat": st["left"].get("tcp_quat"),
                    "eef_yaw_deg": st["left"].get("eef_yaw_deg"),
                    "approach": st["left"].get("approach"),
                    "gripper": st["left"]["gripper"],
                },
                "right": {
                    "xyz": st["right"]["tcp_pos"],
                    "quat": st["right"].get("tcp_quat"),
                    "eef_yaw_deg": st["right"].get("eef_yaw_deg"),
                    "approach": st["right"].get("approach"),
                    "gripper": st["right"]["gripper"],
                },
            },
            "episode_over": bool(self.robo.done or self.robo._truncated),
            "verdict": dict(self._verdict or {}),
            "iter4_stats": self.robo.rt_stats(),
        }

    def active_moves(self) -> dict[str, dict[str, Any]]:
        return self.robo.get_active_moves()

    def project_world_to_pixel(self, xyz: Sequence[float]) -> tuple[float, float] | None:
        wm = None
        for (cam, _st), arr in reversed(list(self.robo._wm_cache.items())):
            if cam == self.primary_camera:
                wm = arr
                break
        if wm is None:
            try:
                wm = self.robo.world_map(self.primary_camera, step=-1)
            except Exception:
                return None
        if wm is None or wm.ndim != 3 or wm.shape[2] < 3:
            return None
        pt = np.asarray([float(xyz[0]), float(xyz[1]), float(xyz[2])], dtype=np.float32)
        sub = wm[::4, ::4, :3]
        d2 = np.sum((sub - pt) ** 2, axis=-1)
        d2 = np.where(np.isfinite(d2), d2, np.inf)
        idx = int(np.argmin(d2))
        if not math.isfinite(float(d2.flat[idx])) or float(d2.flat[idx]) > 0.008:
            return None
        sr, sc = divmod(idx, sub.shape[1])
        return (float(sr * 4), float(sc * 4))

    def probe_pixel(self, camera: str, u: int, v: int, with_sam: bool = True) -> dict[str, Any]:
        try:
            res = self.robo.sample_world_xyz(camera, [[v, u]])
            s = (res.get("samples") or [{}])[0]
            return {"camera": camera, "u": int(u), "v": int(v), "xyz_m": s.get("xyz"), "source": "world_map"}
        except Exception as exc:
            return {"camera": camera, "u": int(u), "v": int(v), "xyz_m": None, "raw_error": str(exc)}

    def finish(self) -> dict[str, Any]:
        ok = bool(self.robo.done)
        self._verdict = {
            "finished": True,
            "success": ok,
            "score": 100.0 if ok else 0.0,
            "reason": "robotwin_eval_success" if ok else "not_solved",
        }
        return dict(self._verdict)

    @classmethod
    def boot(
        cls,
        *,
        task: str,
        suite: str = "demo_randomized",
        seed: int = 100000,
        out_dir: Path,
        rpent_root: str,
        robotwin_assets_path: str | None = None,
        sam3_socket: str | None = None,
        cuda_device: int | None = None,
        max_episode_steps: int = 10000,
        env_endpoint: str | None = None,
    ) -> "RoboTwinLiveAdapter":
        root = str(Path(rpent_root).expanduser().resolve())
        if root not in sys.path:
            sys.path.insert(0, root)
        from robots.robotwin.robot_spec import get_robot_spec
        from robots.robotwin.toolkit import RoboTwinToolkit
        from rpent.dashboard.events import NullDashboardEventSink
        from rpent.memory import MemoryManager
        from rpent.utils.logging import init_output_dir

        if env_endpoint:
            from rpent.utils.rpc import make_rpc_client

            make_rpc_client(env_endpoint).call(
                "env.reconfigure",
                kwargs={
                    "task_name": str(task),
                    "task_config": str(suite),
                    "seed": int(seed),
                    "max_episode_steps": int(max_episode_steps),
                },
                timeout_s=240.0,
            )

        out_dir = Path(out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        init_output_dir(out_dir, verbose=False)
        memory_dir = out_dir / "_memory"
        memory_dir.mkdir(exist_ok=True)
        (memory_dir / "MEMORY.md").touch()
        events = NullDashboardEventSink()
        args = Namespace(
            task_name=task,
            task_config=suite,
            seed=int(seed),
            max_episode_steps=int(max_episode_steps),
            robotwin_assets_path=robotwin_assets_path or os.environ.get("ROBOTWIN_ASSETS_PATH"),
            vla_model_path=None,
            lingbot_robot_config=None,
            env_endpoint=env_endpoint,
            vla_endpoint=None,
            cuda_device=cuda_device,
            env_cuda_device=None,
            vla_cuda_device=None,
            memory_dir=str(memory_dir),
            output_dir=str(out_dir),
        )
        spec = get_robot_spec()
        daemons, runtime_kwargs = spec.init_runtime(args, out_dir, events, {"env"})
        runtime_kwargs.setdefault("model", None)
        try:
            toolkit = RoboTwinToolkit(
                runtime_kwargs=runtime_kwargs,
                dashboard_events=events,
                memory=MemoryManager(root=memory_dir),
            )
        except BaseException:
            for d in reversed(daemons):
                with contextlib.suppress(Exception):
                    d.stop()
            raise
        tag = f"{task}_{suite.replace('demo_', '')}_s{seed}"
        sam3 = RemoteSam3Client(sam3_socket, task=f"robotwin:{task}", case_id=tag) if sam3_socket else None
        ad = cls(
            task=task,
            suite=suite,
            seed=seed,
            toolkit=toolkit,
            daemons=daemons,
            sam3_client=sam3,
            step_limit=max_episode_steps,
        )
        ad._env_endpoint = env_endpoint or extract_rpc_base_url(runtime_kwargs)
        return ad
