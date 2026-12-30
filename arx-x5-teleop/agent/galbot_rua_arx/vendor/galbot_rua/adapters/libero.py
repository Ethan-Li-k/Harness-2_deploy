"""v3.9-E LiveHostAdapter & Robot API for LIBERO-PRO (RPent env_only=True + Remote SAM 3.1, 0 VLA)."""
from __future__ import annotations

from argparse import Namespace
import contextlib
import io
import math
import os
from pathlib import Path
import sys
import threading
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
    libero_capability,
    project_mask_to_xyz,
)

MAX_PLANAR_STEP_M = 0.28  # Safely below RPent's 0.30m hard OSC cap to prevent IK flips
KEEP = "keep"


def _quat_to_matrix_xyzw(q: Sequence[float]) -> list[list[float]]:
    x, y, z, w = (float(v) for v in q)
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


class LiberoProRobot:
    """High-precision Python `robo` facade over RPent `LiberoToolkit` + shared SAM 3.1 (0 VLA)."""

    OPEN: float = -1.0
    CLOSE: float = 1.0
    KEEP: str = KEEP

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
        self._last_gripper: float = -1.0
        self._cell_images: list[tuple[str, bytes]] = []
        self._cell_flags: dict[str, Any] = {}
        self._action_steps = 0
        self._terminated = False
        self._truncated = False
        self._last_state: dict[str, Any] = {}
        self._table_z: float | None = None
        self._pre_end_cb: Any = None
        self._pre_end_fired_in_cell: bool = False
        # Iter L1/L2 telemetry (verified in 6-question audit!)
        self._local_regrasps: int = 0
        self._local_regrasp_hits: int = 0
        self._pre_end_emits: int = 0
        self._locate_many_calls: int = 0
        self._zoom_calls: int = 0
        self._frame_cache: dict[tuple[str, str, int], np.ndarray] = {}
        self._wm_cache: dict[tuple[str, str, int], np.ndarray] = {}
        self._active_move_lock = threading.Lock()
        self._active_moves: dict[str, dict[str, Any]] = {}
        self._move_seq: int = 0
        self._init_step0()

    def get_active_moves(self) -> dict[str, dict[str, Any]]:
        with self._active_move_lock:
            return {k: dict(v) for k, v in self._active_moves.items()}

    def _set_active_move(self, target_xyz: Sequence[float], *, was_holding: bool = False) -> int:
        with self._active_move_lock:
            self._move_seq += 1
            mid = self._move_seq
            self._active_moves["right"] = {
                "move_id": mid,
                "target_xyz": [float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])],
                "was_holding": bool(was_holding),
            }
            return mid

    def _clear_active_move(self, mid: int) -> None:
        with self._active_move_lock:
            cur = self._active_moves.get("right")
            if cur is not None and cur.get("move_id") == mid:
                self._active_moves.pop("right", None)

    def lib_stats(self) -> dict[str, int]:
        return {
            "local_regrasps": int(self._local_regrasps),
            "local_regrasp_hits": int(self._local_regrasp_hits),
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
            rgb = self.image("agentview", resolution="high", step=-1)
            if self._pre_end_cb(rgb=rgb, camera="agentview", note=note):
                self._pre_end_fired_in_cell = True
                self._pre_end_emits += 1
        except Exception:
            pass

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

    def _steps_counter(self) -> int:
        latest = 0
        try:
            st_obj = getattr(self._toolkit, "state", None)
            if st_obj is not None and getattr(st_obj, "latest_step", None) is not None:
                latest = int(st_obj.latest_step)
        except Exception:
            latest = 0
        return max(int(self._action_steps), latest)

    def _exec_tool(self, name: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        self._check_cancel()
        res = self._toolkit.execute_tool(name, kwargs)
        payload = res.result if hasattr(res, "result") else res
        if not isinstance(payload, dict):
            payload = {"result": payload}
        if payload.get("terminated") or self._toolkit_solved():
            self._terminated = True
            self._cell_flags["terminal"] = True
        if payload.get("truncated"):
            self._truncated = True
        steps_used = payload.get("steps_used") or payload.get("env_steps") or payload.get("n_steps") or payload.get("steps") or 0
        if isinstance(steps_used, (int, float)) and steps_used > 0:
            self._action_steps += int(steps_used)
        return payload

    def _toolkit_solved(self) -> bool:
        try:
            if hasattr(self._toolkit, "solved") and callable(self._toolkit.solved):
                return bool(self._toolkit.solved())
        except Exception:
            pass
        return bool(self._terminated)

    def _init_step0(self) -> None:
        st = self.state(0)
        self._last_state = st
        try:
            wm = self.world_map("agentview", resolution="high", step=0)
            zs = wm[..., 2]
            finite = zs[np.isfinite(zs) & (zs > 0.5) & (zs < 1.2)]
            if len(finite) > 100:
                self._table_z = float(np.median(finite))
        except Exception:
            self._table_z = None

    @property
    def done(self) -> bool:
        return bool(self._terminated or self._toolkit_solved())

    @property
    def table_z(self) -> float | None:
        return self._table_z

    def state(self, step: int = -1) -> dict[str, Any]:
        payload = self._exec_tool("view_env_state", {"step": int(step)})
        raw = payload.get("state") or {}
        pos = [float(v) for v in raw.get("robot0_eef_pos", (0.0, 0.0, 0.0))]
        quat = [float(v) for v in raw.get("robot0_eef_quat", (0.0, 0.0, 0.0, 1.0))]
        qpos = [float(v) for v in raw.get("robot0_gripper_qpos", (0.0, 0.0))]
        opening = abs(qpos[0]) + abs(qpos[1]) if len(qpos) >= 2 else 0.0
        m = _quat_to_matrix_xyzw(quat)
        eef_yaw = math.atan2(m[1][0], m[0][0])
        eef_pitch = math.atan2(m[1][2], -m[2][2])
        terminated = bool(payload.get("terminated") or raw.get("terminated") or self._toolkit_solved())
        truncated = bool(payload.get("truncated") or raw.get("truncated") or self._truncated)
        if terminated:
            self._terminated = True
        if truncated:
            self._truncated = True
        st = {
            "step": int(payload.get("step", step if step >= 0 else 0)),
            "task": str(payload.get("task_language") or ""),
            "eef_pos": [round(v, 4) for v in pos],
            "eef_quat": [round(v, 4) for v in quat],
            "eef_yaw": round(eef_yaw, 4),
            "eef_pitch": round(eef_pitch, 4),
            "gripper_qpos": [round(v, 4) for v in qpos],
            "gripper_opening": round(opening, 4),
            "holding": bool(0.008 <= opening <= 0.072 and self._last_gripper > 0.0),
            "last_gripper_cmd": self._last_gripper,
            "table_z": round(self._table_z, 4) if self._table_z is not None else None,
            "object_names": list(raw.get("object_names") or []),
            "terminated": terminated,
            "truncated": truncated,
        }
        if step == -1:
            self._last_state = st
        return st

    def _artifact_bytes(self, name: str, step: int = -1) -> bytes:
        path = self._toolkit.state.artifact_path(name, step=int(step))
        return Path(path).read_bytes()

    def image(self, camera: str = "agentview", *, resolution: str = "high", step: int = -1) -> np.ndarray:
        fname = f"{camera}_high.png" if resolution == "high" else f"{camera}.png"
        with Image.open(io.BytesIO(self._artifact_bytes(fname, step=step))) as img:
            return np.asarray(img.convert("RGB"), dtype=np.uint8)

    def world_map(self, camera: str = "agentview", *, resolution: str = "high", step: int = -1) -> np.ndarray:
        fname = f"{camera}_world_high.npz" if resolution == "high" else f"{camera}_world.npz"
        if hasattr(self._toolkit.state, "load"):
            try:
                return np.asarray(self._toolkit.state.load(fname, step=int(step)), dtype=np.float32)
            except Exception:
                pass
        raw = self._artifact_bytes(fname, step=step)
        with np.load(io.BytesIO(raw)) as z:
            key = "array" if "array" in z else list(z.keys())[0]
            return np.asarray(z[key], dtype=np.float32)

    def show(self, camera: str = "agentview") -> None:
        rgb = self.image(camera, resolution="high", step=-1)
        png = encode_rgb_png_bytes(rgb, max_edge=768)
        if png:
            self._cell_images.append((f"{camera}.png", png))

    def back_project(self, row: int, col: int, *, camera: str = "agentview", resolution: str = "high", step: int = -1) -> dict[str, Any]:
        payload = self._exec_tool(
            "back_project",
            {"row": int(row), "col": int(col), "camera": camera, "resolution": resolution, "step": int(step)},
        )
        return payload

    def region_center(
        self,
        row_range: Sequence[int],
        col_range: Sequence[int],
        *,
        camera: str = "agentview",
        resolution: str = "high",
        z_min: float | None = None,
        z_max: float | None = None,
        step: int = -1,
    ) -> dict[str, Any]:
        kw: dict[str, Any] = {
            "row_range": [int(row_range[0]), int(row_range[1])],
            "col_range": [int(col_range[0]), int(col_range[1])],
            "camera": camera,
            "resolution": resolution,
            "step": int(step),
        }
        if z_min is not None:
            kw["z_min"] = float(z_min)
        if z_max is not None:
            kw["z_max"] = float(z_max)
        return self._exec_tool("back_project", kw)

    def locate(
        self,
        prompt: str,
        camera: str = "agentview",
        *,
        min_score: float = 0.2,
        z_band: tuple[float, float] | None = None,
        step: int = -1,
    ) -> LocateResult:
        """0-step SAM 3.1 segmentation + calibrated LIBERO world_map 3D localization (cached per frame)."""
        self._check_cancel()
        if self._sam3 is None or not self._sam3.available:
            return LocateResult(found=False, prompt=prompt, camera=camera, error="SAM3 client not configured")
        cur_step = self._steps_counter() if step < 0 else int(step)
        ck = (camera, "high", cur_step)
        rgb = self._frame_cache.get(ck)
        if rgb is None:
            rgb = self.image(camera, resolution="high", step=step)
            if len(self._frame_cache) > 8:
                self._frame_cache.clear()
            self._frame_cache[ck] = rgb
        wm = self._wm_cache.get(ck)
        if wm is None:
            wm = self.world_map(camera, resolution="high", step=step)
            if len(self._wm_cache) > 8:
                self._wm_cache.clear()
            self._wm_cache[ck] = wm
        seg = self._sam3.segment(rgb, text_prompt=prompt, min_score=min_score)
        if not seg.found or seg.mask is None:
            return LocateResult(found=False, prompt=prompt, camera=camera, score=seg.score, error=seg.reason or "not found")
        proj = project_mask_to_xyz(seg.mask, wm, z_band=z_band)
        if not proj.get("ok"):
            return LocateResult(
                found=False,
                prompt=prompt,
                camera=camera,
                score=seg.score,
                box=seg.box,
                error=str(proj.get("error") or "projection failed"),
            )
        return LocateResult(
            found=True,
            prompt=prompt,
            camera=camera,
            xyz=proj["xyz"],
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
        camera: str = "agentview",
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
        camera: str = "agentview",
        row: int = 512,
        col: int = 512,
        scale: float = 2.5,
        *,
        resolution: str = "high",
        step: int = -1,
    ) -> None:
        """RUADive-inspired zoomed crop centered at `(row, col)` attached to tool output (0 sim steps)."""
        self._zoom_calls += 1
        rgb = self.image(camera, resolution=resolution, step=step)
        h, w = rgb.shape[:2]
        sc = max(1.2, min(float(scale), 6.0))
        ch, cw = max(32, int(round(h / sc))), max(32, int(round(w / sc)))
        r0 = max(0, min(h - ch, int(row) - ch // 2))
        c0 = max(0, min(w - cw, int(col) - cw // 2))
        crop = np.ascontiguousarray(rgb[r0 : r0 + ch, c0 : c0 + cw])
        png = encode_rgb_png_bytes(crop, max_edge=640)
        if png:
            self._cell_images.append((f"{camera}_zoom_r{int(row)}_c{int(col)}.png", png))

    def _resolve_gripper(self, gripper: float | str | None) -> float:
        if gripper is None or gripper == KEEP or (isinstance(gripper, str) and gripper.lower() in ("keep", "hold")):
            return float(self._last_gripper)
        g = float(gripper)
        g = 1.0 if g > 0 else (-1.0 if g < 0 else float(self._last_gripper))
        self._last_gripper = g
        return g

    def move_to(
        self,
        xyz: Sequence[float],
        gripper: float | str | None = KEEP,
        *,
        tol: float = 0.012,
        step_clip: float = 0.032,
        max_steps: int = 80,
        target_yaw: float | None = None,
        yaw_step_clip: float = 0.10,
        action_scale: float = 0.05,
    ) -> dict[str, Any]:
        """Auto-chunked planar-safe OSC move (never exceeds 0.25m/segment -> zero IK flips)."""
        if self.done:
            return {"reached": True, "terminated": True, "skipped": "already_done"}
        target = [float(v) for v in xyz]
        g = self._resolve_gripper(gripper)
        cur = self.state()["eef_pos"]
        dx, dy = target[0] - cur[0], target[1] - cur[1]
        planar = math.hypot(dx, dy)
        # Sunk Pre-End Lookahead on free-space open-gripper upward retract (>=9cm)
        if (not self.done) and (g < 0) and (target[2] - cur[2] >= 0.09) and planar <= 0.18:
            self._emit_pre_end_lookahead("move_to open retracting clear")
        n_seg = max(1, int(math.ceil(planar / MAX_PLANAR_STEP_M)))
        last_res: dict[str, Any] = {}
        total_steps = 0
        was_hold = bool(g > 0 and 0.009 <= float((self._last_state or {}).get("gripper_opening", 0.0)) <= 0.068)
        # Only bind direct tabletop contact moves (never mid-air hover waypoints!); pick_and_lift binds exact grasp target.
        is_table_contact = (
            (not was_hold)
            and (g < 0)
            and (self._table_z is not None)
            and (target[2] <= float(self._table_z) + 0.09)
            and (target[2] <= float(cur[2]) - 0.015)
        )
        mid = self._set_active_move(target, was_holding=was_hold) if is_table_contact else 0
        try:
            for i in range(1, n_seg + 1):
                frac = float(i) / float(n_seg)
                wp = [
                    cur[0] + (target[0] - cur[0]) * frac,
                    cur[1] + (target[1] - cur[1]) * frac,
                    cur[2] + (target[2] - cur[2]) * frac,
                ]
                kw: dict[str, Any] = {
                    "xyz": wp,
                    "gripper": g,
                    "tol": float(tol),
                    "step_clip": float(step_clip),
                    "max_steps": int(max_steps),
                    "action_scale": float(action_scale),
                }
                if target_yaw is not None and i == n_seg:
                    kw["target_yaw"] = float(target_yaw)
                    kw["yaw_step_clip"] = float(yaw_step_clip)
                raw_r = self._exec_tool("move_to", kw)
                log_d = raw_r.get("log") if isinstance(raw_r, dict) else None
                last_res = log_d["result"] if (isinstance(log_d, dict) and isinstance(log_d.get("result"), dict)) else raw_r
                total_steps += int(last_res.get("steps_used", 0) or 0)
                if self.done or raw_r.get("truncated") or last_res.get("truncated"):
                    break
        finally:
            if mid:
                self._clear_active_move(mid)
        eef_now = last_res.get("final_eef_pos") or self.state()["eef_pos"]
        raw_dist = last_res.get("final_dist_m")
        dist = float(raw_dist) if raw_dist is not None else math.sqrt(sum((float(eef_now[i]) - target[i]) ** 2 for i in range(3)))
        reached = bool(dist <= max(float(tol), 0.025) or self.done)
        # Only escalate `phys_fail` on genuine stall/unreachability (>8cm); 3-7cm contact resistance
        # (microwave door push, drawer pull, stove knob press) is normal and shouldn't force `max` effort!
        if (not reached) and (dist > 0.08):
            self._cell_flags["phys_fail"] = True
        return {
            "target_xyz": [round(v, 4) for v in target],
            "final_eef_pos": [round(float(v), 4) for v in eef_now],
            "final_dist_m": round(dist, 4) if math.isfinite(dist) else None,
            "reached": reached,
            "segments": n_seg,
            "steps_used": total_steps,
            "terminated": bool(self.done),
            "truncated": bool(self._truncated),
        }

    def move_pose(
        self,
        xyz: Sequence[float],
        *,
        target_pitch: float | None = None,
        target_yaw: float | None = None,
        gripper: float | str | None = KEEP,
        step_clip: float = 0.02,
        pitch_step: float = 0.08,
        yaw_step: float = 0.08,
        tol: float = 0.012,
        ori_tol: float = 0.05,
        max_steps: int = 150,
    ) -> dict[str, Any]:
        if self.done:
            return {"reached": True, "terminated": True, "skipped": "already_done"}
        target = [float(v) for v in xyz]
        g = self._resolve_gripper(gripper)
        cur = self.state()["eef_pos"]
        planar = math.hypot(target[0] - cur[0], target[1] - cur[1])
        if planar > MAX_PLANAR_STEP_M:
            # First move close enough safely with auto-chunked move_to, then servo full pose
            mid = [
                cur[0] + (target[0] - cur[0]) * ((planar - 0.15) / planar),
                cur[1] + (target[1] - cur[1]) * ((planar - 0.15) / planar),
                max(cur[2], target[2]),
            ]
            self.move_to(mid, gripper=g, step_clip=step_clip)
            if self.done:
                return {"reached": True, "terminated": True}
        kw: dict[str, Any] = {
            "xyz": target,
            "gripper": g,
            "step_clip": float(step_clip),
            "pitch_step": float(pitch_step),
            "yaw_step": float(yaw_step),
            "tol": float(tol),
            "ori_tol": float(ori_tol),
            "max_steps": int(max_steps),
        }
        if target_pitch is not None:
            kw["target_pitch"] = float(target_pitch)
        if target_yaw is not None:
            kw["target_yaw"] = float(target_yaw)
        raw_res = self._exec_tool("move_pose", kw)
        log_d = raw_res.get("log") if isinstance(raw_res, dict) else None
        res = log_d["result"] if (isinstance(log_d, dict) and isinstance(log_d.get("result"), dict)) else raw_res
        eef_now = res.get("final_eef_pos") or self.state()["eef_pos"]
        raw_dist = res.get("final_dist_m")
        dist = float(raw_dist) if raw_dist is not None else math.sqrt(sum((float(eef_now[i]) - target[i]) ** 2 for i in range(3)))
        reached = bool(dist <= max(float(tol), 0.025) or self.done)
        # Only escalate `phys_fail` on genuine stall/unreachability (>8cm), never on normal contact resistance!
        if (not reached) and (dist > 0.08):
            self._cell_flags["phys_fail"] = True
        return {
            "final_eef_pos": [round(float(v), 4) for v in eef_now],
            "final_dist_m": round(dist, 4) if math.isfinite(dist) else None,
            "final_pitch": res.get("final_pitch"),
            "reached": reached,
            "steps_used": int(res.get("steps_used", 0) or 0),
            "terminated": bool(self.done),
            "truncated": bool(self._truncated),
        }

    def rotate_wrist(
        self,
        *,
        target_yaw: float | None = None,
        delta_yaw: float | None = None,
        gripper: float | str | None = KEEP,
        max_steps: int = 40,
        tol: float = 0.02,
        step_clip: float = 0.10,
    ) -> dict[str, Any]:
        g = self._resolve_gripper(gripper)
        kw: dict[str, Any] = {"gripper": g, "max_steps": int(max_steps), "tol": float(tol), "step_clip": float(step_clip)}
        if target_yaw is not None:
            kw["target_yaw"] = float(target_yaw)
        else:
            kw["delta_yaw"] = float(delta_yaw or 0.0)
        return self._exec_tool("rotate_wrist", kw)

    def rotate_pitch(
        self,
        *,
        target_pitch: float | None = None,
        delta_pitch: float | None = None,
        gripper: float | str | None = KEEP,
        max_steps: int = 40,
        tol: float = 0.02,
        step_clip: float = 0.10,
    ) -> dict[str, Any]:
        g = self._resolve_gripper(gripper)
        kw: dict[str, Any] = {"gripper": g, "max_steps": int(max_steps), "tol": float(tol), "step_clip": float(step_clip)}
        if target_pitch is not None:
            kw["target_pitch"] = float(target_pitch)
        else:
            kw["delta_pitch"] = float(delta_pitch or 0.0)
        return self._exec_tool("rotate_pitch", kw)

    def set_gripper(self, gripper: float, steps: int = 8) -> dict[str, Any]:
        g = self._resolve_gripper(gripper)
        res = self._exec_tool("set_gripper", {"gripper": g, "steps": int(steps)})
        st = self.state()
        return {
            "gripper": g,
            "steps": int(steps),
            "gripper_opening": st["gripper_opening"],
            "holding": st["holding"],
            "terminated": bool(self.done),
            "truncated": bool(self._truncated),
        }

    def release(self, max_steps: int = 16) -> dict[str, Any]:
        self._last_gripper = -1.0
        res = self._exec_tool("release", {"max_steps": int(max_steps)})
        if not self.done:
            self._emit_pre_end_lookahead("release completed, ready for retract/next turn")
        return {
            "steps_used": int(res.get("steps_used", 0)),
            "final_gripper_opening": res.get("final_gripper_opening"),
            "terminated": bool(self.done),
            "truncated": bool(self._truncated),
        }

    def pick_and_lift(
        self,
        xyz: Sequence[float],
        *,
        hover_dz: float = 0.11,
        lift_dz: float = 0.15,
        grasp_dz: float = 0.0,
        target_yaw: float | None = None,
        step_clip: float = 0.028,
        close_steps: int = 8,
        auto_regrasp: bool = True,
    ) -> dict[str, Any]:
        """Compound closed-loop pick: open -> hover -> descend -> close -> mini-lift slip check & 1 local re-grasp -> Pre-End -> lift."""
        x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2]) + float(grasp_dz)
        if self._table_z is not None:
            z = max(z, self._table_z + 0.008)
        cur = self.state()["eef_pos"]
        safe_z = max(cur[2], z + float(hover_dz))
        self.set_gripper(self.OPEN, steps=5)
        pick_mid = self._set_active_move([x, y, z], was_holding=False)
        try:
            if cur[2] < safe_z - 0.03:
                self.move_to([cur[0], cur[1], safe_z], gripper=self.OPEN, step_clip=0.032)
            r_hov = self.move_to([x, y, z + float(hover_dz)], gripper=self.OPEN, target_yaw=target_yaw, step_clip=0.032)
            if self.done:
                return {"holding": True, "reached": True, "terminated": True}
            r_desc = self.move_to([x, y, z], gripper=self.OPEN, step_clip=min(0.020, float(step_clip)), max_steps=75)
        finally:
            self._clear_active_move(pick_mid)
        self.set_gripper(self.CLOSE, steps=int(close_steps))
        st_c = self.state()
        # Mini-lift (+4cm) BEFORE checking slip so edge-pinched bowls/mugs that slip out get caught immediately!
        mini_dz = min(0.04, max(0.02, float(lift_dz) * 0.3))
        if not self.done and float(st_c["gripper_opening"]) >= 0.008:
            self.move_to([x, y, z + mini_dz], gripper=self.CLOSE, step_clip=0.020, max_steps=35)
            st_c = self.state()
        regrasp_tried = False
        if auto_regrasp and not self.done and float(st_c["gripper_opening"]) < 0.008:
            # 1 zero-cloud local re-grasp (-1.2cm deeper) before wasting a full lift + cloud recovery turn!
            self._local_regrasps += 1
            regrasp_tried = True
            self.set_gripper(self.OPEN, steps=5)
            z_deep = z - 0.012
            if self._table_z is not None:
                z_deep = max(z_deep, self._table_z + 0.004)
            self.move_to([x, y, z_deep], gripper=self.OPEN, step_clip=0.016, max_steps=50)
            self.set_gripper(self.CLOSE, steps=int(close_steps) + 3)
            st_c = self.state()
            if float(st_c["gripper_opening"]) >= 0.008:
                self._local_regrasp_hits += 1
        if not self.done and float(st_c["gripper_opening"]) >= 0.008 and float(lift_dz) > mini_dz + 0.03:
            # Overlap the trailing full lift with Turn t+1 if this is the final stage of the cell!
            self._emit_pre_end_lookahead("pick_and_lift confirmed holding, lifting clear")
        r_lift = self.move_to([x, y, z + float(lift_dz)], gripper=self.CLOSE, step_clip=0.032)
        st = self.state()
        holding = bool(st["gripper_opening"] >= 0.008)
        if not holding and not self.done:
            self._cell_flags["phys_fail"] = True
        return {
            "holding": holding,
            "regrasp_tried": regrasp_tried,
            "gripper_opening": st["gripper_opening"],
            "eef_pos": st["eef_pos"],
            "reached_desc": bool(r_desc.get("reached")),
            "reached_lift": bool(r_lift.get("reached")),
            "terminated": bool(self.done),
            "truncated": bool(self._truncated),
        }

    def place_and_retract(
        self,
        xyz: Sequence[float],
        *,
        hover_dz: float = 0.12,
        retract_dz: float = 0.12,
        step_clip: float = 0.028,
    ) -> dict[str, Any]:
        """Compound closed-loop place: transit high -> descend -> release -> pre-end lookahead -> retract clear."""
        x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
        if self._table_z is not None:
            z = max(z, self._table_z + 0.012)
        cur = self.state()["eef_pos"]
        transit_z = max(cur[2], z + float(hover_dz))
        if cur[2] < transit_z - 0.02:
            self.move_to([cur[0], cur[1], transit_z], gripper=self.CLOSE, step_clip=0.032)
        self.move_to([x, y, transit_z], gripper=self.CLOSE, step_clip=0.032)
        if self.done:
            return {"placed": True, "terminated": True}
        r_desc = self.move_to([x, y, z], gripper=self.CLOSE, step_clip=min(0.020, float(step_clip)), max_steps=75)
        rel = self.release(max_steps=14)
        if not self.done:
            self._emit_pre_end_lookahead("place_and_retract retracting clear")
            self.move_to([x, y, z + float(retract_dz)], gripper=self.OPEN, step_clip=0.032)
        return {
            "placed": True,
            "reached_place": bool(r_desc.get("reached")),
            "terminated": bool(self.done or rel.get("terminated")),
            "truncated": bool(self._truncated),
        }


LIBERO_PRO_TOOL_MANUAL = """You are Galbot-RUA controlling a Franka Panda single-arm robot in LIBERO-PRO (MuJoCo) via the `python`, `commit_stage`, and `finish` tools.

## Environment & Coordinate Conventions
- World frame: +x forward away from robot base, +y to robot's LEFT (appears on the LEFT in `agentview` — careful, do not invert +y!), +z UP. Units: metres & radians.
- Cameras: `agentview` (1024x1024 global view — primary) and `wrist` (1024x1024 on gripper).
- Gripper: `robo.OPEN = -1.0`, `robo.CLOSE = +1.0`, `robo.KEEP` (default on `move_to`/`move_pose` — remembers current open/close command so held objects are never dropped accidentally!).
- Holding check: `state()["gripper_opening"]` = `|q0|+|q1|` (~0.08 open, ~0.00 closed on air, `0.010..0.068` closed on an object).
- Counterfactual / LIBERO-PRO discipline: Object locations, identities, and goals may be swapped or perturbed relative to standard scenes. ALWAYS trust the LIVE images and LIVE `robo.locate()` / `robo.back_project()` measurements rather than assumptions.

## `robo` Python API (persistent namespace with `np`, `math`, `cv2`, `json`)
- `robo.state(step=-1)` -> dict `{eef_pos, eef_quat, eef_yaw, eef_pitch, gripper_opening, holding, table_z, object_names, terminated, truncated}`.
- `robo.locate(prompt, camera='agentview', min_score=0.2, z_band=None)` -> `LocateResult(found, xyz, top_z, min_xyz, max_xyz, pixel_rc, score)`. Use short visual descriptions (`"black bowl"`, `"red mug"`, `"silver microwave handle"`, `"top drawer handle"`) — NEVER raw internal IDs.
- `robo.locate_many([p1, p2, ...], camera='agentview')` -> batch-locate multiple objects against ONE cached frame + world_map (fast Turn 0 multi-object localization!).
- `robo.zoom(camera='agentview', row=512, col=512, scale=2.5)` -> attach zoomed high-res crop around `(row, col)` to tool output (0 sim steps).
- `robo.back_project(row, col, camera='agentview', resolution='high', step=-1)` -> `{world_xyz, pixel, image_size}`.
- `robo.region_center(row_range, col_range, camera='agentview', z_min=None, z_max=None)` -> `{center_xyz, median_xyz, n_valid}` (great for basket/bowl/plate/stove centers).
- `robo.image(camera='agentview', resolution='high', step=-1)` -> uint8 `(H, W, 3)` RGB; `robo.world_map(camera='agentview', resolution='high', step=-1)` -> float32 `(H, W, 3)` world xyz.
- `robo.show(camera='agentview')` -> attach fresh `agentview` or `wrist` image to tool output.
- `robo.move_to(xyz, gripper=robo.KEEP, tol=0.012, step_clip=0.025, max_steps=80, target_yaw=None)` -> auto-chunks long moves (>0.25m) safely so OSC IK never flips!
- `robo.move_pose(xyz, target_pitch=None, target_yaw=None, gripper=robo.KEEP, ...)` -> simultaneous position + pitch/yaw servo (essential for drawers, microwave doors, cabinet handles: pitch `0` = straight down, `+pi/2` = pointing along `+y`, `-pi/2` = pointing along `-y`).
- `robo.rotate_wrist(target_yaw=... or delta_yaw=..., gripper=robo.KEEP)` / `robo.rotate_pitch(target_pitch=... or delta_pitch=..., gripper=robo.KEEP)`.
- `robo.set_gripper(robo.OPEN | robo.CLOSE, steps=8)` / `robo.release(max_steps=20)`.
- `robo.pick_and_lift(xyz, hover_dz=0.11, lift_dz=0.15, grasp_dz=0.0, target_yaw=None)` -> compound open -> hover -> descend -> close -> lift -> verifies `holding`!
- `robo.place_and_retract(xyz, hover_dz=0.12, retract_dz=0.12)` -> compound transit high -> descend -> release -> retract clear!
- `robo.done` -> True as soon as LIBERO's native success predicate fires (episode automatically terminates as success).

## High-SR Execution Strategy
1. Turn 0 (FAST THICK TURN!): Measure ALL needed targets with `robo.locate(...)` (and `world_map` / `back_project` fallback) in `# @stage 1`, and immediately execute the FULL first `pick_and_lift` + `place_and_retract` cycle in `# @stage 2` (check `if res["holding"]:` before placing — solve single-object tasks in 1–2 turns total!).
2. Note `locate().xyz` is the visible TOP/FRONT surface median: for grasping a mug/bowl/can/bottle from above, descend to `z = max(table_z + 0.015, obj.top_z - 0.03)` (or rim center for bowls/mugs); for drawers/microwave doors, align with `move_pose(..., target_pitch=...)` before pulling/pushing along the handle normal.
3. `pick_and_lift` automatically verifies grasp and performs 1 local deeper re-grasp if empty — batch `pick_and_lift` + `place_and_retract` in ONE turn with `robo.show("agentview")` ONLY at the end if `not robo.done`.
4. Once `robo.done` is True, STOP immediately (or call `finish(status="success")`). Never call `finish(status="success")` unless visually verified.
"""


class LiberoProLiveAdapter(BaseBenchLiveAdapter):
    """LiveHostAdapter for LIBERO-PRO via RPent `env_only=True` + shared SAM 3.1 socket."""

    backend_name = "libero_pro"
    primary_camera = "agentview"
    supports_demos = False
    default_enable_mid_flight_drop_watchdog = False

    def __init__(
        self,
        *,
        suite: str,
        task_idx: int,
        seed: int,
        toolkit: Any,
        daemons: Sequence[Any],
        sam3_client: RemoteSam3Client | None = None,
        step_limit: int = 10000,
    ) -> None:
        robo = LiberoProRobot(toolkit, sam3_client=sam3_client, step_limit=step_limit)
        st0 = robo.state(0)
        instruction = st0.get("task") or f"{suite}:task_{task_idx}"
        super().__init__(
            task_name=f"{suite}:t{task_idx}",
            instruction=instruction,
            seed=seed,
            robo=robo,
            daemons=daemons,
        )
        self.suite = str(suite)
        self.task_idx = int(task_idx)
        self._toolkit = toolkit

    @property
    def capability(self) -> CapabilitySpec:
        return libero_capability().__class__(
            **{**libero_capability().__dict__, "cameras": ("agentview", "wrist")}
        )

    def audit_camera_order(self) -> list[tuple[str, str]]:
        return [("agentview", "agentview.png"), ("wrist", "wrist.png")]

    def execute_direct_eef(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        if tool_name != "act_eef":
            return {"ok": False, "error": f"LIBERO Direct-EEF only supports 'act_eef', got {tool_name!r}"}
        pos = args.get("position")
        grip = self.robo.CLOSE if bool(args.get("gripper_closed")) else self.robo.OPEN
        steps = int(args["steps"]) if args.get("steps") else 80
        st = getattr(self.robo, "_last_state", None) or (self.robo.state() if hasattr(self.robo, "state") else {})
        cur_p = st.get("eef_pos")
        cur_pitch = float(st.get("eef_pitch") or 0.0)
        cur_yaw = float(st.get("eef_yaw") or 0.0)
        qwxyz = args.get("quaternion_wxyz")
        target_yaw: float | None = None
        target_pitch: float | None = None
        if isinstance(qwxyz, (list, tuple)) and len(qwxyz) == 4:
            w, x, y, z = (float(v) for v in qwxyz)
            n = math.sqrt(w * w + x * x + y * y + z * z)
            if n > 1e-8:
                q_xyzw = [x / n, y / n, z / n, w / n]
                m = _quat_to_matrix_xyzw(q_xyzw)
                target_yaw = math.atan2(m[1][0], m[0][0])
                target_pitch = math.atan2(m[1][2], -m[2][2])
        try:
            dist_m = (
                math.dist([float(v) for v in pos[:3]], [float(v) for v in cur_p[:3]])
                if (pos is not None and cur_p is not None)
                else 0.1
            )
            yaw_diff = abs(((target_yaw - cur_yaw + math.pi) % (2.0 * math.pi)) - math.pi) if target_yaw is not None else 0.0
            pitch_diff = abs(target_pitch - cur_pitch) if target_pitch is not None else 0.0
            if dist_m < 0.003 and yaw_diff < 0.05 and pitch_diff < 0.05:
                res = self.robo.set_gripper(grip, steps=min(16, max(8, steps // 8)))
                return {"ok": True, "result": res}
            if target_pitch is not None and (pitch_diff >= 0.08 or abs(target_pitch) >= 0.15):
                res = self.robo.move_pose(
                    pos,
                    target_pitch=target_pitch,
                    target_yaw=target_yaw,
                    gripper=grip,
                    max_steps=max(steps, 120),
                )
            else:
                res = self.robo.move_to(pos, gripper=grip, max_steps=steps, target_yaw=target_yaw)
            return {"ok": True, "result": res}
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    def tool_reference_markdown(self) -> str:
        return LIBERO_PRO_TOOL_MANUAL

    def is_done_early(self) -> tuple[bool, str]:
        if self.robo.done:
            return (True, "libero_terminated_success")
        if self.robo._truncated:
            return (True, "libero_truncated")
        return (False, "")

    def latest_frames(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for cam in ("agentview", "wrist"):
            try:
                out[cam] = self.robo.image(cam, resolution="high", step=-1)
            except Exception:
                pass
        return out

    def state_snapshot(self) -> dict[str, Any]:
        st = getattr(self.robo, "_last_state", None) or (self.robo.state() if hasattr(self.robo, "state") else {})
        q_xyzw = st.get("eef_quat")
        q_wxyz = (
            [round(float(q_xyzw[3]), 4), round(float(q_xyzw[0]), 4), round(float(q_xyzw[1]), 4), round(float(q_xyzw[2]), 4)]
            if isinstance(q_xyzw, (list, tuple)) and len(q_xyzw) == 4
            else None
        )
        return {
            "task": self.task_name,
            "seed": self.seed,
            "backend": self.backend_name,
            "instruction": self.instruction,
            "steps_used": self.robo._steps_counter(),
            "step_limit": self.robo._step_limit,
            "table_z": st.get("table_z"),
            "arms": {
                "right": {
                    "xyz": st.get("eef_pos", [0.0, 0.0, 0.0]),
                    "quat": q_wxyz,
                    "eef_yaw_rad": st.get("eef_yaw"),
                    "eef_pitch_rad": st.get("eef_pitch"),
                    "gripper": st.get("gripper_opening", 0.0),
                    "holding": bool(st.get("holding", False)),
                }
            },
            "episode_over": bool(self.robo.done or self.robo._truncated),
            "verdict": dict(self._verdict or {}),
            "iter4_stats": self.robo.lib_stats(),
        }

    def active_moves(self) -> dict[str, dict[str, Any]]:
        return self.robo.get_active_moves()

    def project_world_to_pixel(self, xyz: Sequence[float]) -> tuple[float, float] | None:
        wm = None
        for (cam, _res, _st), arr in reversed(list(self.robo._wm_cache.items())):
            if cam == self.primary_camera:
                wm = arr
                break
        if wm is None:
            try:
                wm = self.robo.world_map(self.primary_camera, resolution="high", step=-1)
            except Exception:
                return None
        if wm is None or wm.ndim != 3 or wm.shape[2] < 3:
            return None
        pt = np.asarray([float(xyz[0]), float(xyz[1]), float(xyz[2])], dtype=np.float32)
        stride = 16 if wm.shape[1] >= 768 else 4
        sub = wm[::stride, ::stride, :3]
        d2 = np.sum((sub - pt) ** 2, axis=-1)
        d2 = np.where(np.isfinite(d2), d2, np.inf)
        idx = int(np.argmin(d2))
        if not math.isfinite(float(d2.flat[idx])) or float(d2.flat[idx]) > 0.008:
            return None
        sr, sc = divmod(idx, sub.shape[1])
        return (float(sr * stride), float(sc * stride))

    def probe_pixel(self, camera: str, u: int, v: int, with_sam: bool = True) -> dict[str, Any]:
        try:
            res = self.robo.back_project(v, u, camera=camera)
            return {"camera": camera, "u": int(u), "v": int(v), "xyz_m": res.get("world_xyz"), "source": "world_map"}
        except Exception as exc:
            return {"camera": camera, "u": int(u), "v": int(v), "xyz_m": None, "raw_error": str(exc)}

    def finish(self) -> dict[str, Any]:
        ok = bool(self.robo.done)
        self._verdict = {
            "finished": True,
            "success": ok,
            "score": 100.0 if ok else 0.0,
            "reason": "libero_native_terminated" if ok else "not_terminated",
        }
        return dict(self._verdict)

    @classmethod
    def boot(
        cls,
        *,
        suite: str,
        task_idx: int,
        seed: int,
        out_dir: Path,
        rpent_root: str,
        sam3_socket: str | None = None,
        cuda_device: int | None = None,
        max_episode_steps: int = 10000,
        libero_type: str = "pro",
        env_endpoint: str | None = None,
    ) -> "LiberoProLiveAdapter":
        root = str(Path(rpent_root).expanduser().resolve())
        if root not in sys.path:
            sys.path.insert(0, root)
        from robots.libero.robot_spec import get_robot_spec, get_toolkit
        from rpent.dashboard.events import NullDashboardEventSink
        from rpent.robots.robot_spec import RunConfig
        from rpent.utils.logging import init_output_dir

        if env_endpoint:
            from rpent.utils.rpc import make_rpc_client

            make_rpc_client(env_endpoint).call(
                "env.reconfigure",
                kwargs={
                    "suite": str(suite),
                    "task": int(task_idx),
                    "seed": int(seed),
                    "max_episode_steps": int(max_episode_steps),
                },
                timeout_s=180.0,
            )

        out_dir = Path(out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        init_output_dir(out_dir, verbose=False)
        events = NullDashboardEventSink()
        tag = f"{suite.replace('libero_', '')}_t{task_idx}_s{seed}"
        args = Namespace(
            suite=suite,
            task=int(task_idx),
            seed=int(seed),
            max_episode_steps=int(max_episode_steps),
            libero_type=str(libero_type),
            cuda_device=cuda_device,
            env_endpoint=env_endpoint,
            vla_endpoint=None,
            sam3_endpoint=None,
            molmo_endpoint=None,
            planner="api",
            collect_flywheel_data=False,
            flywheel_root=None,
        )
        spec = get_robot_spec()
        daemons, runtime_kwargs = spec.init_runtime(args, out_dir, events, {"env"})
        runtime_kwargs.setdefault("model", None)
        runtime_kwargs.setdefault("sam3_client", None)
        memory_dir = out_dir / "_memory"
        memory_dir.mkdir(exist_ok=True)
        config = RunConfig(
            recipe_tag=tag,
            output_dir=out_dir,
            prompt_vars={"suite": suite, "task": task_idx, "seed": seed, "recipe_tag": tag, "memory_dir": str(memory_dir)},
            task_desc={"suite": suite, "task": task_idx, "seed": seed},
        )
        try:
            toolkit = get_toolkit(
                runtime_kwargs=runtime_kwargs,
                dashboard_events=events,
                config=config,
                mode="evaluation",
                attempts_per_session=0,
                state_output_dir=out_dir,
            )
        except BaseException:
            for d in reversed(daemons):
                with contextlib.suppress(Exception):
                    d.stop()
            raise
        sam3 = RemoteSam3Client(sam3_socket, task=f"libero:{suite}:{task_idx}", case_id=tag) if sam3_socket else None
        ad = cls(
            suite=suite,
            task_idx=task_idx,
            seed=seed,
            toolkit=toolkit,
            daemons=daemons,
            sam3_client=sam3,
            step_limit=max_episode_steps,
        )
        ad._env_endpoint = env_endpoint or extract_rpc_base_url(runtime_kwargs)
        return ad
