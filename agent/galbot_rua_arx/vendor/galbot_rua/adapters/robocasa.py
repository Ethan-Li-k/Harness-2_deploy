"""v3.9-E LiveHostAdapter & Robot API for RoboCasa365 Target50 (RPent env_only=True + Remote SAM 3.1, 0 VLA)."""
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
    project_mask_to_xyz,
    robocasa_capability,
)

MAX_ARM_STEP_M = 0.25  # Safely below RPent's 0.30m OSC cap
MAX_BASE_REACH_M = 0.76  # Safely inside PandaOmron's 0.80m arm reach envelope


def _base_yaw_xyzw(q: Sequence[float]) -> float:
    x, y, z, w = (float(v) for v in q)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class RoboCasaRobot:
    """Mobile-manipulation Python `robo` facade over RPent `RoboCasaToolkit` + shared SAM 3.1 (0 VLA)."""

    OPEN: float = -1.0
    CLOSE: float = 1.0
    HOLD: str = "hold"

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
        self._action_steps = 0
        self._nav_epoch = 0
        self._terminated = False
        self._last_state: dict[str, Any] = {}
        self._pre_end_cb: Any = None
        self._pre_end_fired_in_cell: bool = False
        self._frame_cache: dict[tuple[str, int], np.ndarray] = {}
        self._wm_cache: dict[tuple[str, int], np.ndarray] = {}
        # Iter C2 telemetry (verified in 6-question audit!)
        self._reposition_calls: int = 0
        self._move_stalls_aborted: int = 0
        self._local_regrasps: int = 0
        self._local_regrasp_hits: int = 0
        self._pre_end_emits: int = 0
        self._locate_many_calls: int = 0
        self._zoom_calls: int = 0
        self._door_push_calls: int = 0
        self._orient_calls: int = 0
        self._diverged_aborts: int = 0
        self._init_step0()

    def rc_stats(self) -> dict[str, int]:
        return {
            "reposition_calls": int(self._reposition_calls),
            "move_stalls_aborted": int(self._move_stalls_aborted),
            "diverged_aborts": int(self._diverged_aborts),
            "orient_calls": int(self._orient_calls),
            "local_regrasps": int(self._local_regrasps),
            "local_regrasp_hits": int(self._local_regrasp_hits),
            "pre_end_emits": int(self._pre_end_emits),
            "locate_many_calls": int(self._locate_many_calls),
            "zoom_calls": int(self._zoom_calls),
            "door_push_calls": int(self._door_push_calls),
            "sam3_cache_hits": int(getattr(self._sam3, "cache_hits", 0) or 0),
            "sam3_rpc_calls": int(getattr(self._sam3, "rpc_calls", 0) or 0),
        }

    def _emit_pre_end_lookahead(self, note: str = "retracting clear") -> None:
        if self._pre_end_fired_in_cell or self.done or not callable(self._pre_end_cb):
            return
        try:
            rgb = self.image("agentview", step=-1)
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

    def _toolkit_solved(self) -> bool:
        try:
            if hasattr(self._toolkit, "solved") and callable(self._toolkit.solved):
                return bool(self._toolkit.solved())
        except Exception:
            pass
        return bool(self._terminated)

    def _exec_tool(self, name: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        self._check_cancel()
        res = self._toolkit.execute_tool(name, kwargs)
        payload = res.result if hasattr(res, "result") else res
        if not isinstance(payload, dict):
            payload = {"result": payload}
        if payload.get("terminated") or payload.get("success") is True and name in ("view_env_state",) or self._toolkit_solved():
            self._terminated = True
            self._cell_flags["terminal"] = True
        sr = self._step_result(payload)
        steps_used = (
            sr.get("steps_used")
            or sr.get("env_steps")
            or sr.get("n_steps")
            or sr.get("steps")
            or payload.get("steps_used")
            or payload.get("steps")
            or 0
        )
        if isinstance(steps_used, (int, float)) and steps_used > 0:
            self._action_steps += int(steps_used)
        return payload

    def _init_step0(self) -> None:
        self._last_state = self.state(0)

    @property
    def done(self) -> bool:
        return bool(self._terminated or self._toolkit_solved())

    @property
    def nav_epoch(self) -> int:
        """Incremented on every base motion (`navigate_to`/`move_base`); re-locate objects whenever this changes!"""
        return int(self._nav_epoch)

    def state(self, step: int = -1) -> dict[str, Any]:
        payload = self._exec_tool("view_env_state", {"step": int(step)})
        raw = payload.get("state") or {}
        eef_pos = [float(v) for v in raw.get("robot0_eef_pos", raw.get("eef_pos", (0.0, 0.0, 0.0)))]
        eef_quat = [float(v) for v in raw.get("robot0_eef_quat", raw.get("eef_quat", (0.0, 0.0, 0.0, 1.0)))]
        base_pos = [float(v) for v in raw.get("robot0_base_pos", raw.get("base_pos", (0.0, 0.0, 0.0)))]
        base_quat = [float(v) for v in raw.get("robot0_base_quat", raw.get("base_quat", (0.0, 0.0, 0.0, 1.0)))]
        qpos = [float(v) for v in raw.get("robot0_gripper_qpos", raw.get("gripper_qpos", (0.0, 0.0)))]
        opening = abs(qpos[0]) + abs(qpos[1]) if len(qpos) >= 2 else 0.0
        ok = bool(payload.get("success") or raw.get("success") or payload.get("terminated") or self._toolkit_solved())
        if ok:
            self._terminated = True
        tp = payload.get("task_progress") if isinstance(payload.get("task_progress"), dict) else raw.get("task_progress")
        st = {
            "step": int(payload.get("step", step if step >= 0 else 0)),
            "task": str(payload.get("task_language") or raw.get("task_language") or ""),
            "eef_pos": [round(v, 4) for v in eef_pos],
            "eef_quat": [round(v, 4) for v in eef_quat],
            "base_pos": [round(v, 4) for v in base_pos],
            "base_yaw_deg": round(math.degrees(_base_yaw_xyzw(base_quat)), 1),
            "gripper_qpos": [round(v, 4) for v in qpos],
            "gripper_opening": round(opening, 4),
            "nav_epoch": self._nav_epoch,
            "task_progress": dict(tp or {}),
            "success": ok,
            "terminated": ok,
        }
        if step == -1:
            self._last_state = st
        return st

    def _artifact_bytes(self, name: str, step: int = -1) -> bytes:
        path = self._toolkit.state.artifact_path(name, step=int(step))
        return Path(path).read_bytes()

    def success_criteria(self) -> str:
        """Return the task's `_check_success` source code (exact sub-predicates & thresholds)."""
        cached = getattr(self, "_cached_success_criteria", None)
        if isinstance(cached, str) and cached:
            return cached
        try:
            prims = getattr(self._toolkit, "_primitives", None)
            if prims is not None and hasattr(prims, "dump_success_criteria"):
                txt = str(prims.dump_success_criteria() or "")
                if txt.strip():
                    self._cached_success_criteria = txt
                    return txt
        except Exception:
            pass
        try:
            p = Path(self._toolkit.state.output_dir) / "success_criteria.md"
            if p.is_file():
                txt = p.read_text(encoding="utf-8", errors="replace")
                if txt.strip():
                    self._cached_success_criteria = txt
                    return txt
        except Exception:
            pass
        return ""

    def image(self, camera: str = "agentview", *, step: int = -1) -> np.ndarray:
        with Image.open(io.BytesIO(self._artifact_bytes(f"{camera}.png", step=step))) as img:
            return np.asarray(img.convert("RGB"), dtype=np.uint8)

    def floor_overlay(self, step: int = -1) -> np.ndarray:
        with Image.open(io.BytesIO(self._artifact_bytes("navview_floor.png", step=step))) as img:
            return np.asarray(img.convert("RGB"), dtype=np.uint8)

    def world_map(self, camera: str = "agentview", *, step: int = -1) -> np.ndarray:
        fname = f"{camera}_world.npz"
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
        rgb = self.floor_overlay(-1) if camera == "navview_floor" else self.image(camera, step=-1)
        png = encode_rgb_png_bytes(rgb, max_edge=512)
        if png:
            self._cell_images.append((f"{camera}.png", png))

    def back_project(self, row: int, col: int, camera: str = "agentview", *, step: int = -1) -> list[float] | None:
        """Return `[x, y, z]` world coordinate for a single `(row, col)` pixel (or `None` if invalid)."""
        res = self.back_project_batch([(int(row), int(col))], camera=camera, step=step)
        summ = res.get("summary") if isinstance(res, dict) else None
        if isinstance(summ, dict) and isinstance(summ.get("median_xyz"), list) and len(summ["median_xyz"]) == 3:
            return [float(v) for v in summ["median_xyz"]]
        items = res.get("results") if isinstance(res, dict) else None
        if isinstance(items, list) and items and isinstance(items[0], dict) and items[0].get("world_xyz"):
            return [float(v) for v in items[0]["world_xyz"]]
        return None

    def back_project_batch(self, pixels: Sequence[Sequence[int]], *, camera: str = "agentview", step: int = -1) -> dict[str, Any]:
        if len(pixels) == 2 and all(isinstance(v, (int, float)) for v in pixels):
            pixels = [pixels]
        pts = [[int(p[0]), int(p[1])] for p in pixels][:50]
        return self._exec_tool("back_project_batch", {"pixels": pts, "step": int(step), "camera": camera, "resolution": "low"})

    def query_world_map(
        self,
        z_min: float = 0.85,
        z_max: float = 0.95,
        *,
        x_range: Sequence[float] | None = None,
        y_range: Sequence[float] | None = None,
        camera: str = "agentview",
        min_cluster_size: int = 10,
    ) -> dict[str, Any]:
        kw: dict[str, Any] = {
            "z_min": float(z_min),
            "z_max": float(z_max),
            "x_range": [float(x_range[0]), float(x_range[1])] if x_range is not None else None,
            "y_range": [float(y_range[0]), float(y_range[1])] if y_range is not None else None,
            "camera": camera,
            "resolution": "low",
            "min_cluster_size": int(min_cluster_size),
        }
        return self._exec_tool("query_world_map", kw)

    def locate(
        self,
        prompt: str,
        camera: str = "agentview",
        *,
        min_score: float = 0.2,
        z_band: tuple[float, float] | None = None,
        step: int = -1,
    ) -> LocateResult:
        """0-step SAM 3.1 segmentation + denoised 256x256 world_map projection (cached per step; re-call after navigate_to!)."""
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
        proj = project_mask_to_xyz(seg.mask, wm, z_band=z_band, erode_px=1)
        if not proj.get("ok"):
            return LocateResult(found=False, prompt=prompt, camera=camera, score=seg.score, box=seg.box, error=str(proj.get("error")))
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
        row: int = 128,
        col: int = 128,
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

    @staticmethod
    def _wrap_deg(deg: float) -> float:
        d = (float(deg) + 180.0) % 360.0 - 180.0
        return d

    def check_reach(self, xyz: Sequence[float]) -> dict[str, Any]:
        """0-step reach + bearing + vertical floor precheck against live PandaOmron base (<= 0.76m & z >= 0.34m)."""
        st = self.state()
        bp = st["base_pos"]
        byaw = float(st.get("base_yaw_deg", 0.0))
        tx, ty = float(xyz[0]), float(xyz[1])
        tz = float(xyz[2]) if len(xyz) >= 3 else 0.90
        dist = math.hypot(tx - bp[0], ty - bp[1])
        z_ok = tz >= 0.34
        ok = (dist <= MAX_BASE_REACH_M) and z_ok
        target_yaw_deg = math.degrees(math.atan2(ty - bp[1], tx - bp[0]))
        rel_yaw_deg = self._wrap_deg(target_yaw_deg - byaw)
        facing_ok = (dist <= 0.35) or (abs(rel_yaw_deg) <= 65.0)
        # Suggest standing 0.52m back from target along current approach line
        ux = (bp[0] - tx) / max(dist, 1e-6)
        uy = (bp[1] - ty) / max(dist, 1e-6)
        out = {
            "reachable": ok,
            "z_reachable": z_ok,
            "facing_ok": facing_ok,
            "dist_to_base_m": round(dist, 3),
            "rel_yaw_deg": round(rel_yaw_deg, 1),
            "suggested_nav_xy": [round(tx + 0.52 * ux, 3), round(ty + 0.52 * uy, 3)],
            "suggested_turn_deg": round(rel_yaw_deg, 1),
        }
        if not z_ok:
            out["warning"] = (
                f"Target z={round(tz, 3)}m is below PandaOmron vertical arm floor (~0.34m) — "
                "object dropped to floor or floor pixel; do NOT loop diving below z=0.34m!"
            )
        return out

    def reposition_for_reach(
        self,
        xyz: Sequence[float],
        *,
        standoff: float = 0.52,
        gripper: float | str = "hold",
        back_up_if_close: bool = True,
    ) -> dict[str, Any]:
        """0-LLM closed-loop mobile-base alignment: backs up if jammed/too close, navigates to standoff, turns to face `xyz`."""
        self._reposition_calls += 1
        if self.done:
            return {"ok": True, "terminated": True}
        tx, ty = float(xyz[0]), float(xyz[1])
        rc = self.check_reach(xyz)
        if back_up_if_close and float(rc["dist_to_base_m"]) < 0.38:
            self.move_base(-0.45, 0.0, 0.0, steps=12, gripper=gripper)
            if self.done:
                return {"ok": True, "terminated": True}
            rc = self.check_reach(xyz)
        if (not rc["reachable"]) or float(rc["dist_to_base_m"]) > max(0.68, float(standoff) + 0.16) or float(rc["dist_to_base_m"]) < 0.36:
            st = self.state()
            bp = st["base_pos"]
            dist = math.hypot(tx - bp[0], ty - bp[1])
            ux = (bp[0] - tx) / max(dist, 1e-6)
            uy = (bp[1] - ty) / max(dist, 1e-6)
            stand_xy = [tx + float(standoff) * ux, ty + float(standoff) * uy]
            self.navigate_to(stand_xy, tol=0.14, max_steps=180, gripper=gripper)
            if self.done:
                return {"ok": True, "terminated": True}
        # Closed-loop yaw face-target alignment (<= 6 short turn bursts, stops within +-18 deg)
        for _turn_i in range(6):
            rc = self.check_reach(xyz)
            dyaw = float(rc["rel_yaw_deg"])
            if abs(dyaw) <= 18.0 or self.done:
                break
            turn_cmd = max(-0.85, min(0.85, dyaw / 45.0))
            if abs(turn_cmd) < 0.25:
                turn_cmd = 0.25 if dyaw > 0 else -0.25
            self.move_base(0.0, 0.0, turn_cmd, steps=10, gripper=gripper)
        st_end = self.state()
        rc_end = self.check_reach(xyz)
        if (not self.done) and rc_end["reachable"] and rc_end["facing_ok"]:
            self._emit_pre_end_lookahead("reposition_for_reach aligned at standoff")
        return {
            "ok": bool(rc_end["reachable"] and rc_end["facing_ok"]),
            "base_pos": st_end["base_pos"],
            "base_yaw_deg": st_end["base_yaw_deg"],
            "reach": rc_end,
            "nav_epoch": self._nav_epoch,
            "terminated": bool(self.done),
        }

    def push_door_closed(
        self,
        door_xyz: Sequence[float],
        push_dxyz: Sequence[float],
        *,
        increments: int = 4,
        gripper: float | str = "hold",
    ) -> dict[str, Any]:
        """Closed-loop cabinet/fridge/drawer push: steps incrementally along `push_dxyz` checking `robo.done` & `task_progress`."""
        self._door_push_calls += 1
        if self.done:
            return {"ok": True, "terminated": True}
        rc = self.check_reach(door_xyz)
        if not rc["reachable"] or not rc["facing_ok"]:
            self.reposition_for_reach(door_xyz, standoff=0.55, gripper=gripper)
        self.move_to(door_xyz, gripper=gripper, step_clip=0.025, max_steps=90)
        n_inc = max(1, min(int(increments), 8))
        dx, dy, dz = [float(push_dxyz[i]) / float(n_inc) for i in range(3)]
        for _ in range(n_inc):
            if self.done:
                break
            r = self.move_delta([dx, dy, dz], gripper=gripper, step_clip=0.025, max_steps=60)
            tp = self.state().get("task_progress") or {}
            if tp.get("cabinet_closed") is True or tp.get("door_closed") is True or self.done:
                break
            if r.get("stalled"):
                break
        st = self.state()
        return {
            "eef_pos": st["eef_pos"],
            "task_progress": st["task_progress"],
            "terminated": bool(self.done),
        }

    @staticmethod
    def _step_result(payload: dict[str, Any]) -> dict[str, Any]:
        log = payload.get("log")
        if isinstance(log, dict) and isinstance(log.get("result"), dict):
            return log["result"]
        return payload

    def navigate_to(self, xy: Sequence[float], *, tol: float = 0.20, max_steps: int = 300, gripper: float | str = "hold") -> dict[str, Any]:
        if self.done:
            return {"reached": True, "terminated": True}
        raw_p = self._exec_tool("navigate_to", {"xy": [float(xy[0]), float(xy[1])], "tol": float(tol), "max_steps": int(max_steps), "gripper": gripper})
        p = dict(self._step_result(raw_p))
        self._nav_epoch += 1
        try:
            prims = getattr(self._toolkit, "_primitives", None)
            if prims is not None and hasattr(prims, "_pos_jac"):
                prims._pos_jac = None
        except Exception:
            pass
        st = self.state()
        if (p.get("stuck") or p.get("ok") is False) and not self.done:
            self._cell_flags["phys_fail"] = True
        elif (not self.done) and float(p.get("moved", 0.0) or 0.0) >= 0.25:
            self._emit_pre_end_lookahead("navigate_to arrived at target station")
        p.setdefault("base_pos", st["base_pos"])
        p["nav_epoch"] = self._nav_epoch
        p["terminated"] = bool(self.done)
        return p

    def move_base(self, forward: float = 0.0, lateral: float = 0.0, turn: float = 0.0, *, steps: int = 10, gripper: float | str = "hold") -> dict[str, Any]:
        if self.done:
            return {"terminated": True}
        raw_p = self._exec_tool(
            "move_base",
            {"forward": float(forward), "lateral": float(lateral), "turn": float(turn), "steps": int(steps), "gripper": gripper},
        )
        p = dict(self._step_result(raw_p))
        self._nav_epoch += 1
        try:
            prims = getattr(self._toolkit, "_primitives", None)
            if prims is not None and hasattr(prims, "_pos_jac"):
                prims._pos_jac = None
        except Exception:
            pass
        st = self.state()
        p.setdefault("base_pos", st["base_pos"])
        p["nav_epoch"] = self._nav_epoch
        p["terminated"] = bool(self.done)
        return p

    def move_to(
        self,
        xyz: Sequence[float],
        gripper: float | str = "hold",
        *,
        step_clip: float = 0.02,
        max_steps: int = 160,
        tol: float = 0.015,
    ) -> dict[str, Any]:
        """Reach-checked & auto-chunked OSC arm move (<= 0.25m per segment)."""
        if self.done:
            return {"reached": True, "terminated": True}
        target = [float(v) for v in xyz]
        rc = self.check_reach(target)
        if not rc["reachable"]:
            err_msg = (
                rc.get("warning")
                if not rc.get("z_reachable", True)
                else f"Target planar dist {rc['dist_to_base_m']}m > {MAX_BASE_REACH_M}m reach limit; call robo.reposition_for_reach(target) first!"
            )
            return {
                "reached": False,
                "need_navigate": bool(rc.get("z_reachable", True)),
                "z_reachable": bool(rc.get("z_reachable", True)),
                "dist_to_base_m": rc["dist_to_base_m"],
                "rel_yaw_deg": rc["rel_yaw_deg"],
                "suggested_nav_xy": rc["suggested_nav_xy"],
                "error": err_msg,
                "terminated": bool(self.done),
            }
        cur = self.state()["eef_pos"]
        dist_3d = math.sqrt(sum((target[i] - cur[i]) ** 2 for i in range(3)))
        n_seg = max(1, int(math.ceil(dist_3d / MAX_ARM_STEP_M)))
        seg_dist = dist_3d / float(n_seg)
        # Per-segment step budget prevents 20-34s OSC runaway flights while leaving room for loaded moves!
        seg_max_steps = min(int(max_steps), max(55, int(math.ceil(seg_dist / 0.006)) + 30))
        last_sr: dict[str, Any] = {}
        total_steps = 0
        stalled = False
        diverged = False
        prev_eef = list(cur)
        for i in range(1, n_seg + 1):
            frac = float(i) / float(n_seg)
            wp = [cur[j] + (target[j] - cur[j]) * frac for j in range(3)]
            seg_start_dist = math.sqrt(sum((float(prev_eef[j]) - float(wp[j])) ** 2 for j in range(3)))
            raw_r = self._exec_tool(
                "move_to",
                {"xyz": wp, "gripper": gripper, "step_clip": float(step_clip), "max_steps": int(seg_max_steps), "tol": float(tol)},
            )
            last_sr = self._step_result(raw_r)
            total_steps += int(last_sr.get("steps_used", last_sr.get("steps", 0)) or 0)
            if self.done:
                break
            eef_seg = last_sr.get("final_eef_pos") or last_sr.get("eef") or self.state()["eef_pos"]
            moved_m = math.sqrt(sum((float(eef_seg[j]) - float(prev_eef[j])) ** 2 for j in range(3)))
            rem_wp = math.sqrt(sum((float(eef_seg[j]) - float(wp[j])) ** 2 for j in range(3)))
            prev_eef = [float(v) for v in eef_seg]
            # OSC Jacobian runaway guard: abort immediately if arm moved AWAY from waypoint (+8cm)!
            if rem_wp > seg_start_dist + 0.08:
                diverged = True
                self._diverged_aborts += 1
                self._move_stalls_aborted += 1
                try:
                    prims = getattr(self._toolkit, "_primitives", None)
                    if prims is not None and hasattr(prims, "_pos_jac"):
                        prims._pos_jac = None
                except Exception:
                    pass
                break
            # Anti-jam early-abort (Iter C6: tightened to true dead-stop < 4mm so slow contact pushes on lids/doors never falsely abort!)
            if moved_m < 0.004 and rem_wp > 0.08:
                stalled = True
                self._move_stalls_aborted += 1
                break
        st_now = self.state()
        eef_now = last_sr.get("final_eef_pos") or last_sr.get("eef") or st_now["eef_pos"]
        raw_dist = last_sr.get("final_dist_m", last_sr.get("final_dist"))
        if raw_dist is not None and not diverged and not stalled:
            fdist = float(raw_dist)
        else:
            fdist = math.sqrt(sum((float(eef_now[j]) - target[j]) ** 2 for j in range(3)))
        reached = bool((not stalled) and (not diverged) and ((last_sr.get("ok") is True) or (fdist <= max(float(tol), 0.025)) or self.done))
        if diverged or stalled or ((not reached) and (fdist > 0.10)):
            self._cell_flags["phys_fail"] = True
        out_r = {
            "target_xyz": [round(v, 4) for v in target],
            "final_eef_pos": [round(float(v), 4) for v in eef_now],
            "final_dist_m": round(fdist, 4) if math.isfinite(fdist) else None,
            "reached": reached,
            "stalled": stalled,
            "diverged": diverged,
            "segments": n_seg,
            "steps_used": total_steps,
            "terminated": bool(self.done),
        }
        if diverged or stalled or (not reached and fdist > 0.12):
            rc_now = self.check_reach(target)
            out_r["hint"] = (
                f"Arm {'diverged (Jacobian reset)' if diverged else 'stalled/jammed'} (dist={round(fdist,3)}m, rel_yaw={rc_now['rel_yaw_deg']}deg, facing_ok={rc_now['facing_ok']}); "
                "call robo.reposition_for_reach(target) or back up with robo.move_base(-0.4, 0, steps=12)!"
            )
        return out_r

    def move_delta(self, dxyz: Sequence[float], gripper: float | str = "hold", *, step_clip: float = 0.02, max_steps: int = 80) -> dict[str, Any]:
        if self.done:
            return {"reached": True, "terminated": True}
        cur = self.state()["eef_pos"]
        target = [cur[i] + float(dxyz[i]) for i in range(3)]
        return self.move_to(target, gripper=gripper, step_clip=step_clip, max_steps=max_steps)

    def rotate_pitch(self, target_pitch: float = 0.6, *, gripper: float = 1.0, n: int = 12) -> dict[str, Any]:
        return self._exec_tool("rotate_pitch", {"target_pitch": float(target_pitch), "gripper": float(gripper), "n": int(n)})

    def rotate_wrist(
        self,
        drot: Sequence[float] = (0.0, 0.0, 0.0),
        *,
        gripper: float | str = "hold",
        n: int = 12,
    ) -> dict[str, Any]:
        """Apply 3-DOF wrist axis-angle rotation `drot=(rx, ry, rz)` rad (pitch/roll/yaw) while holding xyz."""
        if self.done:
            return {"ok": True, "terminated": True}
        arr = [float(v) for v in drot]
        if len(arr) != 3:
            raise ValueError(f"drot must have 3 elements (rx, ry, rz), got {arr!r}")
        raw_p = self._exec_tool("rotate_wrist", {"drot": arr, "gripper": gripper, "n": max(1, min(int(n), 40))})
        p = dict(self._step_result(raw_p))
        st = self.state()
        p.setdefault("eef_pos", st["eef_pos"])
        p.setdefault("eef_quat", st["eef_quat"])
        p["task_progress"] = st["task_progress"]
        p["terminated"] = bool(self.done)
        return p

    def rotate_roll(self, delta_roll: float = 0.6, *, gripper: float | str = "hold", n: int = 12) -> dict[str, Any]:
        """Roll the wrist about OSC control-y axis (radians)."""
        return self.rotate_wrist((0.0, float(delta_roll), 0.0), gripper=gripper, n=n)

    def rotate_yaw(self, delta_yaw: float = 0.6, *, gripper: float | str = "hold", n: int = 12) -> dict[str, Any]:
        """Twist/yaw the wrist about OSC control-z axis (radians; ideal for stove knobs & vertical handles)."""
        return self.rotate_wrist((0.0, 0.0, float(delta_yaw)), gripper=gripper, n=n)

    def orient_eef(
        self,
        target: Any = "down",
        *,
        yaw_deg: float | None = None,
        gripper: float | str = "hold",
        max_iters: int = 6,
        tol_deg: float = 10.0,
    ) -> dict[str, Any]:
        """0-LLM closed-loop wrist orientation servo (eliminates 15-30 turns of manual rotation loops!).
        `target`: 'down' (top-down grasp), 'forward' (horizontal handle/microwave/fridge),
        3x3 rotation matrix, or 4-element xyzw quaternion. Auto-adapts to base_yaw frame!"""
        self._orient_calls += 1
        if self.done:
            return {"ok": True, "err_deg": 0.0, "terminated": True}
        from scipy.spatial.transform import Rotation as _Rot

        st0 = self.state()
        byaw_rad = math.radians(float(st0.get("base_yaw_deg", 0.0) or 0.0))
        r_cur0 = _Rot.from_quat(np.asarray(st0["eef_quat"], dtype=np.float64))
        extra_yaw = math.radians(float(yaw_deg)) if yaw_deg is not None else 0.0
        if isinstance(target, str):
            tl = target.strip().lower()
            if tl == "down":
                if yaw_deg is None:
                    # Iter C5: preserve current wrist yaw when yaw_deg=None — align ONLY tool +Z to world -Z!
                    # Eliminates 15.5-deg yaw ping-pong & redundant Jacobian probes when gripper already points down!
                    cur_z = r_cur0.as_matrix()[:, 2]
                    tgt_z = np.array([0.0, 0.0, -1.0], dtype=np.float64)
                    dot = float(np.clip(np.dot(cur_z, tgt_z), -1.0, 1.0))
                    if dot >= 0.99999:
                        r_tgt = r_cur0
                    elif dot <= -0.99999:
                        r_tgt = _Rot.from_euler("z", byaw_rad) * _Rot.from_euler("y", math.pi)
                    else:
                        ax = np.cross(cur_z, tgt_z)
                        ax_n = float(np.linalg.norm(ax))
                        r_tgt = _Rot.from_rotvec((ax / ax_n) * math.acos(dot)) * r_cur0
                else:
                    # Explicit jaw yaw requested: tool -Z straight down + base_yaw + yaw_deg
                    r_tgt = _Rot.from_euler("z", byaw_rad + extra_yaw) * _Rot.from_euler("y", math.pi)
            elif tl in ("forward", "horiz", "horizontal"):
                # Tool +Z pointing forward along base heading
                r_tgt = _Rot.from_euler("z", byaw_rad + extra_yaw) * _Rot.from_euler("y", math.pi / 2.0)
            else:
                raise ValueError(f"Unsupported orient_eef preset: {target!r} (use 'down', 'forward', 3x3 mat, or xyzw quat)")
        else:
            arr = np.asarray(target, dtype=np.float64)
            if arr.shape == (3, 3):
                r_tgt = _Rot.from_matrix(arr)
            elif arr.size == 4:
                r_tgt = _Rot.from_quat(arr.reshape(4))
            else:
                raise ValueError(f"target must be 'down', 'forward', 3x3 matrix, or 4-vec xyzw quat; got shape {arr.shape}")

        def _err_vec(st_d: dict[str, Any]) -> np.ndarray:
            r_cur = _Rot.from_quat(np.asarray(st_d["eef_quat"], dtype=np.float64))
            return (r_tgt * r_cur.inv()).as_rotvec()

        # Default mapping from world rotvec to OSC base-local drot: Rz(-base_yaw)
        cy, sy = math.cos(-byaw_rad), math.sin(-byaw_rad)
        map_mat = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        # Iter C5: damped gain (1.15 vs 2.6) prevents +-15.5 deg overshoot ping-pong!
        gain = 1.15
        holding_now = (gripper == self.CLOSE) or (0.005 < float(st0.get("gripper_opening", 0.0) or 0.0) < 0.068)
        st_cur = st0
        err = _err_vec(st_cur)
        err_deg = math.degrees(float(np.linalg.norm(err)))
        iters = 0
        probed_jac = False
        for _ in range(max(1, min(int(max_iters), 8))):
            if self.done or err_deg <= float(tol_deg):
                break
            iters += 1
            cmd = np.clip((map_mat @ err) * gain, -1.6, 1.6)
            n_steps = max(4, min(20, int(round(err_deg / 5.0))))
            self.rotate_wrist(cmd.tolist(), gripper=gripper, n=n_steps)
            st_next = self.state()
            err_next = _err_vec(st_next)
            err_next_deg = math.degrees(float(np.linalg.norm(err_next)))
            # Self-calibrating rotational Jacobian fallback ONLY when empty-handed (never shake held objects!)
            if (not probed_jac) and (not holding_now) and err_next_deg >= err_deg * 0.90 and err_next_deg > float(tol_deg) and not self.done:
                probed_jac = True
                cols = []
                for ax in range(3):
                    r0 = _Rot.from_quat(np.asarray(self.state()["eef_quat"], dtype=np.float64))
                    probe = [0.0, 0.0, 0.0]
                    probe[ax] = 0.5
                    self.rotate_wrist(probe, gripper=gripper, n=6)
                    r1 = _Rot.from_quat(np.asarray(self.state()["eef_quat"], dtype=np.float64))
                    cols.append((r1 * r0.inv()).as_rotvec() / 0.5)
                j_rot = np.stack(cols, axis=1)
                col_n = np.linalg.norm(j_rot, axis=0)
                if float(np.min(col_n)) > 1e-3:
                    map_mat = np.linalg.pinv(j_rot)
                    gain = 0.95
                st_next = self.state()
                err_next = _err_vec(st_next)
                err_next_deg = math.degrees(float(np.linalg.norm(err_next)))
            elif (probed_jac or holding_now) and err_next_deg > err_deg + 2.0:
                st_cur, err, err_deg = st_next, err_next, err_next_deg
                break
            st_cur, err, err_deg = st_next, err_next, err_next_deg
        return {
            "ok": bool(err_deg <= max(float(tol_deg), 14.0) or self.done),
            "err_deg": round(err_deg, 1),
            "iters": iters,
            "eef_quat": st_cur["eef_quat"],
            "eef_pos": st_cur["eef_pos"],
            "terminated": bool(self.done),
        }

    def set_gripper(self, gripper: float = 1.0, steps: int = 10) -> dict[str, Any]:
        p = self._exec_tool("set_gripper", {"gripper": float(gripper), "steps": int(steps)})
        st = self.state()
        return {"gripper": float(gripper), "gripper_opening": st["gripper_opening"], "terminated": bool(self.done), "raw": p}

    def release(self, steps: int = 10) -> dict[str, Any]:
        p = self._exec_tool("release", {"steps": int(steps)})
        if not self.done:
            self._emit_pre_end_lookahead("release completed, ready for retract/next turn")
        return {"terminated": bool(self.done), "raw": p}

    def scripted_grasp(self, xyz: Sequence[float], *, approach_z: float = 0.10, grasp_z_offset: float = 0.0, step_clip: float = 0.02) -> dict[str, Any]:
        rc = self.check_reach(xyz)
        if not rc["reachable"]:
            self._cell_flags["phys_fail"] = True
            return {"ok": False, "need_navigate": True, **rc}
        p = self._exec_tool(
            "scripted_grasp",
            {"xyz": [float(v) for v in xyz], "approach_z": float(approach_z), "grasp_z_offset": float(grasp_z_offset), "step_clip": float(step_clip)},
        )
        p["terminated"] = bool(self.done)
        return p

    def pick_and_lift(
        self,
        xyz: Sequence[float],
        *,
        hover_dz: float = 0.10,
        lift_dz: float = 0.14,
        grasp_dz: float = 0.0,
        auto_regrasp: bool = True,
        auto_reposition: bool = True,
    ) -> dict[str, Any]:
        target = [float(xyz[0]), float(xyz[1]), float(xyz[2]) + float(grasp_dz)]
        rc = self.check_reach(target)
        if auto_reposition and (not rc["reachable"] or not rc["facing_ok"]) and not self.done:
            self.reposition_for_reach(target, gripper=self.OPEN)
            rc = self.check_reach(target)
        if not rc["reachable"]:
            return {"holding": False, "need_navigate": True, **rc}
        self.set_gripper(self.OPEN, steps=8)
        r_h = self.move_to([target[0], target[1], target[2] + float(hover_dz)], gripper=self.OPEN)
        if not r_h.get("reached") or self.done:
            return {"holding": False, "stage": "hover", "terminated": bool(self.done), **r_h}
        r_d = self.move_to(target, gripper=self.OPEN, step_clip=0.018)
        self.set_gripper(self.CLOSE, steps=12)
        st_c = self.state()
        mini_dz = min(0.04, max(0.02, float(lift_dz) * 0.3))
        if not self.done and float(st_c["gripper_opening"]) >= 0.006:
            self.move_to([target[0], target[1], target[2] + mini_dz], gripper=self.CLOSE, step_clip=0.020, max_steps=60)
            st_c = self.state()
        regrasp_tried = False
        if auto_regrasp and not self.done and float(st_c["gripper_opening"]) < 0.006:
            self._local_regrasps += 1
            regrasp_tried = True
            self.set_gripper(self.OPEN, steps=6)
            self.move_to([target[0], target[1], target[2] - 0.012], gripper=self.OPEN, step_clip=0.015, max_steps=70)
            self.set_gripper(self.CLOSE, steps=14)
            st_c = self.state()
            if float(st_c["gripper_opening"]) >= 0.006:
                self._local_regrasp_hits += 1
        if not self.done and float(st_c["gripper_opening"]) >= 0.006 and float(lift_dz) > mini_dz + 0.03:
            self._emit_pre_end_lookahead("pick_and_lift confirmed holding, lifting clear")
        r_l = self.move_to([target[0], target[1], target[2] + float(lift_dz)], gripper=self.CLOSE)
        st = self.state()
        holding = bool(st["gripper_opening"] >= 0.006)
        if not holding and not self.done:
            self._cell_flags["phys_fail"] = True
        return {
            "holding": holding,
            "regrasp_tried": regrasp_tried,
            "gripper_opening": st["gripper_opening"],
            "eef_pos": st["eef_pos"],
            "task_progress": st["task_progress"],
            "terminated": bool(self.done),
        }

    def place_and_retract(
        self,
        xyz: Sequence[float],
        *,
        hover_dz: float = 0.12,
        retract_dz: float = 0.12,
        auto_reposition: bool = True,
    ) -> dict[str, Any]:
        target = [float(xyz[0]), float(xyz[1]), float(xyz[2])]
        rc = self.check_reach(target)
        if auto_reposition and (not rc["reachable"] or not rc["facing_ok"]) and not self.done:
            self.reposition_for_reach(target, gripper="hold")
            rc = self.check_reach(target)
        if not rc["reachable"]:
            return {"placed": False, "need_navigate": True, **rc}
        self.move_to([target[0], target[1], target[2] + float(hover_dz)], gripper=self.CLOSE)
        self.move_to(target, gripper=self.CLOSE, step_clip=0.018)
        self.release(steps=10)
        if not self.done:
            self._emit_pre_end_lookahead("place_and_retract retracting clear")
            self.move_to([target[0], target[1], target[2] + float(retract_dz)], gripper=self.OPEN)
        st = self.state()
        return {"placed": True, "task_progress": st["task_progress"], "terminated": bool(self.done)}


ROBOCASA_TOOL_MANUAL = """You are Galbot-RUA controlling a PandaOmron mobile manipulator in RoboCasa365 (MuJoCo kitchen) via the `python`, `commit_stage`, and `finish` tools.

## Environment & Mobile-Manipulation Rules
- World frame: metres & radians, +z UP. The mobile base moves in `(x, y)` with heading `base_yaw_deg`; the Panda arm mounts on the base and has a safe planar reach radius of **`<= 0.76 m`** from `base_pos`.
- Cameras (all 256x256, moving WITH the robot!): `agentview` (shoulder view — primary), `navview` (forward floor view), `wrist` (on gripper).
- **CRITICAL BASE-MOTION RULE**: Whenever `robo.navigate_to(...)` or `robo.move_base(...)` runs, `nav_epoch` increments and all previous camera pixel measurements become stale — ALWAYS re-measure with fresh `robo.locate()` / `robo.query_world_map()` / `robo.show()` after moving the base!
- **LIVE SUCCESS FEEDBACK**: Read `robo.success_criteria()` on Turn 0 and monitor `robo.state()["task_progress"]` inside local Python `for` loops to verify doors/drawers/knobs/appliances actually advanced!

## `robo` Python API (persistent namespace with `np`, `math`, `cv2`, `json`)
- `robo.state(step=-1)` -> dict `{task, eef_pos, base_pos, base_yaw_deg, gripper_opening, nav_epoch, task_progress, success, terminated}`.
- `robo.success_criteria()` -> Python source of `_check_success` showing exact target sub-conditions & thresholds.
- `robo.locate(prompt, camera='agentview', min_score=0.2, z_band=None)` -> `LocateResult(found, xyz, top_z, min_xyz, max_xyz, pixel_rc, score)` via SAM 3.1 + outlier-filtered world map!
- `robo.locate_many([p1, p2, ...], camera='agentview')` -> batch-locate multiple targets against ONE cached RGB + world_map snapshot!
- `robo.zoom(camera='agentview', row=128, col=128, scale=2.5)` -> attach zoomed high-res crop around `(row, col)` (0 sim steps).
- `robo.query_world_map(z_min=0.85, z_max=0.95, x_range=None, y_range=None, camera='agentview')` -> clusters inside a height band (great for denoising 256x256 counters/handles/floors).
- `robo.back_project(row, col, camera='agentview')` -> `[x, y, z]` world coordinate for a single pixel (`None` if invalid).
- `robo.back_project_batch(pixels, camera='agentview')` -> dict `{"results": [...], "summary": {"median_xyz": [x, y, z]}}` under 1..50 `(row, col)` pixels.
- `robo.image(camera='agentview')` / `robo.floor_overlay()` / `robo.world_map(camera='agentview')` / `robo.show(camera='agentview' | 'navview' | 'navview_floor' | 'wrist')`.
- `robo.check_reach(xyz)` -> 0-step check returning `{reachable, facing_ok, dist_to_base_m, rel_yaw_deg, suggested_nav_xy, suggested_turn_deg}`.
- `robo.reposition_for_reach(xyz, standoff=0.52, gripper='hold')` -> **ONE-CALL 0-LLM closed-loop base alignment**! Automatically backs up if jammed/too close, navigates to ideal standoff distance, and rotates base yaw to face `xyz` within +-18 deg! ALWAYS prefer this over hand-rolling multi-turn `move_base` loops when `facing_ok=False`, `!reachable`, or `move_to` returns `stalled=True`!
- `robo.push_door_closed(door_xyz, push_dxyz, increments=4, gripper='hold')` -> closed-loop cabinet/fridge door closer checking `task_progress` after each increment (stops immediately once `cabinet_closed`/`robo.done` is True!).
- `robo.navigate_to(xy, tol=0.20, max_steps=300, gripper='hold')` -> drive base toward `(x, y)` facing it (note: no obstacle path planning; if `stuck=True`, back up/sidestep with `move_base`!).
- `robo.move_base(forward=0.0, lateral=0.0, turn=0.0, steps=10, gripper='hold')` -> raw local-frame base velocities in `[-1, 1]`.
- `robo.move_to(xyz, gripper='hold', step_clip=0.02, max_steps=160)` -> reach-checked & auto-chunked (`<= 0.25m`/segment) OSC arm motion!
- `robo.orient_eef(target='down'|'forward'|rot_mat_or_quat, yaw_deg=None, gripper='hold')` -> optional wrist reset helper (use ONLY ONCE if the gripper is badly tilted >25 deg from vertical; for normal grasps, lids, handles, and stove knobs use direct `rotate_wrist`/`rotate_yaw`/`rotate_roll` instead of calling `orient_eef` repeatedly!).
- `robo.move_delta(dxyz, gripper='hold')` / `robo.rotate_pitch(target_pitch, gripper=1.0, n=12)` / `robo.rotate_wrist(drot=(rx, ry, rz), gripper='hold', n=12)` / `robo.rotate_roll(rad)` / `robo.rotate_yaw(rad)` (FULL 3-DOF wrist orientation for fine twists/stove knobs!).
- `robo.set_gripper(robo.OPEN | robo.CLOSE, steps=10)` / `robo.release(steps=10)`.
- `robo.scripted_grasp(xyz, approach_z=0.10, grasp_z_offset=0.0)` / `robo.pick_and_lift(xyz, auto_reposition=True, ...)` / `robo.place_and_retract(xyz, auto_reposition=True, ...)` (PREFERRED 1-call macros with auto base-repositioning, mini-lift slip re-grasp, and Pre-End overlap!).
- `robo.done` -> True immediately once RoboCasa's native `_check_success` fires.

## High-SR Execution Strategy
1. Turn 0: Print `robo.success_criteria()` + `robo.state()["task_progress"]` + locate initial targets (`robo.locate(...)` / `query_world_map`) in `# @stage 1`, and immediately navigate closer or start the first arm motion in `# @stage 2`!
2. Before any grasp/pull/place, ensure `check_reach(xyz)["reachable"]` is True; if not, call `robo.navigate_to(suggested_nav_xy)` (prefer `navigate_to` over repeated small `move_base` turns for cross-kitchen travel!), then re-locate! **Carry safety**: when holding a small/thin item (knife, sausage, lemon, drumstick), lift arm cleanly (`z >= 1.15m`) BEFORE lateral `move_base` / `reposition_for_reach` so it never snags counter edges and drops to the unreachable floor (`z < 0.34m`).
3. For drawers/doors/faucets/knobs: use `robo.rotate_wrist((rx, ry, rz), gripper='hold')` / `rotate_yaw()` / `rotate_roll()` to align the jaws (e.g., rotate 90 deg for vertical cabinet handles; grasp stove knob with `CLOSE` then twist with `rotate_wrist` / `rotate_yaw`!), and write a 3-5 step local Python `for` loop checking `robo.state()["task_progress"]` after each step (`break` immediately when `robo.done` or criterion reaches threshold).
4. **Anti-jam & Orientation Recovery**: If `move_to`/`move_delta` returns `reached=False` or `eef_pos` barely moves (< 1 cm) near a cabinet, counter, or microwave door, DO NOT repeat `move_to`/`move_delta` at the jammed pose! Immediately back up or sidestep the mobile base (`robo.move_base(-0.35, 0, steps=12)` / `robo.move_base(0, ±0.35, steps=12)`) to clear the collision and raise the arm, then re-approach cleanly! Also prefer direct `robo.rotate_wrist`/`rotate_yaw`/`rotate_roll` over writing custom multi-turn orientation loops.
5. NEVER give up early while `robo.done` is False — inspect `robo.state()["task_progress"]` (which also reports `washed_loc` / `handle_state` / sub-predicate booleans) to see which exact condition is still False and fix it directly. Once `robo.done` is True, stop immediately (or call `finish(status="success")`).
"""


class RoboCasaLiveAdapter(BaseBenchLiveAdapter):
    """LiveHostAdapter for RoboCasa365 via RPent `env_only=True` + shared SAM 3.1 socket."""

    backend_name = "robocasa"
    primary_camera = "agentview"
    supports_demos = False
    default_enable_mid_flight_drop_watchdog = False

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
        robo = RoboCasaRobot(toolkit, sam3_client=sam3_client, step_limit=step_limit)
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
        base = robocasa_capability()
        return CapabilitySpec(**{**base.__dict__, "primary_camera": "agentview", "cameras": ("agentview", "navview", "wrist")})

    def audit_camera_order(self) -> list[tuple[str, str]]:
        return [("agentview", "agentview.png"), ("navview", "navview.png"), ("wrist", "wrist.png")]

    def execute_direct_eef(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        try:
            if tool_name == "act_eef":
                pos = args.get("position")
                grip = self.robo.CLOSE if bool(args.get("gripper_closed")) else self.robo.OPEN
                steps = int(args["steps"]) if args.get("steps") else 80
                st = getattr(self.robo, "_last_state", None) or (self.robo.state() if hasattr(self.robo, "state") else {})
                cur_p = st.get("eef_pos")
                cur_q = st.get("eef_quat")  # MuJoCo XYZW
                qwxyz = args.get("quaternion_wxyz")
                rot_deg = 0.0
                q_xyzw: list[float] | None = None
                if isinstance(qwxyz, (list, tuple)) and len(qwxyz) == 4:
                    w, x, y, z = (float(v) for v in qwxyz)
                    n = math.sqrt(w * w + x * x + y * y + z * z)
                    if n > 1e-8:
                        q_xyzw = [x / n, y / n, z / n, w / n]
                        if isinstance(cur_q, (list, tuple)) and len(cur_q) == 4:
                            cq = [float(v) for v in cur_q]
                            cn = math.sqrt(sum(v * v for v in cq))
                            if cn > 1e-8:
                                dot = abs(sum(a * (b / cn) for a, b in zip(q_xyzw, cq)))
                                rot_deg = math.degrees(2.0 * math.acos(min(1.0, max(0.0, dot))))
                dist_m = (
                    math.dist([float(v) for v in pos[:3]], [float(v) for v in cur_p[:3]])
                    if (pos is not None and cur_p is not None)
                    else 0.1
                )
                out: dict[str, Any] = {}
                done_now = bool(getattr(self.robo, "done", False))
                if q_xyzw is not None and rot_deg >= 8.0 and not done_now:
                    out["orient"] = self.robo.orient_eef(q_xyzw, gripper=grip)
                if not bool(getattr(self.robo, "done", False)):
                    if dist_m < 0.003 and rot_deg < 8.0:
                        out["gripper"] = self.robo.set_gripper(grip, steps=min(18, max(8, steps // 8)))
                    elif pos is not None and dist_m >= 0.003:
                        out["move"] = self.robo.move_to(pos, gripper=grip, max_steps=steps)
                return {"ok": True, "result": out}
            if tool_name == "move_base":
                dx = float(args.get("dx") or 0.0)
                dy = float(args.get("dy") or 0.0)
                dyaw = float(args.get("dyaw") or 0.0)
                st = self.robo.state() if hasattr(self.robo, "state") else (getattr(self.robo, "_last_state", None) or {})
                bp = st.get("base_pos") or [0.0, 0.0, 0.0]
                byaw_rad = math.radians(float(st.get("base_yaw_deg", 0.0) or 0.0))
                out_b: dict[str, Any] = {}
                if math.hypot(dx, dy) >= 0.01 and not bool(getattr(self.robo, "done", False)):
                    wx = float(bp[0]) + dx * math.cos(byaw_rad) - dy * math.sin(byaw_rad)
                    wy = float(bp[1]) + dx * math.sin(byaw_rad) + dy * math.cos(byaw_rad)
                    out_b["navigate"] = self.robo.navigate_to([wx, wy], tol=0.06, max_steps=160)
                if abs(dyaw) >= 0.03 and not bool(getattr(self.robo, "done", False)):
                    tgt_yaw = ((byaw_rad + dyaw + math.pi) % (2.0 * math.pi)) - math.pi
                    for _ in range(12):
                        st_t = self.robo.state() if hasattr(self.robo, "state") else {}
                        cur_yaw = math.radians(float(st_t.get("base_yaw_deg", 0.0) or 0.0))
                        err = ((tgt_yaw - cur_yaw + math.pi) % (2.0 * math.pi)) - math.pi
                        if abs(err) <= math.radians(8.0) or bool(getattr(self.robo, "done", False)):
                            break
                        turn_cmd = max(-0.85, min(0.85, err / 0.65))
                        if abs(turn_cmd) < 0.22:
                            turn_cmd = 0.22 if err > 0 else -0.22
                        out_b["turn"] = self.robo.move_base(0.0, 0.0, turn_cmd, steps=8)
                        if not hasattr(self.robo, "state"):
                            break
                if not out_b:
                    out_b["noop"] = self.robo.move_base(0.0, 0.0, 0.0, steps=2)
                return {"ok": True, "result": out_b}
            return {"ok": False, "error": f"Unsupported RoboCasa Direct-EEF tool {tool_name!r}"}
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    def tool_reference_markdown(self) -> str:
        return ROBOCASA_TOOL_MANUAL

    def is_done_early(self) -> tuple[bool, str]:
        if self.robo.done:
            return (True, "robocasa_native_success")
        return (False, "")

    def latest_frames(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for cam in ("agentview", "navview", "wrist"):
            try:
                out[cam] = self.robo.image(cam, step=-1)
            except Exception:
                pass
        return out

    def state_snapshot(self) -> dict[str, Any]:
        st = self.robo._last_state or self.robo.state()
        q_xyzw = st.get("eef_quat")
        q_wxyz = (
            [round(float(q_xyzw[3]), 4), round(float(q_xyzw[0]), 4), round(float(q_xyzw[1]), 4), round(float(q_xyzw[2]), 4)]
            if isinstance(q_xyzw, (list, tuple)) and len(q_xyzw) == 4
            else None
        )
        opening = float(st.get("gripper_opening", 0.0) or 0.0)
        return {
            "task": self.task_name,
            "seed": self.seed,
            "backend": self.backend_name,
            "instruction": self.instruction,
            "steps_used": self.robo._steps_counter(),
            "step_limit": self.robo._step_limit,
            "arms": {
                "right": {
                    "xyz": st.get("eef_pos", [0.0, 0.0, 0.0]),
                    "quat": q_wxyz,
                    "gripper": opening,
                    "holding": bool(0.008 <= opening <= 0.072),
                }
            },
            "base_pos": st.get("base_pos"),
            "base_yaw_deg": st.get("base_yaw_deg"),
            "task_progress": st.get("task_progress"),
            "episode_over": bool(self.robo.done),
            "iter4_stats": self.robo.rc_stats(),
            "verdict": dict(self._verdict or {}),
        }

    def probe_pixel(self, camera: str, u: int, v: int, with_sam: bool = True) -> dict[str, Any]:
        try:
            res = self.robo.back_project_batch([[v, u]], camera=camera)
            med = (res.get("summary") or {}).get("median_xyz")
            return {"camera": camera, "u": int(u), "v": int(v), "xyz_m": med, "source": "world_map"}
        except Exception as exc:
            return {"camera": camera, "u": int(u), "v": int(v), "xyz_m": None, "raw_error": str(exc)}

    def finish(self) -> dict[str, Any]:
        ok = bool(self.robo.done)
        self._verdict = {
            "finished": True,
            "success": ok,
            "score": 100.0 if ok else 0.0,
            "reason": "robocasa_native_success" if ok else "not_solved",
        }
        return dict(self._verdict)

    @classmethod
    def boot(
        cls,
        *,
        task: str,
        suite: str = "target",
        seed: int = 1,
        out_dir: Path,
        rpent_root: str,
        robocasa_assets_path: str | None = None,
        sam3_socket: str | None = None,
        cuda_device: int | None = None,
        max_episode_steps: int = 10000,
        env_endpoint: str | None = None,
    ) -> "RoboCasaLiveAdapter":
        root = str(Path(rpent_root).expanduser().resolve())
        if root not in sys.path:
            sys.path.insert(0, root)
        if robocasa_assets_path:
            os.environ["ROBOCASA_ASSETS_PATH"] = str(Path(robocasa_assets_path).expanduser().resolve())
        os.environ["PYTHONHASHSEED"] = "0"
        from robots.robocasa.robot_spec import get_robot_spec, get_toolkit
        from rpent.dashboard.events import NullDashboardEventSink
        from rpent.robots.robot_spec import RunConfig
        from rpent.utils.logging import init_output_dir

        if env_endpoint:
            from rpent.utils.rpc import make_rpc_client

            make_rpc_client(env_endpoint).call(
                "env.reconfigure",
                kwargs={"task_name": str(task), "split": str(suite), "seed": int(seed)},
                timeout_s=180.0,
            )

        out_dir = Path(out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        init_output_dir(out_dir, verbose=False)
        memory_dir = out_dir / "_memory"
        memory_dir.mkdir(exist_ok=True)
        (memory_dir / "MEMORY.md").touch()
        events = NullDashboardEventSink()
        tag = f"{task}_{suite}_s{seed}"
        args = Namespace(
            task_name=task,
            split=suite,
            seed=int(seed),
            hi_res=0,
            env_endpoint=env_endpoint,
            vla_endpoint=None,
            vla_model_path=None,
            cuda_device=cuda_device,
            max_episode_steps=int(max_episode_steps),
            memory_dir=str(memory_dir),
            output_dir=str(out_dir),
        )
        spec = get_robot_spec()
        daemons, runtime_kwargs = spec.init_runtime(args, out_dir, events, {"env"})
        runtime_kwargs.setdefault("vla_client", None)
        config = RunConfig(
            recipe_tag=tag,
            output_dir=out_dir,
            prompt_vars={"task_name": task, "split": suite, "seed": seed, "recipe_tag": tag, "memory_dir": str(memory_dir)},
            task_desc={"task_name": task, "split": suite, "seed": seed},
        )
        try:
            toolkit = get_toolkit(runtime_kwargs=runtime_kwargs, dashboard_events=events, config=config)
        except BaseException:
            for d in reversed(daemons):
                with contextlib.suppress(Exception):
                    d.stop()
            raise
        sam3 = RemoteSam3Client(sam3_socket, task=f"robocasa:{task}", case_id=tag) if sam3_socket else None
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
