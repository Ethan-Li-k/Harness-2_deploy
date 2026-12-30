"""Non-invasive Streaming+Guard & Direct-EEF(B) Adapter for RoboDojo (RGB-only XPolicyLab).

Hard Provenance Invariant:
  - RoboDojo `execution_mode="serial"` runs directly through the untouched `release/galbot-rua-xpolicylab`
    (`f72371d`) `driver.run_direct_episode` + `runtime/robodojo.py` + `runtime/robodojo_xpl_rgb.py` +
    `runtime/sandbox.py` (0 lines changed vs `f72371d`).
  - This adapter wraps the same official Bridge + NativeToolkit + bwrap cells strictly from the outside
    for `execution_mode="streaming"` (+ Code-as-Guard / AuxVLMWatcher) and `execution_mode="direct_eef"`,
    enforcing `sensor_modality="rgb_only"` (zero depth/world_map access!).
"""
from __future__ import annotations

import math
import threading
import time
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from ..substrate import BaseBenchAdapter, CapabilitySpec, robodojo_capability


class RoboDojoLiveAdapter(BaseBenchAdapter):
    """Wraps an active official XPolicyLab Bridge + NativeToolkit + bwrap persistent sandbox (RGB-only)."""

    backend_name = "robodojo"
    primary_camera = "cam_head"
    supports_demos = True

    def __init__(
        self,
        *,
        task: str,
        bridge: Any,
        toolkit: Any,
        backend: Any,
        cells: Any,
        arm: Any | None = None,
        step_limit: int = 600,
        seed: int = 0,
        available_seeds: list[int] | None = None,
        gpu: int | None = None,
        result_resolver: Callable[..., dict[str, Any] | None] | None = None,
        on_reset: Callable[[int | None], dict[str, Any]] | None = None,
        on_close: Callable[[], None] | None = None,
    ) -> None:
        self.task = str(task)
        self.seed = int(seed)
        self.available_seeds = list(available_seeds) if available_seeds else [self.seed]
        self.gpu = gpu
        self.bridge = bridge
        self.toolkit = toolkit
        self.backend = backend
        self.cells = cells
        if arm is None:
            from ..driver import SocketArmClient
            self.arm = SocketArmClient(cells.connection)
        else:
            self.arm = arm
        self.step_limit = int(step_limit)
        self._result_resolver = result_resolver
        self._on_reset = on_reset
        self._on_close = on_close
        self._closed = False
        self._lock = threading.Lock()
        self._frames: dict[str, np.ndarray] = {}
        self._instruction: str = ""
        self._verdict: dict[str, Any] = {}
        self._cap = robodojo_capability()
        self._refresh_from_obs()

    @property
    def capability(self) -> CapabilitySpec:
        return self._cap

    def audit_camera_order(self) -> list[tuple[str, str]]:
        return [
            ("cam_head", "cam_head.png"),
            ("cam_left_wrist", "cam_left_wrist.png"),
            ("cam_right_wrist", "cam_right_wrist.png"),
        ]

    def tool_reference_markdown(self) -> str | None:
        from ..driver import build_static_instructions
        from ..runtime.prompt import api_reference
        from ..runtime.robodojo_xpl_rgb import RobodojoOfficialColourRobot
        return build_static_instructions(api_reference(RobodojoOfficialColourRobot))

    def _decode_rgb(self, raw: Any) -> np.ndarray | None:
        if raw is None:
            return None
        if isinstance(raw, np.ndarray):
            if raw.ndim == 3 and raw.shape[2] >= 3:
                return np.ascontiguousarray(raw[:, :, :3], dtype=np.uint8)
            return None
        if isinstance(raw, (bytes, bytearray)):
            arr = np.frombuffer(raw, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is not None:
                return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return None

    def _refresh_from_obs(self) -> None:
        try:
            obs = self.bridge.get_obs()
        except Exception:
            return
        if not isinstance(obs, dict):
            return
        if not self._instruction:
            extra = obs.get("extra_info") or {}
            self._instruction = str(
                obs.get("instruction") or obs.get("instructions") or extra.get("detailed_instruction") or ""
            ).strip()
        vision = obs.get("vision") if isinstance(obs.get("vision"), dict) else {}
        imgs = obs.get("images") if isinstance(obs.get("images"), dict) else {}
        for key in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
            val = None
            vcam = vision.get(key)
            if isinstance(vcam, dict):
                val = vcam.get("color")
                if val is None:
                    val = vcam.get("rgb")
                if val is None:
                    val = vcam.get("image")
            elif vcam is not None:
                val = vcam
            if val is None:
                icam = imgs.get(key)
                if isinstance(icam, dict):
                    val = icam.get("color")
                    if val is None:
                        val = icam.get("rgb")
                else:
                    val = icam
            rgb = self._decode_rgb(val)
            if rgb is not None:
                self._frames[key] = rgb

    def latest_frames(self) -> dict[str, np.ndarray]:
        self._refresh_from_obs()
        return dict(self._frames)

    def robot_mask(self, camera: str = "head") -> np.ndarray | None:
        """Return FK-projected 2D robot arm mask for `camera` when sight provides `robot_pixels()`."""
        for obj in (getattr(self.toolkit, "sight", None), self.toolkit, self.bridge):
            fn = getattr(obj, "robot_pixels", None)
            if callable(fn):
                try:
                    m = fn(camera)
                    if m is not None:
                        return np.asarray(m, dtype=np.uint8)
                except Exception:
                    return None
        return None

    def state_snapshot(self) -> dict[str, Any]:
        self._refresh_from_obs()
        steps = 0
        try:
            st_steps = self.backend.env_steps()
            if st_steps is not None:
                steps = int(st_steps)
            elif getattr(self.bridge, "_action_steps", 0) > 0:
                steps = int(self.bridge._action_steps)
            elif getattr(self.bridge, "_serial", 0) > 0:
                steps = max(0, int(self.bridge._serial) - 1)
        except Exception:
            pass
        ep_over = bool(self.backend.episode_over())
        if ep_over and not self._verdict and self._result_resolver is not None:
            try:
                official = self._result_resolver(wait_s=0.0)
            except Exception:
                official = None
            if isinstance(official, dict) and "success" in official:
                ok = bool(official["success"])
                raw_score = float(official.get("score", 1.0 if ok else 0.0))
                pct_score = round(raw_score * 100.0 if raw_score <= 1.0 else raw_score, 1)
                self._verdict = {
                    "finished": True,
                    "success": ok,
                    "score": pct_score,
                    "reason": f"Official RoboDojo evaluator: {'SUCCESS' if ok else 'FAIL'} (score={pct_score:g}/100)",
                }
        arms = {
            "left": {"xyz": [0.0, 0.0, 0.0], "gripper": 0.0},
            "right": {"xyz": [0.0, 0.0, 0.0], "gripper": 0.0},
        }
        try:
            from ..runtime.robodojo import _arm_state
            obs = self.bridge.get_obs()
            raw_st = obs.get("state") or {}
            for side in ("left", "right"):
                arm_st = _arm_state(raw_st, side)
                arms[side] = {
                    "xyz": [round(float(v), 4) for v in arm_st.tcp_pos],
                    "quat": [round(float(v), 5) for v in arm_st.eef_quat],
                    "gripper": round(float(arm_st.gripper), 4),
                    "pitch": round(float(arm_st.pitch), 1),
                    "yaw": round(float(arm_st.yaw), 1),
                    "roll": round(float(arm_st.roll), 1),
                }
        except Exception:
            pass
        return {
            "task": self.task,
            "seed": self.seed,
            "backend": self.backend_name,
            "instruction": self._instruction or f"RoboDojo task: {self.task}",
            "steps_used": steps,
            "step_limit": self.step_limit,
            "table_z": 0.765,
            "arms": arms,
            "episode_over": ep_over,
            "verdict": dict(self._verdict),
        }

    def exec_code(self, code: str) -> dict[str, Any]:
        prims = getattr(self.toolkit, "_primitives", None)
        if prims is not None:
            for attr in ("cancelled",):
                ev = getattr(prims, attr, None)
                if ev is not None and hasattr(ev, "clear"):
                    ev.clear()
        t0 = time.monotonic()
        if hasattr(self.arm, "call_tool"):
            payload_raw, images = self.arm.call_tool("python", {"code": code})
            payload = payload_raw if isinstance(payload_raw, dict) else {}
            images = list(images or [])
        else:
            raw = self.arm.call("python", {"code": code})
            payload = raw.get("payload") if isinstance(raw, dict) and isinstance(raw.get("payload"), dict) else (raw if isinstance(raw, dict) else {})
            images = list(raw.get("images") or []) if isinstance(raw, dict) else []
        dt = round(time.monotonic() - t0, 3)
        self._refresh_from_obs()
        image_names = list(payload.get("images") or [])
        err = payload.get("exception") or payload.get("error")
        return {
            "stdout": str(payload.get("stdout") or ""),
            "value": payload.get("value"),
            "error": str(err) if err else None,
            "interrupted": bool(payload.get("interrupted") or (err and "Cancelled" in str(err))),
            "terminal": bool(self.backend.episode_over()),
            "images": images,
            "image_names": image_names,
            "elapsed_s": dt,
            "steps_used": int(payload.get("steps_used") or 0),
        }

    def execute_direct_eef(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Option B atomic dual-arm EEF dispatch directly on RoboDojo without exposing `robo.*` code to the VLM.

        Incrementally dispatches pose changes via `move_both_pose` (ONLY for arms whose pose changed, keeping
        stationary arms untouched) and explicitly executes `grip` for any arm whose gripper state changed so
        in-place grasps/releases actuate until fingers settle instead of terminating after 1 sim step!
        """
        if tool_name != "act_eef_dual":
            return {"ok": False, "error": f"RoboDojo Direct-EEF only supports 'act_eef_dual', got {tool_name!r}"}
        l_cfg = args.get("left") or {}
        r_cfg = args.get("right") or {}
        try:
            from ..runtime.robodojo import gripper_angles

            cur_arms = (self.state_snapshot().get("arms") or {})
            payload: dict[str, Any] = {"left_gripper": 0, "right_gripper": 0}
            grip_changes: list[tuple[str, bool]] = []
            moved_sides: list[str] = []

            for side, cfg in (("left", l_cfg), ("right", r_cfg)):
                if not isinstance(cfg, dict) or not cfg:
                    continue
                cur = cur_arms.get(side) or {}
                cur_p = cur.get("xyz")
                cur_q = cur.get("quat")
                cur_g = cur.get("gripper")
                pos = cfg.get("position")
                qwxyz = cfg.get("quaternion_wxyz")

                pos_changed = False
                if isinstance(pos, (list, tuple)) and len(pos) >= 3:
                    p_tgt = [float(v) for v in pos[:3]]
                    pos_changed = (cur_p is None) or (math.dist(p_tgt, [float(v) for v in cur_p[:3]]) >= 0.002)
                rot_changed = False
                qn: tuple[float, float, float, float] | None = None
                if isinstance(qwxyz, (list, tuple)) and len(qwxyz) == 4:
                    n = math.sqrt(sum(float(v) * float(v) for v in qwxyz))
                    if n > 1e-8:
                        qn = tuple(float(v) / n for v in qwxyz)  # type: ignore[assignment]
                        if isinstance(cur_q, (list, tuple)) and len(cur_q) == 4:
                            cn = math.sqrt(sum(float(v) * float(v) for v in cur_q))
                            if cn > 1e-8:
                                dot = abs(sum(qn[i] * (float(cur_q[i]) / cn) for i in range(4)))
                                rot_changed = (2.0 * math.acos(min(1.0, max(0.0, dot)))) >= math.radians(2.0)
                        else:
                            rot_changed = True

                if (pos_changed or rot_changed) and isinstance(pos, (list, tuple)) and len(pos) >= 3:
                    payload[f"{side}_xyz"] = [float(v) for v in pos[:3]]
                    moved_sides.append(side)
                    if qn is not None:
                        p_deg, y_deg, r_deg = gripper_angles(qn)
                        payload[f"{side}_pitch"] = round(float(p_deg), 2)
                        payload[f"{side}_yaw"] = round(float(y_deg), 2)
                        payload[f"{side}_roll"] = round(float(r_deg), 2)

                if "gripper_closed" in cfg:
                    want_closed = bool(cfg["gripper_closed"])
                    cur_closed = (float(cur_g) < 0.5) if isinstance(cur_g, (int, float)) else None
                    if cur_closed is None or want_closed != cur_closed:
                        grip_changes.append((side, want_closed))

            out: dict[str, Any] = {}
            ok = True
            if moved_sides:
                res_m = self.toolkit.execute_tool("move_both_pose", payload)
                out["move"] = res_m
                if isinstance(res_m, dict) and res_m.get("error"):
                    ok = False
            for side, want_closed in grip_changes:
                res_g = self.toolkit.execute_tool("grip", {"arm": side, "gripper": 1 if want_closed else -1})
                out[f"grip_{side}"] = res_g
                if isinstance(res_g, dict) and res_g.get("error"):
                    ok = False
            if not moved_sides and not grip_changes:
                out["noop"] = True
            self._refresh_from_obs()
            return {"ok": ok, "result": out}
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    def cancel(self) -> dict[str, Any]:
        t0 = time.monotonic()
        prims = getattr(self.toolkit, "_primitives", None)
        if prims is not None and hasattr(prims, "cancelled"):
            try:
                prims.cancelled.set()
            except Exception:
                pass
        return {"ok": True, "cancelled": True, "latency_ms": round((time.monotonic() - t0) * 1000.0, 2)}

    def steer(self, arm: str, dxyz: tuple[float, float, float] | list[float]) -> dict[str, Any]:
        prims = getattr(self.toolkit, "_primitives", None)
        if prims is not None and hasattr(prims, "apply_steer_delta"):
            try:
                return dict(prims.apply_steer_delta(arm, dxyz) or {"ok": True})
            except Exception as exc:
                return {"ok": False, "detail": str(exc)}
        return {"ok": False, "detail": "steer unavailable"}

    def active_moves(self) -> dict[str, dict[str, Any]]:
        prims = getattr(self.toolkit, "_primitives", None)
        if prims is not None and hasattr(prims, "get_active_moves"):
            try:
                return dict(prims.get_active_moves() or {})
            except Exception:
                return {}
        return {}

    def finish(self) -> dict[str, Any]:
        self.cancel()
        if self._result_resolver is not None:
            try:
                official = self._result_resolver(wait_s=5.0)
                if isinstance(official, dict) and "success" in official:
                    ok = bool(official["success"])
                    raw_score = float(official.get("score", 1.0 if ok else 0.0))
                    pct = round(raw_score * 100.0 if raw_score <= 1.0 else raw_score, 1)
                    self._verdict = {"finished": True, "success": ok, "score": pct, "official": official}
                    return dict(self._verdict)
            except Exception:
                pass
        self._verdict = {"finished": True, "success": False, "score": 0.0}
        return dict(self._verdict)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self.cancel()
        if self._on_close is not None:
            try:
                self._on_close()
            except Exception:
                pass


__all__ = ["RoboDojoLiveAdapter"]
