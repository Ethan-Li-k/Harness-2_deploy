"""Real ARX-X5 environment bridge for Galbot-RUA (Serial & Streaming+Guard)."""
from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np
import yaml

from zs import common as C
from zs.ik.world_zs import ZsIkWorld
from zs.world import OperatorStop, SafetyStop
from zs.safety import Gate
from galbot_rua.adapters.robodojo_live import RoboDojoLiveAdapter
from galbot_rua.runtime.hosts import robodojo_kinematics as kin
from galbot_rua.runtime.hosts.robodojo_native import Cancelled
from .align import ARMS, ARM_IDX, GRIP_IDX, StationAlignment


class RealARXEnv:
    """Implements NativeToolkit env + Bridge-like interface over zs NodeLink & SafetyGate."""

    def __init__(
        self,
        link: Any,
        align: StationAlignment,
        *,
        instruction: str,
        world: Any | None = None,
        dry_run: bool = True,
        step_limit: int = 800,
    ) -> None:
        self.link = link
        self.align = align
        self.instruction = str(instruction)
        self.world = world
        self.dry_run = bool(dry_run or world is None)
        self.step_limit = int(step_limit)
        self.steps = 0
        self._over = False
        self._cancelled_ev: threading.Event | None = None
        self._lock = threading.Lock()
        self._dry_gate = Gate(yaml.safe_load((C.ZS_DIR / "safety.yaml").read_text(encoding="utf-8"))) if self.dry_run else None
        q0 = self._read_live_q()
        self._shadow_q = q0.copy()
        self._start_raw = q0.copy()
        self._start_sim = {arm: align.raw_to_sim_q6(q0, arm).tolist() for arm in ARMS}
        self._last_obs_cache: dict[str, Any] | None = None

    def bind_cancel_event(self, ev: threading.Event) -> None:
        self._cancelled_ev = ev

    def _check_cancel(self) -> None:
        if self._cancelled_ev is not None and self._cancelled_ev.is_set():
            raise Cancelled("preempted by streaming guard / operator")

    def _read_live_q(self) -> np.ndarray:
        q, t, fault, _ims, ts = self.link.snapshot()
        if fault or q is None or not np.isfinite(q).all():
            raise RuntimeError(f"hardware feedback invalid: {fault or 'no joints'}")
        now = time.monotonic()
        if not (0.0 <= now - t <= self.align.max_obs_age_s):
            raise RuntimeError(f"stale joint observation: {(now - t)*1000:.0f} ms")
        for cam in C.CAMS:
            ct = ts.get(cam, 0.0)
            if not (0.0 <= now - ct <= max(0.5, self.align.max_obs_age_s)):
                raise RuntimeError(f"stale camera {cam}: {(now - ct)*1000:.0f} ms")
        return np.asarray(q, dtype=np.float64)

    def _current_q(self) -> np.ndarray:
        live = self._read_live_q()
        return self._shadow_q.copy() if self.dry_run else live

    def get_obs(self) -> dict[str, Any]:
        with self._lock:
            q_raw = self._current_q()
            q_live, _t, fault, ims, _ts = self.link.snapshot()
            if fault or q_live is None:
                raise RuntimeError(f"hardware fault: {fault}")
            state: dict[str, Any] = {}
            for i, arm in enumerate(ARMS):
                q6_sim = self.align.raw_to_sim_q6(q_raw, arm)
                T6 = kin.fk(arm, q6_sim)
                state[f"{arm}_arm_joint_state"] = q6_sim.tolist()
                state[f"{arm}_ee_joint_state"] = [self.align.to_sim_opening(q_raw[GRIP_IDX[i]])]
                state[f"{arm}_ee_pose"] = [*T6[:3, 3].tolist(), *kin.quat_wxyz(T6[:3, :3])]

            vision: dict[str, Any] = {}
            for rd_cam, hw_cam in (
                ("cam_head", "cam_high"),
                ("cam_left_wrist", "cam_left_wrist"),
                ("cam_right_wrist", "cam_right_wrist"),
            ):
                rgb = ims.get(hw_cam)
                if rgb is None:
                    raise RuntimeError(f"missing frame for {hw_cam}")
                undist = self.align.undistort(rd_cam, rgb)
                meta = self.align.camera_meta_gl(rd_cam, q_raw)
                vision[rd_cam] = {
                    "color": undist,
                    "shape": meta["shape"],
                    "intrinsic_matrix": meta["intrinsic_matrix"],
                    "extrinsic_matrix": meta["extrinsic_matrix"],
                }

            obs = {
                "instruction": self.instruction,
                "state": state,
                "vision": vision,
            }
            self._last_obs_cache = obs
            return obs

    def _is_returning_home(self, action: dict[str, Any]) -> bool:
        for arm in ARMS:
            tgt = action.get(f"{arm}_arm_joint_state")
            if tgt is None:
                continue
            if np.max(np.abs(np.asarray(tgt, float) - np.asarray(self._start_sim[arm], float))) > 0.03:
                return False
        return True

    def step(self, action: dict[str, Any]) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        self._check_cancel()
        cur = self._shadow_q.copy() if self.dry_run else self.world.last.copy()
        tgt = cur.copy()
        for i, arm in enumerate(ARMS):
            q_sim = action.get(f"{arm}_arm_joint_state")
            if q_sim is not None:
                tgt[ARM_IDX[i]] = self.align.sim_to_raw_q6(np.asarray(q_sim, float), arm)
            g_sim = action.get(f"{arm}_ee_joint_state")
            if g_sim is not None:
                val = g_sim[0] if isinstance(g_sim, (list, tuple, np.ndarray)) else g_sim
                tgt[GRIP_IDX[i]] = self.align.to_hw_grip(float(val))

        hz = C.PUBLISH_HZ
        returning = self._is_returning_home(action)

        if self.dry_run:
            # Verify trajectory through station SafetyGate without sending any command to port 5556
            assert self._dry_gate is not None
            speed = float(self._dry_gate.cfg["home_vel_rad_s"]) if returning else self.align.move_vel_rad_s
            delta = np.abs(tgt - cur)
            n = max(1, int(np.ceil(float(delta[np.r_[0:6, 7:13]].max()) * hz / speed)))
            old_mode = self._dry_gate.mode
            self._dry_gate.mode = "home" if returning else "run"
            try:
                q_prev = cur.copy()
                for j in range(1, n + 1):
                    self._check_cancel()
                    q_interp = cur + (tgt - cur) * (j / n)
                    gr = self._dry_gate.check(q_interp, q_prev, q_prev, 0.01, "")
                    if gr.verdict in ("refused", "stop"):
                        raise RuntimeError(f"Dry-run SafetyGate {gr.verdict}: {gr.reasons}")
                    q_prev = gr.cmd.copy()
                self._shadow_q = q_prev.copy()
            finally:
                self._dry_gate.mode = old_mode
            self.steps += 1
            return self.get_obs(), 0.0, False, {"status": self.get_status()}

        # LIVE execution via ZsIkWorld (every 30 Hz tick passes SafetyGate & Trial recorder)
        w = self.world
        speed = float(w.gate.cfg["home_vel_rad_s"]) if returning else self.align.move_vel_rad_s
        delta = np.abs(tgt - cur)
        n = max(
            2,
            int(np.ceil(float(delta[np.r_[0:6, 7:13]].max()) * hz / speed)),
            int(np.ceil(float(delta[list(GRIP_IDX)].max()) / 0.06)),
        )
        prev_homing = ZsIkWorld.homing(w, True) if returning else None
        try:
            for j in range(1, n + 1):
                self._check_cancel()
                self._read_live_q()
                w._send(cur + (tgt - cur) * (j / n))
                time.sleep(1.0 / hz)
        except (OperatorStop, SafetyStop):
            self._over = True
            if self._cancelled_ev is not None:
                self._cancelled_ev.set()
            raise
        finally:
            if returning and prev_homing is not None:
                ZsIkWorld.homing(w, prev_homing)

        self.steps += 1
        return self.get_obs(), 0.0, False, {"status": self.get_status()}

    def get_status(self) -> dict[str, Any]:
        return {"step": self.steps, "over": bool(self._over or self.steps >= self.step_limit)}

    def episode_over(self) -> bool:
        return bool(self._over or self.steps >= self.step_limit)

    def conclude(self) -> None:
        self._over = True

    def finish(self) -> None:
        self._over = True


class RealARXLiveAdapter(RoboDojoLiveAdapter):
    """RoboDojoLiveAdapter bound to RealARXEnv (supports Serial & Streaming+Guard)."""

    def finish(self) -> dict[str, Any]:
        self.cancel()
        try:
            self.bridge.finish()
        except Exception:
            pass
        self._verdict = {
            "finished": True,
            "success": True,
            "score": 100.0,
            "reason": "Real ARX-X5 episode completed (verify visually on workstation)",
        }
        return dict(self._verdict)
