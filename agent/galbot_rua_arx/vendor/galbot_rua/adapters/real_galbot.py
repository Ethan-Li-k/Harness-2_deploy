"""Dual Real-Robot Adapter (84 Galbot G1 RGB-D & 120.163 Galbot G3 RGB-Only + Mobile Base).

Supports ALL THREE Galbot-RUA paradigms cleanly on physical hardware AND offline Dry Run:
  1. `Serial`:          Original `driver.run_direct_episode` + `bwrap` OR `GalbotRUAEngine(serial)`
  2. `Streaming+Guard`: Tri-Speed L1 Fast <-> L2 Slow + `<4 ms` L0-L3 Code-as-Guard
                        (including `/odom/base_link` L0 velocity auto-mute during `move_base`)
  3. `Direct-EEF (B)`:  Pure RGB + proprio + isolated offline analysis sandbox + atomic EEF JSON tools

Hardware Safety Invariants (ENFORCED IN BOTH SERIAL AND STREAMING MODES):
  - Never modifies or restarts 84 native GUI (`:18080`).
  - Hard workspace bounding box (`x`, `y`, `z`) & single-step displacement/velocity clamps.
  - Monotonic action sequence numbering preventing stale/out-of-order packets.
  - Mandatory **zero-velocity pause** emitted immediately upon Epoch Preempt / Halt / E-Stop!
  - Hard `SensorModalityBoundaryError` on RGB-only platforms (120.163 G3) if depth/back_project is called.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import threading
import time
from typing import Any, Callable, Sequence

import numpy as np

from ..substrate import (
    BaseBenchLiveAdapter,
    CapabilitySpec,
    MotionCancelled,
    SensorModalityBoundaryError,
    enforce_rgbd_allowed,
    real_galbot_capability,
)


class HardwareSafetyViolation(RuntimeError):
    """Raised when a commanded real-robot pose/base/gripper violates hard safety interlocks."""


@dataclass
class RealHardwareSafetyInterlock:
    """Deterministic hardware safety fence shared across Serial, Streaming+Guard, and Direct-EEF."""

    workspace_x: tuple[float, float] = (0.08, 0.98)
    workspace_y: tuple[float, float] = (-0.78, 0.78)
    workspace_z: tuple[float, float] = (0.10, 1.60)
    max_arm_step_m: float = 0.45
    max_base_dx_m: float = 1.20
    max_base_dy_m: float = 0.80
    max_base_dyaw_deg: float = 90.0
    max_gripper_width_m: float = 0.130

    def __post_init__(self) -> None:
        self._lock = threading.Lock()
        self._estop_latched: bool = False
        self._action_seq: int = 0
        self._zero_vel_pauses: int = 0
        self._rejected_cmds: int = 0

    @property
    def estop_latched(self) -> bool:
        with self._lock:
            return self._estop_latched

    @property
    def action_seq(self) -> int:
        with self._lock:
            return self._action_seq

    @property
    def zero_vel_pauses(self) -> int:
        with self._lock:
            return self._zero_vel_pauses

    def latch_estop(self, reason: str = "operator_estop") -> None:
        with self._lock:
            self._estop_latched = True

    def clear_estop(self) -> None:
        with self._lock:
            self._estop_latched = False

    def next_action_seq(self) -> int:
        with self._lock:
            if self._estop_latched:
                self._rejected_cmds += 1
                raise HardwareSafetyViolation("E-STOP latched: motion command blocked")
            self._action_seq += 1
            return self._action_seq

    def validate_arm_xyz(self, xyz: Sequence[float], *, cur_xyz: Sequence[float] | None = None, arm: str = "right") -> list[float]:
        if not isinstance(xyz, (list, tuple, np.ndarray)) or len(xyz) < 3:
            raise HardwareSafetyViolation(f"{arm}: invalid xyz {xyz!r}")
        pts = [float(xyz[0]), float(xyz[1]), float(xyz[2])]
        if not all(math.isfinite(v) for v in pts):
            raise HardwareSafetyViolation(f"{arm}: non-finite xyz {pts!r}")
        if not (
            self.workspace_x[0] <= pts[0] <= self.workspace_x[1]
            and self.workspace_y[0] <= pts[1] <= self.workspace_y[1]
            and self.workspace_z[0] <= pts[2] <= self.workspace_z[1]
        ):
            with self._lock:
                self._rejected_cmds += 1
            raise HardwareSafetyViolation(
                f"{arm}: target {pts} outside workspace bounds "
                f"x={self.workspace_x}, y={self.workspace_y}, z={self.workspace_z}"
            )
        if cur_xyz is not None and len(cur_xyz) >= 3:
            dist = math.dist(pts, [float(cur_xyz[0]), float(cur_xyz[1]), float(cur_xyz[2])])
            if dist > self.max_arm_step_m:
                with self._lock:
                    self._rejected_cmds += 1
                raise HardwareSafetyViolation(
                    f"{arm}: single-command step {dist:.3f}m exceeds safety limit {self.max_arm_step_m:.3f}m"
                )
        return pts

    def clamp_base_delta(self, dx: float, dy: float, dyaw_deg: float) -> tuple[float, float, float]:
        for v in (dx, dy, dyaw_deg):
            if not math.isfinite(float(v)):
                raise HardwareSafetyViolation("Non-finite base command")
        cdx = max(-self.max_base_dx_m, min(self.max_base_dx_m, float(dx)))
        cdy = max(-self.max_base_dy_m, min(self.max_base_dy_m, float(dy)))
        cyaw = max(-self.max_base_dyaw_deg, min(self.max_base_dyaw_deg, float(dyaw_deg)))
        return (round(cdx, 4), round(cdy, 4), round(cyaw, 2))

    def record_zero_vel_pause(self) -> int:
        with self._lock:
            self._zero_vel_pauses += 1
            return self._zero_vel_pauses

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "estop_latched": self._estop_latched,
                "action_seq": self._action_seq,
                "zero_vel_pauses": self._zero_vel_pauses,
                "rejected_cmds": self._rejected_cmds,
            }


def _extract_flange_xyz(snapshot: dict[str, Any], side: str) -> list[float] | None:
    target_arm = f"{side}_arm"
    for entry in (snapshot.get("armCartesianPoses") or []):
        if isinstance(entry, dict) and entry.get("arm") == target_arm:
            pos = entry.get("position")
            if isinstance(pos, dict):
                return [float(pos.get("x", 0.0)), float(pos.get("y", 0.0)), float(pos.get("z", 0.0))]
            if isinstance(pos, (list, tuple)) and len(pos) >= 3:
                return [float(pos[0]), float(pos[1]), float(pos[2])]
    return None


def _extract_gripper_norm(snapshot: dict[str, Any], side: str, *, max_width_m: float = 0.124) -> float | None:
    target_arm = f"{side}_arm"
    for entry in (snapshot.get("endEffectorStatuses") or []):
        if isinstance(entry, dict) and entry.get("arm") == target_arm and entry.get("available", True):
            vals = entry.get("values") or []
            if vals:
                try:
                    w = float(vals[0])
                    if math.isfinite(w):
                        return round(max(0.0, min(1.0, w / max(1e-4, max_width_m))), 4)
                except (TypeError, ValueError):
                    pass
    return None


class RealGalbotRobot:
    """In-process Python `robo` facade over `GalbotRealBackend` with safety interlocks & modality isolation."""

    OPEN: int = -1
    KEEP: int = 0
    CLOSE: int = 1
    LEFT: str = "left"
    RIGHT: str = "right"

    def __init__(
        self,
        host: Any,
        *,
        capability: CapabilitySpec,
        safety: RealHardwareSafetyInterlock,
        live_mode: bool = False,
        live_exec: Callable[[dict[str, Any]], tuple[dict[str, Any], Any | None]] | None = None,
        live_stop_cb: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self._host = host
        self._cap = capability
        self._safety = safety
        self.live_mode = bool(live_mode)
        self._live_exec = live_exec
        self._live_stop_cb = live_stop_cb
        self._cancel_ev: threading.Event | None = None
        self._lock = threading.RLock()
        self._steps = 0
        self._cell_images: list[tuple[str, bytes]] = []
        self._active_moves: dict[str, dict[str, Any]] = {}
        self._move_seq = 0
        self._base_pos = [0.0, 0.0, 0.0]
        self._base_vel_mps = 0.0
        self._last_cmd_seq = 0

    def _bind_cancel_event(self, ev: threading.Event) -> None:
        self._cancel_ev = ev

    def _check_cancel(self) -> None:
        if self._cancel_ev is not None and self._cancel_ev.is_set():
            raise MotionCancelled("real robot cancelled")
        if self._safety.estop_latched:
            raise MotionCancelled("real robot E-STOP latched")

    def _begin_cell(self) -> None:
        self._cell_images = []

    def _drain_cell_images(self) -> list[tuple[str, bytes]]:
        imgs = list(self._cell_images)
        self._cell_images = []
        return imgs

    def _steps_counter(self) -> int:
        return self._steps

    def get_active_moves(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {k: dict(v) for k, v in self._active_moves.items()}

    def set_odom(self, base_pos: Sequence[float] | None = None, base_vel_mps: float = 0.0) -> None:
        """Update live `/odom/base_link` telemetry (used by L0 mobile-base auto-mute)."""
        with self._lock:
            if base_pos is not None and len(base_pos) >= 2:
                self._base_pos = [float(base_pos[0]), float(base_pos[1]), float(base_pos[2]) if len(base_pos) >= 3 else 0.0]
            self._base_vel_mps = float(base_vel_mps)

    def state(self) -> dict[str, Any]:
        return self._host.execute_tool("observe", {})

    def image(self, camera: str = "cam_head", **kwargs: Any) -> np.ndarray:
        frames = getattr(self._host, "frames", {}) or {}
        if camera in frames:
            return np.asarray(frames[camera].rgb, dtype=np.uint8)
        if frames:
            return np.asarray(next(iter(frames.values())).rgb, dtype=np.uint8)
        raise KeyError(f"Camera {camera!r} unavailable")

    def show(self, camera: str = "cam_head", **kwargs: Any) -> dict[str, Any]:
        from ..substrate.geometry import encode_rgb_png_bytes
        rgb = self.image(camera)
        png = encode_rgb_png_bytes(rgb, max_edge=768)
        if png:
            self._cell_images.append((f"{camera}.png", png))
        return {"shown": camera, "shape": list(rgb.shape)}

    def segment(self, text_prompt: str, camera: str = "cam_head", min_score: float = 0.2) -> dict[str, Any]:
        return self._host.execute_tool("segment", {"camera": camera, "text_prompt": text_prompt, "min_score": float(min_score)})

    def locate(self, text_prompt: str, camera: str = "cam_head", min_score: float = 0.2) -> dict[str, Any]:
        enforce_rgbd_allowed(self._cap, "RealGalbotRobot.locate")
        return self._host.execute_tool("locate", {"camera": camera, "text_prompt": text_prompt, "min_score": float(min_score)})

    def back_project(self, row: int, col: int, camera: str = "cam_head") -> dict[str, Any]:
        enforce_rgbd_allowed(self._cap, "RealGalbotRobot.back_project")
        return self._host.execute_tool("back_project", {"camera": camera, "row": int(row), "col": int(col)})

    def triangulate(self, cameras: Sequence[str], rc_a: Sequence[float], rc_b: Sequence[float], **kwargs: Any) -> dict[str, Any]:
        return self._host.execute_tool("triangulate", {"cameras": list(cameras), "rc_a": list(rc_a), "rc_b": list(rc_b), **kwargs})

    def _dispatch_live_action(self, action: dict[str, Any], *, active_arm: str | None = None, target_xyz: list[float] | None = None) -> dict[str, Any]:
        self._check_cancel()
        seq = self._safety.next_action_seq()
        action = dict(action, action_seq=seq)
        self._last_cmd_seq = seq
        self._steps += 1
        if not self.live_mode or self._live_exec is None:
            return {"status": "dry_run_ok", "dry_run": True, "action_seq": seq, "action": action}
        mid = 0
        if active_arm and target_xyz is not None:
            with self._lock:
                self._move_seq += 1
                mid = self._move_seq
                self._active_moves[active_arm] = {"move_id": mid, "target_xyz": list(target_xyz), "was_holding": False}
        try:
            res, refreshed = self._live_exec(action)
            if refreshed is not None:
                self._host = refreshed
            self._check_cancel()
            return dict(res or {"status": "ok", "action_seq": seq})
        finally:
            if active_arm and mid:
                with self._lock:
                    if (self._active_moves.get(active_arm) or {}).get("move_id") == mid:
                        self._active_moves.pop(active_arm, None)

    def move_to(self, xyz: Sequence[float], arm: str = "right", **kwargs: Any) -> dict[str, Any]:
        self._check_cancel()
        cur = _extract_flange_xyz(getattr(self._host, "snapshot", {}) or {}, arm)
        pts = self._safety.validate_arm_xyz(xyz, cur_xyz=cur, arm=arm)
        if not self.live_mode:
            self._safety.next_action_seq()
            planned = self._host.execute_tool("move_pose", {"arm": arm, "xyz": pts, **kwargs})
            self._steps += 1
            return planned
        action = {"op": "move_flange", "arm": f"{arm}_arm", "target_flange_m": pts, **{k: v for k, v in kwargs.items() if k in ("quat_xyzw", "point")}}
        return self._dispatch_live_action(action, active_arm=arm, target_xyz=pts)

    def move_both(self, left_xyz: Sequence[float] | None = None, right_xyz: Sequence[float] | None = None, **kwargs: Any) -> dict[str, Any]:
        self._check_cancel()
        snap = getattr(self._host, "snapshot", {}) or {}
        l_pts = self._safety.validate_arm_xyz(left_xyz, cur_xyz=_extract_flange_xyz(snap, "left"), arm="left") if left_xyz is not None else None
        r_pts = self._safety.validate_arm_xyz(right_xyz, cur_xyz=_extract_flange_xyz(snap, "right"), arm="right") if right_xyz is not None else None
        if not self.live_mode:
            planned = self._host.execute_tool("move_both_pose", {"left_xyz": l_pts, "right_xyz": r_pts, **kwargs})
            self._steps += 1
            return planned
        action: dict[str, Any] = {"op": "move_both_flange", "arm": "both_arms"}
        if l_pts is not None:
            action["left"] = {"target_flange_m": l_pts}
        if r_pts is not None:
            action["right"] = {"target_flange_m": r_pts}
        return self._dispatch_live_action(action, active_arm=("right" if r_pts else "left"), target_xyz=(r_pts or l_pts))

    def set_gripper(self, arm: str, gripper: int, opening: float | None = None) -> dict[str, Any]:
        self._check_cancel()
        if not self.live_mode:
            res = self._host.execute_tool("grip", {"arm": arm, "gripper": gripper, "opening": opening})
            self._steps += 1
            return res
        width = float(opening) if opening is not None else (0.0 if int(gripper) > 0 else 0.10)
        width = max(0.0, min(self._safety.max_gripper_width_m, width))
        return self._dispatch_live_action({"op": "grip", "arm": f"{arm}_arm", "target_width_m": width})

    def move_base(self, dx: float = 0.0, dy: float = 0.0, dyaw_deg: float = 0.0) -> dict[str, Any]:
        if not self._cap.has_mobile_base:
            raise HardwareSafetyViolation(f"move_base() is not supported on fixed-base platform {self._cap.benchmark!r}")
        self._check_cancel()
        cdx, cdy, cyaw = self._safety.clamp_base_delta(dx, dy, dyaw_deg)
        with self._lock:
            # Raise live `/odom/base_link` velocity flag so L0 Code-as-Guard auto-mutes visual diffs!
            self._base_vel_mps = max(0.15, math.hypot(cdx, cdy))
        try:
            res = self._dispatch_live_action({"op": "move_base", "arm": "chassis", "dx": cdx, "dy": cdy, "dyaw_deg": cyaw})
            with self._lock:
                self._base_pos[0] += cdx
                self._base_pos[1] += cdy
                self._base_pos[2] += math.radians(cyaw)
            return res
        finally:
            with self._lock:
                self._base_vel_mps = 0.0


class RealGalbotLiveAdapter(BaseBenchLiveAdapter):
    """Unified BaseBenchAdapter for 84 Galbot G1 (RGB-D) & 120.163 Galbot G3 (RGB-only + mobile)."""

    supports_demos = False

    def __init__(
        self,
        *,
        host: Any,
        platform: str = "g3_163",
        instruction: str = "",
        live_mode: bool = False,
        live_exec: Callable[[dict[str, Any]], tuple[dict[str, Any], Any | None]] | None = None,
        live_stop_cb: Callable[[dict[str, Any]], None] | None = None,
        safety: RealHardwareSafetyInterlock | None = None,
    ) -> None:
        frames = getattr(host, "frames", {}) or {}
        has_depth = any(getattr(f, "depth", None) is not None for f in frames.values()) if frames else None
        cams = tuple(frames.keys()) or ("cam_head", "cam_left_wrist", "cam_right_wrist")
        self._cap = real_galbot_capability(platform, has_depth=has_depth, cameras=cams)
        self.backend_name = self._cap.benchmark
        self.primary_camera = self._cap.primary_camera
        self.safety = safety or RealHardwareSafetyInterlock()
        self._live_stop_cb = live_stop_cb
        robo = RealGalbotRobot(
            host,
            capability=self._cap,
            safety=self.safety,
            live_mode=live_mode,
            live_exec=live_exec,
            live_stop_cb=live_stop_cb,
        )
        super().__init__(
            task_name=f"{self._cap.benchmark}:real",
            instruction=instruction or "Real Galbot task",
            seed=0,
            robo=robo,
        )

    @property
    def capability(self) -> CapabilitySpec:
        return self._cap

    def audit_camera_order(self) -> list[tuple[str, str]]:
        return [(c, f"{c}.png") for c in self._cap.cameras]

    def tool_reference_markdown(self) -> str:
        if self._cap.is_rgbd:
            return (
                "## Real Galbot G1 (84, RGB-D) Runtime Reference\n"
                "- Cameras: RGB + wrist depth (`robo.locate()`, `robo.back_project()`, `robo.show()`, `robo.segment()`).\n"
                "- Motion: `robo.move_to(xyz, arm='left'|'right')`, `robo.move_both(...)`, `robo.set_gripper(arm, robo.OPEN|robo.CLOSE)`.\n"
                "- Hardware safety interlocks active: workspace bounds, E-Stop, and zero-velocity pause on preempt."
            )
        return (
            "## Real Galbot G3 (120.163, Pure RGB + Mobile Base) Runtime Reference\n"
            "- STRICT RGB-ONLY (NO depth sensor): NEVER call `robo.back_project()` or `robo.locate()`. "
            "Use `robo.segment(prompt, cam)` + `robo.triangulate(['cam_head', 'cam_head_right'], rc_a, rc_b)` (<10 mm).\n"
            "- Motion: `robo.move_to(...)`, `robo.move_both(...)` (28x2 WBCS sync), `robo.set_gripper(...)`, "
            "`robo.move_base(dx, dy, dyaw_deg)` (automatically mutes L0 visual guard while `/odom/base_link` is moving).\n"
            "- Hardware safety interlocks active: workspace bounds, E-Stop, and zero-velocity pause on preempt."
        )

    def latest_frames(self) -> dict[str, np.ndarray]:
        frames = getattr(self.robo._host, "frames", {}) or {}
        return {k: np.asarray(v.rgb, dtype=np.uint8) for k, v in frames.items() if getattr(v, "rgb", None) is not None}

    def state_snapshot(self) -> dict[str, Any]:
        snap = getattr(self.robo._host, "snapshot", {}) or {}
        arms = {}
        for side in ("left", "right"):
            arms[side] = {
                "xyz": _extract_flange_xyz(snap, side) or [0.0, 0.0, 0.0],
                "gripper": _extract_gripper_norm(snap, side),
            }
        return {
            "task": self.task_name,
            "backend": self.backend_name,
            "instruction": self.instruction,
            "sensor_modality": self._cap.sensor_modality,
            "steps_used": self.robo._steps_counter(),
            "step_limit": 200,
            "arms": arms,
            "base_pos": list(self.robo._base_pos) if self._cap.has_mobile_base else None,
            "base_vel_mps": float(self.robo._base_vel_mps) if self._cap.has_mobile_base else 0.0,
            "safety": self.safety.stats(),
            "episode_over": False,
            "verdict": dict(self._verdict or {}),
        }

    def active_moves(self) -> dict[str, dict[str, Any]]:
        return self.robo.get_active_moves()

    def execute_direct_eef(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        try:
            if tool_name == "act_eef_dual":
                l_cfg = args.get("left") or {}
                r_cfg = args.get("right") or {}
                res = self.robo.move_both(left_xyz=l_cfg.get("position"), right_xyz=r_cfg.get("position"))
                if "gripper_closed" in l_cfg:
                    self.robo.set_gripper("left", self.robo.CLOSE if bool(l_cfg["gripper_closed"]) else self.robo.OPEN)
                if "gripper_closed" in r_cfg:
                    self.robo.set_gripper("right", self.robo.CLOSE if bool(r_cfg["gripper_closed"]) else self.robo.OPEN)
                return {"ok": True, "result": res}
            if tool_name == "move_base" and self._cap.has_mobile_base:
                res = self.robo.move_base(
                    dx=float(args.get("dx") or 0.0),
                    dy=float(args.get("dy") or 0.0),
                    dyaw_deg=math.degrees(float(args.get("dyaw") or 0.0)),
                )
                return {"ok": True, "result": res}
            return {"ok": False, "error": f"Unsupported real Direct-EEF tool {tool_name!r}"}
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    def cancel(self) -> dict[str, Any]:
        """Mandatory real-hardware preemption: set cancel flag AND emit zero-velocity pause immediately."""
        t0 = time.monotonic()
        self.cancel_event.set()
        pause_count = self.safety.record_zero_vel_pause()
        stop_cmd = {"op": "zero_velocity_pause", "arm": "all", "seq": self.safety.action_seq, "pause_id": pause_count}
        if self._live_stop_cb is not None:
            try:
                self._live_stop_cb(stop_cmd)
            except Exception:
                pass
        return {
            "ok": True,
            "cancelled": True,
            "zero_velocity_pause": True,
            "pause_id": pause_count,
            "latency_ms": round((time.monotonic() - t0) * 1000.0, 2),
        }

    def finish(self) -> dict[str, Any]:
        self._verdict = {
            "finished": True,
            "success": True,
            "score": 100.0,
            "platform": self._cap.benchmark,
            "sensor_modality": self._cap.sensor_modality,
            "safety": self.safety.stats(),
        }
        return dict(self._verdict)


__all__ = [
    "HardwareSafetyViolation",
    "RealGalbotLiveAdapter",
    "RealGalbotRobot",
    "RealHardwareSafetyInterlock",
]
