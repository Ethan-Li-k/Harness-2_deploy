"""Unified BaseBenchAdapter contract + deterministic SyntheticTabletopAdapter for CPU testing."""
from __future__ import annotations

import abc
import contextlib
import io
import math
import threading
import time
import traceback
from typing import Any, Sequence

import cv2
import numpy as np

from .capabilities import CapabilitySpec


class MotionCancelled(Exception):
    """Raised immediately inside an active motion when Halt / Epoch Preempt is triggered."""


class BaseBenchAdapter(abc.ABC):
    """Uniform control & observation interface across all 6 simulation benchmarks and 2 real robots."""

    backend_name: str = "base"
    primary_camera: str = "cam_head"
    supports_demos: bool = False
    default_enable_first_finish_audit: bool | None = None
    default_enable_mid_flight_drop_watchdog: bool | None = None

    @property
    def capability(self) -> CapabilitySpec:
        """Declare exact modality, clock, embodiment, and tool boundaries for this adapter."""
        return CapabilitySpec(
            benchmark=self.backend_name,
            sensor_modality="rgb_only",
            clock_mode="soft_continuous",
            embodiment=self.backend_name,
            n_arms=1,
            arm_names=("right",),
            primary_camera=self.primary_camera,
            cameras=(self.primary_camera,),
            supports_demos=self.supports_demos,
        )

    def audit_camera_order(self) -> list[tuple[str, str]]:
        """Ordered `(frame_key, display_filename)` list for Turn-0, commit_stage, and finish audit."""
        cams = self.capability.cameras or (self.primary_camera,)
        return [(c, f"{c}.png") for c in cams]

    def tool_reference_markdown(self) -> str | None:
        """Benchmark-specific static API manual placed in immutable `input[0]`."""
        return None

    def is_done_early(self) -> tuple[bool, str]:
        """Optional simulator sticky success/termination predicate."""
        return (False, "")

    @abc.abstractmethod
    def latest_frames(self) -> dict[str, np.ndarray]:
        """Return latest RGB uint8 frames keyed by camera name."""

    @abc.abstractmethod
    def state_snapshot(self) -> dict[str, Any]:
        """Return JSON-safe telemetry (arms, steps_used, instruction, verdict, backend, optional base_pos/sim_rem_s)."""

    def probe_pixel(self, camera: str, u: int, v: int, with_sam: bool = True) -> dict[str, Any]:
        return {"camera": camera, "u": int(u), "v": int(v), "xyz_m": None, "raw_error": "probe not supported"}

    @abc.abstractmethod
    def exec_code(self, code: str) -> dict[str, Any]:
        """Execute one persistent Python cell (blocking until completion or cancel)."""

    def quick_action(self, action: str) -> dict[str, Any]:
        if action == "state":
            return self.exec_code("print(robo.state())")
        return self.exec_code("")

    @abc.abstractmethod
    def cancel(self) -> dict[str, Any]:
        """Immediately preempt any in-flight motion/cell (<50 ms)."""

    @abc.abstractmethod
    def finish(self) -> dict[str, Any]:
        """Conclude episode and return final verdict dict."""

    def execute_direct_eef(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Optional atomic single-step EEF/base/hand dispatcher for Option B Direct-EEF baseline."""
        return {
            "ok": False,
            "error": f"Direct-EEF tool {tool_name!r} not implemented on backend {self.backend_name!r}",
        }

    def perturb(self) -> dict[str, Any]:
        return {"ok": False, "detail": "perturbation not supported on this backend"}

    def steer(self, arm: str, dxyz: tuple[float, float, float] | list[float]) -> dict[str, Any]:
        return {"ok": False, "detail": "in-flight steer not supported on this backend"}

    def active_moves(self) -> dict[str, dict[str, Any]]:
        return {}

    def camera_geometry(self, camera: str = "cam_head") -> dict[str, Any] | None:
        return None

    def reset_episode(self, seed: int | None = None) -> dict[str, Any]:
        return {"ok": False, "detail": "in-process reset not supported on this backend"}

    @abc.abstractmethod
    def close(self) -> None:
        """Release resources cleanly."""


# Backward-compatible alias
LiveHostAdapter = BaseBenchAdapter


class SyntheticTabletopAdapter(BaseBenchAdapter):
    """Lightweight deterministic dual-arm tabletop simulator for 0-GPU CPU unit & boundary testing."""

    backend_name = "synthetic-preview"
    primary_camera = "cam_head"
    supports_demos = False

    def __init__(
        self,
        *,
        task: str = "synthetic_pick_place",
        instruction: str = "Pick up the red block and place it on the blue tray.",
        sensor_modality: str = "rgbd",
        has_mobile_base: bool = False,
        step_limit: int = 200,
    ) -> None:
        self.task = str(task)
        self.instruction = str(instruction)
        self.step_limit = int(step_limit)
        self._cap = CapabilitySpec(
            benchmark="synthetic-preview",
            sensor_modality="rgbd" if sensor_modality == "rgbd" else "rgb_only",
            clock_mode="soft_continuous",
            embodiment="synthetic_dual_arm",
            n_arms=2,
            arm_names=("left", "right"),
            hand_type="parallel_gripper",
            has_mobile_base=bool(has_mobile_base),
            has_contact_width=True,
            primary_camera="cam_head",
            cameras=("cam_head", "cam_left_wrist", "cam_right_wrist"),
            supports_steer=True,
        )
        self.cancel_event = threading.Event()
        self._lock = threading.Lock()
        self._steps = 0
        self._episode_over = False
        self._verdict: dict[str, Any] = {}
        self._base_pos = [0.0, 0.0, 0.0]
        self._arms: dict[str, dict[str, Any]] = {
            "left": {"xyz": [0.25, 0.22, 0.96], "quat": [1.0, 0.0, 0.0, 0.0], "gripper": 1.0, "holding": False},
            "right": {"xyz": [0.25, -0.22, 0.96], "quat": [1.0, 0.0, 0.0, 0.0], "gripper": 1.0, "holding": False},
        }
        self._obj_xyz = [0.42, -0.10, 0.80]
        self._tray_xyz = [0.42, 0.16, 0.78]
        self._ns: dict[str, Any] = {"__name__": "__main__", "np": np, "math": math, "time": time, "robo": self._build_robo()}

    @property
    def capability(self) -> CapabilitySpec:
        return self._cap

    def _build_robo(self) -> Any:
        parent = self

        class _SyntheticRobo:
            OPEN = 1.0
            CLOSE = 0.0

            def state(self) -> dict[str, Any]:
                return parent.state_snapshot()

            def home(self) -> dict[str, Any]:
                with parent._lock:
                    parent._arms["left"]["xyz"] = [0.25, 0.22, 0.96]
                    parent._arms["right"]["xyz"] = [0.25, -0.22, 0.96]
                    parent._steps += 4
                return {"status": "ok", "steps": 4}

            def move_to(self, arm: str, xyz: Sequence[float], **kwargs: Any) -> dict[str, Any]:
                if parent.cancel_event.is_set():
                    raise MotionCancelled("cancelled")
                with parent._lock:
                    parent._arms[arm]["xyz"] = [round(float(v), 4) for v in xyz[:3]]
                    if parent._arms[arm].get("holding"):
                        parent._obj_xyz = list(parent._arms[arm]["xyz"])
                    parent._steps += 5
                return {"status": "ok", "arm": arm, "xyz": parent._arms[arm]["xyz"]}

            def set_gripper(self, arm: str, cmd: float) -> dict[str, Any]:
                with parent._lock:
                    g = float(cmd)
                    if g < 0.2:
                        ax = parent._arms[arm]["xyz"]
                        dist = math.dist(ax, parent._obj_xyz)
                        if dist < 0.08:
                            parent._arms[arm]["gripper"] = 0.35
                            parent._arms[arm]["holding"] = True
                        else:
                            parent._arms[arm]["gripper"] = 0.005
                            parent._arms[arm]["holding"] = False
                    else:
                        parent._arms[arm]["gripper"] = 1.0
                        parent._arms[arm]["holding"] = False
                    parent._steps += 2
                return {"status": "ok", "arm": arm, "holding": parent._arms[arm]["holding"]}

            def move_base(self, dx: float = 0.0, dy: float = 0.0, dyaw: float = 0.0) -> dict[str, Any]:
                with parent._lock:
                    parent._base_pos[0] += float(dx)
                    parent._base_pos[1] += float(dy)
                    parent._base_pos[2] += float(dyaw)
                    parent._steps += 4
                return {"status": "ok", "base_pos": list(parent._base_pos)}

        return _SyntheticRobo()

    def _render_view(self, cam: str) -> np.ndarray:
        img = np.full((240, 320, 3), (36, 40, 48), dtype=np.uint8)
        with self._lock:
            ox, oy, _ = self._obj_xyz
            tx, ty, _ = self._tray_xyz
            lx, ly, _ = self._arms["left"]["xyz"]
            rx, ry, _ = self._arms["right"]["xyz"]
        def _pt(x: float, y: float) -> tuple[int, int]:
            c = int(max(12, min(308, round(160 - y * 240))))
            r = int(max(12, min(228, round(200 - (x - 0.15) * 280))))
            return (c, r)
        cv2.rectangle(img, (_pt(tx, ty)[0] - 24, _pt(tx, ty)[1] - 18), (_pt(tx, ty)[0] + 24, _pt(tx, ty)[1] + 18), (60, 110, 220), -1)
        cv2.circle(img, _pt(ox, oy), 12, (220, 60, 60), -1)
        cv2.circle(img, _pt(lx, ly), 8, (110, 230, 140), 2)
        cv2.circle(img, _pt(rx, ry), 8, (240, 200, 90), 2)
        cv2.putText(img, cam, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 225, 235), 1, cv2.LINE_AA)
        return img

    def latest_frames(self) -> dict[str, np.ndarray]:
        return {c: self._render_view(c) for c in self._cap.cameras}

    def state_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "task": self.task,
                "backend": self.backend_name,
                "instruction": self.instruction,
                "steps_used": self._steps,
                "step_limit": self.step_limit,
                "arms": {k: dict(v) for k, v in self._arms.items()},
                "base_pos": list(self._base_pos) if self._cap.has_mobile_base else None,
                "episode_over": self._episode_over,
                "verdict": dict(self._verdict),
            }

    def exec_code(self, code: str) -> dict[str, Any]:
        self.cancel_event.clear()
        buf = io.StringIO()
        t0 = time.monotonic()
        err: str | None = None
        interrupted = False
        steps0 = self._steps
        try:
            with contextlib.redirect_stdout(buf):
                exec(compile(code, "<synthetic>", "exec"), self._ns, self._ns)
        except MotionCancelled as exc:
            interrupted = True
            err = f"MotionCancelled: {exc}"
        except Exception:
            err = "\n".join(traceback.format_exc().strip().splitlines()[-8:])
        return {
            "stdout": buf.getvalue(),
            "value": None,
            "error": err,
            "interrupted": interrupted,
            "images": [],
            "image_names": [],
            "elapsed_s": round(time.monotonic() - t0, 3),
            "steps_used": max(0, self._steps - steps0),
        }

    def execute_direct_eef(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        if tool_name == "act_eef_dual":
            with self._lock:
                for side in ("left", "right"):
                    cfg = args.get(side) or {}
                    if "position" in cfg:
                        self._arms[side]["xyz"] = [round(float(v), 4) for v in cfg["position"][:3]]
                    if "quaternion_wxyz" in cfg:
                        self._arms[side]["quat"] = [round(float(v), 4) for v in cfg["quaternion_wxyz"][:4]]
                    if "gripper_closed" in cfg:
                        closed = bool(cfg["gripper_closed"])
                        if closed and math.dist(self._arms[side]["xyz"], self._obj_xyz) < 0.08:
                            self._arms[side]["gripper"] = 0.35
                            self._arms[side]["holding"] = True
                        elif closed:
                            self._arms[side]["gripper"] = 0.005
                            self._arms[side]["holding"] = False
                        else:
                            self._arms[side]["gripper"] = 1.0
                            self._arms[side]["holding"] = False
                    if self._arms[side]["holding"]:
                        self._obj_xyz = list(self._arms[side]["xyz"])
                self._steps += max(1, min(5, int(args.get("steps") or 1)))
            return {"ok": True, "state": self.state_snapshot()}
        if tool_name == "move_base" and self._cap.has_mobile_base:
            return self._ns["robo"].move_base(
                dx=float(args.get("dx") or 0.0),
                dy=float(args.get("dy") or 0.0),
                dyaw=float(args.get("dyaw") or 0.0),
            )
        return {"ok": False, "error": f"Unsupported Direct-EEF tool: {tool_name}"}

    def cancel(self) -> dict[str, Any]:
        self.cancel_event.set()
        return {"ok": True, "cancelled": True, "latency_ms": 0.1}

    def finish(self) -> dict[str, Any]:
        with self._lock:
            self._episode_over = True
            ok = math.dist(self._obj_xyz[:2], self._tray_xyz[:2]) < 0.09
            self._verdict = {
                "finished": True,
                "success": ok,
                "score": 100.0 if ok else 0.0,
                "steps": self._steps,
            }
            return dict(self._verdict)

    def close(self) -> None:
        self.cancel_event.set()


__all__ = ["BaseBenchAdapter", "LiveHostAdapter", "MotionCancelled", "SyntheticTabletopAdapter"]
