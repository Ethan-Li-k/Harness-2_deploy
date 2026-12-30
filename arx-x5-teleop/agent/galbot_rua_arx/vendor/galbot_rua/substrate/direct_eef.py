"""Option B — Agentic Direct-EEF Baseline (aligned with GPT-as-Policy).

Scientific Boundary Contract:
  - Strictly PURE RGB + proprioception ONLY (`sensor_modality="rgb_only"` even on RGB-D
    benchmarks!). Zero depth maps, zero `world_map`, zero SAM 3.1, zero `back_project`,
    zero `robo.*` robot-control Python SDK.
  - Provides a physically isolated **offline analysis Python sandbox** (`analyze_python`)
    matching `GPT-as-Policy`: allows `numpy`, `scipy`, `math`, `json`, `PIL`, `cv2` over
    read-only recorded RGBs in `images/`, writable `scratch/` crops/scripts, and persistent
    `NOTES.md` working memory.
  - Enforces BOTH AST validation AND a restricted runtime `__import__` + path-jailed `open()`
    so the sandbox CANNOT import `galbot_rua`, `socket`, `subprocess`, `http`, `urllib`,
    `requests`, `grpc`, `rclpy`, `ctypes`, `multiprocessing`, or touch any robot/network RPC.
  - All robot actuation happens strictly through per-benchmark atomic single-step EEF JSON
    tools (`act_eef` / `act_eef_dual`, plus `move_base` iff mobile, `set_hand` iff dexterous),
    with optional per-step pose-delta validation (default `<= 0.05 m` & `<= 0.35 rad`).
"""
from __future__ import annotations

import ast
import builtins as _py_builtins
import contextlib
import io
import itertools
import json
import math
from pathlib import Path
import tempfile
import time
import traceback
from typing import Any, Sequence

import cv2
import numpy as np

from ..boundary import to_json_safe
from ..config import RunConfig
from .base_adapter import BaseBenchAdapter
from .capabilities import CapabilitySpec
from .geometry import encode_rgb_jpeg_b64, quat_angle_rad


class DirectEEFSecurityError(PermissionError):
    """Raised when `analyze_python` attempts to import forbidden modules or escape its workspace."""


_ALLOWED_ANALYSIS_IMPORTS = frozenset({
    "math",
    "cmath",
    "statistics",
    "json",
    "re",
    "collections",
    "itertools",
    "functools",
    "dataclasses",
    "typing",
    "pathlib",
    "numpy",
    "scipy",
    "cv2",
    "PIL",
})

_FORBIDDEN_MODULE_PREFIXES = (
    "galbot_rua",
    "robo",
    "guard",
    "sam3",
    "socket",
    "subprocess",
    "http",
    "urllib",
    "requests",
    "httpx",
    "aiohttp",
    "grpc",
    "rclpy",
    "rospy",
    "ctypes",
    "cffi",
    "multiprocessing",
    "threading",
    "concurrent",
    "os",
    "sys",
    "shutil",
    "importlib",
    "inspect",
    "gc",
    "signal",
    "pty",
    "fcntl",
    "resource",
    "builtins",
)

_FORBIDDEN_ATTR_NAMES = frozenset({
    "__subclasses__",
    "__bases__",
    "__mro__",
    "__globals__",
    "__builtins__",
    "__loader__",
    "__spec__",
    "__code__",
    "__closure__",
})


def _top_module_name(name: str) -> str:
    return str(name or "").strip().split(".", 1)[0]


def validate_analysis_ast(code: str) -> ast.Module:
    """Static AST security check rejecting forbidden imports, dunder escapes, and robot symbols."""
    tree = ast.parse(code, filename="<direct_eef_analyze>", mode="exec")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = _top_module_name(alias.name)
                if top not in _ALLOWED_ANALYSIS_IMPORTS or top in _FORBIDDEN_MODULE_PREFIXES:
                    raise DirectEEFSecurityError(f"Forbidden import in Direct-EEF analysis sandbox: {alias.name!r}")
        elif isinstance(node, ast.ImportFrom):
            top = _top_module_name(node.module or "")
            if node.level != 0 or top not in _ALLOWED_ANALYSIS_IMPORTS or top in _FORBIDDEN_MODULE_PREFIXES:
                raise DirectEEFSecurityError(f"Forbidden from-import in Direct-EEF analysis sandbox: {node.module!r}")
        elif isinstance(node, ast.Attribute):
            if node.attr in _FORBIDDEN_ATTR_NAMES:
                raise DirectEEFSecurityError(f"Forbidden attribute access in Direct-EEF sandbox: {node.attr!r}")
        elif isinstance(node, ast.Name):
            if node.id in ("robo", "guard", "__import__", "eval", "exec", "compile", "breakpoint"):
                raise DirectEEFSecurityError(f"Forbidden symbol in Direct-EEF analysis sandbox: {node.id!r}")
    return tree


class DirectEEFAnalysisSandbox:
    """Physically isolated offline Python sandbox for Option B Direct-EEF analysis only."""

    def __init__(self, workdir: str | Path) -> None:
        self.workdir = Path(workdir).resolve()
        self.images_dir = (self.workdir / "images").resolve()
        self.scratch_dir = (self.workdir / "scratch").resolve()
        self.notes_path = (self.workdir / "NOTES.md").resolve()
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.scratch_dir.mkdir(parents=True, exist_ok=True)
        if not self.notes_path.exists():
            self.notes_path.write_text("# Direct-EEF Working Notes\n", encoding="utf-8")

        self._namespace: dict[str, Any] = {
            "__name__": "__main__",
            "__builtins__": self._build_safe_builtins(),
            "np": np,
            "numpy": np,
            "math": math,
            "json": json,
            "cv2": cv2,
            "Path": Path,
            "IMAGES_DIR": self.images_dir,
            "SCRATCH_DIR": self.scratch_dir,
            "NOTES_PATH": self.notes_path,
        }
        try:
            from PIL import Image as _PILImage
            self._namespace["Image"] = _PILImage
        except Exception:
            pass

    def _check_path_access(self, raw_path: Any, mode: str) -> Path:
        p = Path(raw_path)
        if not p.is_absolute():
            p = (self.workdir / p)
        resolved = p.resolve()
        writing = any(ch in str(mode or "r") for ch in ("w", "a", "x", "+"))
        if writing:
            in_scratch = (resolved == self.scratch_dir or self.scratch_dir in resolved.parents)
            is_notes = (resolved == self.notes_path)
            if not (in_scratch or is_notes):
                raise DirectEEFSecurityError(
                    f"Write denied outside scratch/ or NOTES.md: {resolved}"
                )
        else:
            in_work = (resolved == self.workdir or self.workdir in resolved.parents)
            if not in_work:
                raise DirectEEFSecurityError(f"Read denied outside episode workspace: {resolved}")
        return resolved

    def _build_safe_builtins(self) -> dict[str, Any]:
        safe_names = (
            "abs", "all", "any", "ascii", "bin", "bool", "bytearray", "bytes",
            "chr", "complex", "dict", "divmod", "enumerate", "filter", "float",
            "format", "frozenset", "getattr", "hasattr", "hash", "hex", "int",
            "isinstance", "issubclass", "iter", "len", "list", "map", "max",
            "min", "next", "object", "oct", "ord", "pow", "print", "range",
            "repr", "reversed", "round", "set", "slice", "sorted", "str", "sum",
            "tuple", "type", "zip",
            "Exception", "ValueError", "TypeError", "KeyError", "IndexError",
            "RuntimeError", "ZeroDivisionError", "AssertionError", "FileNotFoundError",
        )
        out: dict[str, Any] = {k: getattr(_py_builtins, k) for k in safe_names if hasattr(_py_builtins, k)}

        def _safe_import(name: str, globals_: Any = None, locals_: Any = None, fromlist: Any = (), level: int = 0) -> Any:
            top = _top_module_name(name)
            if level != 0 or top not in _ALLOWED_ANALYSIS_IMPORTS or top in _FORBIDDEN_MODULE_PREFIXES:
                raise DirectEEFSecurityError(f"Forbidden runtime import: {name!r}")
            return _py_builtins.__import__(name, globals_, locals_, fromlist, level)

        def _safe_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            resolved = self._check_path_access(file, mode)
            return _py_builtins.open(resolved, mode, *args, **kwargs)

        out["__import__"] = _safe_import
        out["open"] = _safe_open
        return out

    def save_observation_images(self, step_tag: str, frames: dict[str, np.ndarray]) -> dict[str, str]:
        """Persist pure RGB frames to read-only `images/` and return `{cam: relative_path}`."""
        saved: dict[str, str] = {}
        for cam, rgb in sorted(frames.items()):
            if rgb is None:
                continue
            arr = np.asarray(rgb)
            if arr.ndim != 3 or arr.shape[2] < 3:
                continue
            fname = f"{step_tag}_{cam}.png"
            out_p = self.images_dir / fname
            bgr = cv2.cvtColor(np.ascontiguousarray(arr[:, :, :3], dtype=np.uint8), cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(out_p), bgr)
            saved[cam] = f"images/{fname}"
        return saved

    def read_notes(self) -> str:
        return self.notes_path.read_text(encoding="utf-8") if self.notes_path.exists() else ""

    def write_notes(self, content: str, *, append: bool = False) -> dict[str, Any]:
        text = str(content or "")
        if append:
            cur = self.read_notes()
            text = f"{cur.rstrip()}\n{text}\n"
        self.notes_path.write_text(text, encoding="utf-8")
        return {"ok": True, "path": "NOTES.md", "chars": len(text)}

    def execute(self, code: str) -> dict[str, Any]:
        src = str(code or "").strip()
        if not src:
            return {"ok": True, "stdout": "", "error": None, "elapsed_s": 0.0}
        t0 = time.monotonic()
        buf = io.StringIO()
        try:
            tree = validate_analysis_ast(src)
            compiled = compile(tree, "<direct_eef_analyze>", "exec")
            with contextlib.redirect_stdout(buf):
                exec(compiled, self._namespace, self._namespace)
            return {
                "ok": True,
                "stdout": buf.getvalue()[:8000],
                "error": None,
                "elapsed_s": round(time.monotonic() - t0, 3),
            }
        except DirectEEFSecurityError as exc:
            return {
                "ok": False,
                "stdout": buf.getvalue()[:4000],
                "error": f"DirectEEFSecurityError: {exc}",
                "security_violation": True,
                "elapsed_s": round(time.monotonic() - t0, 3),
            }
        except Exception:
            tb = "\n".join(traceback.format_exc().strip().splitlines()[-10:])
            return {
                "ok": False,
                "stdout": buf.getvalue()[:4000],
                "error": tb,
                "elapsed_s": round(time.monotonic() - t0, 3),
            }


def enforce_eef_step_bounds(
    *,
    cur_pos: Sequence[float] | None,
    cur_quat: Sequence[float] | None,
    target_pos: Sequence[float] | None,
    target_quat: Sequence[float] | None,
    max_pos_m: float = 0.05,
    max_rot_rad: float = 0.35,
    arm_label: str = "eef",
) -> str | None:
    """Validate single-step EEF pose bounds (GPT-as-Policy contract); returns error message or None."""
    if target_pos is not None:
        if not isinstance(target_pos, (list, tuple)) or len(target_pos) != 3:
            return f"{arm_label}: position must be a 3-element list [x, y, z]"
        if not all(math.isfinite(float(v)) for v in target_pos):
            return f"{arm_label}: non-finite target position"
        if cur_pos is not None and len(cur_pos) >= 3:
            dp = math.dist([float(v) for v in cur_pos[:3]], [float(v) for v in target_pos[:3]])
            if dp > float(max_pos_m) + 1e-6:
                return (
                    f"{arm_label}: target position delta {dp:.4f}m exceeds single-step limit "
                    f"{max_pos_m:.3f}m (current={[round(float(v), 4) for v in cur_pos[:3]]})"
                )
    if target_quat is not None:
        if not isinstance(target_quat, (list, tuple)) or len(target_quat) != 4:
            return f"{arm_label}: quaternion_wxyz must be a 4-element list [w, x, y, z]"
        if not all(math.isfinite(float(v)) for v in target_quat):
            return f"{arm_label}: non-finite target quaternion"
        if cur_quat is not None and len(cur_quat) >= 4:
            ang = quat_angle_rad(cur_quat, target_quat)
            if ang > float(max_rot_rad) + 1e-6:
                return (
                    f"{arm_label}: target rotation delta {ang:.3f}rad exceeds single-step limit "
                    f"{max_rot_rad:.3f}rad"
                )
    return None


def _arm_pose_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "position": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 3,
                "maxItems": 3,
                "description": "Target EEF [x, y, z] in metres.",
            },
            "quaternion_wxyz": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 4,
                "maxItems": 4,
                "description": "Unit target orientation quaternion [w, x, y, z].",
            },
            "gripper_closed": {
                "type": "boolean",
                "description": "True to close gripper, False to open.",
            },
        },
        "required": ["position", "quaternion_wxyz", "gripper_closed"],
        "additionalProperties": False,
    }


def build_direct_eef_tools(cap: CapabilitySpec, config: RunConfig | None = None) -> list[dict[str, Any]]:
    """Build OpenAI Responses API tool schemas for Option B Direct-EEF strictly matching `cap`."""
    enforce_bounds = bool(getattr(config, "direct_eef_enforce_step_bounds", False))
    max_pos = float(getattr(config, "direct_eef_max_pos_step_m", cap.direct_eef_max_pos_step_m))
    max_rot = float(getattr(config, "direct_eef_max_rot_step_rad", cap.direct_eef_max_rot_step_rad))
    max_steps = int(getattr(config, "direct_eef_max_steps_per_call", 0) or 0)
    bound_note = (
        f" (each consecutive hop <= {max_pos:.2f}m and <= {max_rot:.2f}rad)"
        if enforce_bounds
        else ""
    )
    wp_arr_spec_dual: dict[str, Any] = {
        "type": "array",
        "minItems": 1,
        "items": {
            "type": "object",
            "properties": {
                "left": _arm_pose_schema(),
                "right": _arm_pose_schema(),
            },
            "required": ["left", "right"],
            "additionalProperties": False,
        },
    }
    wp_arr_spec_single: dict[str, Any] = {
        "type": "array",
        "minItems": 1,
        "items": _arm_pose_schema(),
    }
    steps_spec: dict[str, Any] = {"type": "integer", "minimum": 1}
    if max_steps > 0:
        wp_arr_spec_dual["maxItems"] = max_steps
        wp_arr_spec_single["maxItems"] = max_steps
        # Note: `max_steps` caps the number of waypoints per call (1-5 waypoints, matching GPT-as-Policy),
        # NOT the low-level physics integration ticks (`steps`) needed for the controller to reach each waypoint.
    tools: list[dict[str, Any]] = [
        {
            "type": "function",
            "name": "analyze_python",
            "description": (
                "Run offline Python analysis (numpy, scipy, cv2, PIL, math) on read-only saved RGB images "
                "in `IMAGES_DIR` and write crops/scripts in `SCRATCH_DIR`. Strictly NO robot control, "
                "NO depth/world_map, NO SAM3, and NO network access."
            ),
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
                "additionalProperties": False,
            },
        },
        {
            "type": "function",
            "name": "read_notes",
            "description": "Read your persistent episode working notes (`NOTES.md`).",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
        {
            "type": "function",
            "name": "write_notes",
            "description": "Update or append confirmed progress and geometry estimates to `NOTES.md`.",
            "parameters": {
                "type": "object",
                "properties": {
                    "content": {"type": "string"},
                    "append": {"type": "boolean"},
                },
                "required": ["content"],
                "additionalProperties": False,
            },
        },
    ]
    if cap.is_bimanual:
        tools.append({
            "type": "function",
            "name": "act_eef_dual",
            "description": (
                f"Execute dual-arm EEF target pose(s){bound_note}: pass either single `left`/`right` "
                f"target poses OR an ordered `waypoints` list of `{{left, right}}` poses. "
                f"Repeat an arm's current pose to hold it stationary."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "waypoints": wp_arr_spec_dual,
                    "left": _arm_pose_schema(),
                    "right": _arm_pose_schema(),
                    "steps": steps_spec,
                    "reason": {"type": "string"},
                },
                "required": ["reason"],
                "additionalProperties": False,
            },
        })
    else:
        tools.append({
            "type": "function",
            "name": "act_eef",
            "description": (
                f"Execute single-arm EEF target pose(s){bound_note}: pass either single "
                f"`position`/`quaternion_wxyz`/`gripper_closed` fields OR an ordered `waypoints` list."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "waypoints": wp_arr_spec_single,
                    "position": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                    "quaternion_wxyz": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                    "gripper_closed": {"type": "boolean"},
                    "steps": steps_spec,
                    "reason": {"type": "string"},
                },
                "required": ["reason"],
                "additionalProperties": False,
            },
        })
    if cap.has_mobile_base:
        tools.append({
            "type": "function",
            "name": "move_base",
            "description": "Execute one atomic mobile-base displacement (dx, dy in metres, dyaw in radians).",
            "parameters": {
                "type": "object",
                "properties": {
                    "dx": {"type": "number"},
                    "dy": {"type": "number"},
                    "dyaw": {"type": "number"},
                    "reason": {"type": "string"},
                },
                "required": ["dx", "dy", "dyaw", "reason"],
                "additionalProperties": False,
            },
        })
    if cap.is_dexterous:
        tools.append({
            "type": "function",
            "name": "set_hand",
            "description": "Set dexterous hand posture preset ('open' | 'pinch_pregrasp' | 'pinch' | 'power') or joint target.",
            "parameters": {
                "type": "object",
                "properties": {
                    "arm": {"type": "string"},
                    "preset": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["arm", "preset", "reason"],
                "additionalProperties": False,
            },
        })
    tools.append({
        "type": "function",
        "name": "finish",
        "description": "Declare episode complete after visually verifying all task goals on fresh RGB views.",
        "parameters": {
            "type": "object",
            "properties": {
                "status": {"type": "string", "enum": ["success", "failure", "stuck"]},
                "summary": {"type": "string"},
            },
            "required": ["status", "summary"],
            "additionalProperties": False,
        },
    })
    return tools


def _safe_json(obj: Any) -> str:
    def _fallback(o: Any) -> Any:
        if isinstance(o, (bytes, bytearray, memoryview)):
            return f"<{type(o).__name__} len={len(o)}>"
        return str(o)
    return json.dumps(to_json_safe(obj), ensure_ascii=False, default=_fallback)


def _sanitize_proprio_state(snap: dict[str, Any]) -> dict[str, Any]:
    """Strip any non-proprioceptive / oracle fields, exposing strictly RGB+proprio state."""
    arms_out: dict[str, Any] = {}
    for arm_k, info in (snap.get("arms") or {}).items():
        if isinstance(info, dict):
            rec: dict[str, Any] = {
                "position": info.get("xyz") or info.get("pos") or info.get("tcp_pos"),
                "quaternion_wxyz": info.get("quat") or info.get("eef_quat"),
                "gripper": info.get("gripper"),
            }
            for opt_k in ("holding", "eef_yaw_rad", "eef_pitch_rad", "eef_yaw_deg", "pitch", "yaw", "roll", "approach", "hand_shape"):
                if info.get(opt_k) is not None:
                    rec[opt_k] = info.get(opt_k)
            arms_out[str(arm_k)] = rec
    out: dict[str, Any] = {
        "steps_used": int(snap.get("steps_used") or 0),
        "step_limit": snap.get("step_limit"),
        "arms": arms_out,
        "episode_over": bool(snap.get("episode_over")),
    }
    for opt_top in ("table_z", "base_pos", "base_yaw_deg", "chassis_delta", "actions_left", "waist", "head", "sim_time_s", "sim_rem_s"):
        if snap.get(opt_top) is not None:
            out[opt_top] = snap[opt_top]
    return out


def _direct_eef_robot_spec(cap: CapabilitySpec) -> str:
    """Return purely physical robot coordinate-frame & gripper specification (ZERO depth/SAM3/task hints)."""
    b = str(cap.benchmark or "").strip().lower()
    if b in ("libero", "libero_pro"):
        return (
            "ROBOT PHYSICAL SPEC (LIBERO-PRO Franka Panda 7-DoF):\n"
            "- World frame (metres, WXYZ quaternion): +X forward away from robot base, +Y to robot's LEFT (LEFT in `agentview`), +Z UP.\n"
            "- Cameras: `agentview` (third-person tabletop) and `wrist` (eye-in-hand).\n"
            "- Gripper: `gripper_closed=false` opens (~0.08m), `gripper_closed=true` closes (`holding=true` when 0.008..0.072m on an object). `table_z` is given in proprioception.\n"
            "- Orientation: Start from the initial `quaternion_wxyz` (top-down grasp); rotate around Z for wrist yaw or tilt pitch for horizontal handles/drawers."
        )
    if b == "robotwin":
        return (
            "ROBOT PHYSICAL SPEC (RoboTwin 2.0 Dual-Arm Aloha-AgileX):\n"
            "- World frame (metres, WXYZ quaternion): X runs left-to-right across the table (`left` arm at -X / LEFT in `head`; `right` arm at +X / RIGHT in `head`); +Y points AWAY from robot toward far table edge; +Z UP.\n"
            "- Cameras: `head` (global tabletop), `left_wrist`, `right_wrist`.\n"
            "- TCP & Gripper: `position`/`quaternion_wxyz` target the gripper-centre TCP (0.12m offset handled automatically). `gripper` is commanded (1.0=open, 0.0=closed); verify grasps visually in wrist/`head` views after lifting.\n"
            "- Repeat a stationary arm's current pose & gripper state to keep it still."
        )
    if b == "robocasa":
        return (
            "ROBOT PHYSICAL SPEC (RoboCasa365 Mobile Manipulator — PandaOmron):\n"
            "- World frame (metres, WXYZ quaternion): +Z UP. Mobile base sits at `base_pos=[bx, by, bz]` facing `base_yaw_deg` (body forward = `[cos(yaw), sin(yaw)]`, body left = `[-sin(yaw), cos(yaw)]`).\n"
            "- Planar arm reach is <= 0.76m from `base_pos`. Use `move_base(dx, dy, dyaw)` in BODY frame (metres & radians) to approach/face fixtures before reaching.\n"
            "- Cameras: `agentview` (shoulder view), `navview` (forward floor view), `wrist` (eye-in-hand) — all move WITH the base.\n"
            "- Orientation: Pass `quaternion_wxyz` in world frame to align the gripper (top-down for tabletop picks, horizontal along body forward for cabinet/microwave/fridge doors & drawers)."
        )
    if b == "robodojo":
        return (
            "ROBOT PHYSICAL SPEC (RoboDojo Dual-Arm 6-DoF ARX-X5):\n"
            "- World frame (metres, WXYZ quaternion): +X left-to-right (`left` base x=-0.30, `right` base x=+0.30, y=-0.45); +Y AWAY across table; +Z UP; table surface `table_z = 0.765 m`.\n"
            "- Cameras: `cam_head` (global tabletop), `cam_left_wrist`, `cam_right_wrist`.\n"
            "- TCP & Gripper: `position` is the grasp point between finger pads; `gripper=1.0` open (~0.088m), `0.0` closed (intermediate reading confirms holding). Repeat an arm's current pose to hold it stationary."
        )
    if b == "ruabench":
        return (
            f"ROBOT PHYSICAL SPEC (RUABench — {cap.embodiment}):\n"
            "- World frame (metres, WXYZ quaternion): +Z UP; inspect initial `arms[*].position` and `arms[*].quaternion_wxyz` in proprioception for exact base/table frame.\n"
            "- Cameras: calibrated RGB views listed in `SAVED RGB PATHS` (pure RGB only; no depth).\n"
            "- For dexterous hand embodiments, use `set_hand(arm, preset)` ('open'|'pinch_pregrasp'|'pinch'|'power') to control fingers; for parallel grippers, use `gripper_closed`."
        )
    return (
        f"ROBOT PHYSICAL SPEC ({cap.benchmark} — {cap.embodiment}):\n"
        "- Robot `base_link` frame (metres, WXYZ quaternion): +X forward, +Y left, +Z UP.\n"
        "- Cameras: RGB views listed in `SAVED RGB PATHS` (pure RGB only). Use `act_eef`/`act_eef_dual` (and `move_base` / `set_hand` when available)."
    )


class DirectEEFRunner:
    """Runs one complete Option B Agentic Direct-EEF episode on any `BaseBenchAdapter`."""

    def __init__(
        self,
        adapter: BaseBenchAdapter,
        client: Any,
        config: RunConfig,
        *,
        out_dir: str | Path | None = None,
    ) -> None:
        self.adapter = adapter
        self.client = client
        self.config = config.validate()
        self.raw_cap = adapter.capability
        self.eef_cap = self.raw_cap.as_direct_eef()
        self._tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        if out_dir is None:
            self._tmp_dir = tempfile.TemporaryDirectory(prefix="galbot_direct_eef_")
            self.out_dir = Path(self._tmp_dir.name)
        else:
            self.out_dir = Path(out_dir)
            self.out_dir.mkdir(parents=True, exist_ok=True)
        self.sandbox = DirectEEFAnalysisSandbox(self.out_dir / "direct_eef_workspace")
        self.trace_path = self.out_dir / "direct_eef_trace.jsonl"

    def _trace(self, kind: str, payload: dict[str, Any]) -> None:
        rec = {"ts": round(time.time(), 3), "mode": "direct_eef_b", "kind": kind, **payload}
        try:
            with self.trace_path.open("a", encoding="utf-8") as fh:
                fh.write(_safe_json(rec) + "\n")
        except OSError:
            pass

    def _capture_rgb_parts(self, step_tag: str) -> tuple[dict[str, str], list[dict[str, Any]]]:
        frames = self.adapter.latest_frames()
        saved = self.sandbox.save_observation_images(step_tag, frames)
        parts: list[dict[str, Any]] = []
        for cam, rel_path in saved.items():
            rgb = frames.get(cam)
            if rgb is None:
                continue
            b64 = encode_rgb_jpeg_b64(rgb, max_edge=640, quality=84)
            if b64:
                parts.append({"type": "input_text", "text": f"{cam} ({rel_path})"})
                parts.append({"type": "input_image", "image_url": f"data:image/jpeg;base64,{b64}"})
        return saved, parts

    def _validate_and_dispatch_action(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        snap = self.adapter.state_snapshot()
        arms = snap.get("arms") or {}
        max_hops = int(self.config.direct_eef_max_steps_per_call or 0)

        if name == "act_eef_dual":
            wps = args.get("waypoints")
            if isinstance(wps, list) and wps:
                if max_hops > 0 and len(wps) > max_hops:
                    return {"ok": False, "validation_rejected": True, "error": f"waypoints length {len(wps)} exceeds max {max_hops}"}
                seq = [dict(w) for w in wps if isinstance(w, dict)]
            elif isinstance(args.get("left"), dict) and isinstance(args.get("right"), dict):
                seq = [{"left": args["left"], "right": args["right"]}]
            else:
                return {"ok": False, "validation_rejected": True, "error": "act_eef_dual requires `waypoints` or both `left` and `right`"}

            if self.config.direct_eef_enforce_step_bounds:
                prev_pos = {s: (arms.get(s) or {}).get("xyz") or (arms.get(s) or {}).get("pos") for s in ("left", "right")}
                prev_quat = {s: (arms.get(s) or {}).get("quat") for s in ("left", "right")}
                for idx, wp in enumerate(seq):
                    for side in ("left", "right"):
                        tgt = wp.get(side) or {}
                        err = enforce_eef_step_bounds(
                            cur_pos=prev_pos[side],
                            cur_quat=prev_quat[side],
                            target_pos=tgt.get("position"),
                            target_quat=tgt.get("quaternion_wxyz"),
                            max_pos_m=self.config.direct_eef_max_pos_step_m,
                            max_rot_rad=self.config.direct_eef_max_rot_step_rad,
                            arm_label=f"wp[{idx}].{side}",
                        )
                        if err:
                            return {"ok": False, "validation_rejected": True, "error": err}
                        prev_pos[side] = tgt.get("position")
                        prev_quat[side] = tgt.get("quaternion_wxyz")

            if len(seq) == 1:
                one = dict(args)
                one["left"], one["right"] = seq[0]["left"], seq[0]["right"]
                one.pop("waypoints", None)
                return self.adapter.execute_direct_eef(name, one)
            if getattr(self.adapter, "supports_direct_eef_waypoints", False):
                return self.adapter.execute_direct_eef(name, {**args, "waypoints": seq})
            last_res: dict[str, Any] = {"ok": True, "hops_executed": 0}
            for wp in seq:
                step_args: dict[str, Any] = {"left": wp["left"], "right": wp["right"], "reason": args.get("reason", "")}
                if args.get("steps") is not None:
                    step_args["steps"] = int(args["steps"])
                r = self.adapter.execute_direct_eef(name, step_args)
                last_res = dict(r)
                if not r.get("ok"):
                    return last_res
                early_ok, _ = self.adapter.is_done_early()
                if early_ok or bool(self.adapter.state_snapshot().get("episode_over")):
                    break
            return last_res

        if name == "act_eef":
            wps = args.get("waypoints")
            if isinstance(wps, list) and wps:
                if max_hops > 0 and len(wps) > max_hops:
                    return {"ok": False, "validation_rejected": True, "error": f"waypoints length {len(wps)} exceeds max {max_hops}"}
                seq = [dict(w) for w in wps if isinstance(w, dict)]
            elif args.get("position") is not None:
                seq = [{
                    "position": args.get("position"),
                    "quaternion_wxyz": args.get("quaternion_wxyz"),
                    "gripper_closed": args.get("gripper_closed"),
                }]
            else:
                return {"ok": False, "validation_rejected": True, "error": "act_eef requires `waypoints` or `position`"}

            if self.config.direct_eef_enforce_step_bounds:
                arm_key = self.eef_cap.arm_names[0]
                cur = arms.get(arm_key) or (next(iter(arms.values())) if arms else {})
                prev_p = cur.get("xyz") or cur.get("pos")
                prev_q = cur.get("quat")
                for idx, wp in enumerate(seq):
                    err = enforce_eef_step_bounds(
                        cur_pos=prev_p,
                        cur_quat=prev_q,
                        target_pos=wp.get("position"),
                        target_quat=wp.get("quaternion_wxyz"),
                        max_pos_m=self.config.direct_eef_max_pos_step_m,
                        max_rot_rad=self.config.direct_eef_max_rot_step_rad,
                        arm_label=f"wp[{idx}].{arm_key}",
                    )
                    if err:
                        return {"ok": False, "validation_rejected": True, "error": err}
                    prev_p = wp.get("position")
                    prev_q = wp.get("quaternion_wxyz")

            if len(seq) == 1:
                one = {**args, **seq[0]}
                one.pop("waypoints", None)
                return self.adapter.execute_direct_eef(name, one)
            if getattr(self.adapter, "supports_direct_eef_waypoints", False):
                return self.adapter.execute_direct_eef(name, {**args, "waypoints": seq})
            last_res = {"ok": True, "hops_executed": 0}
            for wp in seq:
                step_args = {**wp, "reason": args.get("reason", "")}
                if args.get("steps") is not None:
                    step_args["steps"] = int(args["steps"])
                r = self.adapter.execute_direct_eef(name, step_args)
                last_res = dict(r)
                if not r.get("ok"):
                    return last_res
                early_ok, _ = self.adapter.is_done_early()
                if early_ok or bool(self.adapter.state_snapshot().get("episode_over")):
                    break
            return last_res

        return self.adapter.execute_direct_eef(name, args)

    def run(self) -> dict[str, Any]:
        t0 = time.monotonic()
        tools = build_direct_eef_tools(self.eef_cap, self.config)
        st0 = self.adapter.state_snapshot()
        instruction = str(st0.get("instruction") or "")
        saved0, img_parts0 = self._capture_rgb_parts("t000")
        sys_inst = (
            "You are an autonomous Direct-EEF robot policy operating strictly from pure RGB images "
            "and measured proprioception (no depth sensor, no SAM3, no robot-control code API). "
            "You may use `analyze_python` for offline math/crops over read-only `IMAGES_DIR` and "
            "maintain working memory in `NOTES.md`. Actuate the robot solely via atomic EEF JSON tools. "
            "Only call `finish(status='success', ...)` after visually confirming on fresh RGB images that every task goal is satisfied."
        )
        bounds_line = (
            f"MAX STEP BOUNDS: pos<={self.config.direct_eef_max_pos_step_m}m, "
            f"rot<={self.config.direct_eef_max_rot_step_rad}rad\n"
            if self.config.direct_eef_enforce_step_bounds
            else ""
        )
        robot_spec = _direct_eef_robot_spec(self.eef_cap)
        prefix_text = (
            f"BENCHMARK: {self.eef_cap.benchmark} | EMBODIMENT: {self.eef_cap.embodiment} | "
            f"MODALITY: rgb_only (Direct-EEF Option B)\n"
            f"{bounds_line}"
            f"{robot_spec}\n\n"
            f"OFFICIAL TASK INSTRUCTION:\n{instruction}\n"
            f"INITIAL PROPRIO (t=0): {json.dumps(_sanitize_proprio_state(st0), ensure_ascii=False)}\n"
            f"SAVED RGB PATHS: {json.dumps(saved0, ensure_ascii=False)}"
        )
        history: list[dict[str, Any]] = [
            {"role": "user", "content": [{"type": "input_text", "text": prefix_text}, *img_parts0]}
        ]
        turns = 0
        actions = 0
        analysis_calls = 0
        total_tokens = 0
        input_tokens = 0
        cached_tokens = 0
        verdict: dict[str, Any] | None = None
        last_had_error = False
        session_tag = f"galbot-deef-{self.eef_cap.benchmark}-{int(time.time())}"

        turn_iter = itertools.count(0) if self.config.max_turns <= 0 else range(self.config.max_turns)
        for turn_idx in turn_iter:
            if self.config.wall_budget_s > 0.0 and (time.monotonic() - t0) >= self.config.wall_budget_s:
                break
            st_now = self.adapter.state_snapshot()
            if st_now.get("episode_over"):
                verdict = dict(st_now.get("verdict") or {"finished": True})
                break
            turns += 1
            if self.config.brain_mode == "fixed":
                effort = self.config.fixed_effort
            else:
                effort = "max" if (turn_idx == 0 or last_had_error) else "high"
            last_had_error = False
            cache_key = (
                f"{session_tag}-t{turn_idx}"
                if self.config.kv_cache_mode == "split_no_kv"
                else session_tag
            )
            res = self.client.stream_native_tools(
                instructions=sys_inst,
                history=history,
                tools=tools,
                effort=effort,
                prompt_cache_key=cache_key,
                model=self.config.model,
                include_reasoning=(effort != "none"),
            )
            u = res.usage or {}
            in_t = int(u.get("input_tokens") or 0)
            c_t = int((u.get("input_tokens_details") or {}).get("cached_tokens") or 0)
            tot_t = int(u.get("total_tokens") or 0)
            total_tokens += tot_t
            input_tokens += in_t
            cached_tokens += c_t
            self._trace("turn", {"turn": turn_idx, "effort": effort, "total_s": res.total_s, "tokens": tot_t, "error": res.error})
            out_items = [dict(it) for it in (res.output_items or []) if isinstance(it, dict)]
            history.extend(out_items)
            calls = [it for it in out_items if it.get("type") == "function_call"]
            if not calls:
                history.append({"role": "user", "content": [{"type": "input_text", "text": "Continue with an atomic tool call or finish."}]})
                continue
            done_ep = False
            for call in calls:
                nm = str(call.get("name") or "")
                cid = str(call.get("call_id") or "")
                try:
                    args = json.loads(call.get("arguments") or "{}")
                    if not isinstance(args, dict):
                        raise TypeError("arguments must be a JSON object")
                except Exception as exc:
                    last_had_error = True
                    history.append({"type": "function_call_output", "call_id": cid, "output": json.dumps({"ok": False, "error": str(exc)})})
                    continue

                if nm == "analyze_python":
                    analysis_calls += 1
                    ares = self.sandbox.execute(str(args.get("code") or ""))
                    history.append({"type": "function_call_output", "call_id": cid, "output": json.dumps(ares, ensure_ascii=False)})
                elif nm == "read_notes":
                    history.append({"type": "function_call_output", "call_id": cid, "output": json.dumps({"notes": self.sandbox.read_notes()}, ensure_ascii=False)})
                elif nm == "write_notes":
                    wres = self.sandbox.write_notes(str(args.get("content") or ""), append=bool(args.get("append", False)))
                    history.append({"type": "function_call_output", "call_id": cid, "output": json.dumps(wres, ensure_ascii=False)})
                elif nm == "finish":
                    verdict = self.adapter.finish()
                    history.append({"type": "function_call_output", "call_id": cid, "output": json.dumps({"status": "finished", "verdict": verdict}, ensure_ascii=False)})
                    done_ep = True
                    break
                elif nm in ("act_eef", "act_eef_dual", "move_base", "set_hand"):
                    if nm not in self.eef_cap.allowed_tools:
                        history.append({"type": "function_call_output", "call_id": cid, "output": json.dumps({"ok": False, "error": f"Tool {nm!r} not allowed on {self.eef_cap.benchmark}"})})
                        continue
                    act_res = self._validate_and_dispatch_action(nm, args)
                    if act_res.get("ok"):
                        actions += 1
                    else:
                        last_had_error = True
                    st_post = self.adapter.state_snapshot()
                    saved_p, img_parts_p = self._capture_rgb_parts(f"t{turn_idx + 1:03d}")
                    payload = {
                        "action_result": act_res,
                        "proprio": _sanitize_proprio_state(st_post),
                        "saved_images": saved_p,
                    }
                    history.append({
                        "type": "function_call_output",
                        "call_id": cid,
                        "output": [{"type": "input_text", "text": _safe_json(payload)}, *img_parts_p],
                    })
                    early_ok, _ = self.adapter.is_done_early()
                    if early_ok or st_post.get("episode_over"):
                        verdict = self.adapter.finish()
                        done_ep = True
                        break
                else:
                    history.append({"type": "function_call_output", "call_id": cid, "output": json.dumps({"ok": False, "error": f"Unknown tool: {nm}"})})
            if done_ep:
                break

        if verdict is None:
            verdict = self.adapter.finish()
        elapsed_s = round(time.monotonic() - t0, 3)
        summary = {
            "mode": "direct_eef_b",
            "benchmark": self.eef_cap.benchmark,
            "embodiment": self.eef_cap.embodiment,
            "sensor_modality": self.eef_cap.sensor_modality,
            "turns": turns,
            "actions": actions,
            "analysis_calls": analysis_calls,
            "elapsed_s": elapsed_s,
            "total_tokens": total_tokens,
            "input_tokens": input_tokens,
            "cached_tokens": cached_tokens,
            "cache_hit_pct": round(100.0 * cached_tokens / input_tokens, 1) if input_tokens > 0 else 0.0,
            "verdict": verdict,
        }
        self._trace("done", summary)
        if self._tmp_dir is not None:
            self._tmp_dir.cleanup()
        return summary


__all__ = [
    "DirectEEFAnalysisSandbox",
    "DirectEEFRunner",
    "DirectEEFSecurityError",
    "build_direct_eef_tools",
    "enforce_eef_step_bounds",
    "validate_analysis_ast",
]
