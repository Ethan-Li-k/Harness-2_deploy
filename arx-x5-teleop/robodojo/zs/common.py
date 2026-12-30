"""zs (T037): constants, conventions and small helpers shared by the whole framework.

Copied (not imported) from robodojo scripts so changes there cannot break zs (user 11-15: the existing frameworks
are kept for other uses):
  * student_rollout.py  (md5 recorded in SOURCES): CAMS, GRIPS, ARM_JOINTS, J1 offset (sim zero), PUBLISH_HZ, SIM_DT,
    LEAD_CAP, letterbox 224;
  * src/robots/zoo/arx_x5/station.py (EVA platform): HOME, base poses, table height, tip offset, joint zero offsets v3.1.
At start-up on franka `station_consistency()` compares these copies with the live EVA station module and refuses to run
on any difference (so a re-calibration is never silently ignored).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

ZS_DIR = Path(__file__).resolve().parent                 # robodojo/zs
ROBODOJO = ZS_DIR.parent                                 # robodojo
ARX_ROOT = ROBODOJO.parent                               # arx-x5-teleop

SOURCES = {  # where the copied code / numbers came from (franka, 2026-11-15)
    "student_rollout.py": "robodojo/student_rollout.py",
    "handover_guard.py": "robodojo/handover_guard.py (ArmFK)",
    "station.py": "src/robots/zoo/arx_x5/station.py",
}

CAMS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
WRISTS = ("cam_left_wrist", "cam_right_wrist")
ARM_NAMES = ("left_arm", "right_arm")
GRIPS = (6, 13)
ARM_JOINTS = (np.arange(0, 6), np.arange(7, 13))
PUBLISH_HZ = 30.0
SIM_DT = 0.04
LEAD_CAP = np.array([0.16, 0.16, 0.16, 0.30, 0.30, 0.30])    # x5_vr.py max_command_lead_rad

# ---- station.py copies (checked against EVA at start-up on franka)
HOME_Q_DEG = {"left_arm": (90.0, 0.2, 0.5, -3.2, 0.9, -1.1), "right_arm": (-90.0, 0.3, 0.3, -5.4, -1.5, -4.1)}
BASE_YAW_DEG = {"left_arm": -90.0, "right_arm": 90.0}
BASE_XYZ_M = {"left_arm": (0.0, 0.3, 0.0), "right_arm": (0.0, -0.3, 0.0)}
TABLE_Z_M = -0.010
TIP_OFFSET_M = 0.13
JOINT_ZERO_OFFSET_RAD = {
    "left_arm": (-0.00397961897894295, 0.02178748628752667, 0.002534607569324376,
                 0.0040836749378445735, 0.004841127636848226, 0.0),
    "right_arm": (-0.010382217440471502, 0.011961631590457466, -0.010708107362847984,
                  0.07360646056725731, 0.006642165001420748, 0.0),
}
# official joint limits (deg) = examples/hardware/arx_x5/robot.py ARX_X5_ARM_JOINT_LIMITS
LIMITS_DEG = np.array([[-150, 180], [0, 210], [0, 180], [-90, 90], [-90, 90], [-120, 120]], np.float64)

# sim zero = raw + J1 offset (left J1 - pi/2, right J1 + pi/2), export_plug.apply_zero / student_rollout
J1_OFFSET = np.zeros(14)
J1_OFFSET[0], J1_OFFSET[7] = -np.pi / 2, np.pi / 2


def home_raw() -> np.ndarray:
    """14-D raw HOME (grippers open = 1)."""
    q = np.zeros(14)
    q[0:6] = np.radians(HOME_Q_DEG["left_arm"])
    q[7:13] = np.radians(HOME_Q_DEG["right_arm"])
    q[6] = q[13] = 1.0
    return q


def to_sim(q_raw) -> np.ndarray:
    return np.asarray(q_raw, np.float64) + J1_OFFSET


def to_raw(q_sim) -> np.ndarray:
    return np.asarray(q_sim, np.float64) - J1_OFFSET


def letterbox224(rgb: np.ndarray) -> np.ndarray:
    """student_rollout.letterbox_all for one image: keep aspect, bilinear, black bars, 224 x 224 uint8."""
    import cv2
    h, w = rgb.shape[:2]
    s = 224.0 / max(h, w)
    nh, nw = int(round(h * s)), int(round(w * s))
    small = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    out = np.zeros((224, 224, 3), np.uint8)
    y0, x0 = (224 - nh) // 2, (224 - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = small
    return out


def md5_file(p) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def md5_tree(root: Path, patterns=("*.py", "*.sh", "*.yaml", "*.json")) -> dict:
    out = {}
    for pat in patterns:
        for p in sorted(Path(root).rglob(pat)):
            if any(part in ("trials", "queue", "__pycache__", "tests_out") for part in p.relative_to(root).parts):
                continue
            out[str(p.relative_to(root))] = md5_file(p)
    return out


def now_str() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


class JsonlWriter:
    """Append-only jsonl with flush per line (a crash never loses what was written)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.path, "a", encoding="utf-8")

    def write(self, **rec):
        rec.setdefault("wall", time.time())
        self.f.write(json.dumps(rec, ensure_ascii=False, default=_jsonable) + "\n")
        self.f.flush()

    def close(self):
        self.f.close()


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def station_consistency() -> list[str]:
    """Differences between the copies above and the live EVA station module (franka only). [] = consistent."""
    from robots.zoo.arx_x5 import station as st   # EVA platform module
    diffs = []
    for name in ("HOME_Q_DEG", "BASE_YAW_DEG", "BASE_XYZ_M", "JOINT_ZERO_OFFSET_RAD"):
        a, b = globals()[name], getattr(st, name)
        for k in ("left_arm", "right_arm"):
            if not np.allclose(np.asarray(a[k], float), np.asarray(b[k], float), atol=1e-12):
                diffs.append(f"{name}[{k}]: zs {a[k]} != EVA {b[k]}")
    for name in ("TABLE_Z_M", "TIP_OFFSET_M"):
        if abs(globals()[name] - getattr(st, name)) > 1e-12:
            diffs.append(f"{name}: zs {globals()[name]} != EVA {getattr(st, name)}")
    if not getattr(st, "JOINT_ZERO_CORRECTION", False):
        diffs.append("EVA JOINT_ZERO_CORRECTION is off (zs assumes the v3.1 corrected chain)")
    try:
        from examples.hardware.arx_x5.robot import ARX_X5_ARM_JOINT_LIMITS
        if not np.allclose(np.radians(LIMITS_DEG), np.asarray(ARX_X5_ARM_JOINT_LIMITS, float), atol=1e-9):
            diffs.append("joint limits differ from ARX_X5_ARM_JOINT_LIMITS")
    except Exception as e:  # noqa: BLE001
        diffs.append(f"cannot read ARX_X5_ARM_JOINT_LIMITS: {e}")
    return diffs


def other_robot_programs(self_pid: int | None = None) -> list[str]:
    """Running programs that command the arms (anything in the EVA envs except the hardware node / viewers / us)."""
    import subprocess
    try:
        out = subprocess.run(["pgrep", "-af", r"envs/eva-x5|envs/eva-teleop|/bin/eva "], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return []
    keep = []
    for line in out.splitlines():
        pid, _, cmd = line.partition(" ")
        if self_pid and pid == str(self_pid) or str(os.getpid()) == pid:
            continue
        if any(s in cmd for s in ("arx_x5/node.py", "cam_view.py", "cam_record.py", "pgrep", "/zs/", "http.server")):
            continue
        keep.append(line[:160])
    return keep
