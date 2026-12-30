"""Robodojo workstation constants for the dual ARX X5 (2023) setup.

Source of truth: ``Robodojo/physrsi_real/config.json`` and ``Robodojo/CLAUDE.md``
(user measurements 2026-10-29 .. 2026-10-31). Change both places together;
``tests/teleop_client/test_robodojo_station.py`` cross-checks the JSON when the
Robodojo checkout is present.

Frames
------
* Workstation frame: x forward (toward the toaster), y left, z up; origin midway
  between the two bases, each base 0.3 m from it.
* Each arm's ``base_link``: rotated about z by ``BASE_YAW_DEG`` relative to the
  workstation. J1 = +90 deg (left) / -90 deg (right) points the arm forward.
* Joint values are raw SDK/URDF joint angles (encoder zero unchanged); "HOME" is
  the user-specified software zero ``HOME_Q_DEG``, not all-zero joints.
"""

from __future__ import annotations

import numpy as np

GROUP_NAMES: tuple[str, str] = ("left_arm", "right_arm")

# X5 2023 single-rail gripper. SDK type 2 (X5 2025) loads the wrong URDF and the
# gripper range -3.4..0.1, so the hardware adapter refuses any other type.
ARM_TYPE = 0
CAN_PORTS: dict[str, str] = {"left_arm": "can1", "right_arm": "can3"}
CAN_DEVICES: dict[str, str] = {"left_arm": "/dev/arxcan1", "right_arm": "/dev/arxcan3"}

HOME_Q_DEG: dict[str, tuple[float, ...]] = {
    "left_arm": (90.0, 0.2, 0.5, -3.2, 0.9, -1.1),
    "right_arm": (-90.0, 0.3, 0.3, -5.4, -1.5, -4.1),
}
# Live joints must be this close to HOME before the hardware node takes control
# (same 3 deg threshold physrsi_real uses before unloading at HOME).
HOME_TOLERANCE_DEG = 3.0

BASE_YAW_DEG: dict[str, float] = {"left_arm": -90.0, "right_arm": 90.0}
BASE_XYZ_M: dict[str, tuple[float, float, float]] = {
    "left_arm": (0.0, 0.3, 0.0),
    "right_arm": (0.0, -0.3, 0.0),
}

# SDK gripper position: 0 = closed, larger = more open (physical range 0..5).
# physrsi_real commands 4.0 as "open"; EVA scalar 1.0 maps to this value.
GRIPPER_OPEN_POS = 4.0
GRIPPER_CLOSE_POS = 0.0

TABLE_Z_M = -0.010  # table top in base_link (10 mm below the base)
TIP_OFFSET_M = 0.13  # fingertip to link6 origin along the gripper axis

# (kind, serial, rotate_180). Wrist cameras since 2026-11-05: left RealSense D435,
# right D435i, both mounted upright (the D405s they replaced: 218622274805, 230322277171).
CAMERAS: dict[str, tuple[str, str, bool]] = {
    "cam_high": ("orbbec", "CP28563000VV", False),
    "cam_left_wrist": ("realsense", "261922074923", False),
    "cam_right_wrist": ("realsense", "243522074886", False),
}
# (model, USB vendor id, USB product id). A RealSense USB serial string is not its
# device serial, so the preflight tells the two wrist cameras apart by product id.
CAMERA_MODELS: dict[str, tuple[str, str, str]] = {
    "cam_high": ("Orbbec Gemini 335L", "2bc5", "0804"),
    "cam_left_wrist": ("RealSense D435", "8086", "0b07"),
    "cam_right_wrist": ("RealSense D435i", "8086", "0b3a"),
}


# Calibrated joint zero offsets (2026-11-11, kinematic calibration v3.1: one static chessboard seen by both wrist
# cameras, InsertKey ep119 left / ep120 right, square 15.00 mm; base distance 598.1 mm vs 600 measured).
# q_true = q_encoder + offset. Encoder readings, joint commands, HOME and limits stay raw: only the FK/IK model
# (teleop IK, recorded eef, clearance) uses the corrected chain. J1 offset = base yaw so that each base +x points
# at the other base (station convention); J6 offset is not observable (absorbed into the wrist camera mount) -> 0.
JOINT_ZERO_CORRECTION = True
JOINT_ZERO_OFFSET_RAD: dict[str, tuple[float, ...]] = {
    "left_arm": (-0.00397961897894295, 0.02178748628752667, 0.002534607569324376,
                 0.0040836749378445735, 0.004841127636848226, 0.0),
    "right_arm": (-0.010382217440471502, 0.011961631590457466, -0.010708107362847984,
                  0.07360646056725731, 0.006642165001420748, 0.0),
}
JOINT_ZERO_CALIB_VERSION = "kin_v3.1 (2026-11-11)"


def _rpy_from_matrix(R: np.ndarray) -> tuple[float, float, float]:
    """URDF rpy (R = Rz(y) Ry(p) Rx(r))."""
    p = float(np.arcsin(np.clip(-R[2, 0], -1.0, 1.0)))
    if abs(np.cos(p)) > 1e-9:
        r = float(np.arctan2(R[2, 1], R[2, 2])); y = float(np.arctan2(R[1, 0], R[0, 0]))
    else:
        r = float(np.arctan2(-R[1, 2], R[1, 1])); y = 0.0
    return r, p, y


def _rot_axis(axis: np.ndarray, ang: float) -> np.ndarray:
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def corrected_urdf(group_name: str, urdf_path) -> str:
    """Path of a copy of ``urdf_path`` whose joint1..6 origins carry this arm's zero offsets
    (origin R' = R @ Rot(axis, offset), i.e. FK(q) of the copy = FK(q + offset) of the original).
    Written once per content hash next to the original (same package:// mesh resolution); the original stays untouched."""
    import hashlib
    import xml.etree.ElementTree as ET
    from pathlib import Path

    off = JOINT_ZERO_OFFSET_RAD[group_name]
    src = Path(urdf_path)
    tree = ET.parse(src); root = tree.getroot()
    for k in range(6):
        j = root.find(f"joint[@name='joint{k + 1}']")
        o = j.find("origin"); ax = np.array([float(v) for v in j.find("axis").get("xyz").split()])
        r, p, y = (float(v) for v in o.get("rpy", "0 0 0").split())
        R0 = rot_z(y) @ _rot_axis([0, 1, 0], p) @ _rot_axis([1, 0, 0], r)
        o.set("rpy", " ".join(f"{v:.12g}" for v in _rpy_from_matrix(R0 @ _rot_axis(ax, off[k]))))
    text = ET.tostring(root, encoding="unicode")
    h = hashlib.sha1(text.encode()).hexdigest()[:10]
    out = src.parent / f"{src.stem}_zc_{group_name}_{h}.urdf"
    if not out.exists():
        tmp = out.with_suffix(".tmp"); tmp.write_text(text); tmp.replace(out)
    return str(out)


def home_qpos(group_name: str) -> np.ndarray:
    """Six arm joints of HOME for one arm, in radians."""
    return np.deg2rad(np.asarray(HOME_Q_DEG[group_name], dtype=np.float64))


def rot_z(yaw_rad: float) -> np.ndarray:
    c, s = float(np.cos(yaw_rad)), float(np.sin(yaw_rad))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def base_from_workstation(group_name: str) -> np.ndarray:
    """Rotation taking workstation-frame vectors into this arm's base_link."""
    return rot_z(-np.deg2rad(BASE_YAW_DEG[group_name]))
