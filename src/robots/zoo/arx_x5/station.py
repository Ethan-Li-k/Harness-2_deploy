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


def home_qpos(group_name: str) -> np.ndarray:
    """Six arm joints of HOME for one arm, in radians."""
    return np.deg2rad(np.asarray(HOME_Q_DEG[group_name], dtype=np.float64))


def rot_z(yaw_rad: float) -> np.ndarray:
    c, s = float(np.cos(yaw_rad)), float(np.sin(yaw_rad))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def base_from_workstation(group_name: str) -> np.ndarray:
    """Rotation taking workstation-frame vectors into this arm's base_link."""
    return rot_z(-np.deg2rad(BASE_YAW_DEG[group_name]))
