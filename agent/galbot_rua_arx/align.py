"""Align feat/unified-6bench-v1 RoboDojo kinematics, limits, cameras & gripper to real ARX-X5."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from zs import common as C
from zs.fk import ArmFK
from galbot_rua.runtime import robodojo as rd_api
from galbot_rua.runtime.hosts import robodojo_kinematics as kin
from galbot_rua.runtime.hosts import robodojo_sight as sight

ARMS = ("left", "right")
ARM_IDX = C.ARM_JOINTS
GRIP_IDX = C.GRIPS

# Station -> Sim rotation: p_station = A @ p_sim + b
A_MAT = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
CV_TO_GL = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float64)


@dataclass
class StationAlignment:
    repo_root: Path
    calib_path: Path
    table_z_station_m: float
    tcp_offset_m: float
    tip_offset_m: float
    plan_margin_deg: tuple[float, ...]
    allow_gripper_180_flip: bool
    move_vel_rad_s: float
    grip_deadband: float
    max_obs_age_s: float
    calib: dict[str, Any]
    shift_14: np.ndarray
    b_vec: np.ndarray
    T_sim_st: np.ndarray
    arm_limits_sim: dict[str, tuple[tuple[float, float], ...]]
    head_K: np.ndarray
    head_dist: np.ndarray
    head_T_sim_gl: np.ndarray
    wrist_calib: dict[str, dict[str, Any]]

    def raw_to_sim_q6(self, q14_raw: np.ndarray, arm: str) -> np.ndarray:
        i = ARMS.index(arm)
        return (np.asarray(q14_raw, dtype=np.float64) + self.shift_14)[ARM_IDX[i]]

    def sim_to_raw_q6(self, q6_sim: np.ndarray, arm: str) -> np.ndarray:
        i = ARMS.index(arm)
        return np.asarray(q6_sim, dtype=np.float64) - self.shift_14[ARM_IDX[i]]

    def to_sim_opening(self, g_hw: float) -> float:
        """Map hardware gripper reading (0..1) -> RoboDojo opening (0..1, 0..0.088 m) with empty deadband."""
        g = float(g_hw)
        if g <= self.grip_deadband:
            return 0.0
        return float(np.clip((g - self.grip_deadband) / max(1e-6, 1.0 - self.grip_deadband), 0.0, 1.0))

    def to_hw_grip(self, g_sim: float) -> float:
        """Map RoboDojo gripper command (0=close, 1=open) -> hardware command (0..1)."""
        g = float(np.clip(g_sim, 0.0, 1.0))
        if g <= 0.01:
            return 0.0
        if g >= 0.99:
            return 1.0
        return float(np.clip(self.grip_deadband + (1.0 - self.grip_deadband) * g, 0.0, 1.0))

    def undistort(self, cam_name: str, rgb: np.ndarray) -> np.ndarray:
        if cam_name == "cam_head":
            return cv2.undistort(rgb, self.head_K, self.head_dist)
        arm = "left" if cam_name == "cam_left_wrist" else "right"
        wc = self.wrist_calib[arm]
        return cv2.undistort(rgb, wc["K"], wc["dist"])

    def camera_meta_gl(self, cam_name: str, q14_raw: np.ndarray) -> dict[str, Any]:
        if cam_name == "cam_head":
            K, T = self.head_K, self.head_T_sim_gl
        else:
            arm = "left" if cam_name == "cam_left_wrist" else "right"
            wc = self.wrist_calib[arm]
            q6_sim = self.raw_to_sim_q6(q14_raw, arm)
            T_sim_link6 = kin.fk(arm, q6_sim)
            K, T = wc["K"], T_sim_link6 @ wc["T_link6_cam_gl"]
        return {
            "shape": [480, 640, 3],
            "intrinsic_matrix": K.tolist(),
            "extrinsic_matrix": T.tolist(),
        }

    def apply_to_galbot_rua(self) -> None:
        """Install aligned bases, per-arm limits, TCP/tip, and calibrated cameras into galbot_rua."""
        kin.TCP_OFFSET = float(self.tcp_offset_m)
        rd_api.TCP_OFFSET = float(self.tcp_offset_m)
        kin.TIP_OFFSET = float(self.tip_offset_m)

        base_z_sim = float(kin.TABLE_Z - self.table_z_station_m)
        kin.set_bases({
            "left": ((-0.3, -0.45, base_z_sim), math.pi / 2.0),
            "right": ((0.3, -0.45, base_z_sim), math.pi / 2.0),
        })
        kin.ARM_JOINT_LIMITS = dict(self.arm_limits_sim)
        kin.ALLOW_GRIPPER_180_FLIP = bool(self.allow_gripper_180_flip)

        sight.REAL_HEAD_CALIB = (self.head_K.copy(), self.head_T_sim_gl.copy())
        sight.REAL_WRIST_CALIB = {
            arm: (self.wrist_calib[arm]["K"].copy(), self.wrist_calib[arm]["T_link6_cam_gl"].copy())
            for arm in ARMS
        }

    def verify_against_station_fk(self, q14_raw: np.ndarray) -> dict[str, Any]:
        """Verify kin.fk vs zs.fk.ArmFK and test J6 ±114 deg IK symmetry."""
        st_fk = ArmFK()
        max_fk_err_mm = 0.0
        for a, arm in enumerate(ARMS):
            T_st = st_fk.link6(q14_raw, a)
            T_sim_expected = self.T_sim_st @ T_st
            T_sim_kin = kin.fk(arm, self.raw_to_sim_q6(q14_raw, arm))
            err_mm = float(np.linalg.norm(T_sim_kin[:3, 3] - T_sim_expected[:3, 3]) * 1000.0)
            rot_err_deg = float(kin.rotation_error(T_sim_kin[:3, :3], T_sim_expected[:3, :3]))
            max_fk_err_mm = max(max_fk_err_mm, err_mm)
            if err_mm > 0.5 or rot_err_deg > 0.1:
                raise RuntimeError(f"FK mismatch on {arm}: pos={err_mm:.3f}mm rot={rot_err_deg:.3f}deg")

        # Verify J6 limit + 180-deg jaw symmetry solve on right arm above table
        test_q = self.raw_to_sim_q6(q14_raw, "right")
        t_goal = np.eye(4)
        t_goal[:3, :3] = kin.orientation(90.0, -170.0, 0.0)
        t_goal[:3, 3] = [0.22, -0.08, kin.TABLE_Z + 0.14]
        res = kin.best_solution("right", t_goal, test_q)
        j6_deg = float(math.degrees(res.q[5]))
        lims_r = self.arm_limits_sim["right"]
        j6_ok = (lims_r[5][0] - 1e-6) <= res.q[5] <= (lims_r[5][1] + 1e-6)
        return {
            "max_fk_err_mm": round(max_fk_err_mm, 4),
            "table_z_station_m": self.table_z_station_m,
            "base_z_sim_m": round(kin.BASES["left"][0][2], 4),
            "j6_test_ok": bool(res.ok and not res.collides and j6_ok),
            "j6_test_solved_deg": round(j6_deg, 2),
            "right_limits_deg": [(round(math.degrees(lo), 1), round(math.degrees(hi), 1)) for lo, hi in lims_r],
            "left_limits_deg": [(round(math.degrees(lo), 1), round(math.degrees(hi), 1)) for lo, hi in self.arm_limits_sim["left"]],
        }


def load_alignment(
    config_path: Path | None = None,
    *,
    table_z_override: float | None = None,
    tcp_offset_override: float | None = None,
) -> tuple[StationAlignment, dict[str, Any]]:
    here = Path(__file__).resolve().parent
    repo_root = here.parents[1]
    cfg = yaml.safe_load((config_path or (here / "config.yaml")).read_text(encoding="utf-8"))
    st_cfg = cfg["station"]

    calib_path = (repo_root / st_cfg["calibration_json"]).resolve()
    calib = json.loads(calib_path.read_text(encoding="utf-8"))

    table_z = float(st_cfg["table_z_station_m"] if table_z_override is None else table_z_override)
    tcp_off = float(st_cfg["tcp_offset_m"] if tcp_offset_override is None else tcp_offset_override)
    tip_off = float(st_cfg["tip_offset_m"])
    margin_deg = tuple(float(x) for x in st_cfg["plan_margin_deg"])

    shift_14 = C.J1_OFFSET.copy()
    for i, arm_name in enumerate(C.ARM_NAMES):
        shift_14[ARM_IDX[i]] += np.asarray(C.JOINT_ZERO_OFFSET_RAD[arm_name], dtype=np.float64)

    # Build per-arm real limits in sim-joint coordinates (raw limits inset by plan_margin_deg + shift)
    raw_lim_deg = np.asarray(C.LIMITS_DEG, dtype=np.float64)
    m_deg = np.asarray(margin_deg, dtype=np.float64)
    arm_limits_sim: dict[str, tuple[tuple[float, float], ...]] = {}
    for i, arm in enumerate(ARMS):
        sh = shift_14[ARM_IDX[i]]
        lo_rad = np.radians(raw_lim_deg[:, 0] + m_deg) + sh
        hi_rad = np.radians(raw_lim_deg[:, 1] - m_deg) + sh
        arm_limits_sim[arm] = tuple((float(lo_rad[k]), float(hi_rad[k])) for k in range(6))

    b_vec = np.array([0.45, 0.0, table_z - kin.TABLE_Z], dtype=np.float64)
    T_sim_st = np.eye(4, dtype=np.float64)
    T_sim_st[:3, :3] = A_MAT.T
    T_sim_st[:3, 3] = -A_MAT.T @ b_vec

    head = calib["cam_high"]
    head_K = np.asarray(head["K"], dtype=np.float64)
    head_dist = np.asarray(head["dist"], dtype=np.float64)
    head_T_st_cv = np.asarray(head["v2_after_20261111"]["T_station_cam"], dtype=np.float64)
    head_T_sim_gl = T_sim_st @ head_T_st_cv @ CV_TO_GL

    wrist_calib: dict[str, dict[str, Any]] = {}
    for arm, cam_key in (("left", "cam_left_wrist"), ("right", "cam_right_wrist")):
        wc = calib["wrist_cameras"][cam_key]
        wrist_calib[arm] = {
            "K": np.asarray(wc["K"], dtype=np.float64),
            "dist": np.asarray(wc["dist"], dtype=np.float64),
            "T_link6_cam_gl": np.asarray(wc["T_link6_cam"], dtype=np.float64) @ CV_TO_GL,
        }

    align = StationAlignment(
        repo_root=repo_root,
        calib_path=calib_path,
        table_z_station_m=table_z,
        tcp_offset_m=tcp_off,
        tip_offset_m=tip_off,
        plan_margin_deg=margin_deg,
        allow_gripper_180_flip=bool(st_cfg.get("allow_gripper_180_flip", True)),
        move_vel_rad_s=float(st_cfg.get("move_vel_rad_s", 0.35)),
        grip_deadband=float(st_cfg.get("grip_deadband", 0.04)),
        max_obs_age_s=float(st_cfg.get("max_obs_age_s", 0.20)),
        calib=calib,
        shift_14=shift_14,
        b_vec=b_vec,
        T_sim_st=T_sim_st,
        arm_limits_sim=arm_limits_sim,
        head_K=head_K,
        head_dist=head_dist,
        head_T_sim_gl=head_T_sim_gl,
        wrist_calib=wrist_calib,
    )
    align.apply_to_galbot_rua()
    return align, cfg
