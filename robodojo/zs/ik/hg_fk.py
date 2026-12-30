"""T039: the FK / IK interface the InsertKey tools expect (robodojo/handover_guard.ArmFK, md5 b1c842ce084bc3b485d766ddc41fc890
on 2026-11-15) built on zs.fk.ArmFK (v3.1 zero offsets on the chain; equal to EVA's FK within 0.000 mm, T037), so zs never
imports handover_guard. Adds: wrist cameras from the calibration (camera / T_link6_cam / T_station_cam), _frames,
shift_link6, rotate_about_tip, rotate_about_point (copied)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from zs import common as C
from zs.fk import ArmFK, axis_rot

TOOL_M = C.TIP_OFFSET_M


class IkFK(ArmFK):
    def __init__(self, calib=None, urdf=None, limits_rad=None):
        super().__init__(urdf)
        if limits_rad is not None:
            self.limits = np.asarray(limits_rad, np.float64)
        self.calib = None
        if calib is not None:
            self.calib = json.loads(Path(calib).read_text())
            self.calib_path = str(calib)

    def camera(self, arm: int) -> dict:
        if self.calib is None:
            raise RuntimeError("IkFK built without a calibration file")
        c = self.calib["wrist_cameras"]["cam_left_wrist" if arm == 0 else "cam_right_wrist"]
        out = {k: np.asarray(v, np.float64) for k, v in c.items() if k in ("K", "dist", "T_link6_cam")}
        out.update({k: v for k, v in c.items() if k not in ("K", "dist", "T_link6_cam")})
        return out

    def T_link6_cam(self, arm: int) -> np.ndarray:
        return self.camera(arm)["T_link6_cam"]

    def T_station_cam(self, q14, arm: int) -> np.ndarray:
        return self.link6(q14, arm) @ self.T_link6_cam(arm)

    def _frames(self, q6, arm: int):
        return self.frames(q6, arm)

    def shift_link6(self, q14, arm: int, dp, margin_rad: float = np.radians(5.0), iters: int = 6, lam: float = 0.01):
        T_goal = self.link6(q14, arm).copy()
        T_goal[:3, 3] += np.asarray(dp, np.float64)
        return self.solve_link6(q14, arm, T_goal, margin_rad, iters, lam)

    def rotate_about_tip(self, q14, arm: int, angle_rad: float, axis_link6=(0.0, 1.0, 0.0), offset_m: float = TOOL_M,
                         margin_rad: float = np.radians(5.0)):
        T0 = self.link6(q14, arm)
        tip = T0[:3, 3] + T0[:3, 0] * offset_m
        T_goal = np.eye(4)
        T_goal[:3, :3] = T0[:3, :3] @ axis_rot(np.asarray(axis_link6, float), angle_rad)
        T_goal[:3, 3] = tip - T_goal[:3, 0] * offset_m
        return self.solve_link6(q14, arm, T_goal, margin_rad)

    def rotate_about_point(self, q14, arm: int, axis_world, angle_rad: float, point_world, margin_rad: float = np.radians(5.0)):
        T0 = self.link6(q14, arm)
        Rw = axis_rot(np.asarray(axis_world, float), angle_rad)
        P = np.asarray(point_world, np.float64)
        T_goal = np.eye(4)
        T_goal[:3, :3] = Rw @ T0[:3, :3]
        T_goal[:3, 3] = P + Rw @ (T0[:3, 3] - P)
        return self.solve_link6(q14, arm, T_goal, margin_rad)
