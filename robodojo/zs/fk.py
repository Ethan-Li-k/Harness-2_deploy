"""Station-frame FK / IK of both ARX X5 arms (copy of robodojo/handover_guard.py ArmFK, T037).

Difference from the original: the v3.1 joint zero offsets are applied inside the chain (FK(q + offset), exactly what
EVA's station.corrected_urdf writes into a URDF copy), so zs needs only the original X5A.urdf and the constants in
common.py and runs (and is tested) without the EVA package. On franka `check_against_eva` compares the fingertips with
EVA's FK at start-up (< 1 mm, as insertkey/world.py does).
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from . import common as C


def axis_rot(axis, ang: float) -> np.ndarray:
    a = np.asarray(axis, np.float64)
    a = a / np.linalg.norm(a)
    K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + np.sin(ang) * K + (1.0 - np.cos(ang)) * (K @ K)


def rpy(r: float, p: float, y: float) -> np.ndarray:
    return axis_rot([0, 0, 1], y) @ axis_rot([0, 1, 0], p) @ axis_rot([1, 0, 0], r)


def rotvec(R: np.ndarray) -> np.ndarray:
    c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    ang = float(np.arccos(c))
    if ang < 1e-9:
        return np.zeros(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if np.pi - ang < 1e-6:
        M = (R + np.eye(3)) / 2.0
        ax = M[:, int(np.argmax(np.diag(M)))]
        return ax / np.linalg.norm(ax) * ang
    return w / (2.0 * np.sin(ang)) * ang


def default_urdf() -> Path:
    return C.ARX_ROOT / "src" / "robots" / "zoo" / "arx_x5" / "assets" / "X5A" / "urdf" / "X5A.urdf"


class ArmFK:
    """link6 FK of both arms in the station frame (x forward, y left, z up; origin between the bases)."""

    def __init__(self, urdf=None, zero_offsets=None):
        urdf = Path(urdf or default_urdf())
        self.urdf = urdf
        self.chain = self._chain(urdf)
        self.off = {a: np.asarray((zero_offsets or C.JOINT_ZERO_OFFSET_RAD)[n], np.float64) for a, n in enumerate(C.ARM_NAMES)}
        self.base = {}
        for a, n in enumerate(C.ARM_NAMES):
            T = np.eye(4)
            T[:3, :3] = axis_rot([0, 0, 1], np.radians(C.BASE_YAW_DEG[n]))
            T[:3, 3] = C.BASE_XYZ_M[n]
            self.base[a] = T
        self.limits = np.radians(C.LIMITS_DEG)

    @staticmethod
    def _chain(path) -> list:
        J = {j.get("name"): j for j in ET.parse(str(path)).getroot().findall("joint")}
        out = []
        for k in range(1, 7):
            j = J[f"joint{k}"]
            o = j.find("origin")
            A = np.eye(4)
            A[:3, :3] = rpy(*[float(v) for v in o.get("rpy", "0 0 0").split()])
            A[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
            out.append((A, np.array([float(v) for v in j.find("axis").get("xyz").split()])))
        return out

    def frames(self, q6, arm: int):
        """link6 pose, and per joint its station axis and origin (joint1..joint6)."""
        q6 = np.asarray(q6, np.float64) + self.off[arm]
        T = self.base[arm].copy()
        axes, origins = [], []
        for k, (A, ax) in enumerate(self.chain):
            T = T @ A
            axes.append(T[:3, :3] @ ax)
            origins.append(T[:3, 3].copy())
            B = np.eye(4)
            B[:3, :3] = axis_rot(ax, q6[k])
            T = T @ B
        return T, axes, origins

    def link6(self, q14, arm: int) -> np.ndarray:
        return self.frames(np.asarray(q14, np.float64)[C.ARM_JOINTS[arm]], arm)[0]

    def tip(self, q14, arm: int, offset_m: float = C.TIP_OFFSET_M) -> np.ndarray:
        T = self.link6(q14, arm)
        return T[:3, 3] + T[:3, 0] * offset_m

    def key_points(self, q14, arm: int, finger_half_m: float = 0.07) -> dict:
        """The EVA StationClearance key points (robodojo/configs/x5_vr.py): link2..link6 origins, the fingertip
        (link6 + 0.13 m x) and two finger edges (fingertip +- finger_half_m along link6 y)."""
        T, _, origins = self.frames(np.asarray(q14, np.float64)[C.ARM_JOINTS[arm]], arm)
        tip = T[:3, 3] + T[:3, 0] * C.TIP_OFFSET_M
        links = np.array(origins[1:6])          # joint2..joint6 origins = link2..link6 frames
        grip = np.array([tip, tip + T[:3, 1] * finger_half_m, tip - T[:3, 1] * finger_half_m])
        return {"links": links, "grip": grip, "tip": tip, "link6": T}

    def solve_link6(self, q14, arm: int, T_goal, margin_rad: float = np.radians(5.0), iters: int = 8,
                    lam: float = 0.01) -> tuple[np.ndarray, float, float]:
        q14 = np.asarray(q14, np.float64).copy()
        idx = C.ARM_JOINTS[arm]
        q = q14[idx].copy()
        lo = np.minimum(self.limits[:, 0] + margin_rad, q)
        hi = np.maximum(self.limits[:, 1] - margin_rad, q)
        p_goal, R_goal = np.asarray(T_goal)[:3, 3], np.asarray(T_goal)[:3, :3]
        for _ in range(iters):
            T, axes, origins = self.frames(q, arm)
            e = np.r_[p_goal - T[:3, 3], rotvec(R_goal @ T[:3, :3].T)]
            if np.linalg.norm(e[:3]) < 1e-4 and np.linalg.norm(e[3:]) < 1e-4:
                break
            J = np.zeros((6, 6))
            for k in range(6):
                J[:3, k] = np.cross(axes[k], T[:3, 3] - origins[k])
                J[3:, k] = axes[k]
            q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(6), e), lo, hi)
        T = self.frames(q, arm)[0]
        q14[idx] = q
        return q14, float(np.linalg.norm(p_goal - T[:3, 3])), float(np.linalg.norm(rotvec(R_goal @ T[:3, :3].T)))

    def check_against_eva(self, eva_tips_fn, samples) -> float:
        """Largest fingertip distance (m) between this FK and EVA's over ``samples`` (list of q14)."""
        err = 0.0
        for q in samples:
            ev = np.asarray(eva_tips_fn(q))
            for a in (0, 1):
                err = max(err, float(np.linalg.norm(self.tip(q, a) - ev[a])))
        return err
