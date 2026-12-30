"""S3 handover keep-out for student_rollout.py (bus task T001, 2026-11-11, win/claude/bcde66e2).

Problem (real rollouts 11-10 / 11-11, sh2 physrsi_real/eval/handover_1111/out3.txt, out4.txt): the two grippers close
along parallel axes. When the receiver's fingertip (link6 + 0.13 m along link6 +x) comes within |z| <= 1.5 cm of the
giver's jaw plane (z of the giver link6 frame; y is the jaw axis, x the approach axis), the receiver closes on the
giver's fingers too: it settles at 0.52-0.67 instead of 0.39-0.42 on the charger, the release interlock took that for
a hold (hold band 0.3-0.6), the giver opened and the charger fell. Normal grasps sit at |z| 1.6-3.5 cm, empty ones
>= 3.1 cm. The student commands go deeper than that (|z| 0-1.4 cm in normal handovers too); the arms lag and stop
higher. Finger-mesh distances cannot separate the cases (FK error between the arms ~1 cm), so the user's
"keep the grippers >= 5 mm apart" is applied as the empirical boundary 1.5 cm + 5 mm: |z| >= 2.0 cm.

What this module does (user decision 11-11 ~18:00: keep --anchor command and GripLock):
1. ``HandoverGuard.filter_row``: in the handover (S1 reached, S3 not; giver commanded closed; receiver open or still
   closing; receiver tip in the box x 0.08-0.19 m, |y| <= 0.04 m of the giver link6 frame, jaw axes |dot| >= 0.7),
   a row whose receiver tip has |z| < z_min is moved along the giver's z axis to |z| = z_min on the side the
   receiver is on, link6 orientation kept (damped least squares within the joint limits). x / y follow the student.
2. ``HandoverGuard.gate``: the receiver may not close while its measured tip is at |z| < close_min (1.7 cm); and a
   receiver that closed on the giver's fingers (locked closed >= settle steps, measured opening in 0.5-0.8 at the
   last block starts and now, grippers near, giver holding) is opened again to re-grasp (at most max_regrasp times).
   Both go to GripLock.step as ``defer_close`` / ``force_open``.
3. (student_rollout.py) the release interlock's hold band defaults to 0.3-0.5, so a mis-grasp (>= 0.52) never lets
   the giver open.

``ArmFK`` is plain numpy FK of the zero-corrected X5A URDFs (EVA station.corrected_urdf) in the station frame; it is
checked against EVA's FK (Kin.tips) at start-up. ``RowFilters`` is the hook student_rollout.py calls after GripLock
in run_sync / run_rtc; T016 (S1 midline) adds its own filter there. Pure numpy: testable offline (sh2).

T002 (grasp the charger upright, same file): ``KPClient`` (KPNet server keypoints -> charger PnP -> prong axis in the
left link6 frame), ``TiltMonitor`` (background thread, ~5 Hz while the grippers are close, axis kept in the giver
frame) and ``UprightGrasp`` (turns the GIVER about the receiver's jaw axis through the receiver's grasp centre until the
charger is upright in the receiver's frame; defers the receiver's close while it is tilted > 6 deg; fail-open).
Offline checks: sh2 /mnt/home/lizekai/physrsi_real/eval/t001_guard/ and eval/t002_tilt/.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

GRIPS = (6, 13)
ARM_JOINTS = (np.arange(0, 6), np.arange(7, 13))
ARM_NAMES = ("left_arm", "right_arm")
TOOL_M = 0.13                    # fingertip along link6 +x (station.TIP_OFFSET_M, StationClearance)
# official joint limits (deg), ~/Robodojo/CLAUDE.md; ARX_X5_ARM_JOINT_LIMITS on franka
LIMITS_DEG = np.array([[-150, 180], [0, 210], [0, 180], [-90, 90], [-90, 90], [-120, 120]], np.float64)


# ----------------------------------------------------------------------------- FK

def _axis_rot(axis: np.ndarray, ang: float) -> np.ndarray:
    a = np.asarray(axis, np.float64)
    a = a / np.linalg.norm(a)
    K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + np.sin(ang) * K + (1.0 - np.cos(ang)) * (K @ K)


def _rpy(r: float, p: float, y: float) -> np.ndarray:
    return _axis_rot([0, 0, 1], y) @ _axis_rot([0, 1, 0], p) @ _axis_rot([1, 0, 0], r)


def _rotvec(R: np.ndarray) -> np.ndarray:
    """Axis-angle vector of a rotation matrix."""
    c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    ang = float(np.arccos(c))
    if ang < 1e-9:
        return np.zeros(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if np.pi - ang < 1e-6:   # 180 deg: axis from the symmetric part
        M = (R + np.eye(3)) / 2.0
        ax = M[:, int(np.argmax(np.diag(M)))]
        return ax / np.linalg.norm(ax) * ang
    return w / (2.0 * np.sin(ang)) * ang


class ArmFK:
    """link6 FK of both arms in the station frame (x forward, y left, z up; origin between the bases)."""

    def __init__(self, urdfs: dict, base_xyz: dict, base_yaw_deg: dict, limits_rad: np.ndarray | None = None,
                 calib=None):
        """calib: optional calibration_v3.1.json (wrist camera K / dist / T_link6_cam, see ``camera``)."""
        self.calib = None
        if calib is not None:
            import json
            self.calib = json.loads(Path(calib).read_text())
            self.calib_path = str(calib)
        self.chain = {a: self._chain(urdfs[a]) for a in (0, 1)}
        self.base = {}
        for a in (0, 1):
            T = np.eye(4)
            T[:3, :3] = _axis_rot([0, 0, 1], np.radians(base_yaw_deg[a]))
            T[:3, 3] = base_xyz[a]
            self.base[a] = T
        self.limits = np.radians(LIMITS_DEG) if limits_rad is None else np.asarray(limits_rad, np.float64)
        self.urdfs = dict(urdfs)

    @staticmethod
    def _chain(path) -> list:
        J = {j.get("name"): j for j in ET.parse(str(path)).getroot().findall("joint")}
        out = []
        for k in range(1, 7):
            j = J[f"joint{k}"]
            o = j.find("origin")
            A = np.eye(4)
            A[:3, :3] = _rpy(*[float(v) for v in o.get("rpy", "0 0 0").split()])
            A[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
            out.append((A, np.array([float(v) for v in j.find("axis").get("xyz").split()])))
        return out

    @classmethod
    def from_station(cls, root: Path, limits_rad=None, calib=None) -> "ArmFK":
        """The URDFs EVA uses on franka (zero-corrected copies) and the station base poses (nominal, as EVA's
        clearance and the recorded eef; the calibrated base poses are in calib['bases'])."""
        from robots.zoo.arx_x5 import station
        src = Path(root) / "src" / "robots" / "zoo" / "arx_x5" / "assets" / "X5A" / "urdf" / "X5A.urdf"
        urdfs, xyz, yaw = {}, {}, {}
        for a, name in enumerate(ARM_NAMES):
            urdfs[a] = station.corrected_urdf(name, src) if getattr(station, "JOINT_ZERO_CORRECTION", False) else src
            xyz[a], yaw[a] = station.BASE_XYZ_M[name], station.BASE_YAW_DEG[name]
        return cls(urdfs, xyz, yaw, limits_rad, calib)

    def camera(self, arm: int) -> dict:
        """Wrist camera of ``arm`` from the calibration: K (3x3), dist (5), T_link6_cam (4x4, OpenCV camera frame),
        image size; for the 640x480 published images. Needs ``calib``."""
        if self.calib is None:
            raise RuntimeError("ArmFK built without a calibration file (--calib)")
        c = self.calib["wrist_cameras"]["cam_left_wrist" if arm == 0 else "cam_right_wrist"]
        out = {k: np.asarray(v, np.float64) for k, v in c.items() if k in ("K", "dist", "T_link6_cam")}
        out.update({k: v for k, v in c.items() if k not in ("K", "dist", "T_link6_cam")})
        return out

    def T_link6_cam(self, arm: int) -> np.ndarray:
        return self.camera(arm)["T_link6_cam"]

    def T_station_cam(self, q14: np.ndarray, arm: int) -> np.ndarray:
        """Wrist camera pose in the station frame at q14 (FK of this class x the calibrated mount)."""
        return self.link6(q14, arm) @ self.T_link6_cam(arm)

    def _frames(self, q6: np.ndarray, arm: int):
        """link6 pose and, per joint, its world axis and origin (for the Jacobian)."""
        T = self.base[arm].copy()
        axes, origins = [], []
        for k, (A, ax) in enumerate(self.chain[arm]):
            T = T @ A
            axes.append(T[:3, :3] @ ax)
            origins.append(T[:3, 3].copy())
            B = np.eye(4)
            B[:3, :3] = _axis_rot(ax, q6[k])
            T = T @ B
        return T, axes, origins

    def link6(self, q14: np.ndarray, arm: int) -> np.ndarray:
        return self._frames(np.asarray(q14, np.float64)[ARM_JOINTS[arm]], arm)[0]

    def tip(self, q14: np.ndarray, arm: int, offset_m: float = TOOL_M) -> np.ndarray:
        """Point ``offset_m`` along link6 +x (0.13 m: grasp centre = StationClearance fingertip; 0.158 m: the real
        finger ends, T016)."""
        T = self.link6(q14, arm)
        return T[:3, 3] + T[:3, 0] * offset_m

    def shift_link6(self, q14: np.ndarray, arm: int, dp: np.ndarray, margin_rad: float = np.radians(5.0),
                    iters: int = 6, lam: float = 0.01) -> tuple[np.ndarray, float, float]:
        """q14 with ``arm``'s joints moved so its link6 translates by dp (station frame) at the same orientation.
        Damped least squares, joints kept ``margin_rad`` inside the limits (a joint already in the band may stay).
        Returns (q14, position error m, rotation error rad) of the result; the other arm and grippers untouched."""
        T0 = self.link6(q14, arm)
        T_goal = T0.copy()
        T_goal[:3, 3] += np.asarray(dp, np.float64)
        return self.solve_link6(q14, arm, T_goal, margin_rad, iters, lam)

    def rotate_about_tip(self, q14: np.ndarray, arm: int, angle_rad: float, axis_link6=(0.0, 1.0, 0.0),
                         offset_m: float = TOOL_M, margin_rad: float = np.radians(5.0)) -> tuple[np.ndarray, float, float]:
        """q14 with ``arm``'s link6 turned by ``angle_rad`` about its own ``axis_link6`` (default y = the jaw axis)
        through the point ``offset_m`` along link6 +x (the grasp centre), which stays where it is."""
        T0 = self.link6(q14, arm)
        tip = T0[:3, 3] + T0[:3, 0] * offset_m
        T_goal = np.eye(4)
        T_goal[:3, :3] = T0[:3, :3] @ _axis_rot(axis_link6, angle_rad)
        T_goal[:3, 3] = tip - T_goal[:3, 0] * offset_m
        return self.solve_link6(q14, arm, T_goal, margin_rad)

    def rotate_about_point(self, q14: np.ndarray, arm: int, axis_world: np.ndarray, angle_rad: float,
                           point_world: np.ndarray, margin_rad: float = np.radians(5.0)) -> tuple[np.ndarray, float, float]:
        """q14 with ``arm``'s whole link6 pose (and what it holds) turned by angle_rad about the station-frame line
        through point_world along axis_world."""
        T0 = self.link6(q14, arm)
        Rw = _axis_rot(axis_world, angle_rad)
        P = np.asarray(point_world, np.float64)
        T_goal = np.eye(4)
        T_goal[:3, :3] = Rw @ T0[:3, :3]
        T_goal[:3, 3] = P + Rw @ (T0[:3, 3] - P)
        return self.solve_link6(q14, arm, T_goal, margin_rad)

    def solve_link6(self, q14: np.ndarray, arm: int, T_goal: np.ndarray, margin_rad: float = np.radians(5.0),
                    iters: int = 8, lam: float = 0.01) -> tuple[np.ndarray, float, float]:
        """q14 with ``arm``'s joints moved toward the link6 pose T_goal (station frame), damped least squares from the
        current joints, joints kept ``margin_rad`` inside the limits. Returns (q14, position error m, rotation error rad)."""
        q14 = np.asarray(q14, np.float64).copy()
        idx = ARM_JOINTS[arm]
        q = q14[idx].copy()
        lo = np.minimum(self.limits[:, 0] + margin_rad, q)
        hi = np.maximum(self.limits[:, 1] - margin_rad, q)
        p_goal, R_goal = np.asarray(T_goal, np.float64)[:3, 3], np.asarray(T_goal, np.float64)[:3, :3]
        ep = er = 0.0
        for _ in range(iters):
            T, axes, origins = self._frames(q, arm)
            e = np.r_[p_goal - T[:3, 3], _rotvec(R_goal @ T[:3, :3].T)]
            ep, er = float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:]))
            if ep < 1e-4 and er < 1e-4:
                break
            J = np.zeros((6, 6))
            for k in range(6):
                J[:3, k] = np.cross(axes[k], T[:3, 3] - origins[k])
                J[3:, k] = axes[k]
            dq = J.T @ np.linalg.solve(J @ J.T + (lam ** 2) * np.eye(6), e)
            q = np.clip(q + dq, lo, hi)
        T = self._frames(q, arm)[0]
        ep = float(np.linalg.norm(p_goal - T[:3, 3]))
        er = float(np.linalg.norm(_rotvec(R_goal @ T[:3, :3].T)))
        q14[idx] = q
        return q14, ep, er


# ----------------------------------------------------------------------------- the T001 guard

class HandoverGuard:
    """See the module docstring. Units m; grippers 0 closed .. 1 open (command and measured opening)."""

    def __init__(self, fk: ArmFK, z_min: float = 0.020, close_min: float = 0.017,
                 box_x: tuple = (0.08, 0.19), box_y: float = 0.04, jaw_dot: float = 0.7,
                 mis_band: tuple = (0.5, 0.8), closing_open: float = 0.7, max_regrasp: int = 3,
                 max_ik_err_m: float = 0.003, margin_rad: float = np.radians(5.0)):
        self.fk = fk
        self.z_min, self.close_min = z_min, close_min
        self.box_x, self.box_y, self.jaw_dot = box_x, box_y, jaw_dot
        self.mis_band, self.closing_open = mis_band, closing_open
        self.max_regrasp, self.regrasps = max_regrasp, 0
        self.max_ik_err_m, self.margin_rad = max_ik_err_m, margin_rad
        self.side = {0: 0.0, 1: 0.0}   # sign of the receiver's z (giver frame), last seen clearly
        self.log: list[dict] = []      # one entry per changed row / gate decision (saved by the caller)

    # -- geometry
    def rel(self, q14: np.ndarray, r: int) -> tuple[np.ndarray, float, np.ndarray]:
        """Receiver r's fingertip in the giver (1 - r) link6 frame, receiver jaw axis . giver jaw axis, giver T."""
        Tr, Tg = self.fk.link6(q14, r), self.fk.link6(q14, 1 - r)
        tip = Tr[:3, 3] + Tr[:3, 0] * TOOL_M
        return Tg[:3, :3].T @ (tip - Tg[:3, 3]), float(Tr[:3, 1] @ Tg[:3, 1]), Tg

    def in_box(self, p: np.ndarray, dot: float) -> bool:
        return bool(self.box_x[0] <= p[0] <= self.box_x[1] and abs(p[1]) <= self.box_y and abs(dot) >= self.jaw_dot)

    @staticmethod
    def receiver(ms) -> int | None:
        """The receiving arm while the handover is on: S1 reached (giver known), S3 not yet."""
        if ms is None or ms.giver is None or "S1" not in ms.reached or "S3" in ms.reached:
            return None
        return 1 - ms.giver

    # -- 1. row keep-out
    def filter_row(self, row: np.ndarray, q_meas: np.ndarray, ctx: dict) -> tuple[np.ndarray, list[str]]:
        r = self.receiver(ctx.get("ms"))
        if r is None:
            return row, []
        g = 1 - r
        if row[GRIPS[g]] >= 0.5:                       # the giver is not commanded closed: no handover now
            return row, []
        if row[GRIPS[r]] < 0.5 and q_meas[GRIPS[r]] <= self.closing_open:
            return row, []                             # the receiver has closed (or holds): never drag it
        p, dot, Tg = self.rel(row, r)
        pm, dotm, _ = self.rel(q_meas, r)
        if self.in_box(pm, dotm) and abs(pm[2]) >= 0.01:
            self.side[r] = float(np.sign(pm[2]))
        if not self.in_box(p, dot) or abs(p[2]) >= self.z_min:
            return row, []
        s = self.side[r] or float(np.sign(pm[2]) or np.sign(p[2]) or 1.0)
        dz = s * self.z_min - p[2]
        new, ep, er = self.fk.shift_link6(row, r, Tg[:3, 2] * dz, self.margin_rad)
        ok = ep <= self.max_ik_err_m and er <= np.radians(1.0)
        how = "shift"
        if not ok:   # no clean shift (joint bound / singular): pull the receiver back toward its measured joints
            new, t = self._pull_back(row, q_meas, r)
            how = f"pull-back t={t:.1f}"
        p2, _, _ = self.rel(new, r)
        self.log.append(dict(kind="keepout", arm=r, how=how, z_cmd=float(p[2]), z_new=float(p2[2]),
                             z_meas=float(pm[2]), x=float(p[0]), y=float(p[1]), ik_err_m=ep, ik_err_rad=er))
        note = f"{ARM_NAMES[r]} handover keep-out z {abs(p[2]) * 100:.1f}->{abs(p2[2]) * 100:.1f} cm"
        if not ok:
            note += f" ({how}, IK {ep * 1000:.0f} mm / {np.degrees(er):.0f} deg)"
        return new, [note]

    def _pull_back(self, row: np.ndarray, q_meas: np.ndarray, r: int) -> tuple[np.ndarray, float]:
        """The receiver's joints moved from the row toward the measured joints until its tip is out of the keep-out
        (t = 1: the row, 0: the measured joints, which the close gate then keeps from closing)."""
        idx = ARM_JOINTS[r]
        for t in np.linspace(1.0, 0.0, 11):
            cand = np.asarray(row, np.float64).copy()
            cand[idx] = q_meas[idx] + t * (row[idx] - q_meas[idx])
            p, dot, _ = self.rel(cand, r)
            if not self.in_box(p, dot) or abs(p[2]) >= self.z_min:
                return cand, float(t)
        return cand, 0.0

    # -- 2. close gate + re-grasp (inputs of GripLock.step)
    def gate(self, q_meas: np.ndarray, ctx: dict) -> tuple[set, set, list[str]]:
        """(defer_close, force_open, notes) for GripLock.step, from the measured pose."""
        r = self.receiver(ctx.get("ms"))
        if r is None:
            return set(), set(), []
        g = 1 - r
        gr, gg = GRIPS[r], GRIPS[g]
        lock = ctx.get("grip_lock")
        pm, dotm, _ = self.rel(q_meas, r)
        defer, force, notes = set(), set(), []
        giver_closed = lock.state.get(gg) == 0.0 if lock is not None and lock.state else q_meas[gg] < 0.5
        if giver_closed and self.in_box(pm, dotm) and abs(pm[2]) < self.close_min:
            defer.add(gr)
            notes.append(f"{ARM_NAMES[r]} close deferred (measured z {abs(pm[2]) * 100:.1f} cm)")
        if lock is not None and lock.state.get(gr) == 0.0 and lock.age.get(gr, 0) >= lock.settle:
            seen = (lock.seen if len(lock.seen) >= lock.stable else [q_meas] * lock.stable)[-lock.stable:]
            lo, hi = self.mis_band
            mis = all(lo < m[gr] < hi for m in seen + [q_meas])
            tips_d = float(np.linalg.norm(self.fk.tip(q_meas, 0) - self.fk.tip(q_meas, 1)))
            if mis and tips_d < lock.zone_m and lock.holds(gg, q_meas):
                if self.regrasps < self.max_regrasp:
                    self.regrasps += 1
                    force.add(gr)
                    notes.append(f"{ARM_NAMES[r]} re-grasp {self.regrasps}/{self.max_regrasp}"
                                 f" (opening {q_meas[gr]:.2f}: closed on the giver's fingers)")
                    self.log.append(dict(kind="regrasp", arm=r, opening=float(q_meas[gr]), z_meas=float(pm[2])))
                else:
                    notes.append(f"{ARM_NAMES[r]} re-grasp limit reached (opening {q_meas[gr]:.2f})")
        return defer, force, notes


# ----------------------------------------------------------------------------- T002: grasp the charger upright

# KPNet charger keypoints used for PnP (measure_real.CHG_KP[:6]: the two prong tips + the four prong-face corners; the
# two back points were never labelled). Charger frame: origin = prong-face centre, +y from the prongs to the back face,
# x along the prong spacing; the prongs point along -y.
CHG_KP6 = np.array([[-0.0064, -0.015, 0], [0.0064, -0.015, 0], [-0.018, 0, -0.012], [0.018, 0, -0.012],
                    [0.018, 0, 0.012], [-0.018, 0, 0.012]], np.float64)


def about_y_deg(v: np.ndarray) -> float:
    """Signed angle (deg) about link6 +y that turns link6 +x onto the line of v (folded to -90..90: the nearer end)."""
    a = float(np.degrees(np.arctan2(-v[2], v[0])))
    return a - 180.0 if a > 90.0 else a + 180.0 if a < -90.0 else a


class KPClient:
    """The KPNet server (lzk5090 kp_server.py, through franka's ssh -L 26530). Only its keypoints are used here: POST
    /measure returns uv / vis of every frame whatever its strip / hold state, and kp_insert.py resets that state when it
    starts. The charger PnP and the prong axis in the left link6 frame are computed here (camera mount: calibration)."""

    def __init__(self, url: str, fk: ArmFK, timeout: float = 1.0):
        self.url, self.timeout = url.rstrip("/"), timeout
        cam = fk.camera(0)
        self.K, self.D, self.X = cam["K"], cam["dist"], cam["T_link6_cam"]

    def ready(self) -> bool:
        import urllib.request
        try:
            with urllib.request.urlopen(self.url + "/", timeout=self.timeout) as r:
                return bool(json.loads(r.read()).get("ready"))
        except Exception:  # noqa: BLE001
            return False

    def prong_in_left_link6(self, rgb: np.ndarray, q6: np.ndarray) -> tuple[np.ndarray | None, int, float]:
        """(prong axis in the left link6 frame or None, keypoints used, PnP rms px) of one left wrist RGB 640x480."""
        import io
        import urllib.request
        import cv2
        ok, jpg = cv2.imencode(".jpg", np.ascontiguousarray(rgb[:, :, ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 90])
        buf = io.BytesIO()
        np.savez(buf, jpg=np.frombuffer(jpg.tobytes(), np.uint8), q=np.asarray(q6, np.float64)[:6])
        req = urllib.request.Request(self.url + "/measure", data=buf.getvalue(),
                                     headers={"Content-Type": "application/octet-stream"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            out = json.loads(r.read())
        uv, vis = np.asarray(out["uv"], np.float64)[:6], np.asarray(out["vis"], np.float64)[:6]
        m = vis > 0.5
        if m.sum() < 5:
            return None, int(m.sum()), float("nan")
        obj, img = CHG_KP6[m], uv[m]
        ok, rv, tv = cv2.solvePnP(obj, img, self.K, self.D, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            return None, int(m.sum()), float("nan")
        ok, rv, tv = cv2.solvePnP(obj, img, self.K, self.D, rv, tv, True, cv2.SOLVEPNP_ITERATIVE)
        pr = cv2.projectPoints(obj, rv, tv, self.K, self.D)[0].reshape(-1, 2)
        rms = float(np.sqrt(np.mean(np.sum((pr - img) ** 2, 1))))
        if not ok or tv.ravel()[2] <= 0.02:
            return None, int(m.sum()), rms
        prong_cam = cv2.Rodrigues(rv)[0] @ np.array([0.0, -1.0, 0.0])
        return self.X[:3, :3] @ prong_cam, int(m.sum()), rms


class TiltMonitor:
    """Background thread: while ``active`` and the grippers are within ``near_m``, the latest left wrist frame (with the
    joints of that frame, node.image_obs) -> KPNet -> prong axis, kept in the GIVER (right) link6 frame (the charger is
    rigid with the giver until the receiver closes: offline the carried axis matched the receiver's post-close
    measurement within 1-6 deg on 7 rollouts). ~5 Hz; never raises into the control loop."""

    def __init__(self, node, kp: KPClient, fk: ArmFK, near_m: float = 0.08, rms_max: float = 15.0,
                 period_s: float = 0.2, keep: int = 5):
        import collections
        import threading
        self.node, self.kp, self.fk = node, kp, fk
        self.near_m, self.rms_max, self.period_s = near_m, rms_max, period_s
        self.active = False
        self.samples = collections.deque(maxlen=keep)      # (monotonic time, axis in the giver frame, raw about-y deg)
        self.errors, self.calls, self.valid = 0, 0, 0
        self.last_err = ""
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._last_t = None
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    def stop(self):
        self._stop.set()

    def reset(self):
        with self._lock:
            self.samples.clear()

    def estimate(self, max_age_s: float = 1.5, min_n: int = 2, max_spread_deg: float = 8.0) -> np.ndarray | None:
        """Prong axis (unit, giver link6 frame) of the recent valid samples: the median, then the median of the samples
        within max_spread_deg of it; None unless at least min_n samples are inliers (one misdetection read -37 deg on
        a mis-grasp, 11-11 16:26; a single frame is never trusted)."""
        import time
        now = time.monotonic()
        with self._lock:
            ax = [a for (t, a, _) in self.samples if now - t <= max_age_s]
        if len(ax) < min_n:
            return None
        ax = [a / np.linalg.norm(a) for a in ax]
        ax = [a if a @ ax[-1] >= 0 else -a for a in ax]
        m = np.median(np.array(ax), axis=0)
        m /= np.linalg.norm(m)
        inl = [a for a in ax if np.degrees(np.arccos(np.clip(a @ m, -1.0, 1.0))) <= max_spread_deg]
        if len(inl) < min_n:
            return None
        m = np.median(np.array(inl), axis=0)
        return m / np.linalg.norm(m)

    def _loop(self):
        import time
        while not self._stop.is_set():
            time.sleep(self.period_s)
            if not self.active:
                continue
            try:
                img, t, q = self.node.image_obs("cam_left_wrist")
                if img is None or t == self._last_t:
                    continue
                self._last_t = t
                if np.linalg.norm(self.fk.tip(q, 0) - self.fk.tip(q, 1)) > self.near_m:
                    continue
                self.calls += 1
                v, nkp, rms = self.kp.prong_in_left_link6(img, q[:6])
                if v is None or not rms <= self.rms_max:
                    continue
                Rl, Rr = self.fk.link6(q, 0)[:3, :3], self.fk.link6(q, 1)[:3, :3]
                with self._lock:
                    self.samples.append((time.monotonic(), Rr.T @ (Rl @ v), about_y_deg(v)))
                self.valid += 1
            except Exception as e:  # noqa: BLE001
                self.errors += 1
                self.last_err = repr(e)[:200]


class UprightGrasp:
    """T002 (2026-11-11): the receiver (left) closed on the charger ~17 deg tilted about its jaw axis in most real
    handovers (KPNet before and after the close agree), so the insertion pose needed J4 past its limit. Before the
    receiver closes, the GIVER's rows are turned about the receiver's jaw axis (station frame) through the receiver's
    grasp centre, so the charger it holds turns upright in the receiver's frame while the spot the receiver goes for
    stays put (TiltMonitor axis, carried with the giver to each row), at most step_deg per row. Turning the giver costs
    ~23 deg of its joints for a 17 deg tilt; turning the receiver instead would cost 50-65 deg (mostly J4) at the
    handover pose (sh2 eval/t002_tilt/t002_ikdbg2.py). The receiver's close is deferred while the measured tilt is
    > tol_deg. Fail-open: no KPNet, no valid measurement within wait_s of being close, or still tilted after
    max_defer_s -> the close goes ahead (as before) with a note. A row whose IK misses, or that would move a giver joint
    by > max_dq_deg, is left as the student planned it."""

    def __init__(self, fk: ArmFK, monitor: TiltMonitor, tol_deg: float = 6.0, step_deg: float = 2.5,
                 max_deg: float = 30.0, wait_s: float = 2.0, max_defer_s: float = 6.0, near_m: float = 0.08,
                 max_ik_err_m: float = 0.003, max_dq_deg: float = 35.0, margin_rad: float = np.radians(5.0)):
        self.fk, self.mon = fk, monitor
        self.tol, self.step, self.max = tol_deg, step_deg, max_deg
        self.wait_s, self.max_defer_s, self.near_m = wait_s, max_defer_s, near_m
        self.max_ik_err_m, self.max_dq, self.margin_rad = max_ik_err_m, max_dq_deg, margin_rad
        self.corr = 0.0                 # deg of tilt removed on the current rows (ramped)
        self.t_near = None              # monotonic time the grippers came within near_m (this approach)
        self.t_defer = None
        self.log: list[dict] = []

    def close(self):
        self.mon.stop()

    def _phase(self, ms, row) -> bool:
        r = HandoverGuard.receiver(ms)
        return r == 0 and row[GRIPS[1]] < 0.5

    def filter_row(self, row: np.ndarray, q_meas: np.ndarray, ctx: dict) -> tuple[np.ndarray, list[str]]:
        on = self._phase(ctx.get("ms"), row) and (row[GRIPS[0]] >= 0.5 or q_meas[GRIPS[0]] > 0.7)
        self.mon.active = on
        if not on:
            self.corr, self.t_near, self.t_defer = 0.0, None, None
            return row, []
        p_g = self.mon.estimate()
        if p_g is None:
            return row, []
        Tl, Rr = self.fk.link6(row, 0), self.fk.link6(row, 1)[:3, :3]
        need = about_y_deg(Tl[:3, :3].T @ (Rr @ p_g))         # tilt of the charger in the receiver's row pose
        target = float(np.clip(need, -self.max, self.max))
        prev = self.corr
        self.corr += float(np.clip(target - self.corr, -self.step, self.step))
        if abs(self.corr) < 0.2:
            return row, []
        # turning the charger by -corr about the receiver's jaw axis lowers its about-y angle there by corr
        grasp = Tl[:3, 3] + Tl[:3, 0] * TOOL_M
        new, ep, er = self.fk.rotate_about_point(row, 1, Tl[:3, 1], np.radians(-self.corr), grasp, self.margin_rad)
        dq = float(np.degrees(np.abs(new[ARM_JOINTS[1]] - row[ARM_JOINTS[1]]).max()))
        if ep > self.max_ik_err_m or er > np.radians(1.0) or dq > self.max_dq:
            self.log.append(dict(kind="upright_skip", need_deg=need, corr_deg=self.corr, ik_err_m=ep, ik_err_rad=er,
                                 dq_deg=dq))
            tried, self.corr = self.corr, prev
            return row, [f"right_arm upright: cannot turn the charger {tried:+.0f} deg (IK {ep * 1000:.0f} mm,"
                         f" dq {dq:.0f} deg; kept the student's row)"]
        self.log.append(dict(kind="upright", need_deg=need, corr_deg=self.corr, dq_deg=dq))
        return new, [f"right_arm upright: charger tilt {need:+.0f} deg in the left gripper, turning it {self.corr:+.0f} deg"]

    def gate(self, q_meas: np.ndarray, ctx: dict) -> tuple[set, set, list[str]]:
        import time
        ms = ctx.get("ms")
        if HandoverGuard.receiver(ms) != 0 or q_meas[GRIPS[1]] > 0.6 or q_meas[GRIPS[0]] < 0.7:
            return set(), set(), []
        now = time.monotonic()
        near = np.linalg.norm(self.fk.tip(q_meas, 0) - self.fk.tip(q_meas, 1)) < self.near_m
        if not near:
            self.t_near = self.t_defer = None
            return set(), set(), []
        self.t_near = self.t_near or now
        p_g = self.mon.estimate()
        if p_g is None:
            if now - self.t_near < self.wait_s:
                return {GRIPS[0]}, set(), [f"left_arm close deferred: measuring the charger tilt ({now - self.t_near:.1f} s)"]
            return set(), set(), ["left_arm upright: no KPNet measurement, close allowed (tilt unknown)"]
        Rl, Rr = self.fk.link6(q_meas, 0)[:3, :3], self.fk.link6(q_meas, 1)[:3, :3]
        tilt = about_y_deg(Rl.T @ (Rr @ p_g))
        if abs(tilt) <= self.tol:
            self.t_defer = None
            return set(), set(), []
        self.t_defer = self.t_defer or now
        if now - self.t_defer > self.max_defer_s:
            self.log.append(dict(kind="upright_timeout", tilt_deg=tilt))
            return set(), set(), [f"left_arm upright: still {tilt:+.0f} deg after {self.max_defer_s:.0f} s, close allowed"]
        return {GRIPS[0]}, set(), [f"left_arm close deferred: charger tilt {tilt:+.0f} deg (> {self.tol:.0f})"]


# ----------------------------------------------------------------------------- the hook in student_rollout.py

class RowFilters:
    """Row filters run after GripLock, in order, on every executed row (run_sync: each block row; run_rtc: each
    sim step). A filter: ``filter_row(row, q_meas, ctx) -> (row, notes)``; optionally ``gate(q_meas, ctx) ->
    (defer_close, force_open, notes)`` feeding GripLock.step; optionally a ``log`` list of dicts, written to
    events.jsonl as kind "guard" and cleared each block / step. Rows and q are raw joints (14, grippers 0..1).
    ctx: ms (Milestones: .giver, .reached), grip_lock (GripLock: .state, .age, .seen, .holds()), fk (ArmFK:
    link6 / tip(offset_m) / shift_link6 / camera / T_link6_cam / T_station_cam), node (NodeLink:
    ``node.image_obs('cam_right_wrist') -> (RGB 640x480, node time, measured q14 of that frame)``)."""

    def __init__(self, filters: list, fk: ArmFK | None = None):
        self.filters, self.fk = list(filters), fk

    def __bool__(self):
        return bool(self.filters)

    def gate(self, q_meas: np.ndarray, ctx: dict) -> tuple[set, set, list[str]]:
        defer, force, notes = set(), set(), []
        for f in self.filters:
            if hasattr(f, "gate"):
                d, o, n = f.gate(q_meas, ctx)
                defer |= d
                force |= o
                notes += n
        return defer, force, notes

    def apply(self, row: np.ndarray, q_meas: np.ndarray, ctx: dict) -> tuple[np.ndarray, list[str]]:
        notes = []
        for f in self.filters:
            row, n = f.filter_row(row, q_meas, ctx)
            notes += n
        return row, notes

    def drain_log(self) -> list[dict]:
        out = []
        for f in self.filters:
            out += getattr(f, "log", [])
            if hasattr(f, "log"):
                f.log = []
        return out

    def close(self):
        """Stop the filters' background threads (TiltMonitor); call once when the run ends."""
        for f in self.filters:
            if hasattr(f, "close"):
                try:
                    f.close()
                except Exception:  # noqa: BLE001
                    pass
