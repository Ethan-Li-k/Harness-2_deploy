"""zs/plug S1 midline guard (T045). Copied (not imported, T037 rule) from franka robodojo/s1_midline.py
md5 9d5869de35fcce28e1323ab1e2f58016 (bus T016, omen/claude/fbbff244, on in the 11-11 22:21-23:10 runs: 10/14 to S3,
2/2 inserted with the new strip lock). The measurement (charger_mask, _robust_line, corners, solve_plane, measure) is
unchanged. Changes, all in the filter:
  * FK = zs.fk.ArmFK (v3.1 zero offsets in the chain), wrist camera K / dist / T_link6_cam from calibration v3.1
    (same file as zs/plug/insert.wrist_T_link6_cam); link6 translation = zs/plug/guard.shift_link6;
  * the guarded arm is the giver given at construction (layouts R->L: the right arm, as in T016), its wrist camera;
  * the image comes from zs.link.Link.image_obs(cam) -> (rgb, t, q at that frame), passed in ctx["link"].

User requirement (11-11, repeated 11-16 for zs): in S1 the giver's finger ends must not go past the charger's mid plane
(the giver takes the half nearer the robot, the front half stays free for the receiver in S3).

Measurement: close to the grasp the charger sits between the open fingers; the far top edge and the two long sides are
clear. The far corners on the top-face plane (normal from the camera orientation only), exactly W = 36 mm apart, give
the far edge without FK positions or the table height; the mid plane is L/2 = 23 mm behind it. T016 offline: finger
ends were past the mid plane at every historical grasp (+2.9..+17.9 mm); close-block prediction within 5 mm in 87 %.
Guard (giver only, while S1 is not reached and the giver's gripper is measured open > 0.5):
  gate()       once per block: giver wrist image + the joints of that frame -> mid plane M and long axis s (station,
               horizontal) when the far edge is within depth_max of the camera; the nearest measurement is kept.
  filter_row() a row whose finger ends (link6 + 0.158 m) would be past M - margin (+ the commanded->actual offset) is
               moved back along -s with link6 orientation kept, by at most max_shift; if that IK is not clean the arm
               is pulled back toward the measured joints. Logged (drain_log -> the student_block event's guard list).
No measurement yet: rows pass unchanged.
"""
from __future__ import annotations

import json

import cv2
import numpy as np

from .. import common as C
from .guard import shift_link6

W = 0.036                 # charger width (top face across the long axis, lying flat)
L = 0.046                 # charger body length along the prongs
TIP_M = 0.158             # real finger ends along link6 +x (X5A finger meshes; 0.13 m is the grasp centre)
UP = np.array([0.0, 0.0, 1.0])


# ----------------------------------------------------------------------------- measurement (camera frame), unchanged

def charger_mask(rgb: np.ndarray):
    """Mask of the charger near the image centre: bright and clearly bluer (Lab b*) than the wood, holes filled
    (the over-exposed top face reads b* ~ 0 inside the bluish rim / shading). Returns (mask | None, info)."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.int16)
    Lc, b = lab[..., 0], lab[..., 2] - 128
    h, w = Lc.shape
    bright = Lc >= 80
    band = np.zeros((h, w), bool)
    band[: h // 10] = True; band[:, : w // 10] = True; band[:, -w // 10:] = True
    sel = band & bright
    if sel.sum() < 300:
        return None, dict(why="no wood reference")
    ref = float(np.median(b[sel])); mad = float(np.median(np.abs(b[sel] - ref))) * 1.4826
    best = None
    for k in (3.0, 4.0, 5.5):
        thr = ref - max(4.0, k * mad)
        m = (bright & (b < thr)) | (rgb.min(axis=2) >= 200)
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        n, lab_, st, _ = cv2.connectedComponentsWithStats(m, 8)
        for i in range(1, n):
            if st[i, 4] < 0.006 * h * w:
                continue
            cnts, _ = cv2.findContours((lab_ == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            comp = np.zeros((h, w), np.uint8)
            cv2.drawContours(comp, cnts, -1, 1, thickness=cv2.FILLED)
            x, y, bw, bh = cv2.boundingRect(max(cnts, key=cv2.contourArea))
            area = int(comp.sum())
            if area < 0.012 * h * w or abs(x + bw / 2 - w / 2) > 0.3 * w:
                continue
            fill = area / float(bw * bh)
            if fill < 0.6 or y == 0:                 # the far edge must be inside the image
                continue
            if best is None or fill > best[0]:
                best = (fill, comp.astype(bool), dict(k=k, bbox=[x, y, bw, bh], fill=round(fill, 2)))
    if best is None:
        return None, dict(why="no compact central component")
    return best[1], best[2]


def _robust_line(x, y, tol=2.5, iters=200, seed=0):
    """RANSAC y = p0 x + p1 (fixed seed per call: same image -> same result), refit on the inliers."""
    if len(x) < 8:
        return None
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iters):
        i, j = rng.choice(len(x), 2, replace=False)
        if x[i] == x[j]:
            continue
        a = (y[j] - y[i]) / (x[j] - x[i]); b = y[i] - a * x[i]
        inl = np.abs(a * x + b - y) < tol
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < max(8, 0.4 * len(x)):
        return None
    p = np.polyfit(x[best], y[best], 1)
    return p, float(np.median(np.abs(np.polyval(p, x[best]) - y[best]))), int(best.sum())


def corners(mask: np.ndarray):
    """The two far top corners (px) from the top edge and the two long sides, with sanity checks."""
    ys, xs = np.nonzero(mask)
    x0, x1 = xs.min(), xs.max()
    cols = np.arange(int(x0 + 0.25 * (x1 - x0)), int(x0 + 0.75 * (x1 - x0)))
    top = np.argmax(mask[:, cols], axis=0).astype(float)
    tl = _robust_line(cols.astype(float), top)
    if tl is None:
        return None, dict(why="top edge fit failed")
    (a, b_), top_res, _ = tl
    v_top = float(np.median(top))
    h = mask.shape[0]
    rows = np.arange(int(v_top + 12), int(min(h - 2, v_top + 12 + 0.35 * (ys.max() - v_top) + 20)))
    if len(rows) < 10:
        return None, dict(why="too few side rows")
    sub = mask[rows]
    has = sub.any(axis=1)
    left = np.argmax(sub, axis=1).astype(float)
    right = (mask.shape[1] - 1 - np.argmax(sub[:, ::-1], axis=1)).astype(float)
    r_ok = rows[has].astype(float)
    ll = _robust_line(r_ok, left[has]); rl = _robust_line(r_ok, right[has])
    if ll is None or rl is None:
        return None, dict(why="side fit failed")
    out = []
    for (c, d), _, _ in (ll, rl):
        u = (c * b_ + d) / (1 - c * a); v = a * u + b_
        out.append((u, v))
    info = dict(top_res=round(top_res, 2), left_res=round(ll[1], 2), right_res=round(rl[1], 2),
                width_px=round(out[1][0] - out[0][0], 1))
    span = float(ys.max() - v_top)
    if max(abs(ll[0][0]), abs(rl[0][0])) > 0.5:
        return None, dict(info, why="side line too slanted")
    if abs(a) > 0.5:
        return None, dict(info, why="top edge too slanted")
    for (u, v) in out:
        if v < v_top - 25 or v > v_top + max(25, 0.12 * span):
            return None, dict(info, why="corner off the top edge")
    if out[0][0] < x0 - 15 or out[1][0] > x1 + 15 or out[1][0] - out[0][0] < 0.6 * (x1 - x0):
        return None, dict(info, why="corners off the mask extent")
    return np.array(out), info


def solve_plane(cpx: np.ndarray, n_cam: np.ndarray, K, dist):
    """Far corners on the top face plane (normal n_cam, pointing up, camera above it) W apart -> far edge midpoint F,
    edge direction e, long axis s (away from the camera), mid plane point M; camera frame."""
    und = cv2.undistortPoints(cpx.reshape(-1, 1, 2).astype(np.float64), np.asarray(K, float),
                              np.asarray(dist, float)).reshape(-1, 2)
    rays = np.c_[und, np.ones(2)]
    n = n_cam / np.linalg.norm(n_cam)
    den = rays @ n
    if np.any(den > -1e-6):
        return None
    P1 = rays / (-den)[:, None]
    sep1 = float(np.linalg.norm(P1[0] - P1[1]))
    if sep1 <= 0:
        return None
    P = P1 * (W / sep1)
    F = P.mean(0); e = (P[1] - P[0]) / W
    s = np.cross(n, e); s /= np.linalg.norm(s)
    if s @ F < 0:
        s = -s
    if not 0.045 < F[2] < 0.35:
        return None
    return dict(P=P, F=F, e=e, s=s, n=n, M=F - L / 2 * s, depth=float(F[2]))


def measure(rgb: np.ndarray, T_station_cam: np.ndarray, K, dist):
    """Charger mid plane from one giver-wrist image. Returns (dict | None, info); dict: M, s (station frame, s
    horizontal), depth (m, far edge along the optical axis), corners (px)."""
    m, mi = charger_mask(rgb)
    if m is None:
        return None, mi
    c, ci = corners(m)
    if c is None:
        return None, dict(mi, **ci)
    R = T_station_cam[:3, :3]
    r = solve_plane(c, R.T @ UP, K, dist)
    if r is None:
        return None, dict(mi, **ci, why="plane solve failed")
    M = (T_station_cam @ np.r_[r["M"], 1.0])[:3]
    s = R @ r["s"]; s[2] = 0.0; s /= np.linalg.norm(s)
    return dict(M=M, s=s, depth=r["depth"], corners=c), dict(mi, **ci)


# ----------------------------------------------------------------------------- the row filter (zs)

def wrist_camera(arm: int, calib_path=None) -> dict:
    """K, dist, T_link6_cam of `arm`'s wrist camera (calibration v3.1; published 640x480 image)."""
    p = calib_path or (C.ROBODOJO / "calib" / "calibration_v3.1.json")
    w = json.loads(open(p, encoding="utf-8").read())["wrist_cameras"][C.WRISTS[arm]]
    return dict(K=np.array(w["K"], float), dist=np.array(w["dist"], float), T6c=np.array(w["T_link6_cam"], float))


class S1MidlineFilter:
    """See the module docstring. Units m."""

    def __init__(self, fk, arm: int = 1, margin: float = 0.003, cmd_offset: float = 0.0015, depth_max: float = 0.12,
                 max_shift: float = 0.020, max_ik_err_m: float = 0.003, margin_rad: float = np.radians(5.0),
                 calib_path=None):
        self.fk, self.arm = fk, int(arm)
        self.margin, self.cmd_offset, self.depth_max, self.max_shift = margin, cmd_offset, depth_max, max_shift
        self.max_ik_err_m, self.margin_rad = max_ik_err_m, margin_rad
        self.cam = C.WRISTS[self.arm]
        self.grip = C.GRIPS[self.arm]
        self.idx = np.asarray(C.ARM_JOINTS[self.arm])
        c = wrist_camera(self.arm, calib_path)
        self.K, self.dist, self.T6c = c["K"], c["dist"], c["T6c"]
        self.est = None              # dict(M, s, depth, t)
        self._last_t = None
        self.log: list[dict] = []

    def T_station_cam(self, q14) -> np.ndarray:
        return self.fk.link6(q14, self.arm) @ self.T6c

    def active(self, q_meas: np.ndarray, ctx: dict) -> bool:
        ms = ctx.get("ms")
        if ms is not None and "S1" in ms.reached:
            return False
        return bool(q_meas[self.grip] > 0.5)          # giver gripper not clamped yet

    def excess(self, q14: np.ndarray) -> float:
        """Commanded finger ends past the mid plane (m), incl. the commanded->actual offset; needs an estimate."""
        return float((self.fk.tip(q14, self.arm, TIP_M) - self.est["M"]) @ self.est["s"]) + self.cmd_offset

    def gate(self, q_meas: np.ndarray, ctx: dict):
        """Once per block: measure from the giver's wrist image (a new frame only)."""
        if not self.active(q_meas, ctx):
            return set(), set(), []
        link = ctx.get("link")
        if link is None:
            return set(), set(), []
        rgb, t, q_img = link.image_obs(self.cam)
        if rgb is None or q_img is None or (self._last_t is not None and t == self._last_t):
            return set(), set(), []
        self._last_t = t
        res, info = measure(rgb, self.T_station_cam(q_img), self.K, self.dist)
        entry = dict(kind="s1_midline_measure", t=t, ok=res is not None, why=info.get("why"))
        notes = []
        if res is not None:
            entry.update(depth=res["depth"], M=res["M"].tolist(), s=res["s"].tolist())
            if res["depth"] > self.depth_max:
                entry["used"] = False; entry["why"] = f"far ({res['depth'] * 1000:.0f} mm > {self.depth_max * 1000:.0f})"
            elif self.est is None or res["depth"] <= self.est["depth"] + 0.010:
                if self.est is not None:
                    entry["jump_mm"] = float((res["M"] - self.est["M"]) @ res["s"]) * 1000
                self.est = dict(M=res["M"], s=res["s"], depth=res["depth"], t=t)
                entry["used"] = True
                notes.append(f"{C.ARM_NAMES[self.arm]} S1 midline: charger far edge at {res['depth'] * 1000:.0f} mm,"
                             f" finger ends now {self.excess(q_meas) * 1000:+.0f} mm past mid")
            else:
                entry["used"] = False; entry["why"] = "a nearer measurement is kept"
        self.log.append(entry)
        return set(), set(), notes

    def filter_row(self, row: np.ndarray, q_meas: np.ndarray, ctx: dict):
        if self.est is None or not self.active(q_meas, ctx):
            return row, []
        e = self.excess(row)
        if e <= -self.margin:
            return row, []
        want = e + self.margin
        shift = min(want, self.max_shift)        # one outlier measurement must not drag the hand off the charger
        dp = -shift * self.est["s"]
        new, ep, er = shift_link6(self.fk, row, self.arm, dp, self.margin_rad)
        new[self.grip] = row[self.grip]
        how = "shift" if shift == want else f"shift capped {self.max_shift * 1000:.0f} mm"
        if not (ep <= self.max_ik_err_m and er <= np.radians(1.0)):
            new, t = self._pull_back(row, q_meas, e - self.max_shift)
            how = f"pull-back t={t:.1f}"
        e2 = self.excess(new)
        self.log.append(dict(kind="s1_midline", arm=self.arm, how=how, excess_cmd=e, excess_new=e2, ik_err_m=ep,
                             ik_err_rad=er, depth=self.est["depth"]))
        note = f"{C.ARM_NAMES[self.arm]} S1 midline {e * 1000:+.0f}->{e2 * 1000:+.0f} mm"
        if how != "shift":
            note += f" ({how})"
        return new, [note]

    def _pull_back(self, row: np.ndarray, q_meas: np.ndarray, floor: float):
        """Giver joints from the row toward the measured joints until the finger ends are behind the line
        (but not more than max_shift back: excess >= floor)."""
        cand = np.asarray(row, np.float64).copy()
        for t in np.linspace(1.0, 0.0, 11):
            cand = np.asarray(row, np.float64).copy()
            cand[self.idx] = q_meas[self.idx] + t * (row[self.idx] - q_meas[self.idx])
            ex = self.excess(cand)
            if ex <= -self.margin or ex <= floor:
                return cand, float(t)
        return cand, 0.0

    def drain_log(self):
        out, self.log = self.log, []
        return out
