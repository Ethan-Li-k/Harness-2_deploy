"""zs/plug S4-S6 (T039): KPNet-guided approach -> align -> insert -> release, every command through World (gate).

Control law copied (not imported) from franka robodojo/kp_insert.py md5 837ab43d222818af1ada0965ce529f2e (the version
that seated the charger on 11-11 22:42 / 22:56 and in the T031 runs): each cycle a fresh wrist image of the inserting
arm + its joints -> KPNet server (T1: sim-trained, real image mapped into the sim camera) -> prong tips, seat, strip
normal, orientation error (station frame) -> a capped correction about the prong tips applied to the last COMMANDED
link6 pose (sag-free) -> IK within the joint bounds -> streamed at 30 Hz through the gate.
Phases: approach (tips 35 mm above the seat, < 3 mm / 3 deg) -> align (10 mm, < 1 mm / 1.5 deg) -> insert (2 mm steps
to 17 mm below the strip top; contact = the arm lags the command by > 6 mm along the normal) -> release (open, lift
60 mm along the normal). Two-pin symmetry: of the two equivalent seats the one needing the least joint motion, then
followed continuously (T031). Tilt model: 'straight' (prongs parallel to the gripper, turned about KPNet's charger point,
11-11 22:xx) or 'kpnet'.
Differences from kp_insert: no operator questions unless params.ask_at_contact (T1 runs like the sim; the operator
judges the result at the end); no touch calibration (the T1 server has no /touch); the strip is locked from the
inserting wrist at HOME before the student starts (lock_strip), as auto_run did.
"""
from __future__ import annotations

import math
import time

import numpy as np

from .. import common as C
from ..world import Refused

IK_TOL_M, IK_TOL_RAD = 1e-3, 5e-3
PARTIAL_M, PARTIAL_RAD = 0.015, math.radians(6.0)
STALL_CYCLES = 10
_SEED_OFFSETS_DEG = [(0, 0, 0, 0, 0, 0), (0, 0, 0, 30, 0, 0), (0, 0, 0, 0, 30, 0), (0, 0, 0, 0, -30, 0),
                     (0, 0, 0, 0, 0, 60), (0, 0, 0, 0, 0, -60), (0, 20, 20, 0, 0, 0), (0, -20, -20, 0, 0, 0),
                     (0, 15, 30, 30, 0, 0)]


class InsertDefaults:
    hover_hi_mm = 35.0
    hover_lo_mm = 10.0
    align_tol_mm = 1.0
    align_tol_deg = 1.5
    insert_depth_mm = 17.0
    seated_mm = 10.0
    # win/claude 11-17: descent from the align pose that counts as seated = (align pose above the REAL strip top, from
    # the known table height: TABLE_Z_M + strip_height_m; clipped 0..15 mm) + seated_depth_mm into the outlet.
    # Locked top 7-8 mm too low (317-324): align ~2.5 mm above the real top -> ~12 mm; refined / correct lock -> ~19.5 mm
    seated_depth_mm = 9.5
    strip_height_m = 0.0202      # CAD (kpcore.TOP)
    # close-range strip refinement (trials 317-324: the strip locked from the look pose sat 7-8 mm BELOW the table and
    # 1.3-2.5 mm off in y; the live close-range fits agree with the table height): during approach / align the seat is
    # moved by the median of the live-minus-locked strip offsets (good frames only), frozen when the insert starts
    refine = True
    refine_min_frames = 5
    refine_window = 15
    refine_max_reproj_px = 4.0
    refine_max_xy_mm = 8.0
    refine_z_mm = (-4.0, 14.0)
    seated_lat_mm = 4.0          # ... when the lateral error is within this
    seated_rot_deg = 5.0         # ... and the angle error within this
    desc_mm = 2.0
    contact_mm = 6.0
    retries = 2
    lift_mm = 60.0
    max_vel = 0.4
    margin_deg = 5.0
    max_travel_m = 0.50          # link6 from the S4 start (turning the hand ~90 deg about the prong tips moves link6 ~0.2 m)
    settle = 0.25
    tilt = "straight"            # straight | kpnet
    straight_pivot = "charger"   # charger | grasp
    target_shift_mm = (0.0, 0.0, 0.0)   # 11-17: the 1 mm right (user) is replaced by the close-range refinement (refine)
    max_miss = 15
    max_cycles = 400
    ask_at_contact = False
    stop_after = "release"       # approach | align | insert | release


# ------------------------------------------------------------------ small math (kp_insert.py)
def skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


def expr(w):
    w = np.asarray(w, float)
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    K = skew(w / th)
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def logr(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    th = math.acos(c)
    if th < 1e-9:
        return np.zeros(3)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th > math.pi - 1e-4:
        A = (R + np.eye(3)) / 2
        ax = A[np.argmax(np.diag(A))]
        ax = ax / np.linalg.norm(ax)
        return ax * th
    return v * th / (2 * math.sin(th))


def clamp_norm(v, m):
    n = float(np.linalg.norm(v))
    return v if n <= m or n < 1e-12 else v * (m / n)


def sym_alt(rv, n):
    return logr(expr(np.asarray(n, float) * math.pi) @ expr(np.asarray(rv, float)))


def sym_pick(rv, n, ref):
    rv = np.asarray(rv, float)
    alt = sym_alt(rv, n)
    if ref is None:
        return rv, False
    R_ref = expr(np.asarray(ref, float))
    d = lambda a: float(np.linalg.norm(logr(expr(a) @ R_ref.T)))  # noqa: E731
    return (alt, True) if d(alt) < d(rv) else (rv, False)


def straighten(r, T_link6, pivot="charger"):
    """Prongs taken parallel to the gripper axis (link6 x), turned about KPNet's charger point (kp_insert.straighten)."""
    tips, n, rv = (np.array(r[k], float) for k in ("tips_station_m", "strip_normal_station", "rot_err_station_rotvec"))
    x6 = T_link6[:3, 0]
    c = np.array(r["charger_station_m"], float) if pivot == "charger" else T_link6[:3, 3] + C.TIP_OFFSET_M * x6
    prong = expr(-rv) @ (-n)
    ax = np.cross(prong, x6)
    s = np.linalg.norm(ax)
    ang = math.atan2(s, float(prong @ x6))
    Rc = np.eye(3) if s < 1e-9 else expr(ax / s * ang)
    r = dict(r)
    r["tilt_kpnet_deg"] = round(math.degrees(ang), 1)
    r["tips_station_m"] = (c + Rc @ (tips - c)).tolist()
    r["rot_err_station_rotvec"] = logr(expr(rv) @ Rc.T).tolist()
    return r


# ------------------------------------------------------------------ motion through World
def stream(world, goal14, max_vel: float, min_time: float = 0.3):
    """Straight joint line from the last command to goal14 at <= max_vel, every tick through the gate (no waiting for
    convergence: kp_insert.stream). Raises Refused / ZsStop."""
    arms = np.r_[C.ARM_JOINTS[0], C.ARM_JOINTS[1]]
    start = world.last.copy()
    goal14 = np.asarray(goal14, np.float64)
    max_step = max_vel / C.PUBLISH_HZ
    steps = max(int(math.ceil(np.abs((goal14 - start)[arms]).max() / max_step)), int(min_time * C.PUBLISH_HZ), 1)
    t0 = time.monotonic()
    for k in range(1, steps + 1):
        world._send(start + (goal14 - start) * (k / steps))
        time.sleep(max(0.0, t0 + k / C.PUBLISH_HZ - time.monotonic()))


def lock_strip(link, kp, arm: int, trial, seconds: float = 8.0, frames: int = 8) -> dict:
    """Read-only: the inserting wrist (arms at HOME) sees the strip -> server-side lock. Returns get_strip()."""
    cam = C.WRISTS[arm]
    kp.reset()
    t_end = time.monotonic() + seconds
    info = {}
    while time.monotonic() < t_end:
        rgb, _, q = link.image_obs(cam)
        info = kp.acquire(rgb, q[C.ARM_JOINTS[arm]])
        print(f"  插排锁定：本帧 {'ok' if info.get('frame_ok') else '--'} 点 {info.get('n_strip')} | 已锁定 {info.get('locked')} "
              f"帧数 {info.get('n_frames')} 离散 {info.get('spread_mm')} mm", flush=True)
        if info.get("locked") and info.get("n_frames", 0) >= frames:
            break
        time.sleep(0.1)
    s = kp.get_strip()
    trial.event("strip_lock", last=info, strip=s)
    trial.image(f"strip_lock_{cam}", rgb)
    return s


def wrist_T_link6_cam(arm: int, calib_path=None) -> np.ndarray:
    """Real wrist camera mount (calibration v3.1, robodojo/calib/calibration_v3.1.json)."""
    import json
    p = calib_path or (C.ROBODOJO / "calib" / "calibration_v3.1.json")
    c = json.loads(open(p, encoding="utf-8").read())
    return np.array(c["wrist_cameras"][C.WRISTS[arm]]["T_link6_cam"], float)


def look_pose(fk, q14, arm: int, target, T_l6_cam, dists=(0.24, 0.30, 0.20), els_deg=(60, 70, 50, 80),
              rolls_deg=(0, 20, -20, 40, -40), margin_rad=np.radians(6.0)):
    """A pose of `arm` whose wrist camera looks at `target` (station xyz) from `dist` m at elevation `el` (down from
    horizontal), coming from the arm's base side, image upright-ish (roll about the optical axis from rolls_deg).
    Returns (q14, info) with the least joint motion among IK-exact candidates (< 2 mm / 1 deg), or (None, info).
    At HOME the real wrist cameras look almost horizontally (11-15 20:07 probe): a strip on the table is out of view."""
    target = np.asarray(target, float)
    base = np.asarray(C.BASE_XYZ_M[C.ARM_NAMES[arm]], float)
    az = np.arctan2(target[1] - base[1], target[0] - base[0])          # looking away from the base
    best, tried = None, 0
    idx = C.ARM_JOINTS[arm]
    for d in dists:
        for el in np.radians(els_deg):
            z_c = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), -np.sin(el)])
            x0 = np.cross(z_c, [0, 0, 1.0]); x0 /= np.linalg.norm(x0)       # image right, horizontal
            y0 = np.cross(z_c, x0)                                            # image down
            for r in np.radians(rolls_deg):
                x_c = np.cos(r) * x0 + np.sin(r) * y0
                y_c = np.cross(z_c, x_c)
                T_cam = np.eye(4)
                T_cam[:3, :3] = np.c_[x_c, y_c, z_c]
                T_cam[:3, 3] = target - d * z_c
                T6 = T_cam @ np.linalg.inv(T_l6_cam)
                tried += 1
                qs, ep, er = fk.solve_link6(q14, arm, T6, margin_rad=margin_rad, iters=150)
                if ep > 0.002 or er > np.radians(1.0):
                    continue
                if fk.tip(qs, arm)[2] < 0.06:                                   # keep the fingertip well above the table
                    continue
                jump = float(np.abs(qs[idx] - np.asarray(q14)[idx]).max())
                if best is None or jump < best[1]:
                    best = (qs, jump, dict(dist_m=d, el_deg=round(float(np.degrees(el)), 1), roll_deg=round(float(np.degrees(r)), 1)))
    if best is None:
        return None, {"tried": tried}
    return best[0], dict(best[2], tried=tried, jump_deg=round(np.degrees(best[1]), 1),
                         tip_station=np.round(fk.tip(best[0], arm), 3).tolist())


def strip_center_from_layout(layout_socket) -> np.ndarray:
    """Station xyz of the strip's middle outlet for a layout socket [x, y, yaw_deg] (sim CAD: outlets along the strip x at
    -0.0295 / 0.0070 / 0.0435 m, y 0.0064, top 0.0202 m; table = base - 10 mm)."""
    x, y, yaw = float(layout_socket[0]), float(layout_socket[1]), np.radians(float(layout_socket[2]))
    c, s = np.cos(yaw), np.sin(yaw)
    lx, ly = 0.0070, 0.0064
    return np.array([x + c * lx - s * ly, y + s * lx + c * ly, C.TABLE_Z_M + 0.0202])


def strip_vs_layout(T_strip, layout_socket) -> dict | None:
    """Locked strip origin vs the card's layout socket [x, y, yaw_deg] (placement page): a sanity number only."""
    if T_strip is None or layout_socket is None:
        return None
    T = np.asarray(T_strip, float)
    d = T[:2, 3] - np.asarray(layout_socket[:2], float)
    yaw = math.degrees(math.atan2(T[1, 0], T[0, 0]))
    dyaw = (yaw - float(layout_socket[2]) + 90) % 180 - 90       # strip ~180 deg symmetric
    return {"dxy_mm": (d * 1000).round(1).tolist(), "dist_mm": round(float(np.linalg.norm(d)) * 1000, 1),
            "dyaw_deg": round(dyaw, 1)}


def run_insert_stage(world, kp, arm: int, params: dict | None = None, extra_shift_mm=None) -> dict:
    """T2 tool entry: the T1 S4-S6 controller from the current pose (the arm holds the charger; the strip should be
    locked on the server). params: InsertDefaults names (stop_after approach / align / insert / release, ...)."""
    ins = Inserter(world, kp, world.trial, arm=arm, params=params, extra_shift_mm=extra_shift_mm)
    res = ins.run()
    return {"result": res, "phases_done": ins.phases_done}


class Inserter:
    """S4-S6 for the arm `arm` (0 left, 1 right) holding the charger."""

    def __init__(self, world, kp, trial, arm: int = 0, params: dict | None = None, extra_shift_mm=None):
        self.w, self.kp, self.trial, self.arm = world, kp, trial, arm
        P = InsertDefaults()
        for k, v in (params or {}).items():
            if hasattr(P, k):
                setattr(P, k, v)
        self.P = P
        shift = np.array(P.target_shift_mm, float)
        if extra_shift_mm is not None:
            shift = shift + np.asarray(extra_shift_mm, float)
        self.shift = shift / 1000.0
        self.fk = world.gate.fk
        self.idx = C.ARM_JOINTS[arm]
        self.g = C.GRIPS[arm]
        self.cam = C.WRISTS[arm]
        self.margin = math.radians(P.margin_deg)
        self.start_l6 = None
        self.nrm_last = np.array([0.0, 0.0, 1.0])
        self.result = "?"
        self.phases_done = []
        self.live = []                 # live-minus-locked strip offsets (m) of good approach / align frames
        self.refine = np.zeros(3)      # seat correction in use (m)
        self.refined = False
        self.refine_frozen = False
        self._refine_logged = None

    def update_refine(self, r, phase):
        """Close-range strip refinement (see InsertDefaults.refine)."""
        P = self.P
        if phase == "insert" and not self.refine_frozen:    # the charger covers the strip from here on: keep it fixed
            self.refine_frozen = True
            self.trial.event("strip_refine_frozen", refined=self.refined, n=len(self.live),
                             d_mm=(self.refine * 1000).round(2).tolist())
        if not P.refine or self.refine_frozen or phase not in ("approach", "align"):
            return
        d = r.get("strip_live_minus_locked_mm")
        rp = (r.get("reproj_px") or {}).get("strip")
        if d is None or rp is None or rp > P.refine_max_reproj_px or (r.get("n_strip") or 0) < 5:
            return
        d = np.asarray(d, float)
        if np.linalg.norm(d[:2]) > P.refine_max_xy_mm or not (P.refine_z_mm[0] <= d[2] <= P.refine_z_mm[1]):
            self.trial.event("strip_refine_reject", d_mm=d.round(1).tolist(), reproj_px=rp)
            return
        self.live = (self.live + [d / 1000.0])[-P.refine_window:]
        if len(self.live) < P.refine_min_frames:
            return
        self.refine = np.median(np.array(self.live), 0)
        self.refined = True
        if self._refine_logged is None or np.linalg.norm(self.refine - self._refine_logged) > 0.0003:
            self._refine_logged = self.refine.copy()
            self.trial.event("strip_refine", phase=phase, n=len(self.live), d_mm=(self.refine * 1000).round(2).tolist())
            print(f"\n  插排近距修正：{(self.refine * 1000).round(1).tolist()} mm（{len(self.live)} 帧）", flush=True)

    # -- helpers
    def T6(self, q14):
        return self.fk.link6(q14, self.arm)

    def move_link6(self, T_new, partial=False):
        q_t, ep, er = self.fk.solve_link6(self.w.last, self.arm, T_new, margin_rad=self.margin, iters=60)
        status = "ok"
        if ep > IK_TOL_M or er > IK_TOL_RAD:
            if partial and ep < PARTIAL_M and er < PARTIAL_RAD:
                status = "partial"
            else:
                self.trial.event("ik_fail", err_mm=round(ep * 1000, 1), err_deg=round(math.degrees(er), 2),
                                 q_deg=np.degrees(q_t[self.idx]).round(1).tolist())
                status = "partial" if partial else "ok"        # auto: nearest pose within the bounds
        if self.start_l6 is not None and np.linalg.norm(self.T6(q_t)[:3, 3] - self.start_l6) > self.P.max_travel_m:
            self.trial.event("travel_limit", limit_m=self.P.max_travel_m)
            return False
        goal = self.w.last.copy()
        goal[self.idx] = q_t[self.idx]
        goal[self.g] = 0.0
        stream(self.w, goal, self.P.max_vel)
        return status

    def adjust(self, r, q14):
        if self.P.tilt == "straight":
            r = straighten(r, self.T6(q14), self.P.straight_pivot)
        if self.shift.any() or self.refine.any():
            r = dict(r)
            r["seat_station_m"] = (np.array(r["seat_station_m"], float) + self.shift + self.refine).tolist()
        return r

    def reach_check(self, r, q14, heights):
        tips, seat, n, rv = (np.array(r[k], float) for k in ("tips_station_m", "seat_station_m", "strip_normal_station",
                                                              "rot_err_station_rotvec"))
        T_meas = self.T6(q14)
        out = {"options": {}}
        for orient, R in (("measured", expr(rv)), ("symmetric", expr(n * math.pi) @ expr(rv))):
            res = {}
            for name, h in heights.items():
                Tn = np.eye(4)
                Tn[:3, :3] = R
                Tn[:3, 3] = seat + n * h - R @ tips
                Tg = Tn @ T_meas
                best = None
                for off in _SEED_OFFSETS_DEG:
                    seed = np.asarray(q14, float).copy()
                    seed[self.idx] = seed[self.idx] + np.radians(off)
                    qs, ep, er = self.fk.solve_link6(seed, self.arm, Tg, margin_rad=self.margin, iters=80)
                    if ep < IK_TOL_M and er < IK_TOL_RAD:
                        d = float(np.abs(qs[self.idx] - np.asarray(q14)[self.idx]).max())
                        if best is None or d < best:
                            best = d
                res[name] = None if best is None else round(math.degrees(best), 1)
            out["options"][orient] = res
        return out

    def measure(self):
        time.sleep(self.P.settle)
        rgb, _, q = self.w.link.image_obs(self.cam)
        t0 = time.monotonic()
        r = self.kp.measure(rgb, q[self.idx])
        return r, rgb, q, time.monotonic() - t0

    def release_lift(self):
        goal = self.w.last.copy()
        goal[self.g] = 1.0
        stream(self.w, goal, self.P.max_vel, min_time=1.0)
        time.sleep(1.0)
        for _ in range(3):
            T_c = self.T6(self.w.last)
            T_c[:3, 3] += self.nrm_last * (self.P.lift_mm / 3000)
            q_t, ep, er = self.fk.solve_link6(self.w.last, self.arm, T_c, margin_rad=self.margin, iters=60)
            goal = self.w.last.copy()
            goal[self.idx] = q_t[self.idx]
            stream(self.w, goal, self.P.max_vel)
        self.trial.event("released")

    # -- main loop
    def run(self) -> str:
        P = self.P
        self.start_l6 = self.T6(self.w.last)[:3, 3]
        n = miss = ok_count = retries = contact = 0
        phase = "approach"
        h_cmd = None
        T_align_end = None
        sym_ref = None
        checked = False
        stall_best, stall = None, 0
        res = "?"
        self.trial.event("insert_start", arm=self.arm, params={k: getattr(P, k) for k in dir(P) if not k.startswith("_")},
                         shift_mm=(self.shift * 1000).tolist())
        while n < P.max_cycles:
            if phase == "release":
                self.release_lift()
                res = "released"
                break
            r, rgb, qm, lat = self.measure()
            n += 1
            if n % 2 == 0:
                self.trial.image(f"kp_{n:04d}", rgb, quality=80)
            self.trial.event("measure", n=n, phase=phase, q=qm, last=self.w.last,
                             r={k: v for k, v in r.items() if k not in ("uv", "uv_real")}, latency=round(lat, 3))
            # (11-17: uv_sim + vis kept in the log, for offline strip refits)
            if not r.get("ok"):
                miss += 1
                print(f"\r  [{n}] {phase}: 无测量（{r.get('why')}，连续 {miss}）        ", end="", flush=True)
                if miss > P.max_miss:
                    res = "no_vision"
                    break
                continue
            miss = 0
            self.update_refine(r, phase)
            r = self.adjust(r, qm)
            if not checked:
                checked = True
                heights = {"hover": P.hover_hi_mm / 1000, "align": P.hover_lo_mm / 1000, "seated": -P.insert_depth_mm / 1000}
                rc = self.reach_check(r, qm, heights)
                ok_o = {o: all(v is not None for v in rc["options"][o].values()) for o in rc["options"]}
                cand = [(max(rc["options"][o].values()), o) for o in rc["options"] if ok_o[o]]
                seat_o = min(cand)[1] if cand else None
                self.trial.event("reach_check", options=rc["options"], seat_used=seat_o, tilt_kpnet_deg=r.get("tilt_kpnet_deg"))
                print(f"\n  可达性预检：{rc['options']} → 用 {seat_o or '都不可达，按限位内最接近的位姿做'}", flush=True)
                rv0 = np.array(r["rot_err_station_rotvec"], float)
                sym_ref = rv0 if seat_o in (None, "measured") else sym_alt(rv0, r["strip_normal_station"])
            tips = np.array(r["tips_station_m"])
            seat = np.array(r["seat_station_m"])
            nrm = np.array(r["strip_normal_station"])
            rv, sym_used = sym_pick(np.array(r["rot_err_station_rotvec"]), nrm, sym_ref)
            sym_ref = rv
            off = tips - seat
            self.nrm_last = nrm
            rot_deg = math.degrees(np.linalg.norm(rv))
            lat_err = off - nrm * (off @ nrm)
            h = float(off @ nrm)
            T_meas, T_cmd = self.T6(qm), self.T6(self.w.last)
            tips_cmd = (T_cmd @ np.linalg.inv(T_meas) @ np.r_[tips, 1.0])[:3]
            print(f"\r  [{n}] {phase:8s} 横向 {np.linalg.norm(lat_err) * 1000:5.1f} mm  高 {h * 1000:6.1f} mm  "
                  f"转角 {rot_deg:5.1f}°  充电器点 {r.get('n_charger')}  {lat * 1000:.0f} ms   ", end="", flush=True)
            h_t = None
            if phase in ("approach", "align"):
                hi = phase == "approach"
                h_t = (P.hover_hi_mm if hi else P.hover_lo_mm) / 1000
                dp = clamp_norm(-0.7 * lat_err + nrm * (h_t - h) * 0.7, 0.010 if hi else 0.003)
                dr = clamp_norm(0.6 * rv, math.radians(4.0 if hi else 1.5))
                done = (np.linalg.norm(lat_err) < (0.003 if hi else P.align_tol_mm / 1000)
                        and abs(h - h_t) < (0.004 if hi else 0.002) and rot_deg < (3.0 if hi else P.align_tol_deg))
                ok_count = ok_count + 1 if done else 0
                if ok_count >= (2 if hi else 3):
                    print(f"\n  {phase} 完成", flush=True)
                    self.phases_done.append(phase)
                    self.trial.event("phase_done", phase=phase, off_mm=(off * 1000).round(1).tolist(), rot_deg=round(rot_deg, 2))
                    if P.stop_after == phase:
                        res = phase
                        break
                    phase = "align" if hi else "insert"
                    ok_count = contact = 0
                    h_cmd = h
                    T_align_end = T_meas.copy()
                    stall_best, stall = None, 0
                    continue
            else:  # insert
                lag = float((T_cmd[:3, 3] - T_meas[:3, 3]) @ nrm)
                contact = contact + 1 if lag < -P.contact_mm / 1000 else 0
                travel = float((T_align_end[:3, 3] - T_meas[:3, 3]) @ nrm)
                deep = h <= -P.seated_mm / 1000 and h_cmd <= -P.insert_depth_mm / 1000
                if P.ask_at_contact and (contact >= 2 or deep) and self.w.keys is not None:
                    print(f"\n  {'接触' if contact >= 2 else '到设定深度'}：估计插脚尖在顶面下 {-h * 1000:.1f} mm，横向 "
                          f"{np.linalg.norm(lat_err) * 1000:.1f} mm，从对准处下降 {travel * 1000:.1f} mm。请看画面。", flush=True)
                    k = self.w.keys.ask("  插好了吗？y 插好了 / p 再压 2 mm / r 抬起 15 mm 重新对准 / n 没插进，结束（两臂保持）", "yprn")
                    self.trial.event("operator", key=k, why="insert_contact", h_mm=round(h * 1000, 1))
                    if k == "n":
                        res = "not_inserted"
                        break
                    if k == "y":
                        res = "seated"
                        self.trial.event("seated", h=h, lag=lag, travel=travel, by="human")
                        if P.stop_after == "insert":
                            break
                        phase = "release"
                        continue
                    if k == "p":
                        T_dn = T_cmd.copy()
                        T_dn[:3, 3] -= nrm * 0.002
                        if not self.move_link6(T_dn):
                            res = "stopped"
                            break
                        h_cmd = min(h_cmd, h) - 0.002
                        contact = 0
                        continue
                    T_up = T_cmd.copy()
                    T_up[:3, 3] += nrm * (0.015 - lag)
                    if not self.move_link6(T_up):
                        res = "stopped"
                        break
                    phase, ok_count, contact = "align", 0, 0
                    continue
                # win/claude 11-17 (user, trial 324: seated after 13.8 mm of descent with h -3.4 mm, taken for a jam,
                # pulled out and re-inserted crooked): descended >= seated_travel_mm from the align pose with no clear
                # lateral / angular deviation -> seated (the KPNet h of inserted prongs reads only -2..-5 mm)
                above = float(np.clip(seat[2] + P.hover_lo_mm / 1000 - (C.TABLE_Z_M + P.strip_height_m), 0.0, 0.015))
                need = above * 1000.0 + P.seated_depth_mm
                by_travel = (travel >= need / 1000 and np.linalg.norm(lat_err) <= P.seated_lat_mm / 1000
                             and rot_deg <= P.seated_rot_deg)
                if by_travel or (h <= -P.seated_mm / 1000 and (contact >= 2 or h_cmd <= -P.insert_depth_mm / 1000)):
                    print(f"\n  插入完成：从对准处下降 {travel * 1000:.1f} mm，插脚尖在顶面下 {-h * 1000:.1f} mm，"
                          f"横向 {np.linalg.norm(lat_err) * 1000:.1f} mm，转角 {rot_deg:.1f}°", flush=True)
                    self.trial.event("seated", h=h, lag=lag, travel=travel, lat=float(np.linalg.norm(lat_err)),
                                     rot_deg=rot_deg, by="travel" if by_travel else "auto")
                    res = "seated"
                    if P.stop_after == "insert":
                        break
                    phase = "release"
                    continue
                if contact >= 2:
                    retries += 1
                    print(f"\n  卡住（插脚尖在顶面上 {h * 1000:.1f} mm，落后指令 {-lag * 1000:.1f} mm），抬起重新对准 ({retries}/{P.retries})", flush=True)
                    self.trial.event("jam", h=h, lag=lag, retries=retries)
                    if retries > P.retries:
                        res = "jammed"
                        break
                    T_up = T_cmd.copy()
                    T_up[:3, 3] += nrm * (0.015 - lag)
                    if not self.move_link6(T_up):
                        res = "stopped"
                        break
                    phase, ok_count = "align", 0
                    continue
                h_cmd = max(h_cmd - P.desc_mm / 1000, -P.insert_depth_mm / 1000)
                dz = float(np.clip(h_cmd - h, -0.003, 0.001)) if contact == 0 else 0.0
                dp = clamp_norm(-0.5 * lat_err, 0.0015) + nrm * dz
                dr = np.zeros(3)
            Tn = np.eye(4)
            Tn[:3, :3] = expr(dr)
            Tn[:3, 3] = tips_cmd + dp - expr(dr) @ tips_cmd
            try:
                st = self.move_link6(Tn @ T_cmd, partial=phase in ("approach", "align"))
            except Refused as e:
                self.trial.event("insert_refused", why=str(e))
                if self.w.gate.too_many_refusals():
                    res = "refused"
                    break
                continue
            if not st:
                res = "stopped"
                break
            if st == "partial":
                err_now = float(np.linalg.norm(lat_err) + abs(h - (h_t or 0)) + 0.05 * math.radians(rot_deg))
                if stall_best is None or err_now < stall_best - 0.0005:
                    stall_best, stall = err_now, 0
                else:
                    stall += 1
                if stall >= STALL_CYCLES:
                    nxt = "align" if phase == "approach" else "insert"
                    self.phases_done.append(phase + "_stalled")
                    self.trial.event("stall", phase=phase, xy_mm=round(float(np.linalg.norm(lat_err)) * 1000, 1), next=nxt)
                    print(f"\n  在关节限位上 {STALL_CYCLES} 个周期没有进展，按最接近的位姿进入 {nxt}", flush=True)
                    if P.stop_after == phase:
                        res = phase
                        break
                    phase, ok_count, contact = nxt, 0, 0
                    h_cmd = h
                    T_align_end = T_meas.copy()
                    stall_best, stall = None, 0
            else:
                stall_best, stall = None, 0
        else:
            res = "max_cycles"
        print(f"\n  S4-S6 结果：{res}", flush=True)
        self.result = res
        self.trial.event("insert_end", result=res, cycles=n)
        return res
