"""T026 (2026-11-12, win/claude/750c0992): kp_insert.py for EITHER hand (--arm left|right), without changing kp_insert.py.
Copied from kp_insert.py (md5 0284ec4867eb8f62ce18d865716e7440) with only the arm bound by --arm: joint indices, gripper, wrist camera, the KPNet
instance (left 26530 / right 26532, the server must report the same arm) and its "<arm>_arm" calibration, the strip lock
file (run/kp_strip.json / run/kp_strip_right.json, pipeline.worlds), the giving arm sent home by --right-away (alias
--giver-away: the OTHER arm). Right hand without --target-shift-mm: the real-world right-hand target of the pipeline
(configs/mirror_run.yaml target_shift_real_mm + target_socket, pipeline.worlds.World.target_shift_mm). Control, phases,
checks and defaults (configs/real_run.yaml kp_insert section) are unchanged.

Original description (left hand):
Real-robot S4-S6 with KPNet: align the charger held by the LEFT gripper over the target gang (second from the right),
insert it, release, lift. Vision = kp_server.py on lzk5090 (KPNet v3A + calibration v3) through ssh -L 26530.
The operator runs this (CLAUDE.md); EVA must be stopped, the hardware node running, left gripper holding the charger.

    python robodojo/kp_insert.py --lock-strip      # left wrist sees the strip (e.g. arms at HOME): lock its pose, no motion
    python robodojo/kp_insert.py                   # MOVES: approach -> align -> insert -> release -> lift
    python robodojo/kp_insert.py --stop-after align

Control: every cycle a fresh left-wrist image + joints -> server -> prong-tip position / orientation error relative to
the seat (station frame) -> a capped correction applied to the last COMMANDED link6 pose (sag-free), about the prong tips
-> damped least-squares IK on the calibrated FK -> streamed at 30 Hz through the student_rollout checks (joint margin,
speed, lead cap, station clearance). Keys: space pause (arms hold), c continue, q quit (arms hold).
Phases: approach (tips 35 mm above the seat) -> align (10 mm, < 1 mm / 1.5 deg) -> insert (2 mm steps down to 17 mm below
the top; stops at contact = the arm lags the command by > 6 mm) -> release (open left gripper) -> lift 6 cm.

2026-11-11 (after three runs stopped with "IK 未收敛" mid-approach): the IK keeps the joint bounds (5 deg margin), so a
command is exactly the pose the next correction starts from; approach/align may take a partial step at a bound and stop
after STALL_CYCLES without progress. Before the first move, reach_check() tests whether the hover / align / seated poses
are reachable with the measured grasp (both symmetric charger orientations) and stops with a diagnosis if not. Cause of
those runs: the charger sat 17 deg tilted about the jaw axis in the left gripper after the handover; the align pose then
needs J4 -104..-117 deg (limit -85) or, turned 180 deg, J6 165 deg (limit 120): unreachable wherever the strip stands.

2026-11-11 22:xx (T017, after 22:05/22:08: aligned per the script, the charger stopped ~10 mm off the hole, +x station):
--tilt straight turned KPNet's charger about an assumed grasp centre (link6 + 0.13 m), 52-56 mm above the measured
charger point; with KPNet's (wrong) 12 deg tilt that moved the charger -10..-11 mm in x on paper. It now turns about
the measured charger point (--straight-pivot charger; KPNet's lateral position is well constrained in the end-on view,
its tilt is not); recomputed on the logged runs the tips were at +9.4..+11.7 mm x. --target-shift-mm moves the target
by a fixed amount for what remains. Defaults come from configs/real_run.yaml (kp_insert section, run_config.py).
With --human the end of the insertion (contact / estimated depth reached) is the operator's call: seated / push 2 mm /
lift and re-align / not inserted.
--auto (auto_run.py, 11-11 23:xx): routine decisions take the defaults (old strip lock: use it; reach check: go on (T031: never
turned 180 deg in the hand: the equivalent two-pin seat needing the least joint motion, followed continuously; with the Astra referee it decides when neither is reachable); IK at the limits: nearest pose; stalled at the limits: go on to the
next phase). The operator only judges the insertion and answers abnormal events (clearance, travel limit, no vision);
at the end it asks once whether to open the gripper and lift (auto_run then takes both arms HOME).
"""
from __future__ import annotations

import argparse
import io
import json
import math
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (str(HERE.parent), str(HERE.parent / "src"), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
from student_rollout import (GRIPS, PUBLISH_HZ, Keys, Kin, NodeLink, TickFilter, eva_running)  # noqa: E402

STRIP_FILE = HERE / "run" / "kp_strip.json"
L = np.arange(6)            # left arm joints in q14
LG = GRIPS[0]               # left gripper index (1 = open)
ARMS = np.r_[0:6, 7:13]     # both arms' joints in q14 (stream() counts its steps over these)
# T026: bound by --arm in main() (_bind); defaults = the left hand as in kp_insert.py
ARM, ARM_CN, CAM, OJ, OG = "left", "左", "cam_left_wrist", np.arange(7, 13), GRIPS[1]
STRIP_FILES = {"left": HERE / "run" / "kp_strip.json", "right": HERE / "run" / "kp_strip_right.json"}
URLS = {"left": "http://127.0.0.1:26530", "right": "http://127.0.0.1:26532"}


def _bind(arm):
    global ARM, ARM_CN, CAM, L, LG, OJ, OG, STRIP_FILE
    ARM, ARM_CN, CAM = arm, {"left": "左", "right": "右"}[arm], f"cam_{arm}_wrist"
    L, OJ = (np.arange(6), np.arange(7, 13)) if arm == "left" else (np.arange(7, 13), np.arange(6))
    LG, OG = (GRIPS[0], GRIPS[1]) if arm == "left" else (GRIPS[1], GRIPS[0])
    STRIP_FILE = STRIP_FILES[arm]

# ------------------------------------------------------------------ calibrated FK / IK (X5A.urdf joint1..6, numpy only)
_URDF = [((0, 0, 0.0605), (0, 0, 0), (0, 0, 1)), ((0.02, 0, 0.04), (0, 0, 0), (0, 1, 0)),
         ((-0.264, 0, 0), (3.1416, 0, 0), (0, 1, 0)), ((0.245, 0, -0.056), (0, 0, 0), (0, 1, 0)),
         ((0.06775, 0.0005, -0.0865), (0, 0, 0), (0, 0, 1)), ((0.02895, 0, 0.0865), (-3.1416, 0, 0), (1, 0, 0))]


def skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


def expr(w):
    th = np.linalg.norm(w)
    if th < 1e-12: return np.eye(3)
    K = skew(w / th); return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def logr(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1); th = math.acos(c)
    if th < 1e-9: return np.zeros(3)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th > math.pi - 1e-4:   # near pi: axis from the symmetric part
        A = (R + np.eye(3)) / 2; ax = A[np.argmax(np.diag(A))]; ax = ax / np.linalg.norm(ax); return ax * th
    return v * th / (2 * math.sin(th))


def rpy(r):
    cx, sx, cy, sy, cz, sz = math.cos(r[0]), math.sin(r[0]), math.cos(r[1]), math.sin(r[1]), math.cos(r[2]), math.sin(r[2])
    return (np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
            @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]))


_CHAIN = []
for xyz, r, ax in _URDF:
    A = np.eye(4); A[:3, :3] = rpy(r); A[:3, 3] = xyz; _CHAIN.append((A, np.array(ax, float)))


def fk(q, dq):
    T = np.eye(4)
    for k, (A, ax) in enumerate(_CHAIN):
        B = np.eye(4); B[:3, :3] = expr(ax * (q[k] + dq[k])); T = T @ A @ B
    return T


def inv(T):
    Ti = np.eye(4); Ti[:3, :3] = T[:3, :3].T; Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]; return Ti


def ik(T_goal, q0, dq, iters=60, lam=0.02, lo=None, hi=None):
    """Damped least squares, base frame; returns (q, pos err m, rot err rad). lo / hi: joint bounds kept on every
    iteration (projected DLS), so the result is what the arm can be commanded to. Without them (2026-11-11) a goal
    beyond J4's limit came back with J4 past it; the TickFilter then clipped J4 while J2/J3 kept the values that
    assumed it, and every later correction started from that wrong pose: the arm ran ~10 cm off and IK failed."""
    q = np.asarray(q0, float).copy()
    if lo is not None: q = np.clip(q, lo, hi)
    for _ in range(iters):
        T = fk(q, dq); e = np.r_[T_goal[:3, 3] - T[:3, 3], logr(T_goal[:3, :3] @ T[:3, :3].T)]
        if np.linalg.norm(e[:3]) < 2e-5 and np.linalg.norm(e[3:]) < 2e-4: break
        J = np.zeros((6, 6)); eps = 1e-6
        for j in range(6):
            qp = q.copy(); qp[j] += eps; Tp = fk(qp, dq)
            J[:3, j] = (Tp[:3, 3] - T[:3, 3]) / eps; J[3:, j] = logr(Tp[:3, :3] @ T[:3, :3].T) / eps
        if lo is not None:   # a joint at a bound that the step would push further out takes no part in the step
            dq_try = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(6), e)
            stuck = ((q <= lo + 1e-9) & (dq_try < 0)) | ((q >= hi - 1e-9) & (dq_try > 0))
            J[:, stuck] = 0.0
        q = q + J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(6), e)
        if lo is not None: q = np.clip(q, lo, hi)
    T = fk(q, dq)
    return q, float(np.linalg.norm(T_goal[:3, 3] - T[:3, 3])), float(np.linalg.norm(logr(T_goal[:3, :3] @ T[:3, :3].T)))


def joint_bounds(limits, margin, q_now):
    """The TickFilter's bounds: margin inside the official limits; a joint already in the band may stay there."""
    return np.minimum(limits[:, 0] + margin, q_now), np.maximum(limits[:, 1] - margin, q_now)


IK_TOL_M, IK_TOL_RAD = 1e-3, 5e-3
PARTIAL_M, PARTIAL_RAD = 0.015, math.radians(6.0)   # approach / align: a bounded step may miss by this much
STALL_CYCLES = 10                                    # partial steps in a row without progress -> stop
# extra IK starts for the reachability check: the current pose plus wrist / elbow variations (other branches)
_SEED_OFFSETS_DEG = [(0, 0, 0, 0, 0, 0), (0, 0, 0, 30, 0, 0), (0, 0, 0, 0, 30, 0), (0, 0, 0, 0, -30, 0),
                     (0, 0, 0, 0, 0, 60), (0, 0, 0, 0, 0, -60), (0, 20, 20, 0, 0, 0), (0, -20, -20, 0, 0, 0),
                     (0, 15, 30, 30, 0, 0)]


def reach_check(T_SB, DQ, q6, r, heights, lo_lim, hi_lim):
    """Is the charger pose of this measurement's targets reachable within the joint bounds? For each target height
    (tips this far above the seat along the strip normal, orientation error fully corrected) and the
    equivalent seats of the two-pin charger (KPNet's reading and the same seat turned 180 deg about the strip normal): the limit-aware IK
    solution nearest to the current joints, or None. Also the in-hand tilt (prong axis vs gripper axis) and, per
    target, the joints an unbounded solution would need (diagnosis)."""
    tips, seat, n, rv = (np.array(r[k], float) for k in ("tips_station_m", "seat_station_m", "strip_normal_station",
                                                          "rot_err_station_rotvec"))
    T_meas = T_SB @ fk(q6, DQ)
    prong_now = expr(-rv) @ (-n)                    # the prongs point along -n once seated
    tilt = math.degrees(math.acos(np.clip(prong_now @ T_meas[:3, 0], -1, 1)))
    lo, hi = lo_lim, hi_lim
    out = dict(tilt_deg=round(tilt, 1), options={})
    # T031 (2026-11-14): no automatic "flip when unreachable" any more. The two orientations checked are the two
    # equivalent SEATS of the symmetric two-pin charger (the seat turned 180 deg about the strip normal): KPNet reports the
    # yaw in (-90, 90], so near +-90 deg its sign jumps from frame to frame. The insertion uses the equivalent that needs
    # the least wrist motion and then follows it continuously (sym_pick), so the charger is never twisted in the hand.
    for orient, R in (("measured", expr(rv)), ("symmetric", expr(n * math.pi) @ expr(rv))):
        res = {}
        for name, h in heights.items():
            Tn = np.eye(4); Tn[:3, :3] = R; Tn[:3, 3] = seat + n * h - R @ tips
            Tg = inv(T_SB) @ Tn @ T_meas
            best = None
            for off in _SEED_OFFSETS_DEG:
                q, ep, er = ik(Tg, np.clip(q6 + np.radians(off), lo, hi), DQ, iters=150, lo=lo, hi=hi)
                if ep < IK_TOL_M and er < IK_TOL_RAD:
                    d = float(np.abs(q - q6).max())
                    if best is None or d < best[1]: best = (q, d)
            q_free, ep_f, er_f = ik(Tg, q6, DQ, iters=150)
            res[name] = dict(q=None if best is None else best[0], jump_deg=None if best is None else round(math.degrees(best[1]), 1),
                             unbounded_q_deg=np.degrees(q_free).round(1).tolist() if ep_f < IK_TOL_M and er_f < IK_TOL_RAD else None)
        out["options"][orient] = res
    return out


def sym_alt(rv, n):
    """The other equivalent seat of the two-pin charger: the orientation error turned 180 deg about the strip normal."""
    return logr(expr(np.asarray(n, float) * math.pi) @ expr(np.asarray(rv, float)))


def sym_pick(rv, n, ref):
    """T031: of the two equivalent seats (rv, sym_alt(rv, n)) the one closest to ``ref`` (the orientation error used for
    the previous command): KPNet's sign jumps near +-90 deg yaw must not make the controller twist the wrist."""
    rv = np.asarray(rv, float)
    alt = sym_alt(rv, n)
    if ref is None:
        return rv, False
    ref = expr(np.asarray(ref, float))
    d = lambda a: float(np.linalg.norm(logr(expr(a) @ ref.T)))  # noqa: E731
    return (alt, True) if d(alt) < d(rv) else (rv, False)


def straighten(r, q6, T_SB, DQ, pivot="charger"):
    """T017 (2026-11-11): KPNet's in-hand charger ROTATION is unreliable in the end-on left-wrist view (read 12 deg while
    the charger was visibly parallel to the fingers). Replace the prong direction by the gripper axis (link6 x): turn
    the measured charger about the grasp centre (link6 + 0.13 m) so its prongs are parallel to the fingers; KPNet's
    roll about the prongs, the tip position along the axis and the strip are kept.
    pivot "charger" (default since 11-11 22:xx): turn about KPNet's measured charger point (its lateral position is well
    measured end-on); "grasp": the old pivot link6 + 0.13 m, which put the charger ~10 mm off on 11-11 (see the top)."""
    tips, n, rv = (np.array(r[k], float) for k in ("tips_station_m", "strip_normal_station", "rot_err_station_rotvec"))
    T = T_SB @ fk(q6, DQ); x6 = T[:3, 0]
    c = np.array(r["charger_station_m"], float) if pivot == "charger" else T[:3, 3] + 0.13 * x6
    prong = expr(-rv) @ (-n)
    ax = np.cross(prong, x6); s = np.linalg.norm(ax); ang = math.atan2(s, float(prong @ x6))
    Rc = np.eye(3) if s < 1e-9 else expr(ax / s * ang)
    r = dict(r); r["tilt_kpnet_deg"] = round(math.degrees(ang), 1)
    r["tips_station_m"] = (c + Rc @ (tips - c)).tolist()
    r["rot_err_station_rotvec"] = logr(expr(rv) @ Rc.T).tolist()
    return r


def clamp_norm(v, m):
    n = np.linalg.norm(v); return v if n <= m or n == 0 else v * (m / n)


# ------------------------------------------------------------------ vision client
class Vision:
    def __init__(self, url, timeout=5.0):
        self.url, self.timeout = url.rstrip("/"), timeout

    def get(self):
        with urllib.request.urlopen(self.url + "/", timeout=self.timeout) as r:
            return json.loads(r.read())

    def post(self, path, data: bytes, ctype="application/octet-stream"):
        req = urllib.request.Request(self.url + path, data=data, method="POST", headers={"Content-Type": ctype})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def frame(self, path, rgb, q6):
        import cv2
        ok, jpg = cv2.imencode(".jpg", np.ascontiguousarray(rgb[:, :, ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 95])
        buf = io.BytesIO(); np.savez(buf, jpg=np.frombuffer(jpg.tobytes(), np.uint8), q=np.asarray(q6, np.float64))
        return self.post(path, buf.getvalue())


# ------------------------------------------------------------------ main
def lock_strip(a, vis, node) -> int:
    vis.post("/reset", b"")
    t_end = time.monotonic() + a.lock_seconds; info = {}
    while time.monotonic() < t_end:
        q, fault, images = node.wait_fresh(time.monotonic(), 0.5)
        info = vis.frame("/acquire", images[CAM], q[L])
        print(f"  strip: frame {'ok' if info.get('frame_ok') else '--'} gangs {info.get('n_gangs')} | locked {info.get('locked')} "
              f"n {info.get('n_frames')} spread {info.get('spread_mm')} mm", flush=True)
        if info.get("locked") and info.get("n_frames", 0) >= a.lock_frames: break
    s = vis.post("/get_strip", b"")
    if s["T"] is None:
        print(f"插排未锁定: {ARM_CN}腕相机需看到插排至少两片插座(例如两臂在 HOME)。"); return 1
    STRIP_FILE.parent.mkdir(parents=True, exist_ok=True)
    STRIP_FILE.write_text(json.dumps(dict(t=time.time(), arm=ARM, **s)))
    print(f"插排已锁定 -> {STRIP_FILE}: {s['info']}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=("left", "right"), default="left", help="T026: the inserting hand (holds the charger)")
    ap.add_argument("--url", default=None, help="T026: KPNet instance of that wrist (default left 26530 / right 26532)")
    ap.add_argument("--obs-endpoint", default="tcp://127.0.0.1:5555")
    ap.add_argument("--action-endpoint", default="tcp://127.0.0.1:5556")
    ap.add_argument("--eva-config", default=str(HERE / "configs" / "x5_vr.py"))
    ap.add_argument("--out", default=str(HERE / "data" / "kp_insert"))
    ap.add_argument("--lock-strip", action="store_true", help="lock the strip pose from the inserting wrist view (no motion)")
    ap.add_argument("--lock-seconds", type=float, default=6.0); ap.add_argument("--lock-frames", type=int, default=10)
    ap.add_argument("--strip-max-age-min", type=float, default=120.0)
    ap.add_argument("--stop-after", choices=("approach", "align", "insert", "release"), default="release")
    ap.add_argument("--hover-hi-mm", type=float, default=35.0); ap.add_argument("--hover-lo-mm", type=float, default=10.0)
    ap.add_argument("--align-tol-mm", type=float, default=1.0); ap.add_argument("--align-tol-deg", type=float, default=1.5)
    ap.add_argument("--insert-depth-mm", type=float, default=17.0, help="tips below the strip top at the end (prongs 15 mm)")
    ap.add_argument("--seated-mm", type=float, default=10.0, help="tips at least this deep = seated")
    ap.add_argument("--desc-mm", type=float, default=2.0, help="descent per insert cycle")
    ap.add_argument("--contact-mm", type=float, default=6.0, help="arm lags the command along the strip normal -> contact")
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--max-travel-m", type=float, default=0.25, help="max link6 distance from the start pose")
    ap.add_argument("--max-vel", type=float, default=0.4, help="rad/s per joint")
    ap.add_argument("--margin-deg", type=float, default=5.0)
    ap.add_argument("--settle", type=float, default=0.25, help="s after each move before the next image")
    ap.add_argument("--lift-mm", type=float, default=60.0)
    ap.add_argument("--assume-straight", action="store_true",
                    help="T017: ignore KPNet's in-hand tilt, take the prongs parallel to the left gripper axis (= --tilt straight)")
    ap.add_argument("--tilt", choices=("kpnet", "straight", "ask"), default="kpnet",
                    help="T017: in-hand tilt model: KPNet's reading, prongs parallel to the gripper, or ask the operator"
                         " at the first measurement (shows both and their reachability)")
    ap.add_argument("--human", action="store_true",
                    help="T017: the operator decides: every check that would stop the run (old strip lock, gripper"
                         " opening, reachability, clearance, IK at the limits, travel, stall, jam, no vision) asks instead")
    ap.add_argument("--no-grip-check", action="store_true", help="T017: do not require the inserting gripper to look closed")
    ap.add_argument("--auto", action="store_true",
                    help="T017 auto_run: routine decisions take the defaults; the operator judges the insertion, answers"
                         " abnormal events and is asked at the end whether to open the gripper and lift (implies --human)")
    ap.add_argument("--right-away", "--giver-away", dest="right_away", action="store_true",
                    help="first open the OTHER (giving) gripper and take that arm to HOME (T026: --giver-away; the name is kept)")
    ap.add_argument("--target-shift-mm", type=float, nargs=3, default=[0.0, 0.0, 0.0], metavar=("X", "Y", "Z"),
                    help="T017: move the prong-tip target by this much, station frame (x forward / away from the robot,"
                         " y left, z up), every phase")
    ap.add_argument("--straight-pivot", choices=("charger", "grasp"), default="charger",
                    help="T017: --tilt straight turns the charger about its measured point (charger) or link6+0.13 m (grasp, old)")
    import run_config
    try:
        cfg_used = run_config.apply_to_parser(ap, "kp_insert", special={"target_shift_mm": run_config.xyz})
    except run_config.ConfigError as e:
        print(e); return 2
    a = ap.parse_args(argv)
    if a.auto:
        a.human = True
    _bind(a.arm)
    a.url = a.url or URLS[a.arm]
    if a.arm == "right" and not any(x.startswith("--target-shift-mm") for x in (argv if argv is not None else sys.argv[1:])):
        try:   # the pipeline's real-world right-hand target (mirror_run.yaml), not the left one from real_run.yaml
            from pipeline import worlds
            a.target_shift_mm = [float(v) for v in worlds.make("real").target_shift_mm(1)]
        except Exception as e:  # noqa: BLE001
            print(f"右手插的目标偏置读不到（{e}）：用 --target-shift-mm X Y Z 给出"); return 2
    SHIFT = np.array(a.target_shift_mm, float) / 1000.0
    print(f"配置: {run_config.PATH}" + ("（文件不存在，全部用默认值）" if not run_config.PATH.is_file() else
                                       f"（kp_insert 一节 {len(cfg_used)} 项）" if cfg_used else "（没有 kp_insert 一节，用默认值）"))
    print(f"插入目标偏置: x {a.target_shift_mm[0]:+.1f} / y {a.target_shift_mm[1]:+.1f} / z {a.target_shift_mm[2]:+.1f} mm"
          f"（站坐标系: x+ 远离机器人, y+ 往左, z+ 往上）| 平行模型转轴: {a.straight_pivot}")

    vis = Vision(a.url)
    info = vis.get()
    print(f"vision: {info['model']['ckpt'].split('/')[-1]} | {info['calib']} | {a.url} {info.get('arm', 'left')} wrist | 插入手 {ARM_CN}")
    if info.get("arm", "left") != a.arm or f"{a.arm}_arm" not in info:
        print(f"KPNet {a.url} 是 {info.get('arm', 'left')} 腕实例，插入手是 {a.arm}：不开始"); return 2
    T_SB = np.array(info[f"{a.arm}_arm"]["T_station_base"]); DQ = np.array(info[f"{a.arm}_arm"]["dq_rad"])

    if a.lock_strip:
        node = NodeLink(a.obs_endpoint, None)
        try:
            node.wait_ready(); return lock_strip(a, vis, node)
        finally:
            node.close()

    if eva_running():
        print("EVA 客户端在运行(它和本脚本向同一个硬件节点发指令)。先停: bash robodojo/stop_stack.sh"); return 2
    if not STRIP_FILE.exists():
        print(f"没有插排锁定({STRIP_FILE})。先运行: python robodojo/kp_insert_arm.py --arm {ARM} --lock-strip"); return 2
    age_min = (time.time() - json.loads(STRIP_FILE.read_text())["t"]) / 60
    if age_min > a.strip_max_age_min:
        if not a.human:
            print(f"插排锁定是 {age_min:.0f} 分钟前的。先运行: python robodojo/kp_insert_arm.py --arm {ARM} --lock-strip"); return 2
        if a.auto:
            print(f"插排锁定是 {age_min:.0f} 分钟前的，照用（--auto）。")
        elif input(f"插排锁定是 {age_min:.0f} 分钟前的(超过 {a.strip_max_age_min:.0f})。u = 照用 / 回车 = 退出: ").strip() != "u":
            return 2
    strip = json.loads(STRIP_FILE.read_text())
    vis.post("/reset", b""); vis.post("/set_strip", json.dumps(dict(T=strip["T"])).encode(), "application/json")
    print(f"插排: {strip['info']} ({(time.time() - strip['t']) / 60:.0f} min ago)")

    from examples.hardware.arx_x5.robot import ARX_X5_ARM_JOINT_LIMITS
    print("loading clearance FK (~10 s) ...", flush=True)
    kin = Kin(a.eva_config)
    tick = TickFilter(ARX_X5_ARM_JOINT_LIMITS, math.radians(a.margin_deg), a.max_vel / PUBLISH_HZ)
    run = HERE / "data" / "kp_insert" / time.strftime("%Y%m%d_%H%M%S"); (run / "img").mkdir(parents=True, exist_ok=True)
    ev = open(run / "events.jsonl", "a")

    def log(kind, **f):
        ev.write(json.dumps(dict(t=time.time(), kind=kind, **{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in f.items()})) + "\n"); ev.flush()

    node = NodeLink(a.obs_endpoint, a.action_endpoint)
    try:
        node.wait_ready()
        q, _, fault, _, _ = node.snapshot()
        if fault: print(f"硬件节点报错: {fault}"); return 1
        g = q[LG]
        if not (0.08 < g < 0.75) and not a.no_grip_check:
            if not a.human:
                print(f"{ARM_CN}夹爪开度 {g:.2f}: 看起来没有夹住充电器(夹住约 0.42)。"); return 1
            if a.auto:
                print(f"{ARM_CN}夹爪开度 {g:.2f}，看起来没有夹住充电器，照样继续（--auto）。")
            elif input(f"{ARM_CN}夹爪开度 {g:.2f}，看起来没有夹住充电器(夹住约 0.42)。c = 照样继续 / 回车 = 退出: ").strip() != "c":
                return 1
        kin.violations(q, q, q)
        vis.post("/reset_hold", b"")
        last = q.copy(); last[LG] = 0.0                           # keep the inserting gripper closed
        last[OG] = 1.0 if q[OG] > 0.8 else q[OG]
        start_l6 = (T_SB @ fk(q[L], DQ))[:3, 3]
        log("start", q=q, strip=strip, args=vars(a), arm=ARM, script="kp_insert_arm")

        no_clear = False

        def stream(q_goal14, min_time=0.3) -> bool:
            nonlocal last, no_clear
            steps = max(int(math.ceil(np.abs((q_goal14 - last)[ARMS]).max() / tick.max_step)), int(min_time * PUBLISH_HZ), 1)
            start = last.copy()
            for k in range(1, steps + 1):
                if keys.quit.is_set(): return False
                while keys.pause.is_set() and not keys.quit.is_set(): time.sleep(0.05)
                qm, _, fault, _, _ = node.snapshot()
                if fault: print(f"\n硬件故障: {fault}"); keys.quit.set(); return False
                tgt = start + (q_goal14 - start) * (k / steps)
                cmd, notes = tick.apply(tgt, qm, last)
                viol = [] if no_clear else kin.violations(cmd, qm, last)
                if viol:
                    print(f"\n避障检查不通过: {viol}"); log("clearance", viol=[list(v) for v in viol])
                    if a.human and ask("  a = 本次运行关闭避障检查并继续 / q = 停止(臂保持)", "aq") == "a":
                        no_clear = True; log("human", what="clearance_off")
                    else:
                        keys.quit.set(); return False
                node.publish(cmd); last = cmd
                time.sleep(1.0 / PUBLISH_HZ)
            return True

        def move_link6(T_new_S, partial=False):
            """IK within the joint bounds -> stream. Returns 'ok', 'partial' (partial=True: the bounded solution misses
            this cycle's small step by < PARTIAL_*; the next cycle re-plans from that true pose) or False."""
            lo, hi = joint_bounds(ARX_X5_ARM_JOINT_LIMITS, tick.margin, last[L])
            q_t, ep, er = ik(inv(T_SB) @ T_new_S, last[L], DQ, lo=lo, hi=hi)
            status = "ok"
            if ep > IK_TOL_M or er > IK_TOL_RAD:
                at = [f"J{j + 1} {math.degrees(q_t[j]):.1f}" for j in range(6) if min(q_t[j] - lo[j], hi[j] - q_t[j]) < 1e-3]
                if partial and ep < PARTIAL_M and er < PARTIAL_RAD:
                    status = "partial"
                    print(f"  [限位: {', '.join(at) or '-'}]", end="", flush=True)
                else:
                    print(f"\nIK 在关节限位内到不了这一步的目标 (差 {ep*1000:.1f} mm / {math.degrees(er):.2f} deg"
                          + (f"; 到限位的关节: {', '.join(at)} deg" if at else "") + "), 臂保持当前位置")
                    log("ik_fail", err_mm=ep * 1000, err_deg=math.degrees(er), q_deg=np.degrees(q_t), at_limit=at,
                        goal_link6_station=T_new_S)
                    if a.auto:
                        print("  （自动）用限位内最接近的位姿继续")
                    elif not (a.human and ask("  c = 用限位内最接近的位姿继续 / q = 停止(臂保持)", "cq") == "c"):
                        return False
                    log("human", what="ik_fail_continue"); status = "partial" if partial else "ok"
            if np.linalg.norm((T_SB @ fk(q_t, DQ))[:3, 3] - start_l6) > a.max_travel_m:
                print(f"\n超出最大行程 {a.max_travel_m * 100:.0f} cm")
                if not (a.human and ask("  c = 本次运行取消行程限制并继续 / q = 停止(臂保持)", "cq") == "c"):
                    return False
                a.max_travel_m = float("inf"); log("human", what="travel_limit_off")
            goal = last.copy(); goal[L] = q_t
            return status if stream(goal) else False

        nrm_last = np.array([0.0, 0.0, 1.0]); touched = False; T_align_end = None
        checked = False                 # reachability checked on the first measurement (T031: no 180 deg flip any more)
        sym_ref = None                  # T031: orientation error used for the last command (two-pin seat continuity)
        reach_info = None               # T031: KPNet's solution + the reachability numbers, handed to the Astra referee
        tilt_mode = "straight" if a.assume_straight else a.tilt

        def release_lift() -> bool:
            """open the left gripper, wait 1 s, lift lift_mm along the strip normal (3 IK steps)"""
            goal = last.copy(); goal[LG] = 1.0
            if not stream(goal, min_time=1.0): return False
            time.sleep(1.0)
            for _ in range(3):
                T_c = T_SB @ fk(last[L], DQ); T_c[:3, 3] += nrm_last * (a.lift_mm / 3000)
                if not move_link6(T_c): return False
            log("released"); return True

        def adjust(r, q6, mode):
            """the tilt model (straight: prongs parallel to the gripper) and the target shift, applied to one measurement"""
            if mode == "straight":
                r = straighten(r, q6, T_SB, DQ, a.straight_pivot)
            if SHIFT.any():
                r = dict(r); r["seat_station_m"] = (np.array(r["seat_station_m"], float) + SHIFT).tolist()
            return r

        _judge = None   # T029: Astra referee, only when the framework set ROBODOJO_JUDGE (otherwise the operator, as before)
        try:
            import astra_judge as _aj
            _judge = _aj.from_env("plug")
            if _judge is not None:
                _judge.grab = lambda: {c: node.image_obs(c)[0] for c in ("cam_high", CAM)}
                print("Astra 裁判：插好了吗 / 张爪归零 / 重试等提问先由 Astra 回答（按选项键 = 你来答，空格 = 不等它）", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"(Astra 裁判没起来，照常问人: {e})", flush=True)

        def _facts():
            f = {"inserting_hand": ARM}
            for name, fn in (("phase", lambda: phase), ("tip_below_strip_top_mm", lambda: round(-h * 1000, 1)),
                             ("lateral_error_mm", lambda: round(float(np.linalg.norm(lat_err)) * 1000, 1)),
                             ("descended_from_aligned_mm", lambda: round(travel * 1000, 1)), ("retries", lambda: retries),
                             ("contact", lambda: contact >= 2), ("result_so_far", lambda: res),
                             ("kpnet_reach", lambda: reach_info)):
                try:
                    f[name] = fn()
                except Exception:  # noqa: BLE001  (not measured yet)
                    pass
            return f

        def ask(prompt, choices):
            """--human: the operator answers with one key (Keys raw mode); q always means stop, arms hold.
            T029: with the referee, the known questions go to Astra first (astra_judge.kp_ask); the rest stay human."""
            if _judge is not None:
                k = _aj.kp_ask(_judge, prompt, choices, keys, _judge.cams, _facts(), lambda: keys.ask(prompt, choices))
            else:
                k = keys.ask(prompt, choices)
            log("human", prompt=prompt, answer=k)
            return k
        stall_best, stall = None, 0     # progress while bounded IK steps are partial (a joint at its bound)
        n = 0; miss = 0; phase = "approach"; ok_count = 0; retries = 0; h_cmd = None; contact = 0; res = "?"
        with Keys() as keys:
            print("开始 (space 暂停 / c 继续 / q 退出)", flush=True)
            if a.right_away:
                # after the handover the right (giver) arm is next to the left one: open it and take it straight to HOME
                from student_rollout import home_pose
                goal = last.copy(); goal[OJ] = home_pose()[OJ]; goal[OG] = 1.0
                print(f"{'右' if ARM == 'left' else '左'}臂（递出手）张开并回 HOME({ARM_CN}臂保持夹住充电器)...", flush=True)
                if not stream(goal, min_time=1.5):
                    print("递出手回 HOME 被中止(避障/按键), 停止。"); log("end", result="right_away_failed"); return 1
                log("right_away_done", q=node.snapshot()[0])
                start_l6 = (T_SB @ fk(last[L], DQ))[:3, 3]
            while not keys.quit.is_set():
                while keys.pause.is_set() and not keys.quit.is_set(): time.sleep(0.05)
                if keys.quit.is_set(): break
                if phase == "release":
                    if release_lift():
                        print(f"\n已松手并抬起。{ARM_CN}臂保持在当前位置。"); res = "released"
                    break
                time.sleep(a.settle)
                qm, fault, images = node.wait_fresh(time.monotonic(), 0.5)
                if fault: print(f"硬件故障: {fault}"); res = "hardware_fault"; break
                t0 = time.monotonic(); r = vis.frame("/measure", images[CAM], qm[L]); lat = time.monotonic() - t0
                n += 1
                if n % 2 == 0:
                    import cv2
                    cv2.imwrite(str(run / "img" / f"{n:04d}.jpg"), images[CAM][:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 80])
                log("measure", n=n, phase=phase, q=qm, last=last, r={k: v for k, v in r.items() if k not in ("uv", "vis")}, latency=lat)
                if not r.get("ok"):
                    miss += 1
                    print(f"\r[{n}] {phase}: 无测量 ({r.get('why')}, 连续 {miss})        ", end="", flush=True)
                    if miss > 15:
                        print("\n连续 15 帧没有测量 (臂保持)")
                        if a.human and ask("  w = 继续等 / q = 停止", "wq") == "w":
                            miss = 0; continue
                        res = "no_vision"; break
                    continue
                miss = 0
                if tilt_mode != "ask":
                    r = adjust(r, qm[L], tilt_mode)
                if not checked:
                    # before the first move: are the hover / align / seated poses reachable within the joint limits?
                    checked = True
                    lo_c, hi_c = joint_bounds(ARX_X5_ARM_JOINT_LIMITS, tick.margin, qm[L])
                    heights = {"hover": a.hover_hi_mm / 1000, "align": a.hover_lo_mm / 1000, "seated": -a.insert_depth_mm / 1000}
                    okf = lambda rc: {o: all(v["q"] is not None for v in rc["options"][o].values()) for o in rc["options"]}

                    def need_txt(rc, o):
                        need = rc["options"][o]["align"]["unbounded_q_deg"]; lim = np.degrees(np.c_[lo_c, hi_c])
                        if need is None: return "无界解也不收敛"
                        over = [f"J{j + 1} 需 {need[j]:.1f} (允许 {lim[j, 0]:.0f}..{lim[j, 1]:.0f})" for j in range(6)
                                if not lim[j, 0] - 0.05 <= need[j] <= lim[j, 1] + 0.05]
                        return "; ".join(over) or "各关节在限位内"

                    def pick_seat(rc):
                        """T031: the equivalent seat (KPNet's reading or the same seat turned 180 deg about the strip
                        normal) whose targets are all reachable with the least wrist / joint motion; None if neither."""
                        ok = okf(rc)
                        cand = [(max(v["jump_deg"] for v in rc["options"][o].values()), o) for o in rc["options"] if ok[o]]
                        return min(cand)[1] if cand else None

                    def desc(rc):
                        s = pick_seat(rc)
                        if s is None:
                            return f"两种等价插法都不可达(按读数: {need_txt(rc, 'measured')}; 对称: {need_txt(rc, 'symmetric')})"
                        j = max(v["jump_deg"] for v in rc["options"][s].values())
                        return f"可达，用{'KPNet 读数的朝向' if s == 'measured' else '对称的等价插法(KPNet 偏航读数在 ±90° 附近正负号跳)'}，关节最大变化 {j:.0f} 度"
                    if tilt_mode == "ask":
                        r_s = adjust(r, qm[L], "straight"); r = adjust(r, qm[L], "kpnet")
                        rc_k = reach_check(T_SB, DQ, qm[L], r, heights, lo_c, hi_c)
                        rc_s = reach_check(T_SB, DQ, qm[L], r_s, heights, lo_c, hi_c)
                        print(f"\nKPNet 测得插脚相对夹爪轴倾斜 {rc_k['tilt_deg']:.1f} 度"
                              f"（{ARM_CN}腕相机正对充电器尾部，这个读数可能偏十几度，11-11 20:19 实测平行时读 12 度）")
                        print(f"  按 KPNet 读数: {desc(rc_k)}")
                        print(f"  按平行于夹爪: {desc(rc_s)}")
                        k = ask("  你看充电器和夹爪平行吗? p = 按平行处理 / k = 按 KPNet 读数 / q = 停止(臂保持)", "pkq")
                        if k == "q": res = "stopped_by_human"; break
                        tilt_mode = "straight" if k == "p" else "kpnet"
                        log("tilt_choice", mode=tilt_mode, kpnet_tilt_deg=rc_k["tilt_deg"])
                        r, rc = (r_s, rc_s) if tilt_mode == "straight" else (r, rc_k)
                    else:
                        rc = reach_check(T_SB, DQ, qm[L], r, heights, lo_c, hi_c)
                    ok_o = okf(rc)
                    log("reach_check", tilt_deg=rc["tilt_deg"], tilt_mode=tilt_mode, reachable=ok_o, options={
                        o: {k: dict(v, q=None if v["q"] is None else np.degrees(v["q"]).round(1).tolist()) for k, v in rc["options"][o].items()}
                        for o in rc["options"]})
                    print(f"\n可达性预检({'按平行' if tilt_mode == 'straight' else '按 KPNet'}): 倾斜 {rc['tilt_deg']:.1f} 度 | {desc(rc)}")
                    # T031 (2026-11-14, user): no "unreachable -> turn 180" decision any more. The two orientations are the
                    # two equivalent seats of the symmetric two-pin charger; the one needing the least joint motion is
                    # used and then followed continuously (sym_pick below), so the wrist is never twisted toward a
                    # 90/180 deg target. KPNet's solution and the numbers go to the Astra referee (facts.kpnet_reach).
                    seat_o = pick_seat(rc)
                    sym_ref = None if seat_o is None else (np.array(r["rot_err_station_rotvec"], float) if seat_o == "measured"
                                                           else sym_alt(r["rot_err_station_rotvec"], r["strip_normal_station"]))
                    _off = np.array(r["tips_station_m"], float) - np.array(r["seat_station_m"], float)
                    reach_info = dict(
                        tilt_vs_gripper_deg=rc["tilt_deg"], tilt_model=tilt_mode,
                        kpnet_tilt_deg=r.get("tilt_kpnet_deg"), kpnet_yaw_err_deg=r.get("yaw_err_deg"),
                        tips_minus_seat_station_mm=(_off * 1000).round(1).tolist(),
                        rot_err_deg=round(math.degrees(float(np.linalg.norm(np.array(r["rot_err_station_rotvec"], float)))), 1),
                        charger_keypoints=r.get("n_charger"), strip_keypoints=r.get("n_strip"),
                        seat_used=seat_o, reachable_all=seat_o is not None,
                        seats={o: {k: dict(height_above_seat_mm=round(heights[k] * 1000, 1), reachable=v["q"] is not None,
                                           joint_jump_deg=v["jump_deg"], unbounded_ik_q_deg=v["unbounded_q_deg"])
                                   for k, v in rc["options"][o].items()} for o in rc["options"]},
                        joint_bounds_deg=np.degrees(np.c_[lo_c, hi_c]).round(1).tolist(),
                        out_of_bounds=None if seat_o is not None else {o: need_txt(rc, o) for o in rc["options"]})
                    log("kpnet_reach", **reach_info)
                    if seat_o is None:
                        sym_ref = np.array(r["rot_err_station_rotvec"], float)
                        if _judge is not None:
                            k = ask("  可达性：按 KPNet 解算，两种等价插法的插排目标都超出关节限位（" + need_txt(rc, "measured") + "）。"
                                    "c = 照样继续(到关节限位会停在限位上, 按最接近的位姿往下做) / q = 停止(臂保持)", "cq")
                            if k == "q": res = "stopped_unreachable"; break
                        elif not a.human:
                            print(f"  按这个倾斜模型, 插排目标超出{ARM_CN}臂关节限位, 不动臂, 停止。"); res = "unreachable"; break
                        elif a.auto:
                            print("  照样继续（--auto：到关节限位就停在限位上，按最接近的位姿往下做）。", flush=True)
                        else:
                            k = ask("  c = 照样继续(到关节限位会停在限位上, 再问你) / q = 停止(臂保持)", "cq")
                            if k == "q": res = "stopped_by_human"; break
                tips = np.array(r["tips_station_m"]); seat = np.array(r["seat_station_m"]); nrm = np.array(r["strip_normal_station"])
                rv_raw = np.array(r["rot_err_station_rotvec"]); off = tips - seat; nrm_last = nrm
                rv, sym_used = sym_pick(rv_raw, nrm, sym_ref)   # T031: the equivalent seat closest to the previous one
                sym_ref = rv
                log("used", n=n, tips_m=tips, seat_m=seat, tilt_mode=tilt_mode, sym_seat=sym_used, yaw_raw=r.get("yaw_err_deg"))
                rot_deg = math.degrees(np.linalg.norm(rv))
                lat_err = off - nrm * (off @ nrm); h = float(off @ nrm)
                T_meas = T_SB @ fk(qm[L], DQ); T_cmd = T_SB @ fk(last[L], DQ)
                tips_cmd = (T_cmd @ inv(T_meas) @ np.r_[tips, 1.0])[:3]
                print(f"\r[{n}] {phase:8s} xy {np.linalg.norm(lat_err)*1000:5.1f} mm  h {h*1000:6.1f} mm  rot {rot_deg:5.1f} deg  "
                      f"strip-along/across {r['offset_strip_mm'][0]:6.1f}/{r['offset_strip_mm'][1]:6.1f}  kp {r['n_charger']}  {lat*1000:.0f} ms   ",
                      end="", flush=True)
                if phase in ("approach", "align"):
                    hi = phase == "approach"; h_t = (a.hover_hi_mm if hi else a.hover_lo_mm) / 1000
                    dp = clamp_norm(0.7 * lat_err * -1 + nrm * (h_t - h) * 0.7, 0.010 if hi else 0.003)
                    dr = clamp_norm(0.6 * rv, math.radians(4.0 if hi else 1.5))
                    done = (np.linalg.norm(lat_err) < (0.003 if hi else a.align_tol_mm / 1000) and abs(h - h_t) < (0.004 if hi else 0.002)
                            and rot_deg < (3.0 if hi else a.align_tol_deg))
                    ok_count = ok_count + 1 if done else 0
                    if ok_count >= (2 if hi else 3):
                        print(f"\n{phase} 完成"); log("phase_done", phase=phase, off_mm=off * 1000, rot=rot_deg)
                        if a.stop_after == phase: res = phase; break
                        phase = "align" if hi else "insert"; ok_count = 0; h_cmd = h; contact = 0; T_align_end = T_meas.copy()
                        stall_best, stall = None, 0
                        continue
                elif phase == "insert":
                    lag = float((T_cmd[:3, 3] - T_meas[:3, 3]) @ nrm)       # < 0: commanded below where the arm is
                    contact = contact + 1 if lag < -a.contact_mm / 1000 else 0
                    travel = float((T_align_end[:3, 3] - T_meas[:3, 3]) @ nrm)
                    deep = h <= -a.seated_mm / 1000 and h_cmd <= -a.insert_depth_mm / 1000
                    if a.human and (contact >= 2 or deep):
                        # the operator decides whether the prongs are in (cameras), not the depth estimate
                        extra = ""
                        if contact >= 2 and not touched:
                            touched = True
                            tr = vis.frame("/touch", images[CAM], qm[L])
                            log("touch", r={k: v for k, v in tr.items() if k not in ("uv", "vis")}, travel=travel)
                            if tr.get("ok"):
                                tr = adjust(tr, qm[L], tilt_mode)
                                off_t = np.array(tr["tips_station_m"]) - np.array(tr["seat_station_m"])
                                extra = f"; 按触碰标定横向偏差 {np.linalg.norm(off_t - nrm * (off_t @ nrm)) * 1000:.1f} mm"
                        print(f"\n{'接触（臂落后指令 %.1f mm）' % (-lag * 1000) if contact >= 2 else '到了设定的插入深度'}: "
                              f"估计插脚尖在顶面下 {-h * 1000:.1f} mm, 横向偏差 {np.linalg.norm(lat_err) * 1000:.1f} mm, "
                              f"从对准位置下降 {travel * 1000:.1f} mm{extra}。请看相机画面判断插脚进没进插孔。")
                        k = ask("  插好了吗? y = 插好了 / p = 再往下压 2 mm 再看 / r = 没插进: 抬起 15 mm 重新对准再插"
                                " / n = 没插进: 结束这次(臂保持)", "yprn")
                        if k in ("n", "q"): res = "not_inserted"; log("verdict", inserted=False); break
                        if k == "y":
                            log("verdict", inserted=True)
                            print(f"\n插入完成(人确认): 估计插脚尖在顶面下 {-h * 1000:.1f} mm"); log("seated", h=h, lag=lag, travel=travel, by="human")
                            res = "seated"
                            if a.stop_after == "insert": break
                            phase = "release"; continue
                        if k == "p":
                            T_dn = T_cmd.copy(); T_dn[:3, 3] -= nrm * 0.002
                            if not move_link6(T_dn): break
                            h_cmd = min(h_cmd, h) - 0.002; contact = 0; continue
                        log("jam", h=h, lag=lag, retries=retries, by="human")
                        T_up = T_cmd.copy(); T_up[:3, 3] += nrm * (0.015 - lag)
                        if not move_link6(T_up): break
                        phase = "align"; ok_count = 0; contact = 0; continue
                    if contact >= 2 and not touched:
                        # first contact: assume the tips rest on the strip top -> fixes this grasp's PnP depth bias
                        touched = True
                        tr = vis.frame("/touch", images[CAM], qm[L]); log("touch", r={k: v for k, v in tr.items() if k not in ("uv", "vis")}, travel=travel)
                        if tr.get("ok"):
                            tr = adjust(tr, qm[L], tilt_mode)   # same tilt model + shift as the loop (was raw: 14 mm "off")
                            off_t = np.array(tr["tips_station_m"]) - np.array(tr["seat_station_m"]); lat_t = off_t - nrm * (off_t @ nrm)
                            print(f"\n触碰标定: 深度比例 {tr['depth_scale']:.3f}, 修正后横向偏差 {np.linalg.norm(lat_t)*1000:.1f} mm, 已下降 {travel*1000:.1f} mm")
                            if np.linalg.norm(lat_t) < 0.0025 and travel > 0.010:
                                h = -a.insert_depth_mm / 1000           # in the slot, pushed to the bottom
                            else:
                                retries += 1
                                if retries > a.retries:
                                    if not (a.human and ask(f"  已重试 {a.retries} 次仍没对准插孔。r = 再试 / q = 停止(臂保持)", "rq") == "r"):
                                        res = "jammed"; break
                                    retries = 1
                                print(f"  没对准插孔: 抬起 5 mm 按修正后的偏差重新对准 ({retries}/{a.retries})")
                                T_up = T_cmd.copy(); T_up[:3, 3] += nrm * (0.005 - lag)
                                if not move_link6(T_up): break
                                phase = "align"; ok_count = 0; contact = 0; continue
                        else:
                            print(f"\n触碰标定失败: {tr.get('why')}")
                    if h <= -a.seated_mm / 1000 and (contact >= 2 or h_cmd <= -a.insert_depth_mm / 1000):
                        print(f"\n插入完成: 插脚尖在顶面下 {-h*1000:.1f} mm"); log("seated", h=h, lag=lag, travel=travel); res = "seated"
                        if a.stop_after == "insert": break
                        phase = "release"; continue
                    if contact >= 2:
                        retries += 1; print(f"\n卡住 (插脚尖在顶面上 {h*1000:.1f} mm, 落后指令 {-lag*1000:.1f} mm), 抬起重新对准 ({retries}/{a.retries})")
                        log("jam", h=h, lag=lag, retries=retries)
                        if retries > a.retries:
                            if not (a.human and ask(f"  已重试 {a.retries} 次仍卡住。r = 再试 / q = 停止(臂保持)", "rq") == "r"):
                                res = "jammed"; break
                            retries = 1
                        T_up = T_cmd.copy(); T_up[:3, 3] += nrm * (0.015 - lag)
                        if not move_link6(T_up): break
                        phase = "align"; ok_count = 0; continue
                    h_cmd = max(h_cmd - a.desc_mm / 1000, -a.insert_depth_mm / 1000)
                    dz = float(np.clip(h_cmd - h, -0.003, 0.001)) if contact == 0 else 0.0   # at most 3 mm down per step
                    dp = clamp_norm(-0.5 * lat_err, 0.0015) + nrm * dz
                    dr = np.zeros(3)
                # correction about the prong tips, applied to the commanded pose
                Tn = np.eye(4); Tn[:3, :3] = expr(dr); Tn[:3, 3] = tips_cmd + dp - expr(dr) @ tips_cmd
                st = move_link6(Tn @ T_cmd, partial=phase in ("approach", "align"))
                if not st: res = "stopped"; break
                if st == "partial":   # at a joint bound: go on while the total error still shrinks
                    err_now = float(np.linalg.norm(lat_err) + abs(h - h_t) + 0.05 * math.radians(rot_deg))
                    if stall_best is None or err_now < stall_best - 0.0005: stall_best, stall = err_now, 0
                    else: stall += 1
                    if stall >= STALL_CYCLES:
                        print(f"\n在关节限位上连续 {STALL_CYCLES} 个周期没有进展 (xy {np.linalg.norm(lat_err)*1000:.0f} mm,"
                              f" rot {rot_deg:.1f} deg), 停止 (臂保持)。目标在这个抓取下够不到: 摆正充电器或挪近插排。")
                        log("stall", xy_mm=np.linalg.norm(lat_err) * 1000, h_mm=h * 1000, rot_deg=rot_deg, q_deg=np.degrees(last[L]))
                        if a.auto:
                            nxt = "align" if phase == "approach" else "insert"
                            print(f"  （自动）按现在最接近的位姿进入下一阶段: {nxt}")
                            log("phase_done", phase=phase, off_mm=off * 1000, rot=rot_deg, by="auto_stall")
                            if a.stop_after == phase: res = phase; break
                            phase = nxt; ok_count = 0; h_cmd = h; contact = 0; T_align_end = T_meas.copy()
                            stall_best, stall = None, 0
                        elif a.human and ask(f"  c = 再试 {STALL_CYCLES} 个周期 / q = 停止(臂保持)", "cq") == "c":
                            stall_best, stall = None, 0
                        else:
                            res = "stalled"; break
                else:
                    stall_best, stall = None, 0
            if a.auto and res != "hardware_fault":
                keys.quit.clear(); keys.pause.clear()
                print(f"\n结果: {res}。")
                k = ask("  张开夹爪并归零? y = 张开插入手夹爪 -> 抬起 %.0f mm -> 两臂回 HOME / n = 不动(臂保持)" % a.lift_mm, "yn")
                log("end_question", answer=k)
                if k == "y":
                    ok = release_lift()
                    log("home_requested", lifted=ok)
                    if not ok:
                        print("  松手/抬起没有做完（看上面的原因）；auto_run 仍会把两臂回 HOME。")
        print(f"\n结果: {res}. 记录: {run}")
        log("end", result=res)
        return 0 if res in ("released", "seated") or (res == a.stop_after and res != "insert") else 1
    finally:
        node.close(); ev.close()


if __name__ == "__main__":
    sys.exit(main())
