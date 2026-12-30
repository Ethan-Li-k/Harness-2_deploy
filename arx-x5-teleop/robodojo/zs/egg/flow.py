"""T042 FillEggHolder on the real arms: the of3 route (native_chain.py.bak-v54, tag ..._ntr = no truth anywhere) on the zs chain.

One arm (the basket side, as of3) does everything:
  scene    head image -> egg server /head (kp-hb-v0: 4 cup-rim centres + basket centre, ray-plane on the real calibration,
           rigid fit of the cup square) -> holder pose, basket centre                                    [no motion]
  per egg  (cup order of3 EGG_CUP_ORDER: right arm 3,1,2,0 / left 2,0,1,3)
    hover    TCP h_meas above the egg height over the basket centre (of3 --coarse kp without the head egg net), then over
             the measured egg (EGG_DUAL_MEAS: measure, re-hover over it, measure again); ring re-hover if not seen
    measure  wrist image -> /wrist (kp-egg-wrist-v1 + eggfit, real camera pose from FK + calibration) -> centre, long axis
    grasp    egg_tools.grasp_egg recipe: closing axis across the egg body, variant with least wrist turn (j6 margin),
             TCP 4 mm toward link6 -y, 3 mm above the centre (EGG_GZ_UP), pre-shape egg width + 6 mm per side,
             15 deg tilt about the egg axis for eggs off the basket centre (EGG_TILT, outer finger up), descend, close,
             gripper reading check, one re-measure + re-close (EGG_GR_RETRIES 1), lift 5 cm then to the carry height
    place    the place teacher's scripted reference (place_env.reference: approach leaning REF_TILT toward the far side
             of the holder, closing axis left-right, egg centre over the cup, release <= REF_RZ above the seat height),
             then back off along the approach and up; the RL teacher itself is NOT used on the real arm
  lid      native_chain EGG_LID=demo: the 5 demo waypoints in the holder frame, gripper closed
  Astra    judges every grasp (holding?), every place (seated?), the lid and the end result from the cameras.
Every command: zs.ik.world_zs.ZsIkWorld.step -> zs Gate (safety.yaml) -> node; the trial records every tick."""
from __future__ import annotations

import base64
import json
import math
import time
import urllib.request

import numpy as np

from zs.ik import frames as F
from zs.ik import tools as T

TCP = 0.145                                   # egg_tools TCP_OFFSET (link6 x)
EGG_A, EGG_B = 0.0209, 0.0288                 # egg semi-axes (README: 41 x 42 x 58 mm)
CUPS_SIM = np.array(((-0.027, -0.028), (0.027, -0.028), (-0.027, 0.028), (0.027, 0.028)))
SIM2ST = np.array([[0.0, 1.0], [-1.0, 0.0]])
CUP_ORDER = {"right": (3, 1, 2, 0), "left": (2, 0, 1, 3)}      # of3 EGG_CUP_ORDER '2013,3120' (left, right)
CUP_NAME = ("near-left", "near-right", "far-left", "far-right")
SEAT_Z = 0.032                                # seated egg centre above the holder base (place_env)
LIDW = {'left': [((-0.058, -0.001, 0.121), (0.269, 0.424, -0.841), (-0.865, 0.493, -0.069)), ((-0.108, 0.064, 0.147), (0.338, 0.509, -0.775), (-0.885, 0.423, -0.107)),
                 ((-0.076, 0.122, 0.150), (0.544, 0.466, -0.700), (-0.767, 0.579, -0.208)), ((-0.038, 0.107, 0.135), (0.663, 0.247, -0.688), (-0.586, 0.753, -0.258)),
                 ((-0.035, 0.078, 0.156), (0.704, 0.254, -0.670), (-0.532, 0.780, -0.251))],
        'right': [((0.056, -0.014, 0.141), (-0.246, 0.416, -0.836), (-0.901, -0.410, 0.062)), ((0.109, 0.053, 0.174), (-0.366, 0.555, -0.627), (-0.900, -0.376, 0.104)),
                  ((0.090, 0.117, 0.145), (-0.535, 0.474, -0.647), (-0.759, -0.588, 0.163)), ((0.039, 0.108, 0.144), (-0.690, 0.211, -0.636), (-0.493, -0.772, 0.249)),
                  ((0.049, 0.080, 0.178), (-0.710, 0.248, -0.612), (-0.455, -0.742, 0.237))]}   # native_chain LIDW (sim world, holder yaw 0)
LID_V = (0.02, 0.012, 0.012, 0.008, 0.008)


class Unreachable(RuntimeError):
    pass


class StageStop(RuntimeError):
    """Astra / the operator ended the run (no exception from the safety chain)."""


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def o_for_half(h):                             # egg_tools._o_for_half: gripper command for a per-finger half gap (m)
    return float(min(1.0, max(0.0, (h + 0.01) / 0.054)))


def slerp(R0, R1, s):
    w = F.rotvec(R1 @ R0.T)
    return F.from_rotvec(w * s) @ R0


class Perception:
    def __init__(self, url: str, timeout: float = 5.0):
        self.url, self.timeout = url.rstrip("/"), timeout

    def ready(self) -> dict:
        try:
            with urllib.request.urlopen(self.url + "/", timeout=3) as r:
                return json.loads(r.read())
        except Exception as e:  # noqa: BLE001
            return dict(ready=False, why=repr(e)[:200])

    def _post(self, path, body):
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            out = json.loads(r.read())
        if "error" in out:
            raise RuntimeError(f"egg server {path}: {out['error']}")
        return out

    @staticmethod
    def jpeg(rgb) -> str:
        import cv2
        ok, enc = cv2.imencode(".jpg", np.ascontiguousarray(rgb[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 92])
        return base64.b64encode(enc.tobytes()).decode()

    def head(self, rgb, table_z):
        return self._post("/head", dict(jpeg_b64=self.jpeg(rgb), table_z=table_z))

    def head_eggs(self, rgb, egg_z):
        return self._post("/head_eggs", dict(jpeg_b64=self.jpeg(rgb), egg_z=egg_z))

    def wrist(self, arm: int, rgb, T_station_cam, z0):
        return self._post("/wrist/" + "lr"[arm], dict(jpeg_b64=self.jpeg(rgb), T_station_cam=np.asarray(T_station_cam).tolist(), z0=z0))


class EggFlow:
    def __init__(self, world, cfg: dict, perc: Perception, judge, trial, arm: int, layout=None):
        self.w, self.cfg, self.perc, self.judge, self.trial, self.arm = world, cfg, perc, judge, trial, arm
        self.name = F.NM[arm]
        self.fk = world.fk
        self.idx = F.ARM_JOINTS[arm]
        self.g = F.GRIPS[arm]
        c = cfg["egg"]
        self.c = c
        self.table_z = float(cfg["robot"]["table_z_m"])
        self.egg_z = self.table_z + float(c["egg_centre_dz"])        # egg centre height on the basket floor
        self.hold_z = self.table_z + float(c["holder_base_dz"])
        self.margin = np.radians(np.asarray(c["ik_margin_deg"], float))
        self.v = float(c["v_free"])
        self.grip = 1.0
        self.log = []
        self.layout = layout
        self.holder = None                     # dict(xy, yaw, cups[4] station xy)
        self.basket = None                     # station xy
        self.done_cups = []
        self.eggs = []                         # per egg: cup, tries, grasp, place, result (kept when the run stops)
        self.taken_xy = []                     # where eggs were grasped this run (the wrist search skips those spots)
        self.n_clear = 0                       # clear-view homings this run

    # ------------------------------------------------------------------ state / events
    def event(self, kind, **kw):
        self.trial.event("egg_" + kind, **kw)
        self.log.append(dict(t=round(time.time(), 2), kind=kind, **{k: v for k, v in kw.items() if k != "image"}))

    def q(self):
        return self.w.observe().q

    def tcp(self, q=None):
        T6 = self.fk.link6(self.q() if q is None else q, self.arm)
        return T6[:3, 3] + T6[:3, 0] * TCP, T6[:3, :3]

    def T6_of(self, p, R):
        T6 = np.eye(4)
        T6[:3, :3] = R
        T6[:3, 3] = np.asarray(p, float) - R[:, 0] * TCP
        return T6

    def grip_reading(self):
        return float(self.q()[self.g])

    def _cmd(self, q_arm_raw, grip):
        raw = self.w.last.copy()
        raw[self.idx] = q_arm_raw
        raw[self.g] = grip
        cmd = F.to_sim(raw)
        cmd[list(F.GRIPS)] = raw[list(F.GRIPS)]
        return cmd

    # ------------------------------------------------------------------ motion
    def solve(self, q_seed14, p, R, w_rot=1.0):
        q, ep, er = T.ik(self.fk, q_seed14, self.arm, self.T6_of(p, R), seeds=[np.asarray(q_seed14)[self.idx]], w_rot=w_rot,
                         margin_rad=self.margin, iters=150)
        return q, ep, er

    def plan_line(self, p, R, v, rot_step=0.10, w_rot=1.0, tol_rot_deg=3.0):
        """straight TCP line (orientation slerped) from where the arm is commanded now; IK of every waypoint first,
        refused as a whole if any waypoint misses (> 3 mm / tol_rot_deg) or jumps (> 0.25 rad in one step)."""
        q0 = self.w.last.copy()
        p0, R0 = self.tcp(q0)
        L = float(np.linalg.norm(np.asarray(p) - p0))
        ang = float(np.linalg.norm(F.rotvec(R @ R0.T)))
        n = max(1, int(math.ceil(L / v)), int(math.ceil(ang / rot_step)))
        out, qk = [], q0
        for i in range(1, n + 1):
            s = i / n
            qn, ep, er = self.solve(qk, p0 + (np.asarray(p) - p0) * s, slerp(R0, R, s), w_rot)
            if ep > 0.003 or (w_rot >= 1.0 and er > math.radians(tol_rot_deg)):
                raise Unreachable(f"waypoint {i}/{n} misses by {ep * 1000:.1f} mm / {math.degrees(er):.1f} deg")
            if np.abs(qn[self.idx] - qk[self.idx]).max() > 0.25:
                raise Unreachable(f"IK branch jump at waypoint {i}/{n} ({np.degrees(np.abs(qn[self.idx] - qk[self.idx]).max()):.0f} deg)")
            out.append(qn[self.idx].copy())
            qk = qn
        return out

    def plan_any(self, p, R, v, w_rot=1.0, flip=True, soft=False, rot_step=0.10):
        """plan_line with fallbacks: the same pose with the fingers swapped (180 deg about the approach; the gripper is
        symmetric), then (soft moves only: hover / transit) position first with the wrist as close as the limits allow."""
        tries = [(R, w_rot)] + ([(R @ np.diag([1.0, -1.0, -1.0]), w_rot)] if flip else []) + ([(R, 0.4)] if soft and w_rot >= 1.0 else [])
        last = None
        for Rt, wr in tries:
            try:
                return self.plan_line(p, Rt, v, rot_step=rot_step, w_rot=wr), Rt
            except Unreachable as e:
                last = e
        raise last

    def move(self, p, R, v=None, why="move", grip=None, tol=0.004, settle=12, w_rot=1.0, rot_step=0.10, flip=True, soft=False):
        """returns the TCP error (m); self.R_last = the orientation actually used (may be the finger-swapped variant)."""
        grip = self.grip if grip is None else grip
        rows, self.R_last = self.plan_any(p, R, v or self.v, w_rot=w_rot, flip=flip, soft=soft, rot_step=rot_step)
        for qa in rows:
            self.w.step(self._cmd(qa, grip))
        self.grip = grip
        err = None
        for _ in range(settle):
            err = float(np.linalg.norm(self.tcp()[0] - np.asarray(p)))
            if err < tol:
                break
            self.w.step(self._cmd(rows[-1], grip))
        err = float(np.linalg.norm(self.tcp()[0] - np.asarray(p))) if err is None or err >= tol else err
        self.event("move", why=why, n=len(rows), err_mm=round(err * 1000, 1), grip=round(grip, 2))
        return err

    def set_grip(self, grip, steps=8, why="grip"):
        qa = self.w.last[self.idx].copy()
        for _ in range(steps):
            self.w.step(self._cmd(qa, grip))
        self.grip = grip
        r = self.grip_reading()
        self.event("grip", why=why, cmd=round(grip, 2), reading=round(r, 3))
        return r

    # ------------------------------------------------------------------ orientations
    def j6(self):
        return float(self.w.last[self.idx][5])

    def down_R(self, y, tilt_axis=None, tilt=0.0, lean_deg=0.0):
        """approach straight down (link6 x = -z), closing axis y (horizontal): the variant with the least wrist turn,
        unless that leaves < 0.4 rad to the j6 limit (native_chain.down_R). lean_deg: the approach leans that far toward
        +x station (away from the robot). T042: high poses straight down (hover 14 cm, carry height) need the real j4
        past its -90 deg limit next to the arm; a forward lean reaches them (wrist KPNet trained with tilts up to 12 deg)."""
        y = unit(np.r_[np.asarray(y, float)[:2], 0.0])
        Rc = self.tcp(self.w.last)[1]
        yc = unit(np.r_[Rc[:2, 1], 0.0])
        if y @ yc < 0:
            y = -y
        turn = math.atan2(float(np.cross(yc, y)[2]), float(yc @ y))
        if abs(self.j6() - turn) > math.radians(120) - 0.4:
            y = -y
        x = np.array([0.0, 0.0, -1.0])
        R = np.column_stack([x, y, np.cross(x, y)])
        if tilt and tilt_axis is not None:
            R = F.from_rotvec(unit(tilt_axis) * tilt) @ R
        if lean_deg:
            R = F.from_rotvec(np.array([0.0, -1.0, 0.0]) * math.radians(lean_deg)) @ R
        return R

    # ------------------------------------------------------------------ Astra
    def decide(self, kind, question, options, safe, facts, note=""):
        if self.judge is None:
            ch = "".join(k for k, _ in options)
            return self.w.ask(question + "  " + " / ".join(f"{k} = {d}" for k, d in options), ch)
        t0 = time.monotonic()
        k = self.judge.ask(kind, question, options, images=self.judge.grab(), facts=facts, safe=safe, note=note,
                           keys=getattr(self.judge, "_keys_adapter", None))
        self.w.judge_wait(time.monotonic() - t0)
        self.event("astra", decision=kind, choice=k, facts=facts)
        return k

    # ------------------------------------------------------------------ scene
    def perceive_scene(self, rgb):
        h = self.perc.head(rgb, self.table_z)
        cups = np.asarray(h["cups"], float)
        self.holder = dict(xy=np.asarray(h["holder_xy"], float), yaw=float(h["holder_yaw"]), cups=cups)
        self.basket = np.asarray(h["basket_xy"], float)
        self.event("scene", holder_xy=np.round(self.holder["xy"], 4).tolist(), holder_yaw_deg=round(math.degrees(self.holder["yaw"]), 1),
                   basket_xy=np.round(self.basket, 4).tolist(), n_cups_vis=h["n_cups_vis"], basket_vis=round(h["basket_vis"], 2),
                   fit_rms_mm=h["fit_rms_mm"], points=h["points"])
        return h

    def cup_xy(self, k):
        return self.holder["cups"][k]

    # ------------------------------------------------------------------ measure
    def measure(self, raw=False):
        rgb, q_img = self.w.wrist_frame(self.arm)
        Tsc = self.fk.T_station_cam(q_img, self.arm)
        r = self.perc.wrist(self.arm, rgb, Tsc, self.egg_z)
        # T042 11-16 16:31 run (7 empty closes): a 2-keypoint fit is exactly determined by the height prior (rms ~0 px), so the
        # rms gate checks nothing; 4 of the 7 empty closes came from such fits -> all keypoints must be seen
        n_ok = int(r.get("n_vis") or 0) >= int(self.c.get("min_vis", 3))
        fixed = bool(self.c.get("fix_height", False)) and r.get("ok") and n_ok
        if fixed:
            fx = self._fix_height(r, Tsc)        # T048: centre / axis on the egg-height plane; the fitted height is not used
            ok = fx["ok"] and r["rms_px"] <= float(self.c["max_rms_px"])
            if not ok:
                r["why"] = fx["why"] if not fx["ok"] else f"fit rms {r['rms_px']:.1f} px (fixed-height fit)"
            r["free_centre"], r["centre"], r["axis"] = r["centre"], fx["centre"], fx["axis"]
        else:
            fx = None
            ok = bool(r.get("ok")) and n_ok and r["rms_px"] <= float(self.c["max_rms_px"]) and abs(r["centre"][2] - self.egg_z) <= float(self.c["max_dz_m"])
        if r.get("ok") and not n_ok:
            r["why"] = f"only {r.get('n_vis')} keypoints (a 2-point fit is unchecked)"
        elif r.get("ok") and not ok and not fixed:
            r["why"] = f"fit rms {r['rms_px']:.1f} px / centre {1000 * (r['centre'][2] - self.egg_z):+.0f} mm from the egg height"
        extra = {} if fx is None else dict(fixed=True, free_centre=np.round(r["free_centre"], 4).tolist(), mid_off_mm=fx["mid_off_mm"], len_ratio=fx["len_ratio"])
        self.event("measure", ok=ok, why=r.get("why"), centre=None if not r.get("ok") else np.round(r["centre"], 4).tolist(),
                   axis=None if not r.get("ok") else np.round(r["axis"], 3).tolist(), rms_px=r.get("rms_px"), n_vis=r.get("n_vis"), **extra)
        m = (np.asarray(r["centre"], float), np.asarray(r["axis"], float)) if ok else None
        return (m, r) if raw else m

    EGG_HALF = 0.0288          # eggfit.HALF: centre-to-end distance of the egg model (m)

    def _fix_height(self, r, Tsc):
        """T048 11-21 (T1, sim wrist KPNet): the free fit takes the egg height from the egg's length in the image, and the sim
        KPNet puts the ends too far apart on real eggs -> centre +5..+15 mm high for an egg lying left-right, +23..+28 mm when
        its long axis runs along the camera's view (and the xy slides along the viewing ray with it). The eggs lie flat on the
        basket floor, so put all three keypoints on the egg-centre plane instead: centre = mean of the centre-keypoint ray
        point and the midpoint of the two end ray points, axis = end to end (horizontal). Checks that replace the height gate:
        the centre keypoint must sit near the ends' midpoint, and the end-to-end length must be plausible."""
        import cv2
        cam = self.fk.camera(self.arm)
        K, dist = np.asarray(cam["K"], float), np.asarray(cam["dist"], float)
        pts = np.asarray(r["points"], float)[:3]
        ideal = cv2.undistortPoints(pts[:, :2].reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)
        R, o = np.asarray(Tsc, float)[:3, :3], np.asarray(Tsc, float)[:3, 3]
        P = []
        for uv in ideal:
            d = R @ np.array([(uv[0] - K[0, 2]) / K[0, 0], (uv[1] - K[1, 2]) / K[1, 1], 1.0])
            d = d / np.linalg.norm(d)
            if d[2] > -0.05:                       # ray (almost) parallel to the plane
                return dict(ok=False, why="fixed-height fit: a keypoint ray does not reach the egg height", centre=r["centre"],
                            axis=r["axis"], mid_off_mm=None, len_ratio=None)
            P.append(o + d * (self.egg_z - o[2]) / d[2])
        Pc, P1, P2 = P
        mid = (P1 + P2) / 2
        L = float(np.linalg.norm((P1 - P2)[:2]))
        off = float(np.linalg.norm((Pc - mid)[:2]))
        lr = L / (2 * self.EGG_HALF)
        c = np.r_[((Pc + mid) / 2)[:2], self.egg_z]
        u = np.r_[(P1 - P2)[:2], 0.0] / max(L, 1e-9)
        if u[0] < 0:
            u = -u
        lo, hi = (float(x) for x in self.c.get("fix_len_ratio", [0.6, 1.6]))
        out = dict(centre=c.tolist(), axis=u.tolist(), mid_off_mm=round(1000 * off, 1), len_ratio=round(lr, 2), ok=True, why=None)
        if off > float(self.c.get("fix_mid_tol_m", 0.010)):
            out.update(ok=False, why=f"fixed-height fit: centre keypoint {1000 * off:.0f} mm from the ends' midpoint")
        elif not lo <= lr <= hi:
            out.update(ok=False, why=f"fixed-height fit: egg length {lr:.2f} x the model (outside {lo}-{hi})")
        return out

    def near_miss(self, r):
        """T042 17:01 run: the last egg (at the basket rim) was measured once at the right height but rms 3.1 px (> 3.0)
        and dropped. A 3-keypoint fit at the egg height with a modest rms is a candidate: look again straight at it."""
        if not r.get("ok") or r.get("centre") is None or int(r.get("n_vis") or 0) < int(self.c.get("min_vis", 3)):
            return None
        c = np.asarray(r["centre"], float)
        if r["rms_px"] <= float(self.c.get("cand_rms_px", 8.0)) and abs(c[2] - self.egg_z) <= float(self.c["max_dz_m"]):
            return c
        return None

    def clear_view(self, why):
        """T042 17:01 run (user): when no egg is found / a grasp closes on nothing, the working arm hovering over the basket
        hides the egg from the head camera, so Astra cannot see it. Open, lift and bring both arms to HOME first; the
        Astra decision and the next search (head-camera hints) then use an unblocked head image."""
        if not self.c.get("clear_view", True):
            return False
        self.n_clear += 1
        self.event("clear_view", why=why, n=self.n_clear)
        self.home()
        return True

    def hover(self, xy, why="hover"):
        p = np.r_[xy, self.egg_z + float(self.c["h_meas"])]
        R = self.down_R(self.tcp(self.w.last)[1][:, 1], lean_deg=float(self.c["hover_lean_deg"]))
        if self.c.get("aim_camera", True):
            p = self.aim(xy, R, p[2])
        return self.go(p, R, why)

    def aim(self, xy, R, z_tcp):
        """T042 (11-16 run: every measurement straight above an egg saw 0/3 keypoints): the real wrist camera looks ~31 deg
        off the approach and its vertical half field of view is only 21.5 deg (sim 31), so an egg right under the TCP lies
        outside the real image. Place the TCP so that the camera's optical axis meets the egg height at xy (translation
        only, so one step is exact)."""
        p = np.r_[xy, z_tcp]
        Tsc = self.T6_of(p, R) @ self.fk.T_link6_cam(self.arm)
        o, d = Tsc[:3, 3], Tsc[:3, 2]
        if d[2] > -0.2:
            return p
        hit = o + d * (self.egg_z - o[2]) / d[2]
        return p + np.r_[np.asarray(xy) - hit[:2], 0.0]

    def go(self, p, R, why, v=None):
        """free move: rise to the transit height first if the hand is low and has to travel sideways (native_chain.go).
        The wrist camera pose comes from FK, so a hover may tilt (soft) when straight down is out of reach."""
        pc, Rc = self.tcp(self.w.last)
        zt = self.table_z + float(self.c["transit_dz"])
        if np.linalg.norm((pc - p)[:2]) > 0.02 and pc[2] < min(p[2], zt) - 0.005:
            zr = max(p[2], min(zt, pc[2] + 0.10))
            Rr = self.down_R(Rc[:, 1], lean_deg=float(self.c["transit_lean_deg"])) if zr > self.egg_z + 0.12 else Rc
            self.move(np.r_[pc[:2], zr], Rr, v=v, why=why + "-rise", soft=True)
        return self.move(p, R, v=v, why=why, soft=True)

    def search_points(self):
        """T042 11-16 (runs 15:25 / 15:33 / 16:10: after 1-2 eggs the rest lay 5-8 cm from the basket centre, at the edge of
        the wrist image behind a finger, and the old search only re-aimed at the centre +-12 mm): aim points in order
        = head-camera egg hints (coarse, 20-40 mm), the basket centre, a 5.5 cm ring, an 8 cm ring; points within 3 cm of
        an egg already taken this run are skipped."""
        pts, src = [], []
        if self.c.get("head_egg_hint", True):
            try:
                rgb = self.w.head_frame()
                h = self.perc.head_eggs(rgb, self.egg_z)
                hints = [np.asarray(e["xy"], float) for e in h.get("eggs", []) if np.linalg.norm(np.asarray(e["xy"]) - self.basket) < 0.11]
                self.event("head_egg_hints", hints=[np.round(x, 3).tolist() for x in hints])
                pts += hints
                src += ["head"] * len(hints)
            except Exception as e:  # noqa: BLE001
                self.event("head_egg_hints_failed", why=repr(e)[:160])
        pts.append(self.basket.copy())
        src.append("centre")
        for r, n in ((0.055, 6), (0.08, 6)):
            for a in np.linspace(0, 2 * math.pi, n, endpoint=False) + (0.0 if r < 0.07 else math.pi / n):
                pts.append(self.basket + r * np.array([math.cos(a), math.sin(a)]))
                src.append(f"ring{int(r * 100)}")
        out = []
        for p, s in zip(pts, src):
            if any(np.linalg.norm(p - g) < 0.03 for g in self.taken_xy):
                continue
            if any(np.linalg.norm(p - q) < 0.015 for q, _ in out):
                continue
            out.append((p, s))
        return out

    def locate(self, near=None, attempt=0):
        """aimed hovers over the search points (or `near`), measure; dual measurement (re-aim at the egg, measure again).
        T042 11-16 16:31: the wrist KPNet decides; the head camera only orders the search. A grasp needs both wrist
        measurements to pass and agree within confirm_tol_m (that run grasped 6 times on a failed second measurement).
        T042 17:01: retries of the same egg go on where the last search stopped (head hints first again), instead of
        re-visiting the centre / 5.5 cm ring every time (10 tries reached only 3 of the 6 points on the 8 cm ring);
        a near miss (see near_miss) is looked at again before moving on."""
        cand = [(np.asarray(near, float), "near")] if near is not None else self.search_points()
        n = int(self.c["measure_tries"])
        if attempt and near is None:
            head = [x for x in cand if x[1] == "head"]
            rest = [x for x in cand if x[1] != "head"]
            if rest:
                s0 = (attempt * max(1, n - len(head))) % len(rest)
                cand = head + rest[s0:] + rest[:s0]
        k = 0
        queue = list(cand[:n])
        looked = 0
        while queue:
            pt, s = queue.pop(0)
            self.hover(pt, why=f"hover{k}-{s}")
            k += 1
            m, r = self.measure(raw=True)
            if m is None:
                nm = self.near_miss(r)
                if nm is not None and looked < int(self.c.get("cand_looks", 2)) and np.linalg.norm(nm[:2] - self.basket) <= 0.13:
                    looked += 1
                    self.event("measure_near_miss", centre=np.round(nm, 4).tolist(), rms_px=r.get("rms_px"))
                    queue.insert(0, (nm[:2], "cand"))
                continue
            c, u = m
            if np.linalg.norm(c[:2] - self.basket) > 0.13:
                self.event("measure_outside_basket", centre=np.round(c, 4).tolist())
                continue
            if self.c.get("dual_measure", True):
                self.hover(c[:2], why="hover-over-egg")
                m2 = self.measure()
                if m2 is None or np.linalg.norm(m2[0][:2] - c[:2]) > float(self.c.get("confirm_tol_m", 0.015)):
                    self.event("measure_unconfirmed", first=np.round(c, 4).tolist(),
                               second=None if m2 is None else np.round(m2[0], 4).tolist())
                    continue
                c, u = m2
            return c, u
        return None

    # ------------------------------------------------------------------ grasp
    def grasp(self, c, u):
        """egg_tools.grasp_egg (of3 flags: FAST, GZ_UP 3 mm, G_BAD 22 mm, TILT 15, NO_SWAP, retries 1, POSTLIFT)."""
        cc = self.c
        y = np.cross([0.0, 0.0, 1.0], unit(np.r_[u[:2], 0.0]))         # closing axis across the egg body
        tilt_axis, tilt = None, 0.0
        d = self.basket - c[:2]
        if np.linalg.norm(d) > float(cc["tilt_from_m"]) and cc["tilt_deg"] > 0:   # outer finger up (egg_tools._tilt_out, EGG_TILT_QUANT-like snap)
            R0 = self.down_R(y)
            cs = float(unit(R0[:2, 1]) @ unit(d))
            if abs(cs) >= 0.5:
                ax = unit(np.r_[u[:2], 0.0])
                for sg in (1.0, -1.0):
                    yn = F.from_rotvec(ax * sg * math.radians(cc["tilt_deg"])) @ R0[:, 1]
                    if (yn[2] < 0) == (cs > 0):
                        tilt_axis, tilt = ax * sg, math.radians(cc["tilt_deg"])
                        break
        R = self.down_R(y, tilt_axis, tilt)
        if tilt and R[0, 0] < -0.02:
            # T042: a tilt that leans the approach back toward the robot needs the real j4 near its -90 deg limit (the lift
            # after the close then cannot be planned) -> grasp straight down for this egg
            self.event("grasp_tilt_skipped", approach=np.round(R[:, 0], 2).tolist())
            R = self.down_R(y)
        o_pre = o_for_half(EGG_A + float(cc["pre_clear_m"]))
        res = dict(attempts=[])
        for k in range(1 + int(cc["grasp_retries"])):
            gz = self.egg_z + float(cc["grasp_dz"])                    # egg_tools._gz: fixed egg height + GZ_UP (not the fitted z)
            tcp = np.r_[c[:2], gz] + R[:, 1] * float(cc["ybias_m"])
            _, R = self.plan_any(tcp, R, 0.02)                         # the finger-swapped variant if only that one reaches
            tcp = np.r_[c[:2], gz] + R[:, 1] * float(cc["ybias_m"])
            self.move(tcp + [0, 0, 0.02], R, v=0.02, why=f"grasp{k}-descend-fast", grip=o_pre, flip=False)
            err = self.move(tcp, R, v=float(cc["v_grasp"]), why=f"grasp{k}-descend", grip=o_pre, tol=0.003, flip=False)
            if err > 0.015:
                self.move(tcp + [0, 0, 0.08], R, v=0.01, why="grasp-cannot-reach")
                res.update(ok=False, why=f"hand stopped {err * 1000:.0f} mm short of the grasp pose (blocked?)")
                return res
            r = self.set_grip(0.0, steps=int(cc["close_steps"]), why=f"grasp{k}-close")
            res["attempts"].append(round(r, 3))
            if r > float(cc["g_empty"]):
                break
            # closed on nothing: reopen, rise, re-measure (egg_tools re-close path, no finger swap: EGG_NO_SWAP)
            self.set_grip(o_pre, steps=4, why="grasp-reopen")
            self.move(tcp + [0, 0, 0.10], R, v=0.015, why="grasp-rise-remeasure", grip=o_pre)
            m = self.measure()
            if m is None or np.linalg.norm(m[0][:2] - c[:2]) > float(cc.get("retry_tol_m", 0.03)):
                res.update(ok=False, why="closed on nothing and the egg is no longer under the hand")
                return res
            c, u = m
            R = self.down_R(np.cross([0.0, 0.0, 1.0], unit(np.r_[u[:2], 0.0])))
        r = res["attempts"][-1]
        if r <= float(cc["g_empty"]):
            self.move(np.r_[c[:2], c[2] + 0.06], R, v=0.01, why="grasp-empty-back-up", grip=1.0)
            res.update(ok=False, why=f"gripper closed on nothing (reading {r:.3f})")
            return res
        # lift: 5 cm straight up (keeps the tilt), then upright at the carry height (position first, the wrist as the limits allow)
        p_now = self.tcp(self.w.last)[0]
        self.move(p_now + [0, 0, 0.05], R, v=float(cc["v_lift"]), why="lift", grip=0.0)
        Rv = self.down_R(R[:, 1], lean_deg=float(cc["transit_lean_deg"]))
        self.move(np.r_[p_now[:2], self.table_z + float(cc["transit_dz"])], Rv, v=float(cc["v_lift"]) * 2, why="lift-to-carry", grip=0.0, soft=True)
        r2 = self.grip_reading()
        res.update(ok=None, reading_after_lift=round(r2, 3), symmetric=bool(cc["g_empty"] < r2 <= cc["g_bad"]), egg_xy=np.round(c[:2], 4).tolist())
        return res

    # ------------------------------------------------------------------ place (place_env.reference, scripted)
    def place_R(self, lean_deg):
        f = np.array([math.cos(self.holder["yaw"]), math.sin(self.holder["yaw"]), 0.0])   # holder far side (+x station at yaw 0)
        x = math.cos(math.radians(lean_deg)) * np.array([0, 0, -1.0]) + math.sin(math.radians(lean_deg)) * f
        y = np.cross([0, 0, 1.0], f)                                                         # closing axis left-right
        Rc = self.tcp(self.w.last)[1]
        if y @ Rc[:, 1] < 0:
            y = -y
        y = unit(y - (y @ x) * x)
        return np.column_stack([x, y, np.cross(x, y)])

    def place(self, cup):
        cc = self.c
        cxy = self.cup_xy(cup)
        zs = self.hold_z + SEAT_Z
        zt = self.table_z + float(cc["transit_dz"])
        # carry upright at the carry height to above the cup
        Rv = self.down_R(self.tcp(self.w.last)[1][:, 1], lean_deg=float(cc["transit_lean_deg"]))
        # T042: the right arm cannot reach the far / left cups at the full carry height (19.5 cm): lower carry heights
        # (the egg's bottom stays >= 2 cm above the basket rim; the open lid stands behind the cups, off the path)
        for k, dz in enumerate([float(cc["transit_dz"])] + [float(x) for x in cc["carry_dz_fallback"]]):
            try:
                self.move(np.r_[cxy, self.table_z + dz], Rv, v=float(cc["v_carry"]), why=f"carry{'' if k == 0 else f'-low{int(dz * 100)}'}", grip=0.0, soft=True)
                break
            except Unreachable as e:
                self.event("carry_height_unreachable", dz=dz, why=str(e))
        else:
            return dict(ok=False, why="the cup is out of reach at every carry height")
        chosen = None
        for lean in cc["place_lean_deg"]:
            R = self.place_R(lean)
            try:
                _, R = self.plan_any(np.r_[cxy, zs + 0.08], R, float(cc["v_carry"]))     # either finger variant
                self.plan_any(np.r_[cxy, zs + float(cc["release_dz"])], R, float(cc["v_place"]), flip=False)   # the lowering must reach too
            except Unreachable as e:
                self.event("place_lean_unreachable", lean=lean, why=str(e))
                continue
            chosen = (lean, R)
            break
        if chosen is None:
            return dict(ok=False, why="no reachable place orientation over this cup")
        lean, R = chosen
        self.move(np.r_[cxy, zs + 0.08], R, v=float(cc["v_carry"]), why=f"place-funnel-lean{lean}", grip=0.0)
        self.move(np.r_[cxy, zs + float(cc["release_dz"])], R, v=float(cc["v_place"]), why="place-lower", grip=0.0, tol=0.003)
        self.set_grip(1.0, steps=int(cc["open_steps"]), why="release")
        p = self.tcp(self.w.last)[0]
        self.move(p - R[:, 0] * 0.03 + [0, 0, 0.02], R, v=0.01, why="retreat-back", grip=1.0)
        self.move(np.r_[self.tcp(self.w.last)[0][:2], self.hold_z + 0.18], self.down_R(R[:, 1], lean_deg=float(cc["transit_lean_deg"])),
                  v=0.015, why="retreat-up", grip=1.0, soft=True)
        return dict(ok=None, lean=lean)

    # ------------------------------------------------------------------ lid (native_chain EGG_LID=demo)
    def lid(self):
        yaw = self.holder["yaw"]
        Rz = F.from_rotvec(np.array([0, 0, 1.0]) * yaw)
        hc = np.r_[self.holder["xy"], self.hold_z]
        S = np.eye(3)
        S[:2, :2] = SIM2ST
        for k, (pw, ax, yv) in enumerate(LIDW[self.name]):
            x = unit(Rz @ S @ np.array(ax))
            y = Rz @ S @ np.array(yv)
            y = unit(y - (y @ x) * x)
            self.move(hc + Rz @ S @ np.array(pw), np.column_stack([x, y, np.cross(x, y)]), v=LID_V[k], why=f"lid{k}", grip=0.0, tol=0.01, w_rot=0.7)
        return dict(ok=None)

    # ------------------------------------------------------------------ home
    def joint_line(self, arm, target_raw, dq=0.03, n_max=400, settle=10):
        idx = F.ARM_JOINTS[arm]
        n, at = 0, 0
        for _ in range(n_max):
            raw = self.w.last.copy()
            d = target_raw[idx] - raw[idx]
            m = float(np.abs(d).max())
            if m < 1e-3:
                at += 1
                if at > settle or float(np.abs(self.w.observe().q[idx] - target_raw[idx]).max()) < 0.01:
                    break
            raw[idx] = raw[idx] + d * min(1.0, dq / max(m, 1e-9))
            raw[list(F.GRIPS)] = target_raw[list(F.GRIPS)]
            cmd = F.to_sim(raw)
            cmd[list(F.GRIPS)] = raw[list(F.GRIPS)]
            self.w.step(cmd)
            n += 1
        return n

    def home(self, lift=0.06):
        """open the gripper (a held egg drops), lift the TCP, then joint lines to HOME (the working arm first) with the
        gate in home mode (home speed, no limit margin: HOME lies inside the margin band)."""
        from zs import common as ZC
        w = self.w
        prev, w.going_home = getattr(w, "going_home", False), True
        out = dict(steps=0)
        try:
            self.set_grip(1.0, steps=6, why="home-open")
            p, R = self.tcp(w.last)
            try:
                self.move(p + [0, 0, lift], R, v=0.012, why="home-lift", grip=1.0, soft=True)
            except Unreachable as e:
                self.event("home_lift_skipped", why=str(e))
            tgt = ZC.home_raw().copy()
            tgt[list(F.GRIPS)] = 1.0
            w.homing(True)
            for a in (self.arm, 1 - self.arm):
                out["steps"] += self.joint_line(a, tgt)
            err = float(np.degrees(np.abs((w.observe().q - ZC.home_raw())[np.r_[0:6, 7:13]]).max()))
            out["err_deg"] = round(err, 2)
            self.event("home", **out)
        finally:
            w.homing(False)
            w.going_home = prev
        return out

    # ------------------------------------------------------------------ the run
    def run(self, stop_after=None, n_eggs=4):
        out = dict(eggs=self.eggs, outcome=None)
        order = [k for k in CUP_ORDER[self.name]][:n_eggs]
        for i, cup in enumerate(order):
            rec = dict(cup=cup, cup_name=CUP_NAME[cup], tries=0)
            out["eggs"].append(rec)
            while True:
                rec["tries"] += 1
                loc = self.locate(attempt=rec["tries"] - 1)
                if loc is None:
                    cv = self.clear_view("egg not found")
                    k = self.decide("egg_locate", f"蛋 {i + 1}/{len(order)}：腕部 KPNet 在篮子上方没测到蛋。"
                                    + ("两臂已回 HOME，头部画面没有手臂遮挡：请看篮子里还有没有蛋。" if cv else ""), [
                        ("r", "retry: hover over the basket again and measure"),
                        ("s", "skip: no egg left in the basket that can be seen; go on (lid / end)"),
                        ("q", "stop the run")], safe="q", facts=dict(egg=i + 1, basket_xy=np.round(self.basket, 3).tolist()))
                    if k == "r" and rec["tries"] < 4:
                        continue
                    rec["result"] = "not_found"
                    if k == "q":
                        raise StageStop("egg not found")
                    break
                g = self.grasp(*loc)
                rec["grasp"] = g
                if g.get("ok") is False:
                    cv = self.clear_view("grasp failed")
                    k = self.decide("egg_grasp_result", f"蛋 {i + 1}：抓取失败（{g.get('why')}）。"
                                    + ("两臂已回 HOME，头部画面没有手臂遮挡：请看篮子里还有没有蛋。" if cv else ""), [
                        ("r", "retry: locate an egg again and grasp"), ("q", "stop the run")], safe="q",
                        facts=dict(egg=i + 1, grasp=g))
                    if k == "r" and rec["tries"] < 4:
                        continue
                    raise StageStop("grasp failed")
                k = self.decide("egg_grasp_result", f"蛋 {i + 1}：抓起来了吗（右腕 / 左腕相机看夹爪里有没有蛋）？", [
                    ("y", "yes: an egg is between the fingers, lifted off the basket"),
                    ("r", "no egg in the hand (or it is about to fall): open, go back over the basket and grasp again"),
                    ("q", "stop the run (the hand keeps the egg)")], safe="r",
                    facts=dict(egg=i + 1, gripper_reading=g.get("reading_after_lift"), attempts=g.get("attempts"),
                               reading_meaning="real gripper 1 = open, ~0.46-0.52 = closed across an egg, ~0.74 = closed along it, < 0.15 = closed on nothing"),
                    note="Success = the egg is clearly held between the two fingers and above the basket rim.")
                if k == "y":
                    if g.get("egg_xy") is not None:
                        self.taken_xy.append(np.asarray(g["egg_xy"], float))
                    break
                if k == "q":
                    raise StageStop("operator / Astra stop after grasp")
                self.set_grip(1.0, steps=6, why="drop-retry")
                if rec["tries"] >= 4:
                    raise StageStop("4 grasp attempts")
            if rec.get("result") == "not_found":
                break
            if stop_after == "grasp":
                out["outcome"] = "stopped_after_grasp"
                return out
            pl = self.place(cup)
            rec["place"] = pl
            if pl.get("ok") is False:
                raise StageStop(pl["why"])
            k = self.decide("egg_place_result", f"蛋 {i + 1}：放进蛋托的 {CUP_NAME[cup]} 杯了吗（头部相机）？", [
                ("y", "yes: the egg sits in that cup"),
                ("m", "the egg is not in a cup (rim, table, basket): leave it, go on with the next egg"),
                ("q", "stop the run")], safe="m",
                facts=dict(egg=i + 1, cup=CUP_NAME[cup], cup_xy=np.round(self.cup_xy(cup), 3).tolist(), lean_deg=pl.get("lean")),
                note="The holder has 4 cups in a 2 x 2 square; near = closer to the robot. Seated = the egg rests down inside the cup.")
            rec["result"] = "seated" if k == "y" else "missed"
            if k == "y":
                self.done_cups.append(cup)
            if k == "q":
                raise StageStop("stop after place")
            if stop_after == "place":
                out["outcome"] = "stopped_after_place"
                return out
        seated = len(self.done_cups)
        out["seated"] = seated
        if seated == 0:
            out["outcome"] = "no_egg_seated"
            return out
        if not self.c.get("lid", False):          # T042: the real egg holder has no lid (11-16 head image)
            out["outcome"] = "completed"
            return out
        k = "y" if seated == len(order) else self.decide("egg_lid_go", f"{seated}/{len(order)} 个蛋放好了，要关盖吗？", [
            ("y", "close the lid now"), ("n", "do not close the lid; end the run")], safe="n", facts=dict(seated=seated))
        if k == "y":
            self.lid()
            k2 = self.decide("egg_lid_result", "蛋托的盖子关上了吗（头部相机）？", [
                ("y", "yes: the lid is down on the holder"), ("n", "no: the lid is still open / half open")], safe="n",
                facts=dict(seated=seated))
            out["lid"] = k2 == "y"
        out["outcome"] = "completed"
        return out
