"""carry_to_lock: geometric servo of the receiver to the pre-insert pose (key blade vertical, keyway aligned, tip
hover_m above the keyhole). Stand-in for the simulator's v255 expert transport segment (CarryRunner + ExpertClient,
not portable to franka); same inputs: the A1 lock, refined by the receiver-wrist KPNet when it is available, and the
key-in-hand pose G (KPNet multi-frame fit, else the nominal grasp)."""
from __future__ import annotations

import math

import numpy as np

from zs.ik import frames as F
from zs.ik import geom
from zs.ik import tools as T
from zs.ik.components import Carry


class GeomServoCarry(Carry):
    """components.carry: impl geom_servo, hover_m, giver_home, refine_lock, reject_m, inhand_G (read by tools.recv_G),
    refine_every (steps between KPNet frames), done_tol (rad), hold_steps."""

    def __init__(self, spec, ctx):
        self.hover = float(spec.take("hover_m", 0.035))
        self.via = float(spec.take("via_m", 0.06))       # first waypoint this much higher ("high"), then down ("pre")
        self.giver_home = bool(spec.take("giver_home", True))
        self.refine = bool(spec.take("refine_lock", True))
        self.reject = float(spec.take("reject_m", 0.03))
        spec.take("inhand_G", None)
        self.every = int(spec.take("refine_every", 3))
        self.tol = float(spec.take("done_tol", 0.01))
        self.hold_steps = int(spec.take("hold_steps", 2))
        # T032 (11-14 19:12 run): the real arm settles ~0.5-1.7 deg from its command (gravity / servo deadband; the
        # student blocks' track error is the same), so 0.01 rad on every joint was never met: carry hovered right above
        # the lock until its budget ran out and A4 never started. Done also when the measured joints are within
        # done_tol_meas of the target, or the error has stopped shrinking for stall_steps while below stall_max.
        # T033: target = demo -> the pre-insert hand pose of the teleop demos (configs/insertkey_demo_insert.json: the
        # right TCP 3.5 cm above where it was with the key in the lock, the mean hand orientation), moved to this lock:
        # the horizontal TCP-to-keyhole offset of the demos rotated by (lock yaw - demo key heading) about the vertical,
        # the demo TCP height. The simulator's nominal-grasp target put the wrist at j4 -86 deg / j6 108 deg (no turn
        # room, keyhole at the edge of the real wrist view); the demos: j4 -75 deg / j6 54 deg. geom = the T024 target.
        self.target_kind = str(spec.take("target", "geom"))
        self.demo = None
        if self.target_kind == "demo":
            import json
            from pathlib import Path
            p = Path(spec.take("demo_file", "robodojo/configs/insertkey_demo_insert.json"))
            if not p.is_absolute():
                p = Path(__file__).resolve().parents[3] / p        # zs/ik -> arx-x5-teleop (T039 port)
            d = json.loads(p.read_text())
            self.demo = dict(p_ins=np.asarray(d["p_ins"], float), rel=np.asarray(d["rel_pre_minus_ins"], float),
                             R=np.asarray(d["R_pre"], float), yaw=math.radians(float(d["key_yaw_deg"])),
                             tip=np.asarray(d["tip_ins_nominal"], float), q_pre=np.asarray(d["q_pre_raw"], float), n=int(d["n"]))
            self.demo_max_dyaw = math.radians(float(spec.take("demo_max_dyaw_deg", 60.0)))
        else:
            spec.take("demo_file", None)
            spec.take("demo_max_dyaw_deg", None)
        self.tol_meas = float(spec.take("done_tol_meas", 0.035))
        self.stall_steps = int(spec.take("stall_steps", 12))
        self.stall_max = float(spec.take("stall_max", 0.07))
        spec.take("keyway_symmetric", False)                 # read by tools.keyway_branches / wrap_dyaw
        # CAD fit of the in-hand pose (geom.fit_inhand_G) only when the A4 estimator also trusts the CAD key geometry
        # (window); with the real labels it does not hold (T022), the touch calibration measures the tip instead
        self.cad_fit = bool(spec.take("cad_fit", ctx.cfg["components"]["insert"].get("estimator", "touch") == "window"))
        spec.done()

    def _target(self, sess, G, high=False, prev_sim=None):
        """Receiver joints (sim) for the key above the keyhole with grasp G. Both keyway branches (key x along / against
        the lock x) are tried, the current one first; a new grasp fit can make the other one the reachable one.
        prev_sim: the previous target (sim joints of the receiver), the best IK seed after a small refit."""
        r = sess.receiver
        if self.demo is not None:
            got = self._demo_target(sess, high, prev_sim)
            if got is not None:
                return got
        h = self.hover + (self.via_now if high else 0.0)
        seeds = [F.recv_entry_raw(r), np.asarray(sess.start_q_raw)[F.ARM_JOINTS[r]]]
        if prev_sim is not None:
            full = np.zeros(14)
            full[F.ARM_JOINTS[r]] = prev_sim
            seeds.insert(0, F.to_raw(full)[F.ARM_JOINTS[r]])
        best = None
        for flip in [sess.key_flip] + [f for f in T.keyway_branches(sess) if f != sess.key_flip]:
            T6 = T.link6_for_key(sess, T.key_target(sess, h, flip), G)
            q, ep, er = T.ik(sess.fk, sess.obs.q, r, T6, seeds=seeds, iters=200, margin_rad=sess.ik_margin)
            if best is None or ep + 0.05 * er < best[1] + 0.05 * best[2]:
                best = (q, ep, er, flip)
            if ep < 0.003 and er < math.radians(3):
                break
        q, ep, er, flip = best
        if ep < 0.003 and er < math.radians(3):
            sess.key_flip = flip
        return F.to_sim(q)[F.ARM_JOINTS[sess.receiver]], ep, er

    def demo_pose(self, sess, high=False):
        """T033: the demo pre-insert TCP pose (station) for the current lock, and the yaw it was turned by."""
        D = self.demo
        hole = F.lock_hole(sess.lock["T"])
        dyaw = (float(sess.lock["yaw"]) - D["yaw"] + math.pi) % (2 * math.pi) - math.pi
        Rz = F.rot_z(dyaw)
        off = D["p_ins"] - D["tip"]                       # demo: TCP minus the key tip, key in the lock
        p = np.array([hole[0], hole[1], 0.0]) + Rz @ np.array([off[0], off[1], 0.0])
        p[2] = D["p_ins"][2]                              # same table and lock: the demos' TCP height
        p = p + Rz @ D["rel"] + np.array([0.0, 0.0, self.via_now if high else 0.0])
        return F.T_of(p, Rz @ D["R"]), dyaw

    def _demo_target(self, sess, high, prev_sim):
        """IK of the demo pose (seeded with the demos' median joints); None -> the geometric target (logged)."""
        r = sess.receiver
        T_tcp, dyaw = self.demo_pose(sess, high)
        self.demo_info = dict(dyaw_deg=round(math.degrees(dyaw), 1), tcp=np.round(T_tcp[:3, 3], 4).tolist())
        if abs(dyaw) > self.demo_max_dyaw:
            self.demo_info["why_not"] = f"lock yaw {math.degrees(dyaw):.0f} deg from the demos (> {math.degrees(self.demo_max_dyaw):.0f})"
            return None
        seeds = [self.demo["q_pre"], F.recv_entry_raw(r)]
        if prev_sim is not None:
            full = np.zeros(14)
            full[F.ARM_JOINTS[r]] = prev_sim
            seeds.insert(0, F.to_raw(full)[F.ARM_JOINTS[r]])
        q, ep, er = T.ik(sess.fk, sess.obs.q, r, F.link6_of_tcp(T_tcp, sess.tcp_off), seeds=seeds, iters=200, margin_rad=sess.ik_margin)
        self.demo_info.update(ik_err_mm=round(ep * 1e3, 1), ik_err_deg=round(math.degrees(er), 1))
        if ep > 0.003 or er > math.radians(3):
            self.demo_info["why_not"] = "demo pose not reachable inside the execution margin"
            return None
        self.demo_info["used"] = True
        return F.to_sim(q)[F.ARM_JOINTS[r]], ep, er

    def _kp_frame(self, sess, store):
        kp = sess.c["kpnet"]
        r = sess.receiver
        rgb, q_img = sess.wrist(r)
        d = kp.detect(rgb, r)
        if d is None:
            return
        cam = sess.fk.camera(r)
        store.append(dict(d=d, K=cam["K"], dist=cam["dist"], Tc=sess.fk.T_station_cam(q_img, r),
                          Ttcp=F.tcp_of_link6(sess.fk.link6(q_img, r), sess.tcp_off)))
        sess.run.save_jpg(f"carry_{sess.step_id:04d}_wrist", rgb)

    def run(self, sess, budget, rate):
        r, g = sess.receiver, sess.side
        G = T.recv_G(sess)
        G_prior = G.copy()
        g_src = "carry_fit" if sess.inhand_G is not None else ("config" if sess.cfg["components"]["carry"].get("inhand_G") is not None else "nominal")
        use_kp = self.refine and bool(sess.c["kpnet"].ready(r).get("ready"))
        top_z = float(sess.lock["T"][2, 3] + F.SLOT_TOP)
        frames: list = []
        self.via_now = 0.0
        # keyway branch for the grasp actually held (not the A1-time nominal): reachable, clockwise room, wrist view
        branch, _both = T.choose_branch(sess, G)
        G_branch, n_branch = G.copy(), 0
        q_pre, ep, er = self._target(sess, G)
        if ep > 0.003 or er > math.radians(3):
            return dict(status="failed", steps=0, why=f"pre-insert pose not reachable (IK {ep * 1e3:.1f} mm / {math.degrees(er):.1f} deg)")
        qt, high = q_pre, False
        for v in (self.via, self.via / 2):         # "high" waypoint: the highest reachable of via, via / 2 (else none)
            if v <= 0:
                continue
            self.via_now = v
            qh, ep, er = self._target(sess, G, True, prev_sim=q_pre)
            if ep < 0.003 and er < math.radians(3):
                qt, high = qh, True
                break
        home = F.to_sim(sess.parking(sess.start_q_raw))[F.ARM_JOINTS[g]]   # HOME pulled inside the execution margin
        n = held = 0
        best = None
        info = dict(lock_src=sess.lock_src, g_src=g_src, kpnet=use_kp, refits=0, via_m=self.via_now if high else 0.0,
                    branch=dict(flip=branch["flip"], turn_room_deg=branch["turn_room_deg"], all_in_view=branch["pre_view"].get("all_in_view"),
                                min_edge_px=branch["pre_view"].get("min_edge_px")), rate=round(rate, 3))
        while n < budget and sess.remaining() > 0:
            st = sess.q_sim()
            cmd = sess.hold_cmd()
            e = qt - st[F.ARM_JOINTS[r]]
            cmd[F.ARM_JOINTS[r]] = st[F.ARM_JOINTS[r]] + e * min(1.0, rate / max(np.abs(e).max(), 1e-9))
            cmd[7 * r + 6] = 0.0
            if self.giver_home:
                eg = home - st[F.ARM_JOINTS[g]]
                cmd[F.ARM_JOINTS[g]] = st[F.ARM_JOINTS[g]] + eg * min(1.0, rate / max(np.abs(eg).max(), 1e-9))
            cmd[7 * g + 6] = 1.0
            sess.replay(cmd)
            n += 1
            if not sess.holding(r):
                return dict(status="failed", steps=n, why="key lost by the receiver during carry", **info)
            if use_kp and n % self.every == 0:
                try:
                    self._kp_frame(sess, frames)
                    changed = False
                    hy = geom.fit_hole([(f["d"], f["K"], f["dist"], f["Tc"]) for f in frames[-6:]], top_z)
                    if hy is not None:
                        hole0 = F.lock_hole(sess.lock["T"])
                        if np.linalg.norm(hy[0][:2] - hole0[:2]) < self.reject:
                            yaw = hy[1]
                            Tl = F.T_of(np.array([0.0, 0.0, 0.0]), F.rot_z(yaw))
                            Tl[:3, 3] = hy[0] - Tl[:3, :3] @ F.LOCKP[0]
                            Tl[2, 3] = sess.lock["T"][2, 3]
                            sess.lock = dict(xy=list(Tl[:2, 3]), yaw=yaw, T=Tl)
                            sess.lock_src = "wrist_kpnet"
                            changed = True
                        else:
                            info["lock_rejected_m"] = round(float(np.linalg.norm(hy[0][:2] - hole0[:2])), 4)
                    cams = (frames[-1]["K"], frames[-1]["dist"]) if frames else None
                    if info.get("teeth_sign") is None and len(frames) >= 4:
                        # which way round the key sits in the hand (KPNet teeth side): decided once, then G is rolled if needed
                        sgn, votes = T.teeth_sign(sess, frames[-10:], G_prior)
                        if sgn != 0:
                            info["teeth_sign"], info["teeth_votes"] = sgn, votes
                            if sgn < 0:
                                G_prior = G_prior @ T.ROLL_Z4
                                G = G_prior
                                sess.inhand_G = G
                                info["g_src"] = "nominal_rolled_by_teeth"
                                changed = True
                                n_branch = -99      # re-pick the branch now
                    if cams and len(frames) >= 3 and self.cad_fit:
                        # prior = the grasp at carry start (fixed, never the last fit: refits must not drift)
                        Gf, gi = geom.fit_inhand_G([(f["d"], f["Tc"]) for f in frames[-6:]], [f["Ttcp"] for f in frames[-6:]], G_prior, cams)
                        info["fit_rms_px"] = None if Gf is None else round(gi["rms_px"], 2)
                        if Gf is not None and gi["rms_px"] < 3.0 and np.linalg.norm(Gf[:3, 3] - G_prior[:3, 3]) < 0.015:
                            G = Gf
                            sess.inhand_G = Gf
                            info["refits"] += 1
                            info["g_src"] = "carry_fit"
                            changed = True
                    if changed and n - n_branch >= 9 and (np.linalg.norm(G[:3, 3] - G_branch[:3, 3]) > 0.003
                                                          or np.linalg.norm(F.rotvec(G[:3, :3] @ G_branch[:3, :3].T)) > math.radians(3)):
                        branch, _both = T.choose_branch(sess, G)    # the fitted grasp moved: re-pick the branch
                        G_branch, n_branch = G.copy(), n
                        info["branch"] = dict(flip=branch["flip"], turn_room_deg=branch["turn_room_deg"], all_in_view=branch["pre_view"].get("all_in_view"),
                                              min_edge_px=branch["pre_view"].get("min_edge_px"), at=n)
                    if changed:
                        qt2, ep, er = self._target(sess, G, high, prev_sim=qt)
                        if ep < 0.003 and er < math.radians(3):
                            qt = qt2
                            best = None                # new target: progress / stall are measured afresh
                        else:                          # the measured grasp / lock make the pre-insert pose unreachable
                            return dict(status="failed", steps=n, why=f"pre-insert pose unreachable with the fitted grasp (IK {ep * 1e3:.0f} mm / {math.degrees(er):.0f} deg)", **info)
                except Exception as e_:  # noqa: BLE001  (a vision error keeps the last target)
                    info["kp_err"] = repr(e_)[:160]
            err_v = np.abs(qt - sess.q_sim()[F.ARM_JOINTS[r]])
            err = float(err_v.max())
            if best is None or err < best[0] - 0.002:     # progress: the error shrank by > 0.002 rad
                best = (err, n)
            stalled = n - best[1] >= self.stall_steps and err < self.stall_max
            if err < max(self.tol, self.tol_meas) or stalled:
                held += 1
                if high:                                  # reached "high": go down to "pre"
                    high, held, best = False, 0, None
                    qt, ep, er = self._target(sess, G, False, prev_sim=qt)
                    continue
                if held >= self.hold_steps or stalled:
                    info["lock_src"] = sess.lock_src
                    info.update(self._residual(sess, G, qt), settled="stalled" if stalled and err >= self.tol_meas else "within_tol")
                    return dict(status="ok", steps=n, **info)
            else:
                held = 0
        info["lock_src"] = sess.lock_src
        info.update(self._residual(sess, G, qt))
        return dict(status="budget", steps=n, why=f"pre-insert pose not reached in {n} steps", **info)

    def _residual(self, sess, G, qt):
        """Where the receiver ended vs the pre-insert target: per-joint error (deg) and the key tip (FK of the measured
        joints with grasp G) vs the target tip above the keyhole (mm)."""
        r = sess.receiver
        e = np.degrees(qt - sess.q_sim()[F.ARM_JOINTS[r]])
        out = dict(joint_err_deg=np.round(e, 2).tolist(), joint_err_max_deg=round(float(np.abs(e).max()), 2))
        di = getattr(self, "demo_info", None)
        out["target"] = dict(di, kind="demo") if di and di.get("used") else dict(kind="geom", demo=di)
        if di and di.get("used"):                       # T033: the residual against the demo pose (tip_err below is vs the geometric target)
            out["tcp_err_mm"] = np.round((sess.tcp(r)[:3, 3] - self.demo_pose(sess)[0][:3, 3]) * 1e3, 1).tolist()
        try:
            Tk = sess.tcp(r) @ G
            tip = Tk[:3, :3] @ F.KEY_PTS[F.TIP] + Tk[:3, 3]
            tgt = T.key_target(sess, self.hover)
            tip_t = tgt[:3, :3] @ F.KEY_PTS[F.TIP] + tgt[:3, 3]
            d = (tip - tip_t) * 1e3
            out.update(tip_err_mm=np.round(d, 1).tolist(), tip_err_xy_mm=round(float(np.linalg.norm(d[:2])), 1))
        except Exception as e_:  # noqa: BLE001
            out["residual_err"] = repr(e_)[:120]
        return out
