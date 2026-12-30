"""A4 insert + turn: the simulator's funnel rule (harness_tools.insert_funnel, 'funnel2' as run by gstkc) on the real
robot. Every control step: KPNet on the receiver wrist image -> geom.measure_key_offset (key tip vs keyhole). Rules:
hover ~25 mm above the lock top and centre there; go down only while |dxy| < lat, tilt < tilt, |dyaw| < yaw; low (< 10 mm)
and off-centre by > lift_lat -> lift back to the hover height; jam (commanded down, < 0.8 mm in 4 steps) -> lift 8 mm;
unstick (holding at the mouth 8 steps) -> lift; key points hidden in the lock -> depth carried by FK from the last valid
measurement; seated (depth > seat, no more descent, tilt < seat_tilt) -> turn clockwise turn_dq / step (late start:
faster), pushing down <= 3 mm, wobble past wobble_from; j6 at its limit -> ratchet (open, wrist back, close).
Motion: the 7-D action of a4native (dx, dy, dz, yaw, tilt_x, tilt_y, grip) in [-1, 1] -> world-frame TCP increments
(vmax, wmax, wtilt), leash, IK (ArmFK) with |dq| <= dq_max per step -- a4native.A4Native.act."""
from __future__ import annotations

import math

import numpy as np

from zs.ik import frames as F
from zs.ik import geom
from zs.ik import tools as T
from zs.ik.components import Insert


class _Cart:
    """a4native.A4Native.act: commanded TCP pose leashed to the measured one, one IK solve, joint step capped."""

    def __init__(self, sess, arm, vmax, wmax, wtilt, dq_max, leash):
        self.s, self.arm = sess, arm
        self.vmax, self.wmax, self.wtilt, self.dq_max, self.leash = vmax, wmax, wtilt, dq_max, leash
        self.reset()

    def reset(self):
        Tt = self.s.tcp(self.arm)
        self.p_cmd, self.R_cmd = Tt[:3, 3].copy(), Tt[:3, :3].copy()

    def command(self, a):
        s, arm = self.s, self.arm
        Tt = s.tcp(arm)
        p, R = Tt[:3, 3], Tt[:3, :3]
        pc = self.p_cmd + np.asarray(a[:3]) * self.vmax
        off = pc - p
        self.p_cmd = p + off * min(1.0, self.leash / max(np.linalg.norm(off), 1e-9))
        w = np.array([a[4] * self.wtilt, a[5] * self.wtilt, a[3] * self.wmax])
        Rc = F.from_rotvec(w) @ self.R_cmd
        if np.linalg.norm(F.rotvec(Rc @ R.T)) < math.radians(10):
            self.R_cmd = Rc
        cmd = self.to_pose(F.T_of(self.p_cmd, self.R_cmd), self.dq_max)
        if getattr(self, "rot_fallback", False) and self.blocked_run > 0:
            # T043 11-16 18:38: the tilt / heading corrections drove the left wrist j4 onto its limit (-87 deg) and every
            # pose after that was 'unreachable' -> held 10 steps -> A4 stopped without ever trying to go down (a pure
            # descent was reachable, j4 even moving off the limit). Unreachable orientation: drop the rotation, keep the
            # hand's present one, do the translation
            self.blocked_run -= 1
            self.R_cmd = R.copy()
            cmd = self.to_pose(F.T_of(self.p_cmd, self.R_cmd), self.dq_max)
            self.rot_blocked = 8                                  # 'rotation blocked recently' for the next 8 steps
        elif getattr(self, "rot_blocked", 0) > 0:
            self.rot_blocked -= 1
        return cmd

    def to_pose(self, T_tcp, dq_max, grip_r=0.0, iters=12):
        s, arm = self.s, self.arm
        q, _ep, _er = s.fk.solve_link6(s.obs.q, arm, F.link6_of_tcp(T_tcp, s.tcp_off), margin_rad=s.ik_margin, iters=iters, lam=0.02)
        self.last_err = (_ep, _er)
        idx = F.ARM_JOINTS[arm]
        if _ep > 0.0015 or _er > math.radians(1.5):
            # the pose is not reachable inside the joint limits / execution margin: a clipped IK moves the hand some
            # other way (offline 8d: the funnel kept correcting 'towards' the hole while the clipped joints carried the
            # key away, 41 mm). Hold instead; the caller counts it (blocked_run) and gives up after a few steps.
            self.blocked_run = getattr(self, "blocked_run", 0) + 1
            cmd = s.hold_cmd()
            cmd[7 * arm + 6] = grip_r
            cmd[7 * (1 - arm) + 6] = 1.0
            return cmd
        self.blocked_run = 0
        dq = q[idx] - s.obs.q[idx]
        dq = dq * min(1.0, s.rate(dq_max) / max(np.abs(dq).max(), 1e-9))   # inside the real per-step cap
        cmd = s.hold_cmd()
        cmd[idx] = F.to_sim(s.obs.q)[idx] + dq
        cmd[7 * arm + 6] = grip_r
        cmd[7 * (1 - arm) + 6] = 1.0
        return cmd


class FunnelInsert(Insert):
    KEYS = ("hover_m", "lat_m", "tilt_deg", "yaw_deg", "lift_lat_m", "seat_m", "seat_tilt_deg", "unstick", "median",
            "median_left", "turn_dq_deg", "turn_max_deg", "turn_k", "turn_push_m", "wobble_deg", "wobble_from_deg", "late",
            "late_rem", "late_turn_dq_deg", "seatv_mm", "fd_v", "fd_top_m", "fd_ind_m", "ratchet", "ratchet_margin_rad",
            "ratchet_back_deg", "ratchet_dq", "ratchet_open_n", "ratchet_close_n", "vmax_m", "wmax_deg", "wtilt_deg",
            "dq_max", "leash_m", "min_rem_ratchet")

    def __init__(self, spec, ctx):
        self.p = {k: spec.take(k) for k in self.KEYS}
        self.no_meas_max = int(spec.take("no_meas_max", 15))
        # real-robot additions (T024 优化):
        self.turn_hold = bool(spec.take("turn_hold", True))                       # simulator KF_TURN_HOLD (off there)
        self.hold_lag = math.radians(float(spec.take("turn_hold_lag_deg", 6.0)))   # target at most this ahead of the hand
        self.hold_min = math.radians(float(spec.take("turn_ok_deg", 30.0)))        # turned this far = done (simulator success: ~30)
        self.push_lag = float(spec.take("turn_push_lag_m", 0.0015))               # push target at most this below the hand
        self.pivot_n = int(spec.take("pivot_median_n", 5))                          # keyhole axis = median of the last n holes
        self.relax_after = int(spec.take("lat_relax_after", 10))                    # 0 = off (simulator behaviour)
        # T043 11-16: orientation unreachable (wrist joint at its limit) -> translate only; while blocked the entry gate is
        # lateral + |heading| < rot_blocked_yaw_deg (tilt not gated: it cannot be corrected) -- try the hole, the jam rule
        # lifts and re-centres if the key does not go in. false / 0 = simulator behaviour (hold, stop after 10 steps)
        self.rot_fallback = bool(spec.take("rot_fallback", False))
        self.rot_blocked_yaw = math.radians(float(spec.take("rot_blocked_yaw_deg", 0.0)))
        self.lat_relax = float(spec.take("lat_relax_m", 0.001))
        # estimator (real KPNet: 1.5 px median / 4.5 px p90 vs hand clicks -> one-frame PnP jitters by mm):
        #   per_frame = the simulator's funnel2 (one PnP per step, optional median);
        #   window    = the key is rigid in the hand and the lock does not move: key-in-hand pose G fitted over the last
        #               g_window frames (all 5 key points visible), keyhole + slot heading = median over hole_window frames;
        #               every step the tip comes from FK x G (simulator a4kp_est "key = link6 x G, slot remembered", but
        #               re-fitted continuously so a key slipping in the fingers is followed while it is visible)
        #   touch     = the method the user chose for the real key (bus T022, 11-13): the CAD key PnP does not work on real
        #               frames (the 5 key points are nearly collinear in the wrist view, the labelled points differ from the
        #               CAD: tip -> blade root 40.2 mm vs 42.8, grasp depth +-15 mm). Touch calibration once per grasp: the key
        #               tip touches the lock top beside the keyhole -> tip = KPNet tip ray x lock-top plane, kept in link6;
        #               blade root = KPNet root ray x sphere(tip, root_len) -> the key axis. Then tip / axis by FK, keyhole +
        #               slot heading = KPNet lock points (median over hole_window frames), key heading = hand x grasp.
        self.est = spec.take("estimator", "touch")
        self.g_window = int(spec.take("g_window", 12))
        self.hole_window = int(spec.take("hole_window", 40))
        self.fit_rms_max = float(spec.take("fit_rms_max_px", 5.0))
        self.touch_off = float(spec.take("touch_off_m", 0.015))          # touch point: this far from the keyhole, across the slot
        self.touch_hover = float(spec.take("touch_hover_m", 0.030))      # start height of the (nominal) tip above the lock top
        self.touch_over = float(spec.take("touch_over_m", 0.025))        # give up if the nominal tip is this far below the top
        self.touch_frames = int(spec.take("touch_frames", 5))
        self.root_len = float(spec.take("root_len_m", 0.0402))           # tip -> blade root as the KPNet labels it (T022)
        self.max_xy = float(spec.take("max_xy_m", 0.03))                 # safety: A4 stops if the hand leaves its start by more
        # T032 (11-14 19:28 run): at the hover the keyhole sits at the top edge of the real right-wrist view (D435 43 deg
        # vertical vs 62 in the simulator; the plan already had it 1.6 px from the edge, a 13 mm deeper real grasp pushed
        # it out): KPNet saw no lock in 15 frames and A4 never moved. Look first: if the hole is not seen at the hover,
        # lift the hand look_lift_m at a time (up to look_lifts times; farther = nearer the image centre) until KPNet has
        # the hole in look_min frames, remember it (the lock does not move), go back down and insert.
        self.look_lifts = int(spec.take("look_lifts", 3))
        self.look_lift = float(spec.take("look_lift_m", 0.03))
        self.look_frames = int(spec.take("look_frames", 5))
        self.look_min = int(spec.take("look_min", 3))
        self.survey = bool(spec.take("survey", True))     # T032: read by the router (tools.survey_lock before the students)
        # T033 (11-14 21:55): at the touch the KPNet tip score was 0.52 / below 0.5 in all 8 frames (19:25: 0.70-0.74)
        # although the detected pixel was steady: the touch accepts the tip from this score (median of >= 3 frames)
        self.touch_tip_vis = float(spec.take("touch_tip_vis", 0.35))
        # T040 (user 11-16 00:07 run: the key went into the keyhole, then every time at ~4-5 mm the KPNet tip estimate
        # froze at about -5 mm and its tilt jumped to 8-14 deg -- the tip is hidden in the lock, the wrist images show a
        # straight key going deeper -- so the funnel's tilt / off-centre rules lifted it out 11 times and the seat (depth
        # > 22 mm by KPNet) was never reached). FK depth: once a VALID KPNet reading has the tip >= fk_entry_m below the
        # lock top and centred (< lift_lat), the key is rigid in the hand: depth = that reading + the hand's measured descent
        # (FK); KPNet tilt / depth are ignored, the hand only goes straight down (1 mm / step, no sideways / tilt moves).
        # depth >= fk_seat_m (user: "下降超过 2 cm") -> push on to the bottom (stall, or fk_push_max_m) and turn.
        # Blocked before fk_seat_m (the hand stops going down for fk_stall_steps while commanded down) -> hold (no
        # pressing), lift 10 mm and back to the normal funnel; fk_max_jams times -> this A4 call ends (Astra decides).
        self.fk_mode = bool(spec.take("fk_depth", True))
        self.fk_entry = float(spec.take("fk_entry_m", 0.002))
        self.fk_entry_max = float(spec.take("fk_entry_max_m", 0.008))   # T043: a first reading deeper than this = KPNet outlier
        self.fk_entry_n = int(spec.take("fk_entry_n", 2))               # T043: frames in a row
        self.fk_seat = float(spec.take("fk_seat_m", 0.020))
        self.fk_push_max = float(spec.take("fk_push_max_m", 0.028))
        self.fk_stall = int(spec.take("fk_stall_steps", 4))
        self.fk_max_jams = int(spec.take("fk_max_jams", 3))
        spec.done()
        if self.est not in ("touch", "window", "per_frame"):
            from zs.ik.components import ConfigError
            raise ConfigError("components.insert.estimator: touch / window / per_frame")
        miss = [k for k, v in self.p.items() if v is None]
        if miss:
            from zs.ik.components import ConfigError
            raise ConfigError(f"components.insert 缺少 {miss}")

    def run(self, sess, budget):
        P = self.p
        kp = sess.c["kpnet"]
        r = sess.receiver
        kinfo = kp.ready(r)
        if not kinfo.get("ready"):
            return dict(status="failed", steps=0, why="KPNet not ready for receiver %s (components.kpnet = %s): %s"
                        % (("left", "right")[r], getattr(kp, "impl_name", "?"), str(kinfo.get("why", ""))[:160]))
        fk = sess.fk
        cam = fk.camera(r)
        K, dist = cam["K"], cam["dist"]
        late = bool(P["late"]) and sess.remaining() < int(P["late_rem"])
        turn_dq = math.radians(float(P["late_turn_dq_deg"] if late else P["turn_dq_deg"]))
        SEATV, FD = late, late
        SEATV_MM = float(P["seatv_mm"]) / 1e3
        LAT, TILT, YAW = float(P["lat_m"]), math.radians(float(P["tilt_deg"])), math.radians(float(P["yaw_deg"]))
        HOVER, SEAT, LIFT_LAT = float(P["hover_m"]), float(P["seat_m"]), float(P["lift_lat_m"])
        SEAT_TILT = math.radians(float(P["seat_tilt_deg"]))
        VMAX, WTILT, WMAX = float(P["vmax_m"]), math.radians(float(P["wtilt_deg"])), math.radians(float(P["wmax_deg"]))
        UNSTICK = bool(P["unstick"])
        NMED = int(P["median_left"] if r == 0 else P["median"])
        RAT = P["ratchet"] in ("both", F.NM[r])
        WOB, WOB_FROM = float(P["wobble_deg"]), math.radians(float(P["wobble_from_deg"]))
        top_z = float(sess.lock["T"][2, 3] + F.SLOT_TOP)
        G = T.recv_G(sess)
        ex = _Cart(sess, r, VMAX, WMAX, WTILT, float(P["dq_max"]), float(P["leash_m"]))
        ex.rot_fallback = self.rot_fallback
        st = dict(last=None, lift_to=None, zs=[], lifts=0, jams=0, cmd_down=0, hist=[], hold_n=0, unstick=0, no_meas=0)
        turn = None
        seated_at = None
        n = 0
        Tk_last = None
        rat_log = []
        lim6 = fk.limits[5]

        def hand_turn():
            """clockwise hand turn since the seat, measured (FK), incl. the angle before a ratchet."""
            return turn["off"] - float(F.rotvec(sess.link6(r)[:3, :3] @ turn["R0"].T)[2])

        def summary(status, why=None):
            return dict(status=status, steps=n, why=why, seated_step=seated_at, lifts=st["lifts"], jams=st["jams"],
                        unstick=st["unstick"], late=late, lat_relaxed=bool(st.get("relaxed")), turned_deg=None if turn is None else round(math.degrees(hand_turn()), 1),
                        pivot_xy=None if turn is None else np.round(turn["ax"], 4).tolist(), estimator=self.est,
                        g_fits=st.get("g_fits", 0), g_rms_px=st.get("g_rms"), hole_frames=len(st.get("hwin", [])), slot_frames=len(st.get("lwin", [])),
                        touch={k: v for k, v in (st.get("touch") or {}).items() if k not in ("tip_l6", "root_l6")},
                        ratchet=rat_log, kp_ms=getattr(kp, "last_ms", None),
                        hole_src=st.get("hole_src", "a4_kpnet"), max_excursion_mm=round(1e3 * st.get("exc", 0.0), 1),
                        look=st.get("look"))

        if self.est == "touch":
            tc = self._touch(sess, r, kp, K, dist, top_z, G, ex, float(P["dq_max"]), st)
            n += tc["steps"]
            budget += tc["steps"]                     # the simulator budget had no touch phase
            st["touch"] = tc
            sess.event("a4_touch", **{k: v for k, v in tc.items() if k not in ("tip_l6", "root_l6")})
            if not tc["ok"]:
                return summary("failed", "touch calibration: " + tc["why"])
            if tc.get("xsign", 1.0) < 0:
                # the teeth are on the other side than the grasp G says (carry could not tell): roll G by 180 deg and let
                # carry bring the key back over the keyhole the right way round; the touched tip stays valid (same grasp)
                G = G @ T.ROLL_Z4
                sess.inhand_G = G
                st["touch"]["xsign"] = 1.0
                g_ = sess.cfg["gstkc"]
                rc = sess.c["carry"].run(sess, sess.scaled(int(g_["carry_budget"]), float(g_["fast_carry_rate"])),
                                         sess.rate(float(g_["fast_carry_rate"])))
                n += rc["steps"]
                budget += rc["steps"]
                st["touch"]["recarry"] = {k: rc.get(k) for k in ("status", "steps", "why")}
                if rc["status"] != "ok":
                    return summary("failed", "key held the other way round; re-carry: " + str(rc.get("why")))
            ex.reset()
        if self.est == "touch" and st.get("hole_w") is None and getattr(sess, "lock_src", None) in ("wrist_kpnet", "survey_kpnet", "a4_look"):
            # keyhole until A4's own frames see hole + slot end: the lock as carry refined it from the wrist KPNet
            # (a shallow grasp can keep them out of view at the hover; 8d -12 mm). Replaced by the A4 window fit.
            Tl = sess.lock["T"]
            st["hole_w"] = (np.asarray(F.lock_hole(Tl), float), math.atan2(Tl[1, 0], Tl[0, 0]))
            st["hole_src"] = "carry"
        if self.est == "touch" and st.get("hole_w") is None and self.look_lifts >= 0:
            lk = self._look(sess, r, kp, K, dist, top_z, G, ex, st)
            n += lk["steps"]
            budget += lk["steps"]
            st["look"] = lk
            sess.event("a4_look", **lk)
            if not lk["found"]:
                k = sess.confirm(f"  A4：换了 {lk['lifts']} 个观察位姿（倾斜 / 抬高，共 {lk.get('n_candidates', 0)} 个可达候选）后右腕 KPNet 仍没看到锁孔。"
                                 "s 按摆放表的锁位置继续插 / h 结束本局并两臂归零 / q 结束本局", "shq", kind="stage_failed",
                                 options=[("s", "按摆放表的锁位置继续插（没有 KPNet 锁孔）"), ("q", "结束本局（两臂保持）")],
                                 operator_only=[("h", "结束本局并两臂归零（张爪、抬起、回开始位姿）")],
                                 moves="s", safe="q", facts=dict(a4_look=lk),
                                 note="The receiver's wrist camera did not see the keyhole even after lifting the key. s = insert "
                                      "at the lock position from the layout table (fine only if the head camera shows the key "
                                      "right above the keyhole); q = stop.")
                if k == "h":
                    from zs.ik.session import HomeRequest
                    raise HomeRequest("operator chose h when A4 did not see the keyhole")
                if k != "s":
                    return summary("failed", f"keyhole not seen by the wrist KPNet (hover + {lk['lifts']} view poses, {lk['frames']} frames)")
                Tl = sess.lock["T"]
                st["hole_w"] = (np.asarray(F.lock_hole(Tl), float), math.atan2(Tl[1, 0], Tl[0, 0]))
                st["hole_src"] = "scene_after_look"
            elif lk.get("hole_vs_layout_mm", 0.0) > 15.0:
                # the real keyhole is away from the layout lock carry aimed at: move the lock there and carry again, so A4
                # starts above the real hole (its own safety stop is 3 cm of hand travel)
                hole, yaw = np.asarray(st["hole_w"][0], float), float(st["hole_w"][1])
                Tl = F.T_of(np.zeros(3), F.rot_z(yaw))
                Tl[:3, 3] = hole - Tl[:3, :3] @ F.LOCKP[0]
                Tl[2, 3] = sess.lock["T"][2, 3]
                sess.lock, sess.lock_src = dict(xy=list(Tl[:2, 3]), yaw=yaw, T=Tl), "a4_look"
                g_ = sess.cfg["gstkc"]
                rc = sess.c["carry"].run(sess, sess.scaled(int(g_["carry_budget"]), float(g_["fast_carry_rate"])),
                                         sess.rate(float(g_["fast_carry_rate"])))
                n += rc["steps"]
                budget += rc["steps"]
                lk["recarry"] = {k: rc.get(k) for k in ("status", "steps", "why", "joint_err_max_deg", "tip_err_xy_mm")}
                sess.event("a4_look_recarry", **lk["recarry"])
                if rc["status"] == "failed":
                    return summary("failed", "keyhole seen away from the layout; re-carry: " + str(rc.get("why")))
            ex.reset()

        xy0 = sess.tcp(r)[:2, 3].copy()     # A4 starts over the keyhole (carry / touch put it there)
        while n < budget and sess.remaining() > 0:
            # ------------------------------------------------- safety: the hand stays near where A4 started
            # (offline 8d -12 mm with a view-lift: a 2-frame keyhole fit drifted with the hand and A4 followed it 23 cm
            # sideways and 13 cm down; the hole is never more than a few mm from the A4 start, so leave on > max_xy)
            st["exc"] = max(st.get("exc", 0.0), float(np.linalg.norm(sess.tcp(r)[:2, 3] - xy0)))
            if st["exc"] > self.max_xy and turn is None:
                return summary("failed", f"A4 hand moved {1e3 * st['exc']:.0f} mm sideways from its start (> {1e3 * self.max_xy:.0f}): "
                                         "keyhole estimate not trusted, stopped")
            # ---------------------------------------------------------- measure
            rgb, q_img = sess.wrist(r)
            d = kp.detect(rgb, r)
            sess.run.save_jpg(f"a4_{sess.step_id:04d}_wrist", rgb)
            tcp_m = F.tcp_of_link6(fk.link6(q_img, r), sess.tcp_off)
            if d is None:
                m = dict(valid=False)
            else:
                Tc = fk.T_station_cam(q_img, r)
                m = geom.measure_key_offset(d, K, dist, Tc, Tk_last if Tk_last is not None else tcp_m @ G, top_z)
            if m["valid"] and (Tk_last is None or np.linalg.norm(m["T_key"][:3, 3] - Tk_last[:3, 3]) < 0.02):
                Tk_last = m["T_key"]
                st["last"] = dict(tip=m["tip"], tcp_z=float(tcp_m[2, 3]), tcp_xy=tcp_m[:2, 3].copy(), Rin=tcp_m[:3, :3].T @ m["T_key"][:3, :3], m=m)
                st.setdefault("holes", []).append(np.asarray(m["hole"], float)[:2])
            if self.est in ("window", "touch") and d is not None and turn is None:
                self._window_update(st, np.asarray(d, float), K, dist, fk.T_station_cam(q_img, r), tcp_m, top_z, G,
                                    fit_key=self.est == "window", lock_yaw=float(sess.lock["yaw"]))
            tcp = sess.tcp(r)
            L = st["last"]
            a = np.zeros(7)
            a[6] = -1.0
            if self.est == "touch" and st.get("hole_w") is not None:
                # tip / axis from the touch calibration (link6 frame) by FK; key heading = hand x grasp (a flat key between
                # parallel fingers: its roll about its own axis is set by the fingers)
                st["G_w"] = self._touch_G(st, sess.link6(r), tcp, G)
            W_ok = self.est in ("window", "touch") and st.get("G_w") is not None and st.get("hole_w") is not None
            if L is None and not W_ok:
                st["no_meas"] += 1
                if st["no_meas"] >= self.no_meas_max:
                    return summary("failed", f"no valid KPNet measurement in {st['no_meas']} frames")
            elif turn is None:
                above = tilt = dyaw = 0.0
                dxy_cur = np.zeros(2)
                kz = np.array([0.0, 0.0, 1.0])
                if L is not None:                              # per-frame path (simulator funnel2 + median)
                    above = m["tip_above_mm"] / 1e3 if m["valid"] else L["tip"][2] + (float(tcp[2, 3]) - L["tcp_z"]) - top_z
                    Rk = tcp[:3, :3] @ L["Rin"]
                    kz = Rk[:, 2]
                    tilt = math.acos(float(np.clip(kz[2], -1, 1)))
                    mm = m if m["valid"] else L["m"]
                    dxy = np.array([mm["dx_mm"], mm["dy_mm"]]) / 1e3
                    dxy_cur = dxy if m["valid"] else dxy + (tcp[:2, 3] - L["tcp_xy"])
                    dyaw = math.radians(mm["dyaw_deg"]) if mm.get("dyaw_deg") is not None else 0.0
                    kyaw = math.atan2(tcp[1, 1], tcp[0, 1])             # hand heading about the vertical from FK only (no PnP noise)
                    if m["valid"]:
                        st["hist"].append(dict(dxy=dxy, xy=tcp[:2, 3].copy(), above=above, z=float(tcp[2, 3]),
                                               dyaw=None if m.get("dyaw_deg") is None else math.radians(m["dyaw_deg"]), kyaw=kyaw))
                    if NMED > 1 and len(st["hist"]) >= 2:
                        # median of the last NMED readings, each carried to now by the hand motion (FK); the simulator did this
                        # for the lateral offset only -- on the real KPNet the keyway heading (two points 14 mm apart) and the
                        # tip height jitter as much, so they get the same treatment
                        H = st["hist"][-NMED:]
                        dxy_cur = np.median([h["dxy"] + (tcp[:2, 3] - h["xy"]) for h in H], axis=0)
                        if m["valid"] and above > 0.010:          # approach only: at the mouth the median would lag the entry
                            above = float(np.median([h["above"] + (float(tcp[2, 3]) - h["z"]) for h in H]))
                        ys = [h["dyaw"] + (kyaw - h["kyaw"]) for h in H if h["dyaw"] is not None]
                        if ys:
                            dyaw = (float(np.median(ys)) + math.pi / 2) % math.pi - math.pi / 2
                if W_ok:                                       # window estimator: everything from FK x G and the fixed hole
                    Tk_w = tcp @ st["G_w"]
                    tip_w = Tk_w[:3, :3] @ F.KEY_PTS[F.TIP] + Tk_w[:3, 3]
                    hole_w, syaw_w = st["hole_w"]
                    dxy_cur = tip_w[:2] - hole_w[:2]
                    above = float(tip_w[2] - top_z)
                    kz = Tk_w[:3, 2]
                    tilt = math.acos(float(np.clip(kz[2], -1, 1)))
                    dyaw = T.wrap_dyaw(sess, math.atan2(Tk_w[1, 0], Tk_w[0, 0]) - syaw_w)   # full circle: the teeth must go into the slot side
                depth = -above
                lat_now = self.lat_relax if st.get("relaxed") else LAT
                centred = np.linalg.norm(dxy_cur) < lat_now and tilt < TILT and abs(dyaw) < YAW
                if not centred and self.rot_blocked_yaw > 0 and getattr(ex, "rot_blocked", 0) > 0:
                    centred = np.linalg.norm(dxy_cur) < lat_now and abs(dyaw) < max(YAW, self.rot_blocked_yaw)
                    if centred and not st.get("rot_try"):
                        st["rot_try"] = True
                        sess.event("a4_rot_blocked_try", tilt_deg=round(math.degrees(tilt), 1), dyaw_deg=round(math.degrees(dyaw), 1),
                                   dxy_mm=(dxy_cur * 1e3).round(2).tolist())
                        print(f"  [A4] 腕关节到限位、姿态扶不正（倾斜 {math.degrees(tilt):.0f}°）：对准了位置就直接往下插试试", flush=True)
                zs = st["zs"]
                sv = SEATV and len(zs) >= 3 and st["cmd_down"] >= 2 and zs[-1] - zs[-2] > -SEATV_MM and zs[-2] - zs[-3] > -SEATV_MM
                # ---------------- T040 FK depth (see __init__): KPNet only decides the entry; then the hand's descent
                fk_done, fk_seat_now = False, False
                if self.fk_mode:
                    fkst = st.get("fk")
                    zt = float(tcp[2, 3])
                    # T043 11-16 18:43 (turned in the air): 12 mm above the lock top one KPNet frame said 32.8 mm BELOW it (the
                    # hand had moved ~1 mm); that single frame started FK depth at 32.8 >= fk_push_max -> 'seated' -> turned.
                    # Entry now needs fk_entry_n frames in a row with fk_entry <= depth <= fk_entry_max_m, each consistent
                    # with the hand's descent since the last reading above the top (KPNet not more than 6 mm deeper)
                    ok_e = (fkst is None and st.get("fk_lift") is None and L is not None and m["valid"] and depth >= self.fk_entry)
                    if ok_e:
                        ref = next((h for h in reversed(st["hist"][:-1]) if h["above"] > 0.004), None)
                        pred = None if ref is None else (ref["z"] - zt) - ref["above"]
                        why = ("deeper than fk_entry_max" if depth > self.fk_entry_max else
                               "deeper than the hand went" if pred is not None and depth > pred + 0.006 else None)
                        if why:
                            ok_e = False
                            st["fk_rej"] = st.get("fk_rej", 0) + 1
                            if st["fk_rej"] <= 5:
                                sess.event("a4_fk_entry_rejected", depth_mm=round(depth * 1e3, 1), why=why,
                                           hand_pred_mm=None if pred is None else round(pred * 1e3, 1))
                            # the outlier must not drive the funnel either (its own seat rule: depth > seat_m): clip it to
                            # what the hand's descent explains
                            depth = min(depth, pred if pred is not None else self.fk_entry_max)
                            above = -depth
                    ok_e = ok_e and np.linalg.norm(dxy_cur) < LIFT_LAT
                    st["fk_cand"] = st.get("fk_cand", 0) + 1 if ok_e else 0
                    if ok_e and st["fk_cand"] >= self.fk_entry_n:
                        depth = min(depth, self.fk_entry_max)
                        fkst = st["fk"] = dict(z0=zt, d0=depth, zmin=zt, stall=0, step=sess.step_id)
                        sess.event("a4_fk_entry", depth_mm=round(depth * 1e3, 1), dxy_mm=(dxy_cur * 1e3).round(2).tolist(),
                                   tilt_deg=round(math.degrees(tilt), 1))
                        print(f"  [A4] 钥匙尖已在锁顶以下 {depth * 1e3:.1f} mm：改用手的下降量算深度，竖直往下推", flush=True)
                    if st.get("fk_lift") is not None:                    # lifting out after a block
                        fk_done = True
                        a[2] = 0.6 if zt < st["fk_lift"] else 0.0
                        if zt >= st["fk_lift"]:
                            st["fk_lift"] = None
                            ex.reset()
                    elif fkst is not None:
                        fk_done = True
                        depth = fkst["d0"] + (fkst["z0"] - zt)
                        above, tilt = -depth, 0.0
                        if zt < fkst["zmin"] - 0.0003:
                            fkst["zmin"], fkst["stall"] = zt, 0
                        else:
                            fkst["stall"] += 1
                        if depth >= self.fk_seat and (fkst["stall"] >= 2 or depth >= self.fk_push_max):
                            fk_seat_now = True                           # at the bottom (or deep enough): turn
                        elif fkst["stall"] >= self.fk_stall:             # blocked before fk_seat: no pressing, lift, retry
                            st["jams"] += 1
                            sess.event("a4_fk_blocked", depth_mm=round(depth * 1e3, 1), jams=st["jams"])
                            print(f"  [A4] 推到 {depth * 1e3:.1f} mm 推不动了（第 {st['jams']} 次）：抬起 10 mm 重对", flush=True)
                            st["fk"] = None
                            st["fk_lift"] = zt + 0.010
                            ex.reset()
                            a[2] = 0.6
                            if st["jams"] >= self.fk_max_jams:
                                return summary("failed", f"key blocked {st['jams']} times before {self.fk_seat * 1e3:.0f} mm "
                                                         f"(last at {depth * 1e3:.1f} mm, FK depth)")
                        elif fkst["stall"] >= 2:
                            ex.reset()                                   # not going down: hold, do not press
                            a[2] = 0.0
                        else:
                            a[2] = -0.25                                 # 1 mm / step straight down
                if fk_done and not fk_seat_now:
                    pass
                elif fk_seat_now or (depth > SEAT and len(zs) >= 3 and (zs[-1] - zs[-3] > -0.0005 or sv) and tilt < SEAT_TILT):
                    T6 = sess.link6(r)
                    # turn axis = the vertical line through the keyhole (last measured hole, else the key tip carried by FK).
                    # The simulator turned about the TCP axis, which is fine only when the key sits on it (A4 G0: 0.3 mm
                    # off); the nominal real grasp puts it ~8 mm off -> turning about the TCP would drag the key sideways.
                    # median of the last pivot_n hole measurements (one reading carries the KPNet jitter into the pivot)
                    holes = st.get("holes", [])[-self.pivot_n:]
                    ax = (np.asarray(st["hole_w"][0], float)[:2] if W_ok else
                          np.median(np.array(holes), axis=0) if holes else np.asarray(L["tip"], float)[:2])
                    turn = dict(k=0, R0=T6[:3, :3].copy(), Rt0=tcp[:3, :3].copy(), tcp0=tcp[:3, 3].copy(), ax=ax, off=0.0, rat=0)
                    seated_at = sess.step_id
                    sess.event("a4_seated", depth_mm=round(depth * 1e3, 1), tilt_deg=round(math.degrees(tilt), 2))
                else:
                    if depth < 0 or (UNSTICK and depth < 0.003):
                        a[:2] = np.clip(-dxy_cur / VMAX, -1, 1) * 0.8
                        tv = np.cross(kz, [0.0, 0.0, 1.0])
                        a[4:6] = np.clip(tv[:2] / WTILT, -1, 1) * 0.8
                        a[3] = float(np.clip(-dyaw / WMAX, -1, 1)) * 0.5
                    jam = st["cmd_down"] >= 4 and len(zs) >= 4 and zs[-1] - zs[-4] > -0.0008 and depth < SEAT
                    if st["lift_to"] is not None:
                        a[2] = 0.6 if above < st["lift_to"] else 0.0
                        if above >= st["lift_to"]:
                            st["lift_to"] = None
                    elif jam:
                        st["jams"] += 1
                        st["lift_to"] = max(above + 0.008, 0.004)
                        st["cmd_down"] = 0
                        a[2] = 0.6
                    elif above > HOVER + 0.003:
                        a[2] = -0.5 if np.linalg.norm(dxy_cur) < 0.004 else -0.25
                    elif centred or depth > 0.003:
                        a[2] = -0.25 if (-0.004 < above < 0.010 or depth > 0.003) else -0.5
                        if FD and ((centred and above >= float(P["fd_top_m"]) and depth <= 0.003) or depth > float(P["fd_ind_m"])):
                            a[2] = -float(P["fd_v"])
                    elif above < 0.010 and np.linalg.norm(dxy_cur) > LIFT_LAT:
                        st["lifts"] += 1
                        st["lift_to"] = HOVER
                        a[2] = 0.6
                    else:
                        a[2] = 0.0
                    if UNSTICK:
                        st["hold_n"] = st["hold_n"] + 1 if (a[2] == 0.0 and st["lift_to"] is None and above < 0.010 and depth < 0.003) else 0
                        if st["hold_n"] >= 8:
                            st["hold_n"] = 0
                            st["lifts"] += 1
                            st["lift_to"] = HOVER
                            a[2] = 0.6
                            st["unstick"] += 1
                    st["cmd_down"] = st["cmd_down"] + 1 if a[2] < 0 else 0
                    # hover relax (real-robot addition): held at the hover height, never centred for relax_after steps
                    # (KPNet jitter after the median > lat) -> lateral gate lat_relax; jams / off-centre lifts still guard entry
                    st["hover_n"] = st.get("hover_n", 0) + 1 if (a[2] == 0.0 and st["lift_to"] is None and above >= 0.010) else 0
                    if self.relax_after > 0 and not st.get("relaxed") and st["hover_n"] >= self.relax_after:
                        st["relaxed"] = True
                        sess.event("a4_relax", lat_mm=self.lat_relax * 1e3)
                sess.event("a4", valid=bool(m["valid"]), above_mm=round(above * 1e3, 2), dxy_mm=(dxy_cur * 1e3).round(2).tolist(),
                           hole_mm=None if st.get("hole_w") is None else np.round(np.asarray(st["hole_w"][0])[:2] * 1e3, 1).tolist(),
                           hole_src=st.get("hole_src"),
                           tilt_deg=round(math.degrees(tilt), 2), dyaw_deg=round(math.degrees(dyaw), 2), a=a.round(3).tolist(),
                           rms_px=m.get("rms_px"), lifts=st["lifts"], jams=st["jams"],
                           fk=None if st.get("fk") is None else dict(stall=st["fk"]["stall"]), fk_lift=st.get("fk_lift") is not None)
            # ---------------------------------------------------------- ratchet (j6 at its limit while turning)
            if turn is not None and RAT and turn["rat"] < 1 and turn["k"] >= 3 and sess.remaining() > int(P["min_rem_ratchet"]):
                q6 = float(sess.obs.q[F.ARM_JOINTS[r][5]])
                mg = float(P["ratchet_margin_rad"]) + float(sess.ik_margin[5])   # + the planning margin (IK never goes closer), else never reached
                # j6 at its limit, or the turn has not been feasible (any joint limit, IK) for 2 steps: right receiver with
                # the simulator grasp seats at j6 ~108-120 deg (real limit 120) with 0-30 deg of turn room (11-13 reach table)
                if q6 > lim6[1] - mg or q6 < lim6[0] + mg or turn.get("infeasible_run", 0) >= 2:
                    used = self._ratchet(sess, r, turn, q6, lim6, rat_log)
                    budget += used
                    ex.reset()
                    continue
            # ---------------------------------------------------------- act
            if turn is None:
                cmd = ex.command(a)
                if getattr(ex, "blocked_run", 0) >= 10:
                    return summary("failed", "A4 pose not reachable inside the joint limits / execution margin for 10 steps "
                                             f"(IK {ex.last_err[0] * 1e3:.1f} mm / {math.degrees(ex.last_err[1]):.1f} deg): held, stopped")
            else:
                turn["k"] += 1
                tmx = math.radians(float(P["turn_max_deg"])) - turn["off"]
                tgt = min(turn["k"] * turn_dq, tmx)
                meas = hand_turn() - turn["off"]                      # since the last (re)grip
                if self.turn_hold:                                    # KF_TURN_HOLD: never wind the target up on a stuck key
                    if meas > turn.get("best", -9.0) + math.radians(0.3):
                        turn["best"], turn["since"] = meas, 0
                    else:
                        turn["since"] = turn.get("since", 0) + 1
                    if tgt - meas > self.hold_lag:
                        turn["k"] -= 1
                        tgt = min(meas + self.hold_lag, tmx)
                pa = np.r_[turn["ax"], top_z - SEAT]                 # pivot: keyhole axis at the seated tip depth (wobble tilts about the tip)
                cmd = None
                # the turn target must be reachable WITHOUT moving the key off the keyhole axis: near the joint limits the
                # IK would otherwise trade position for rotation and drag the seated key sideways (seen offline: 6 mm).
                # Try the target, half way back to the measured turn, the measured turn; else hold (the turn-hold stop rule ends it).
                for tg in (tgt, 0.5 * (tgt + max(meas, 0.0)), max(meas, 0.0)):
                    Rw = F.rot_z(-tg)                                 # clockwise seen from above
                    if WOB > 0 and tg > WOB_FROM:
                        ph = turn["k"] % 4
                        wax = np.array([1.0, 0.0, 0.0]) if ph % 2 == 0 else np.array([0.0, 1.0, 0.0])
                        Rw = F.from_rotvec(wax * math.radians(WOB) * (1.0 if ph < 2 else -1.0)) @ Rw
                    tp = pa + Rw @ (turn["tcp0"] - pa) + np.array([0.0, 0.0, -min(0.0005 * turn["k"], float(P["turn_push_m"]))])
                    # push-down bounded by the tracking lag: a position-controlled arm pressing on the seat makes a force
                    # ~ (command - measured); never command more than push_lag below where the hand is
                    tp[2] = max(tp[2], float(sess.tcp(r)[2, 3]) - self.push_lag)
                    c_ = ex.to_pose(F.T_of(tp, Rw @ turn["Rt0"]), 0.08, iters=40)
                    if ex.last_err[0] < 0.001 and ex.last_err[1] < math.radians(1.0):
                        cmd, tgt = c_, tg
                        turn["infeasible_run"] = 0 if tg > max(meas, 0.0) + 1e-6 else turn.get("infeasible_run", 0) + 1
                        break
                if cmd is None:
                    cmd = sess.hold_cmd()
                    cmd[7 * r + 6] = 0.0
                    cmd[7 * (1 - r) + 6] = 1.0
                    turn["infeasible"] = turn.get("infeasible", 0) + 1
                    turn["infeasible_run"] = turn.get("infeasible_run", 0) + 1
                    turn["since"] = turn.get("since", 0) + 1
                T6m = sess.link6(r)
                sess.event("a4_turn", k=turn["k"], target_deg=round(math.degrees(tgt + turn["off"]), 1),
                           hand_deg=round(math.degrees(turn["off"] - float(F.rotvec(T6m[:3, :3] @ turn["R0"].T)[2])), 1),
                           q6=round(float(sess.obs.q[F.ARM_JOINTS[r][5]]), 3), q6_cmd=round(float(cmd[F.ARM_JOINTS[r][5]]), 3))
            sess.replay(cmd)
            st["zs"].append(float(sess.tcp(r)[2, 3]))
            n += 1
            if turn is not None:
                since = turn.get("since", 0)
                done = (turn["k"] > int(P["turn_k"]) and (not self.turn_hold or hand_turn() >= self.hold_min or since >= 12)) \
                    or (self.turn_hold and since >= 25)       # simulator stop rule with KF_TURN_HOLD
                if done:
                    if hand_turn() >= self.hold_min:
                        return summary("ok")
                    return summary("failed", f"turn stalled at {math.degrees(hand_turn()):.0f} deg (< {math.degrees(self.hold_min):.0f})")
        if turn is not None and hand_turn() >= self.hold_min:   # budget ran out after the key was turned far enough
            return summary("ok", "budget used up after the turn")
        return summary("budget", f"A4 not finished in {n} steps" + ("" if turn is None else f" (turned {math.degrees(hand_turn()):.0f} deg)"))

    @staticmethod
    def _touch_G(st, T6, tcp, G):
        """Key pose (as key-in-TCP, so the window code path uses it unchanged) from the touch calibration: tip and blade
        root in link6 by FK, key x from the grasp (orthogonalised to the measured axis)."""
        tip = T6[:3, :3] @ st["touch"]["tip_l6"] + T6[:3, 3]
        root = T6[:3, :3] @ st["touch"]["root_l6"] + T6[:3, 3]
        z = (root - tip) / max(np.linalg.norm(root - tip), 1e-9)
        x = (tcp[:3, :3] @ G[:3, :3])[:, 0] * float(st["touch"].get("xsign", 1.0))   # teeth side checked at the touch
        x = x - (x @ z) * z
        x = x / max(np.linalg.norm(x), 1e-9)
        R = np.stack([x, np.cross(z, x), z], 1)
        return np.linalg.inv(tcp) @ F.T_of(tip - R @ F.KEY_PTS[F.TIP], R)

    def _touch(self, sess, r, kp, K, dist, top_z, G, ex, dq_max, st):
        """Touch calibration (once per grasp). 1) bring the nominal tip (TCP x G) above the lock top, touch_off beside the
        keyhole across the slot; 2) go down <= 1 mm per step, never commanding more than turn_push_lag below the hand
        (bounded force), until the hand stops (contact: < 0.6 mm in 3 steps); 3) with the arm still, touch_frames KPNet
        frames: tip = tip ray x lock-top plane, root = root ray x sphere(tip, root_len), both stored in link6;
        4) lift back to touch_hover. Returns dict(ok, why, steps, tip_l6, root_l6, depth_err_mm = nominal - measured tip)."""
        fk = sess.fk
        Tl = sess.lock["T"]
        tgt = F.lock_hole(Tl) + Tl[:3, :3] @ np.array([0.0, self.touch_off, 0.0])
        steps = 0
        out = dict(ok=False, why="", steps=0)

        def tip_nom():
            Tk = sess.tcp(r) @ G
            return Tk[:3, :3] @ F.KEY_PTS[F.TIP] + Tk[:3, 3]

        def move(dp):
            Tt = sess.tcp(r).copy()
            Tt[:3, 3] += dp
            sess.replay(ex.to_pose(Tt, dq_max, iters=30))

        for _ in range(60):                                          # 1) over the touch point
            e = np.r_[tgt[:2] - tip_nom()[:2], top_z + self.touch_hover - tip_nom()[2]]
            if np.linalg.norm(e) < 0.001:
                break
            move(e * min(1.0, 0.004 / np.linalg.norm(e)))
            steps += 1
        zs = [float(sess.tcp(r)[2, 3])]
        contact = False
        for _ in range(int((self.touch_hover + self.touch_over) / 0.001) + 5):   # 2) down to contact
            move(np.array([0.0, 0.0, -min(0.001, self.push_lag)]))
            steps += 1
            zs.append(float(sess.tcp(r)[2, 3]))
            if len(zs) >= 4 and zs[-4] - zs[-1] < 0.0006:
                contact = True
                break
            if tip_nom()[2] < top_z - self.touch_over:
                break
        if not contact:
            out.update(why=f"no contact down to {self.touch_over * 1e3:.0f} mm below the lock top (nominal tip)", steps=steps)
            return out
        tips, roots, tframes = [], [], []
        for _ in range(self.touch_frames + 3):                       # 3) measure with the arm still
            if len(tips) >= self.touch_frames:
                break
            rgb, q_img = sess.wrist(r)
            d = kp.detect(rgb, r)
            sess.run.save_jpg(f"a4touch_{sess.step_id:04d}_{len(tips)}", rgb)
            if d is None or d[F.TIP, 2] < self.touch_tip_vis:
                continue
            Tc, T6 = fk.T_station_cam(q_img, r), fk.link6(q_img, r)
            xn = geom.undistort(np.asarray(d, float)[[F.TIP, F.ROOT], :2], K, dist)
            tip_w = geom.plane_point(Tc, xn[0], top_z)
            if tip_w is None:
                continue
            Ti = np.linalg.inv(T6)
            tips.append(Ti[:3, :3] @ tip_w + Ti[:3, 3])
            tframes.append(dict(d=np.asarray(d, float), K=K, dist=dist, Tc=Tc, Ttcp=F.tcp_of_link6(T6, sess.tcp_off)))
            if d[F.ROOT, 2] >= geom.VIS:                              # root on its ray at root_len from the tip, the upper one
                o, dr = geom.ray(Tc, xn[1])
                b = dr @ (o - tip_w)
                c = (o - tip_w) @ (o - tip_w) - self.root_len ** 2
                disc = b * b - c
                if disc >= 0:
                    cand = [o + s * dr for s in (-b - math.sqrt(disc), -b + math.sqrt(disc)) if s > 0]
                    if cand:
                        rw = max(cand, key=lambda p: p[2])
                        roots.append(Ti[:3, :3] @ rw + Ti[:3, 3])
        if len(tips) < 3:
            out.update(why=f"KPNet saw the key tip in {len(tips)} of {self.touch_frames + 3} frames at contact", steps=steps)
            return out
        tip_l6 = np.median(np.array(tips), axis=0)
        T6 = sess.link6(r)
        if len(roots) >= 3:
            root_l6 = np.median(np.array(roots), axis=0)
        else:                                                        # axis from the grasp when the root is not seen
            Tk = sess.tcp(r) @ G
            Ti = np.linalg.inv(T6)
            root_l6 = tip_l6 + Ti[:3, :3] @ Tk[:3, 2] * self.root_len
        nom = tip_nom()
        meas = T6[:3, :3] @ tip_l6 + T6[:3, 3]
        hole0 = F.lock_hole(sess.lock["T"])
        for _ in range(60):                                          # 4) lift, then back over the keyhole at touch_hover
            T6c = sess.link6(r)
            tip_c = T6c[:3, :3] @ tip_l6 + T6c[:3, 3]
            e = np.r_[hole0[:2] - tip_c[:2], top_z + self.touch_hover - tip_c[2]]
            if np.linalg.norm(e) < 0.0015:
                break
            if tip_c[2] < top_z + 0.005:                             # still at the lock top: straight up first
                e[:2] = 0.0
            move(e * min(1.0, 0.004 / max(np.linalg.norm(e), 1e-9)))
            steps += 1
        sgn, votes = T.teeth_sign(sess, tframes, G)            # teeth side at the touch (carry may have decided it already)
        out.update(ok=True, steps=steps, tip_l6=tip_l6, root_l6=root_l6, n_tip=len(tips), n_root=len(roots),
                   xsign=-1.0 if sgn < 0 else 1.0, teeth_votes=votes,
                   nominal_minus_measured_mm=np.round((nom - meas) * 1e3, 1).tolist(),
                   contact_above_top_mm=round(float(meas[2] - top_z) * 1e3, 2))
        return out

    def _look(self, sess, r, kp, K, dist, top_z, G, ex, st):
        """T032: find the keyhole with the wrist KPNet before inserting (see __init__): frames at the hover, then after
        each lift; back to the hover pose at the end. Fills st['hole_w'] through _window_update."""
        fk = sess.fk
        out = dict(found=False, lifts=0, frames=0, hole_frames=0, steps=0)

        def grab(tag):
            for i in range(self.look_frames):
                rgb, q_img = sess.wrist(r)
                d = kp.detect(rgb, r)
                sess.run.save_jpg(f"a4look_{sess.step_id:04d}_{tag}_{i}", rgb)
                out["frames"] += 1
                if d is None:
                    continue
                self._window_update(st, np.asarray(d, float), K, dist, fk.T_station_cam(q_img, r),
                                    F.tcp_of_link6(fk.link6(q_img, r), sess.tcp_off), top_z, G, fit_key=False,
                                    lock_yaw=float(sess.lock["yaw"]))
            out["hole_frames"] = len(st.get("hwin", []))
            return out["hole_frames"] >= self.look_min

        idx = F.ARM_JOINTS[r]

        def joint_line(q_tgt, n_max=80):
            """receiver joints (sim) to q_tgt at the real per-step cap; giver open, receiver closed; until within 2 deg
            or no progress for 8 steps (the real arm settles ~1 deg short)."""
            best, best_n, n = None, 0, 0
            rate = sess.rate(float(self.p["dq_max"]))
            for _ in range(n_max):
                st_ = sess.q_sim()
                e_v = q_tgt - st_[idx]
                e = float(np.abs(e_v).max())
                if e < 0.035:
                    break
                if best is None or e < best - 0.002:
                    best, best_n = e, n
                elif n - best_n >= 8:
                    break
                cmd = sess.hold_cmd()
                cmd[idx] = st_[idx] + e_v * min(1.0, rate / max(e, 1e-9))
                cmd[7 * r + 6] = 0.0
                cmd[7 * (1 - r) + 6] = 1.0
                sess.replay(cmd)
                n += 1
            out["steps"] += n
            return n

        def hole_margin(q14):
            """predicted keyhole + slot-end pixel distance to the edge of the wrist image at joints q14 (layout lock)"""
            Tc = fk.T_station_cam(q14, r)
            X = F.lock_points(sess.lock["T"])[:2]
            _, z = geom.project_norm(Tc, X)
            if (z <= 0.02).any():
                return -1e9
            px = geom.project_px(K, dist, Tc, X)
            return float(np.min(np.minimum(np.minimum(px[:, 0], 639 - px[:, 0]), np.minimum(px[:, 1], 479 - px[:, 1]))))

        Gk = st.get("G_w") if st.get("G_w") is not None else G

        def view_score(q14):
            """T033 (11-14 21:55): with the key hanging over the hole the wrist camera looks down along the key and the
            hole sits right behind the key tip in the image (predicted (297, 101) px, tip ~(300, 75-100)): KPNet gave it
            0.14-0.18. Score = min(edge margin of hole + slot end, pixel distance of the hole from the key's image
            segment tip..bow); the hole has to be beside the key, not behind it."""
            Tc = fk.T_station_cam(q14, r)
            X = F.lock_points(sess.lock["T"])[:2]
            Tk = F.tcp_of_link6(fk.link6(q14, r), sess.tcp_off) @ Gk
            Kp = F.key_points(Tk)[[F.TIP, F.BOW]]
            _, z = geom.project_norm(Tc, np.r_[X, Kp])
            if (z <= 0.02).any():
                return -1e9
            px = geom.project_px(K, dist, Tc, np.r_[X, Kp])
            edge = float(np.min(np.minimum(np.minimum(px[:2, 0], 639 - px[:2, 0]), np.minimum(px[:2, 1], 479 - px[:2, 1]))))
            a, b, h = px[2], px[3], px[0]
            t = float(np.clip((h - a) @ (b - a) / max((b - a) @ (b - a), 1e-9), 0.0, 1.0))
            sep = float(np.linalg.norm(h - (a + t * (b - a))))
            return min(edge, sep)

        def candidates():
            """view poses near the hover: the hand moved sideways 3 / 5 cm (8 directions, same orientation, also 2 cm
            higher) so the key tip is beside the hole, and the key tilted about its tip (6 / 12 / 20 deg); reachable
            inside the execution margin (pose IK), sorted by view_score"""
            Tk0 = T0 @ G
            tip = Tk0[:3, :3] @ F.KEY_PTS[F.TIP] + Tk0[:3, 3]
            out_c = []
            for dz in (0.0, 0.02):
                for rad in (0.03, 0.05):
                    for k in range(8):
                        Tt = T0.copy()
                        Tt[:3, 3] += np.array([rad * math.cos(k * math.pi / 4), rad * math.sin(k * math.pi / 4), dz])
                        out_c.append((dz, -rad, k, Tt))
            for ang in (6.0, 12.0, 20.0):
                for k in range(8):
                    ax = np.array([math.cos(k * math.pi / 4), math.sin(k * math.pi / 4), 0.0])
                    Rm = F.from_rotvec(ax * math.radians(ang))
                    Tt = T0.copy()
                    Tt[:3, :3] = Rm @ T0[:3, :3]
                    Tt[:3, 3] = tip + Rm @ (T0[:3, 3] - tip)
                    out_c.append((0.0, ang, k, Tt))
            res = []
            for dz, ang, k, Tt in out_c:
                q14, ep, er = T.ik_arm(sess, sess.obs.q, r, F.link6_of_tcp(Tt, sess.tcp_off), iters=60, extra_seeds=False)
                if ep > 0.002 or er > math.radians(2):
                    continue
                res.append((view_score(q14), dz, ang, k, q14))
            res.sort(key=lambda x: -x[0])
            return res

        T0 = sess.tcp(r).copy()
        q0 = sess.q_sim()[idx].copy()
        if grab("0"):
            out["found"] = True
        else:
            m0 = view_score(sess.obs.q)
            cands = candidates()
            out.update(margin_now_px=round(m0, 1), n_candidates=len(cands),
                       best=[dict(score_px=round(c[0], 1), dz_m=c[1], tilt_deg_or_minus_shift_m=c[2], dir=c[3]) for c in cands[:3]])
            tried = 0
            for m, dz, ang, k, q14 in cands:
                if tried >= self.look_lifts or m < max(m0 + 20.0, 40.0):
                    break
                tried += 1
                joint_line(F.to_sim(q14)[idx])
                out["lifts"] = tried
                if grab(f"v{tried}"):
                    out["found"] = True
                    out["view"] = dict(margin_px=round(m, 1), dz_m=dz, tilt_deg=ang, dir=k)
                    break
            joint_line(q0)                                  # back to the hover joints the touch left the key at
            out["back_err_mm"] = round(1e3 * float(np.linalg.norm(sess.tcp(r)[:3, 3] - T0[:3, 3])), 1)
        if out["found"]:
            h = np.asarray(st["hole_w"][0], float)
            out["hole_xy"] = np.round(h[:2], 4).tolist()
            out["hole_vs_layout_mm"] = round(1e3 * float(np.linalg.norm(h[:2] - F.lock_hole(sess.lock["T"])[:2])), 1)
        return out

    def _window_update(self, st, d, K, dist, Tc, Ttcp, top_z, G_prior, fit_key=True, lock_yaw=0.0):
        """Window estimator: add this frame, refit the key-in-hand pose G over the last g_window frames that show all 5
        key points (soft-L1, both key rolls, prior = the current G), and the keyhole / slot heading over the last
        hole_window frames that show hole + slot end. A fit is kept only if its reprojection rms < fit_rms_max px and
        it stays within 15 mm of the carry grasp (a gross mismatch is a misdetection, not a slip)."""
        vis = d[:, 2] >= geom.VIS
        if fit_key and vis[:5].all():
            st.setdefault("gwin", []).append((d, Tc, Ttcp))
            win = st["gwin"][-self.g_window:]
            if len(win) >= 3:
                G0 = st.get("G_w", G_prior)
                Gf, gi = geom.fit_inhand_G([(x[0], x[1]) for x in win], [x[2] for x in win], G0, (K, dist))
                st["g_rms"] = None if Gf is None else round(gi["rms_px"], 2)
                if Gf is not None and gi["rms_px"] < self.fit_rms_max and np.linalg.norm(Gf[:3, 3] - G_prior[:3, 3]) < 0.015:
                    st["G_w"] = Gf
                    st["g_fits"] = st.get("g_fits", 0) + 1
        if vis[F.HOLE] and vis[F.SLOT]:
            st.setdefault("lwin", []).append((d, K, dist, Tc))
            hy = geom.fit_hole(st["lwin"][-self.hole_window:], top_z)
            if hy is not None:
                st["slot_yaw"] = hy[1]
        if vis[F.HOLE]:
            # the hole alone fixes the position; the slot end often sits just above the narrow real wrist view (11-13:
            # v = -5 px), then the slot heading stays the last measured one, else the carry / A1 lock yaw
            xn = geom.undistort(d[[F.HOLE], :2], K, dist)[0]
            h = geom.plane_point(Tc, xn, top_z)
            if h is not None:
                st.setdefault("hwin", []).append(h)
                hole = np.median(np.array(st["hwin"][-self.hole_window:]), axis=0)
                st["hole_w"] = (hole, st.get("slot_yaw", lock_yaw))
                st["hole_src"] = "a4_kpnet"

    def _ratchet(self, sess, r, turn, q6, lim6, rat_log):
        """Open, turn the wrist back by ratchet_back_deg, settle, close; continue the turn from there (KF_RATCHET)."""
        P = self.p
        turn["rat"] += 1
        T6 = sess.link6(r)
        off = -float(F.rotvec(T6[:3, :3] @ turn["R0"].T)[2])        # clockwise angle turned so far
        idx = F.ARM_JOINTS[r]
        qh = F.to_sim(sess.obs.q)[idx].copy()
        s6 = 1.0 if q6 > 0 else -1.0
        qt = qh.copy()
        qt[5] = float(np.clip(qh[5] - s6 * math.radians(float(P["ratchet_back_deg"])), lim6[0] + float(sess.ik_margin[5]), lim6[1] - float(sess.ik_margin[5])))
        nr = int(math.ceil(abs(qt[5] - qh[5]) / sess.rate(float(P["ratchet_dq"]))))   # inside the real per-step cap
        plan = [("open", qh, 1.0)] * int(P["ratchet_open_n"]) + [("rot", qh + (qt - qh) * (i + 1) / nr, 1.0) for i in range(nr)] \
            + [("settle", qt, 1.0)] * 6 + [("close", qt, 0.0)] * int(P["ratchet_close_n"])
        used = 0
        info = dict(at=sess.step_id, k=turn["k"], q6=round(q6, 3), off_deg=round(math.degrees(off), 1), ph=[])
        for ph, q, gcmd in plan:
            if ph == "settle" and abs(float(F.to_sim(sess.obs.q)[idx][5]) - qt[5]) < 0.04:
                continue
            cmd = sess.hold_cmd()
            cmd[idx] = q
            cmd[7 * r + 6] = gcmd
            cmd[7 * (1 - r) + 6] = 1.0
            sess.replay(cmd)
            used += 1
            if info["ph"] and info["ph"][-1][0] == ph:
                info["ph"][-1][1] += 1
            else:
                info["ph"].append([ph, 1])
            if sess.remaining() <= 0:
                break
        T6n = sess.link6(r)
        turn["R0"] = T6n[:3, :3].copy()
        turn["Rt0"] = sess.tcp(r)[:3, :3].copy()
        turn["tcp0"] = sess.tcp(r)[:3, 3].copy()
        turn["k"] = 0
        turn["off"] = turn["off"] + max(off, 0.0)
        info.update(steps=used, q6_after=round(float(sess.obs.q[idx][5]), 3))
        rat_log.append(info)
        sess.event("a4_ratchet", **info)
        return used
