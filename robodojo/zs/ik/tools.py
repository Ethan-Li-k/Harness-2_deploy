"""InsertKey tools on the real robot: one function per simulator tool (harness_tools.py, gstkc), same return contract:
  status : 'ok' | 'failed' | 'budget'      ('ended' does not exist on the real robot: success is graded by the operator)
  steps  : simulator control steps used
  why    : short reason when status != 'ok'
Decisions use only RGB (components) and proprio (gripper model + FK). Models / scripts come from the components
(sess.c[slot]); the gstkc switches from cfg['gstkc']."""
from __future__ import annotations

import math
import time

import numpy as np

from zs.ik import frames as F


def _g(sess):
    return sess.cfg["gstkc"]


# ============================================================================ A1 perceive + plan

def perceive_scene(sess, again: bool = False):
    """A1: key on the table, lock, giver from the head camera (components.scene). The lock is remembered after the
    first valid estimate (it does not move); the key is re-measured by every call."""
    rgb = sess.head()
    sess.run.save_jpg(f"perceive_{sess.step_id:04d}_cam_high", rgb)
    r = sess.c["scene"].perceive(rgb, again)
    out = dict(status=r.get("status", "failed"), steps=0, why=r.get("why"))
    if r.get("lock") is not None and (sess.lock is None or not again):
        sess.lock, sess.lock_src = r["lock"], "scene"
    if r.get("key") is not None:
        sess.key_T0 = np.asarray(r["key"]["T"], float)
        sess.side = int(r["giver"])
        sess.kt_att = None
        out.update(giver=F.NM[sess.side], key_xy=[round(float(x), 4) for x in r["key"]["xy"]], key_yaw_deg=round(math.degrees(r["key"]["yaw"]), 1))
    if sess.lock is not None:
        out.update(lock_xy=[round(float(x), 4) for x in sess.lock["xy"]], lock_yaw_deg=round(math.degrees(sess.lock["yaw"]), 1))
    if sess.lock is None or sess.side is None:
        out.update(status="failed", why=out.get("why") or "no key / lock estimate")
    return out


def recv_G(sess):
    """Key root in the receiver TCP: carry fit if any, else the configured / inferred nominal grasp."""
    if sess.inhand_G is not None:
        return sess.inhand_G
    g = sess.cfg["components"]["carry"].get("inhand_G")
    G = np.asarray(g, float) if g is not None else F.nominal_recv_G(sess.fk, sess.ss, sess.receiver, sess.tcp_off)
    return G


def key_target(sess, tip_above: float, flip: bool | None = None, extra_yaw: float = 0.0):
    """Key root pose (station) with the blade vertical (bow up), its x axis along the lock's hole -> slot-end axis
    (flip: the other 180 deg branch), tip ``tip_above`` m above the keyhole centre on the lock top."""
    flip = sess.key_flip if flip is None else flip
    T_lock = sess.lock["T"]
    yaw = float(sess.lock["yaw"]) + (math.pi if flip else 0.0) + extra_yaw
    R = F.rot_z(yaw)
    tip = F.lock_hole(T_lock) + np.array([0.0, 0.0, tip_above])
    return F.T_of(tip - R @ F.KEY_PTS[F.TIP], R)


def link6_for_key(sess, T_key, G):
    return F.link6_of_tcp(T_key @ np.linalg.inv(G), sess.tcp_off)


def ik(fk, q14_raw, arm, T6, seeds=(), w_rot=1.0, margin_rad=math.radians(2.0), iters=150, lam=0.02):
    """link6 pose IK on the real FK (handover_guard.ArmFK chain / limits): weighted damped least squares (w_rot < 1 =
    position first, the orientation as close as the joint limits allow), from q14_raw's arm joints and each seed (6 raw
    joints of ``arm``); joints kept margin_rad inside the limits (a seed / start joint already in the band may stay).
    Returns (q14, position error m, rotation error rad) of the best (position + 0.05 m/rad x rotation)."""
    idx = F.ARM_JOINTS[arm]
    base = np.asarray(q14_raw, np.float64).copy()
    p_goal, R_goal = np.asarray(T6)[:3, 3], np.asarray(T6)[:3, :3]
    W = np.r_[np.ones(3), np.full(3, w_rot)]
    best = None
    for s in [base[idx]] + [np.asarray(x, np.float64) for x in seeds]:
        q = s.copy()
        lo = np.minimum(fk.limits[:, 0] + margin_rad, q)
        hi = np.maximum(fk.limits[:, 1] - margin_rad, q)
        q = np.clip(q, lo, hi)
        for _ in range(iters):
            T, axes, origins = fk._frames(q, arm)
            e = np.r_[p_goal - T[:3, 3], F.rotvec(R_goal @ T[:3, :3].T)] * W
            if np.linalg.norm(e[:3]) < 1e-5 and np.linalg.norm(e[3:]) < 1e-5:
                break
            J = np.zeros((6, 6))
            for k in range(6):
                J[:3, k] = np.cross(axes[k], T[:3, 3] - origins[k])
                J[3:, k] = axes[k]
            J = J * W[:, None]
            dq = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(6), e)
            q = np.clip(q + np.clip(dq, -0.3, 0.3), lo, hi)
        T = fk._frames(q, arm)[0]
        ep = float(np.linalg.norm(p_goal - T[:3, 3]))
        er = float(np.linalg.norm(F.rotvec(R_goal @ T[:3, :3].T)))
        if best is None or ep + 0.05 * er < best[1] + 0.05 * best[2]:
            best = (q, ep, er)
    out = base.copy()
    out[idx] = best[0]
    return out, best[1], best[2]


def ik_arm(sess, q14_raw, arm, T6, iters=150, extra_seeds=True, seeds=(), w_rot=1.0):
    """Pose IK seeded from the current joints, the A3 entry pose and the start pose, joints kept sess.ik_margin inside
    the limits (= the execution filter's margin + 1 deg: a target the filter would clip is never planned)."""
    sd = list(seeds) + ([F.recv_entry_raw(arm), np.asarray(sess.start_q_raw)[F.ARM_JOINTS[arm]]] if extra_seeds else [])
    out = ik(sess.fk, q14_raw, arm, T6, seeds=sd, iters=iters, w_rot=w_rot, margin_rad=sess.ik_margin)
    if extra_seeds and out[1] > 0.002:
        # the few natural seeds can miss a solution near the wrist limits (11-13: the correct-keyway pre-insert pose was
        # reported 3 mm off although it exists): retry from fixed pseudo-random seeds inside the execution margin
        lim = sess.fk.limits
        lo, hi = lim[:, 0] + sess.ik_margin, lim[:, 1] - sess.ik_margin
        rng = np.random.default_rng(1234 + arm)
        more = [lo + (hi - lo) * rng.random(6) for _ in range(12)]
        out2 = ik(sess.fk, q14_raw, arm, T6, seeds=more, iters=iters, w_rot=w_rot, margin_rad=sess.ik_margin)
        if out2[1] + 0.05 * out2[2] < out[1] + 0.05 * out[2]:
            out = out2
    return out


def margin_block(sess, arm, T6, q14_seed):
    """Why a pose is not reachable inside the execution margin: solve it with no margin; if that works, name the joints
    that would have to enter the margin band (deg needed vs allowed). [] = not reachable even at the hard limits."""
    lim = sess.fk.limits
    rng = np.random.default_rng(99 + arm)
    seeds = [lim[:, 0] + (lim[:, 1] - lim[:, 0]) * rng.random(6) for _ in range(12)] + [F.recv_entry_raw(arm)]
    q, ep, er = ik(sess.fk, q14_seed, arm, T6, seeds=seeds, iters=200, margin_rad=0.0)
    if ep > 0.002 or er > math.radians(2):
        return dict(reachable_at_hard_limits=False)
    jq = q[F.ARM_JOINTS[arm]]
    need = []
    for j in range(6):
        lo, hi = lim[j, 0] + sess.exec_margin[j], lim[j, 1] - sess.exec_margin[j]
        if jq[j] < lo or jq[j] > hi:
            need.append(dict(joint=j + 1, need_deg=round(math.degrees(jq[j]), 1), allowed_deg=[round(math.degrees(lo), 1), round(math.degrees(hi), 1)],
                             margin_would_be_deg=round(math.degrees(min(jq[j] - lim[j, 0], lim[j, 1] - jq[j])), 1)))
    return dict(reachable_at_hard_limits=True, joints_in_margin_band=need)


def view_check(sess, q14_raw, arm, T_key):
    """How many of the 5 key / 3 lock keypoints the receiver wrist camera (real calibration, 640x480) would see with
    the key at T_key and the arm at q14_raw: the real D435 view is narrower than the simulator's (43 vs 62 deg vertical)."""
    try:
        from zs.ik import geom
        cam = sess.fk.camera(arm)
        Tc = sess.fk.T_station_cam(q14_raw, arm)
        X = np.r_[F.key_points(T_key), F.lock_points(sess.lock["T"])]
        px = geom.project_px(cam["K"], cam["dist"], Tc, X)
        _, z = geom.project_norm(Tc, X)
        inn = (z > 0.02) & (px[:, 0] >= 0) & (px[:, 0] < 640) & (px[:, 1] >= 0) & (px[:, 1] < 480)
        edge = np.minimum(np.minimum(px[:, 0], 639 - px[:, 0]), np.minimum(px[:, 1], 479 - px[:, 1]))
        return dict(key_in_view=int(inn[:5].sum()), lock_in_view=int(inn[5:].sum()), all_in_view=bool(inn.all()),
                    min_edge_px=float(edge.min()), px=px.round(0).tolist())
    except Exception as e:  # noqa: BLE001
        return dict(error=repr(e)[:100], all_in_view=False, min_edge_px=-1.0)


def branch_eval(sess, G, flip, q14_seed=None, hover=0.035, seat=0.025, room_step=10, room_max=90):
    """One keyway branch (key x along / against the lock x) with grasp G: pre-insert + seat reachable (IK inside the
    execution margin), clockwise turn room at the seat (real j6 +-120 deg), what the wrist camera sees at pre-insert."""
    r = sess.receiver
    q14 = (sess.obs.q if q14_seed is None else np.asarray(q14_seed)).copy()
    qp, ep1, er1 = ik_arm(sess, q14, r, link6_for_key(sess, key_target(sess, hover, flip), G))
    qs, ep2, er2 = ik_arm(sess, qp, r, link6_for_key(sess, key_target(sess, -seat, flip), G), extra_seeds=False)
    ok = ep1 < 0.002 and er1 < math.radians(2) and ep2 < 0.002 and er2 < math.radians(2)
    room, qt = 0.0, qs
    if ok:
        for deg in range(room_step, room_max + 1, room_step):
            qt2, ep, er = ik_arm(sess, qt, r, link6_for_key(sess, key_target(sess, -seat, flip, -math.radians(deg)), G),
                                 iters=80, extra_seeds=False)
            if ep > 0.002 or er > math.radians(2):
                break
            room, qt = float(deg), qt2
    lim = sess.fk.limits
    jq = qs[F.ARM_JOINTS[r]]
    view = view_check(sess, qp, r, key_target(sess, hover, flip))
    return dict(flip=flip, reachable=ok, turn_room_deg=room,
                joint_margin_rad=round(float(np.min(np.minimum(jq - lim[:, 0], lim[:, 1] - jq))), 3) if ok else None,
                ik_err_mm=[round(ep1 * 1e3, 2), round(ep2 * 1e3, 2)], q_pre_raw=qp[F.ARM_JOINTS[r]].round(4).tolist(),
                pre_view=view)


def choose_branch(sess, G, q14_seed=None, need_room=40.0):
    """Keyway branch for grasp G: reachable first, then clockwise room >= need_room (35 deg + margin: no ratchet needed),
    then all 8 keypoints in the wrist view, then more room, then more distance of the keypoints to the image edge.
    Sets sess.key_flip; returns (chosen, both)."""
    cands = [branch_eval(sess, G, f, q14_seed) for f in keyway_branches(sess)]

    def score(c):
        v = c["pre_view"]
        return (c["reachable"], c["turn_room_deg"] >= need_room, bool(v.get("all_in_view")), c["turn_room_deg"], v.get("min_edge_px", -1.0))
    best = max(cands, key=score)
    sess.key_flip = best["flip"]
    return best, cands


def plan_reach(sess):
    """Receiver kinematics on the ESTIMATED lock (simulator reach_planner.harness_plan, re-done with the real FK, the
    real joint limits minus the execution margin, real j6 +-120 deg): pre-insert and seat reachable, clockwise turn room
    >= 35 deg, keypoints in the wrist view; picks the keyway branch (sess.key_flip, see choose_branch)."""
    q14 = sess.obs.q.copy()
    q14[F.ARM_JOINTS[sess.receiver]] = F.recv_entry_raw(sess.receiver)
    best, both = choose_branch(sess, recv_G(sess), q14)
    feasible = best["reachable"] and best["turn_room_deg"] >= 35
    why = None if feasible else ("no reachable seat pose" if not best["reachable"] else f"turn room {best['turn_room_deg']:.0f} deg < 35 (ratchet needed)")
    out = dict(status="ok" if feasible else "failed", steps=0, feasible=feasible, **best, why=why)
    if not best["reachable"]:
        mb = margin_block(sess, sess.receiver, link6_for_key(sess, key_target(sess, 0.035, best["flip"]), recv_G(sess)), q14)
        out["margin_block"] = mb
        if mb.get("joints_in_margin_band"):
            out["why"] = "pre-insert pose needs " + "; ".join(
                f"j{x['joint']} {x['need_deg']} deg (execution margin allows {x['allowed_deg']}, i.e. margin {x['margin_would_be_deg']} deg)"
                for x in mb["joints_in_margin_band"]) + " -> robot.margin_deg per joint"
    if len(both) > 1:
        o = both[1 - int(best["flip"])]
        out["other"] = dict(reachable=o["reachable"], turn_room_deg=o["turn_room_deg"], all_in_view=o["pre_view"].get("all_in_view"))
    return out


def keyway_branches(sess):
    """Keyway orientations allowed for the key: the slot opens from the hole toward the slot end only, so the key's
    teeth side (key x) must point along the lock x (simulator: a4native yaw = key x in the slot frame, success needs key
    x vs the lock's (1/2, -sqrt3/2) direction <= 30 deg after the clockwise turn). The reversed branch only for a
    symmetric keyway (components.carry.keyway_symmetric: true)."""
    return (False, True) if sess.cfg["components"]["carry"].get("keyway_symmetric", False) else (False,)


def wrap_dyaw(sess, a):
    """key-heading error wrapped to (-pi, pi], or (-pi/2, pi/2] for a symmetric keyway."""
    if sess.cfg["components"]["carry"].get("keyway_symmetric", False):
        return (a + math.pi / 2) % math.pi - math.pi / 2
    return (a + math.pi) % (2 * math.pi) - math.pi


def teeth_sign(sess, frames, G):
    """Which way round the receiver holds the key (roll about the key axis, 0 or 180 deg vs G): vote with the KPNet
    teeth points. frames = [dict(d (8,3), K, dist, Tc, Ttcp)]. For both rolls the CAD teeth (12.7 mm beside the key
    axis) are projected with the tip / axis of TCP x G; the roll whose teeth land nearer the detected ones wins in each
    frame (pixel error along the key axis -- where the real labels differ from the CAD -- matters little, the side
    does). Returns (+1 keep G / -1 roll G by 180 deg / 0 undecided, votes)."""
    from zs.ik import geom
    votes = [0, 0]
    for f in frames:
        d = np.asarray(f["d"], float)
        if d[F.T1, 2] < geom.VIS and d[F.T2, 2] < geom.VIS:
            continue
        idx = [i for i in (F.T1, F.T2) if d[i, 2] >= geom.VIS]
        errs = []
        for Gc in (G, G @ ROLL_Z4):
            Tk = f["Ttcp"] @ Gc
            px = geom.project_px(f["K"], f["dist"], f["Tc"], F.key_points(Tk)[idx])
            errs.append(float(np.mean(np.linalg.norm(px - d[idx, :2], axis=1))))
        if abs(errs[0] - errs[1]) > 3.0:
            votes[int(errs[1] < errs[0])] += 1
    if sum(votes) < 3:
        return 0, votes
    if votes[0] >= 2 * votes[1]:
        return 1, votes
    if votes[1] >= 2 * votes[0]:
        return -1, votes
    return 0, votes


ROLL_Z4 = np.diag([-1.0, -1.0, 1.0, 1.0])


def settle(sess, n: int):
    """Hold the start pose, both grippers open (simulator --settle 4)."""
    hold = sess.hold_cmd()
    hold[list(F.GRIPS)] = 1.0
    for _ in range(n):
        sess.replay(hold)
    return dict(status="ok", steps=n), hold


def nominal_giver_grasp(sess):
    """Key root in the giver TCP: the canonical two-finger template (or its x-flip) closest to the current hand
    orientation (rgb_harness.nominal_giver_grasp)."""
    if sess.key_T0 is None:
        return sess.G_nom if sess.G_nom is not None else F.T_of(F.CANON_P, F.CANON_R)
    Rk = sess.key_T0[:3, :3]
    Rtcp = sess.tcp(sess.side)[:3, :3]
    best = None
    for Rr, pr in ((F.CANON_R, F.CANON_P), (F.FLIP_X @ F.CANON_R, F.FLIP_X @ F.CANON_P)):
        e = np.linalg.norm(F.rotvec((Rk @ Rr.T) @ Rtcp.T))
        if best is None or e < best[0]:
            best = (e, Rr, pr)
    return F.T_of(best[2], best[1])


# ============================================================================ students

def run_student(sess, student, exit_fn, budget, tag, act_filter=None):
    """T032: while a student drives, a station-clearance refusal does not stop at the c / q question: the arms hold,
    the rest of the block is dropped and the student plans again from where the arms are (gstkc.student_clear_retries
    times in a row, then the question; 0 = always the question, the T024 behaviour). 11-14 18:39: right after the
    receiver closed on the key its next command came within 8 cm of the giver's wrist and the run ended there."""
    w = sess.world
    retries = int(_g(sess).get("student_clear_retries") or 0)
    prev = getattr(w, "refuse_raises", False)
    w.refuse_raises = retries > 0
    try:
        return _run_student(sess, student, exit_fn, budget, tag, act_filter, retries)
    finally:
        w.refuse_raises = prev


def _after_refusal(sess):
    """The world held the arms: re-read them; the command they hold = the measured joints, grippers as commanded."""
    sess.obs = sess.world.observe()
    c = F.to_sim(sess.obs.q)
    c[list(F.GRIPS)] = sess.last_cmd[list(F.GRIPS)]
    sess.last_cmd = c


def _run_student(sess, student, exit_fn, budget, tag, act_filter, retries):
    """Run a pi0.5 student until exit_fn(sess) is True ('drop' = failed), the budget or the episode limit.
    Budget accounting (real robot): a block shrunk by the per-block safety cap (world.limit_block, 4.5 cm fingertip)
    only covers that fraction of the simulator's motion, so it counts only that fraction of its steps (11-13 runs: the
    A2 approach blocks were cut to 60-79 %); at most 2x the budget in real steps.
    T032: budget None = no step budget (the real-data students move at the demonstrators' pace: A2 ~100 steps, A3 ~175;
    the simulator's 50 / 90 cut them off half way, 11-14 17:34 run); every gstkc.student_ask_every steps without the
    milestone the referee is asked: c continue / r retreat and regrasp (A2 only) / q end the run."""
    from zs.ik.session import ClearanceRefused, SafetyStop
    n = 0
    n_eff = 0.0
    blk = 0
    refused = 0
    every = _g(sess).get("student_ask_every")
    next_ask = int(every) if every else None

    def within():
        return (budget is None or (n_eff < budget and n < 2 * budget)) and sess.remaining() > 0

    while within():
        if next_ask is not None and n >= next_ask:
            k = _student_check(sess, tag, n)
            next_ask = n + int(every)
            if k == "r":
                return dict(status="failed", steps=n, why=f"{tag}: referee chose retreat + regrasp after {n} steps", regrasp=True)
            if k == "q":
                from zs.ik.session import OperatorStop
                raise OperatorStop(f"{tag}: referee / operator ended the run after {n} student steps")
            if k == "h":
                from zs.ik.session import HomeRequest
                raise HomeRequest(f"{tag}: referee / operator chose h (home) after {n} student steps")
        imgs = sess.images224()
        if hasattr(student, "bind"):          # T030 pi05_by_giver: pick the sub-student of this giver
            student.bind(sess)
        state = sess.world.student_state(sess.obs, sess.last_cmd, anchor=getattr(student, "anchor", None))
        track = float(np.degrees(np.abs(F.to_sim(sess.obs.q) - sess.last_cmd)[np.r_[F.ARM_JOINTS[0], F.ARM_JOINTS[1]]].max()))
        t0 = time.monotonic()
        chunk = np.asarray(student.infer(imgs, state), np.float64)
        lat = time.monotonic() - t0
        rows = chunk[:student.exec].copy()
        if hasattr(sess.world, "from_student_rows"):       # T040: the student's frame -> real joints (robot.student_frame)
            rows = sess.world.from_student_rows(rows)
        rows[:, list(F.GRIPS)] = np.clip(rows[:, list(F.GRIPS)], 0, 1)
        rows, fracs = sess.world.limit_block(rows, sess.last_cmd)
        sk = getattr(sess, "skills", None)     # T040 (zs): T2 skill pack = pi0.5 constraint script; the gate still checks every tick
        if sk is not None:
            rows = np.asarray(sk.filter_student(tag.lower(), n, sess.obs.q, rows, dict(
                giver=sess.side, receiver=None if sess.side is None else 1 - sess.side,
                layout=getattr(sess, "layout_id", None), fk=sess.fk, step_in_stage=n, step=sess.step_id)), np.float64)
            for rec in sk.drain_log():
                sess.event("skill_log", detail=rec)
        frac = float(max(0.25, min(fracs)))
        gs = sess.side
        zc = getattr(sess, "_z_close", None)
        sess.event("student_block", tag=tag, block=blk, latency_s=round(lat, 3), scale=[round(float(f), 3) for f in fracs],
                   track_err_deg=round(track, 2),            # last command vs measured at the request (state lag check)
                   grip_raw=[round(float(sess.obs.q[F.GRIPS[a]]), 4) for a in (0, 1)],
                   gm=[round(sess.gm(a), 3) for a in (0, 1)], holding=[bool(sess.holding(a)) for a in (0, 1)],
                   giver_lift_mm=None if zc is None else round((float(sess.tcp(gs)[2, 3]) - zc) * 1e3, 1))
        if blk % 2 == 0:
            for c, im in (sess.obs.images or {}).items():
                sess.run.save_jpg(f"{tag}_{sess.step_id:04d}_{c}", im)
        blk += 1
        for k in range(len(rows)):
            act = rows[k].copy()
            if act_filter is not None:
                act = act_filter(sess, act)
            try:
                sess.replay(act)
            except ClearanceRefused as e:
                refused += 1
                _after_refusal(sess)
                sess.event("clearance_refused", tag=tag, n_in_row=refused, why=str(e)[:240])
                print(f"  [{tag}] 工位间隙检查拒绝了学生指令（第 {refused} 次连续）：两臂保持，丢掉这一段，学生从当前位置重新推理", flush=True)
                if tag == "A3" and getattr(sess, "_a3lock", {}).get("frozen") is not None:
                    # T033 (11-14 23:39): the key was already in both hands and the student's next giver move was
                    # refused 12 times in a row; the arms stay where they are, only the grippers act: the interlock
                    # (receiver closed a3x_n steps + A3RV) opens the giver, which ends A3 (a3_exit_plug)
                    rr = _hold_release(sess, exit_fn, act_filter)
                    sess.event("a3_hold_release", **{k_: v_ for k_, v_ in rr.items() if k_ != "ex"})
                    if rr["ex"] == "drop":
                        return dict(status="failed", steps=n + rr["steps"], why=f"{tag}: key dropped")
                    if rr["ex"]:
                        return dict(status="ok", steps=n + rr["steps"], hold_release=True)
                if refused > retries:
                    k = sess.world.ask(f"工位间隙检查连续 {refused} 次拒绝了学生的指令（{e}），两臂保持。c 再让学生试 / "
                                       "h 结束本局并两臂归零（张爪、抬起、回开始位姿，夹着的钥匙会掉）/ q 结束本局（两臂保持）", "chq")
                    if k == "q":
                        raise SafetyStop(str(e))
                    if k == "h":
                        from zs.ik.session import HomeRequest
                        raise HomeRequest(f"{tag}: operator chose h after {refused} clearance refusals")
                    refused = 0
                break
            refused = 0
            n += 1
            n_eff += frac
            ex = exit_fn(sess)
            if ex == "drop" and getattr(sess, "judged", False):
                # T040 (11-15 22:56): with Astra judging, the gripper-scale "key dropped" (A3X both open / receiver
                # empty) no longer ends the chunk: the left receiver's reading on the key is below the simulator scale.
                # Astra looks at the cameras at the next checkpoint.
                if not getattr(sess, "_drop_noted", False):
                    sess.event("script_drop_ignored", tag=tag)          # Session.event adds step itself
                    sess._drop_noted = True
                ex = False
            if ex == "drop":
                return dict(status="failed", steps=n, why=f"{tag}: key dropped")
            if ex:
                return dict(status="ok", steps=n)
            if not within():
                break
    return dict(status="budget", steps=n, why=f"{tag} exit condition not reached in {n} steps ({n_eff:.0f} at full block size)")


def _hold_release(sess, exit_fn, act_filter, n_max=30):
    """T033: arms hold the measured joints (no motion), grippers through the A3 interlock (act_filter): the receiver stays
    closed, the giver opens once the interlock releases. Until exit_fn says done / drop, at most n_max steps."""
    from zs.ik.session import ClearanceRefused
    out = dict(steps=0, ex=False)
    for _ in range(n_max):
        act = sess.hold_cmd()
        if act_filter is not None:
            act = act_filter(sess, act)
        try:
            sess.replay(act)
        except ClearanceRefused as e:          # even standing still was refused: give up here, the caller asks
            _after_refusal(sess)
            out["refused"] = str(e)[:160]
            return out
        out["steps"] += 1
        ex = exit_fn(sess)
        if ex:
            out["ex"] = ex
            return out
    return out


def _student_check(sess, tag, n):
    """T032: the student has run n steps without its milestone: ask the referee (Astra, else the operator) whether it
    goes on. Uses the referee's 'stage_failed' decision (retry / continue / end). None (no keyboard) = continue."""
    a2 = tag == "A2"
    opts = [("c", "继续让学生做")] + ([("r", "回撤、张爪、重新抓取")] if a2 else []) + [("q", "结束本局（两臂保持）")]
    goal = "抓起钥匙（给出手合爪且抬起 ≥ 4 cm）" if a2 else "交接完成（接收手夹住钥匙、给出手张开）"
    home = [("h", "结束本局并两臂归零（张爪、抬起、回开始位姿，夹着的钥匙会掉）")]
    k = sess.confirm(f"  {tag}：学生已走 {n} 步，还没{goal}。" + " / ".join(f"{a} {b}" for a, b in opts + home),
                     "".join(a for a, _ in opts + home), kind="stage_failed", options=opts, operator_only=home,
                     moves="cr" if a2 else "c", safe="q", cap=("r", "student_regrasp"),
                     facts=dict(stage=("A2 grasp and lift" if a2 else "A3 handover"), student_steps=n,
                                milestone=("giver closed on the key and lifted >= 4 cm" if a2 else
                                           "receiver closed on the key and the giver open")),
                     note=("The pi0.5 student drives the arms (it was trained on human teleoperation, so it is slow: the "
                           "demos close on the key after about 90 steps and finish the handover after about 275). "
                           "c = it is still making progress (the hand is approaching / adjusting on the key, or carrying it "
                           "to the other hand); " + ("r = it is stuck or wandering away from the key (e.g. hovering in the "
                           "same place, or the key was pushed away): the giver opens, both arms go back and it tries again; "
                           if a2 else "") + "q = something is wrong (key fell somewhere unreachable, a person is near "
                           "the arms, an arm is pressing on the table or the lock)."))
    return k if k in dict(opts + home) else "c"


def a2_exit(sess):
    """A2 done: giver fingers closed on a key-sized object and its TCP risen >= lift_min since they closed."""
    g = sess.side
    if sess._z_close is None:
        if sess.gm(g) < 0.5:
            sess._z_close = float(sess.tcp(g)[2, 3])
        return False
    lifted = float(sess.tcp(g)[2, 3]) - sess._z_close >= sess.LIFT_MIN
    if lifted and not sess.holding(g) and sess.closed_on_something(g) and sess.cfg["run"].get("confirm_release", False):
        # lifted with the fingers closed but the scale says 'empty': stop the student here (it was trained to hand over
        # to A2.5 at this point; driven on it may do anything, 11-13 runs) and let the operator decide (Router.do_a2)
        sess._a2_unsure = True
        return True
    return sess.holding(g) and lifted


def a3_exit(sess):
    sep = float(np.linalg.norm(sess.tcp(sess.side)[:3, 3] - sess.tcp(1 - sess.side)[:3, 3]))
    return sess.holding(1 - sess.side) and sess.gm(sess.side) > 0.5 and sep > 0.12


def a3_exit_plug(sess):
    """A3X_EXIT: receiver closed in [.2, .6] and giver > gopen for a3x_n steps -> done; both open (or receiver closed
    empty with the giver open / empty for 5 steps) -> 'drop'."""
    g = _g(sess)
    gr, gg, go = sess.gm(1 - sess.side), sess.gm(sess.side), float(g["a3x_gopen"])
    if gr > go and gg > go:
        return "drop"
    sess._a3d = (getattr(sess, "_a3d", 0) + 1) if (gr < sess.GMIN and (gg > go or gg < sess.GMIN)) else 0
    if sess._a3d >= 5:
        return "drop"
    sess._a3x = (getattr(sess, "_a3x", 0) + 1) if (0.2 <= gr <= 0.6 and gg > go) else 0
    return sess._a3x >= int(g["a3x_n"])


def key_visible_count(sess):
    """A3RV: key keypoints (of 5) with visibility >= .5 in the receiver wrist image. Raises if no KPNet."""
    kp = sess.c["kpnet"]
    rgb, _q = sess.wrist(sess.receiver)
    d = kp.detect(rgb, sess.receiver)
    if d is None:
        raise RuntimeError("KPNet not available for this receiver")
    sess.run.save_jpg(f"a3rv_{sess.step_id:04d}", rgb)
    return int((np.asarray(d)[:5, 2] >= 0.5).sum())


def a3_interlock(sess, act):
    """A3X_LOCK: the giver may open only after the receiver has been closed on the key ([.2, .6]) for a3x_n steps
    (A3RV: and the receiver wrist KPNet sees >= a3rv_min key points; at most a3rv_maxrej refusals); once open the
    giver never closes again and the receiver stays closed."""
    g = _g(sess)
    n_ = int(g["a3x_n"])
    st = sess.__dict__.setdefault("_a3lock", dict(rc=0, released=False, gopen=False, n_block=0))
    g6, r6 = 7 * sess.side + 6, 7 * (1 - sess.side) + 6
    gr, gg = sess.gm(1 - sess.side), sess.gm(sess.side)
    st["rc"] = st["rc"] + 1 if 0.2 <= gr <= 0.6 else 0
    if not st["released"] and st["rc"] >= n_:
        if g["a3rv"] and st.get("rv_rej", 0) < int(g["a3rv_maxrej"]):
            try:
                nv = key_visible_count(sess)
            except Exception as e:  # noqa: BLE001  (simulator: an error releases, nv = 99)
                nv = 99
                st["rv_err"] = repr(e)[:120]
            st.setdefault("rv", []).append([sess.step_id, nv])
            if nv >= int(g["a3rv_min"]):
                st["released"] = True
            else:
                st["rv_rej"] = st.get("rv_rej", 0) + 1
                st["rc"] = n_ - 3
        else:
            st["released"] = True
    if not st["released"]:
        if act[g6] > 0.5:
            st["n_block"] += 1
        act[g6] = 0.0
    else:
        if act[g6] > 0.5 or gg > 0.5:
            st["gopen"] = True
        if st["gopen"]:
            act[g6] = 1.0
            act[r6] = 0.0
    if g.get("a3_freeze_receiver") and (st.get("frozen") is not None or 0.2 <= gr <= 0.6):
        # T032: once the receiver has closed on the key its arm stays where it is (gripper closed) until A3 ends; only
        # the giver opens and backs off. 11-14 18:39: the receiver's next student command after closing came within
        # 8 cm of the giver's wrist (station clearance refusal) with the key already in both hands.
        ri = F.ARM_JOINTS[1 - sess.side]
        if st.get("frozen") is None:
            st["frozen"] = sess.q_sim()[ri].copy()
            st["frozen_at"] = sess.step_id
            sess.event("a3_receiver_frozen", receiver=F.NM[1 - sess.side], gm_receiver=round(gr, 3))
            # T033 (11-14 23:39): the frozen receiver was blamed by the station clearance check (it sagged and its fixed
            # command pulled it back up 'closer'): it now counts as an arm that keeps its last command (holding rule)
            sess.world.hold_arms = {1 - sess.side}
        act[ri] = st["frozen"]
        act[r6] = 0.0
    return act


def a2_grasp_assist(sess, act):
    """T040 (11-15 23:13-23:26: the sim student closed with the grasp point (link6 + 0.13 m) 22-47 mm above the real table
    level where the simulator demos close at 29 mm above THEIR table (= 19 mm in the real station; the real table is
    10 mm lower), i.e. the fingers overlapped the 10 mm key by ~2 mm instead of ~9). When the student first commands the
    giver closed, near the table: the giver goes straight down (same orientation and xy, <= 3 mm per step, gripper open)
    until the grasp point is at gstkc.a2_grasp_z_m, closes there for a few steps, then the student goes on (it lifts).
    Every command still passes the safety gate (table clearance)."""
    from zs.ik.session import ClearanceRefused
    g = _g(sess)
    gi = F.GRIPS[sess.side]
    prev = float(sess.last_cmd[gi])
    # T040 grip latch: after a close near the table the student may not open the giver again in A2 (Astra's r releases)
    if g.get("a2_grip_latch") and getattr(sess, "_grip_latched", False):
        if float(act[gi]) >= 0.5:
            act = act.copy()
            act[gi] = 0.0
            sess._latch_held = getattr(sess, "_latch_held", 0) + 1
            if sess._latch_held == 1:
                sess.event("a2_grip_latch_hold", why="student commanded the giver open after the grasp: kept closed")
                print("  [A2] 学生要张开递出手：已合爪，保持合着（没抓到由 Astra 在检查点判）", flush=True)
        return act
    # every open -> close of the giver near the table (11-15 23:45: the student closed twice in one chunk and the second
    # close, not assisted, was at 30-45 mm)
    if not g.get("a2_grasp_assist") or not (prev >= 0.5 > float(act[gi])):
        return act
    tip = sess.fk.tip(sess.obs.q, sess.side, 0.13)
    z_goal = float(g.get("a2_grasp_z_m", 0.019))
    above = float(tip[2]) - z_goal
    if not (0.002 < above <= float(g.get("a2_grasp_assist_max_m", 0.06))):
        sess.event("a2_grasp_assist", done=False, tip_z_mm=round(float(tip[2]) * 1e3, 1), why="not near the table / already low")
        if above <= 0.002:                                  # the student closed low by itself: latch that grasp too
            sess._grip_latched, sess._latch_held = True, 0
        return act
    sess._assist_done = True
    T6 = sess.fk.link6(sess.obs.q, sess.side)
    # T043 11-16 (user: the fingers close near the key tip - unstable, hurts key and fingers): while going down, also move
    # gstkc.a2_grasp_bow_shift_m along the key's long axis toward the bow (head); axis = the key pose from the layout
    # T043 11-16 18:03 (handover 4 cm off): the fixed 8 mm on top of where the student closed put the giver ON the bow
    # (24 mm bow-ward of the simulator grasp), where the receiver grasps. a2_grasp_axis_align: move along the key axis to the
    # simulator's nominal grasp point (mid blade, CANON_P) + a2_grasp_bow_shift_m, at most a2_grasp_axis_max_m; the
    # lateral position stays the student's (the closing fingers centre the key)
    shift = np.zeros(3)
    bs = float(g.get("a2_grasp_bow_shift_m") or 0.0)
    kT = getattr(sess, "key_T0", None)
    axis_info = {}
    if kT is not None and (bs or g.get("a2_grasp_axis_align")):
        kT = np.asarray(kT, float)
        ax = kT[:3, 2].copy()
        ax[2] = 0.0
        if np.linalg.norm(ax) > 1e-6:
            ax /= np.linalg.norm(ax)
            if g.get("a2_grasp_axis_align"):
                Gn = nominal_giver_grasp(sess)                       # key root in the giver TCP (simulator template)
                s_tgt = float((-Gn[:3, :3].T @ Gn[:3, 3])[2]) + bs    # TCP along the key axis from the root (+ = bow-ward)
                s_now = float((sess.tcp(sess.side)[:3, 3] - kT[:3, 3]) @ ax)
                mx = float(g.get("a2_grasp_axis_max_m", 0.015))
                dl = float(np.clip(s_tgt - s_now, -mx, mx))
                axis_info = dict(s_now_mm=round(s_now * 1e3, 1), s_target_mm=round(s_tgt * 1e3, 1), axis_move_mm=round(dl * 1e3, 1))
            else:
                dl = bs
            shift = ax * dl
    n = int(np.ceil(max(above, float(np.linalg.norm(shift))) / 0.003))
    q = sess.obs.q.copy()
    for k in range(1, n + 1):
        Tk = T6.copy()
        Tk[2, 3] -= above * k / n
        Tk[:3, 3] += shift * k / n
        sol, ep, er = sess.fk.solve_link6(q, sess.side, Tk, margin_rad=float(sess.ik_margin.min()), iters=30)
        if ep > 0.002:
            sess.event("a2_grasp_assist", done=False, why=f"IK {ep * 1e3:.1f} mm at step {k}/{n}")
            break
        c = _a2_hold_cmd(sess)
        c[F.ARM_JOINTS[sess.side]] = F.to_sim(sol)[F.ARM_JOINTS[sess.side]]
        c[gi] = 1.0
        try:
            sess.replay(c)
        except ClearanceRefused as e:          # the gate keeps the fingers off the table: close where we are
            sess.event("a2_grasp_assist", done=False, why=f"gate refused at step {k}/{n}: {str(e)[:120]}")
            break
        q = sol
    c = _a2_hold_cmd(sess)
    c[F.ARM_JOINTS[sess.side]] = F.to_sim(q)[F.ARM_JOINTS[sess.side]]
    c[gi] = 0.0
    for _ in range(int(g.get("a2_grasp_close_steps", 8))):
        try:
            sess.replay(c)
        except ClearanceRefused:
            break
    tip2 = sess.fk.tip(sess.obs.q, sess.side, 0.13)
    # T043: the key root in the giver TCP as grasped (FK at the close x the layout key pose); lateral (closing axis) = the
    # template's (the fingers centre the key). A2.5 puts THIS point on the canonical exchange point (was the template).
    kin = None
    if kT is not None:
        Kg = np.linalg.inv(sess.tcp(sess.side)) @ np.asarray(kT, float)
        kin = Kg[:3, 3].copy()
        kin[1] = float(nominal_giver_grasp(sess)[1, 3])
        sess._kin_meas = kin
        sess._kin_meas_R = Kg[:3, :3].copy()
    sess.event("a2_grasp_assist", done=True, from_mm=round(float(tip[2]) * 1e3, 1), to_mm=round(float(tip2[2]) * 1e3, 1),
               steps=n, grip_raw=round(float(sess.obs.q[gi]), 4), bow_shift_mm=round(float(np.linalg.norm(shift)) * 1e3, 1),
               moved_xy_mm=np.round((tip2 - tip)[:2] * 1e3, 1).tolist(), **axis_info,
               kin_mm=None if kin is None else np.round(kin * 1e3, 1).tolist(), kin_nominal_mm=np.round(nominal_giver_grasp(sess)[:3, 3] * 1e3, 1).tolist())
    print(f"  [A2] 合爪前竖直下降 {above * 1e3:.0f} mm 到抓取高度（抓取中心 {tip2[2] * 1e3:.0f} mm），再合爪", flush=True)
    sess._grip_latched, sess._latch_held = True, 0
    act = act.copy()
    act[gi] = 0.0
    return act


def _a2_hold_cmd(sess):
    """hold command for the A2 scripts: the frozen receiver keeps its frozen command (not its measured, sagging joints)."""
    c = sess.hold_cmd()
    fr = getattr(sess, "_a2_recv_frozen", None)
    if fr is not None:
        r = 1 - sess.side
        c[F.ARM_JOINTS[r]] = fr[0]
        c[F.GRIPS[r]] = fr[1]
    return c


def a2_freeze_receiver(sess, act):
    """T043 11-16 (user: in the grasp stage the other arm also moved and reached as if to grasp): the sim A2 student outputs
    both arms (in the simulator demos the receiver also moves during A2); on the real arms only the giver may move in A2.
    The receiver keeps the command it had when A2 started (arm joints and gripper) until A2 ends; it counts as a holding
    arm for the station clearance check (as the frozen receiver in A3)."""
    r = 1 - sess.side
    ri, rg = F.ARM_JOINTS[r], F.GRIPS[r]
    if getattr(sess, "_a2_recv_frozen", None) is None:
        sess._a2_recv_frozen = (np.asarray(sess.last_cmd, float)[ri].copy(), float(sess.last_cmd[rg]))
        sess.world.hold_arms = {r}
        sess.event("a2_receiver_frozen", receiver=F.NM[r], joints_deg=np.round(np.degrees(F.to_raw(sess.last_cmd)[ri]), 1).tolist())
    q0, g0 = sess._a2_recv_frozen
    d = float(np.abs(np.asarray(act, float)[ri] - q0).max())       # how far the student wanted the receiver to move (logged)
    sess._a2_recv_blocked = max(getattr(sess, "_a2_recv_blocked", 0.0), d)
    act = np.asarray(act, float).copy()
    act[ri] = q0
    act[rg] = g0
    return act


def a2_act_filter(sess, act):
    g = _g(sess)
    if g.get("a2_freeze_receiver"):
        act = a2_freeze_receiver(sess, act)
    if g.get("a2_grasp_assist"):
        act = a2_grasp_assist(sess, act)
    return act


def grasp_lift(sess, budget):
    """A2: the giver grasps the key from the table and lifts it (student_a2)."""
    sess._z_close = None
    sess._a2_unsure = False
    sess._assist_done = False
    sess._a2_recv_frozen = None
    sess._a2_recv_blocked = 0.0
    sess._kin_meas = None
    sess._kin_meas_R = None
    sess.__dict__.pop("_a3shift", None)      # new grasp -> new A3 shift (axis, ramp)
    g = _g(sess)
    try:
        r = run_student(sess, sess.c["student_a2"], a2_exit, budget, tag="A2",
                        act_filter=a2_act_filter if (g.get("a2_grasp_assist") or g.get("a2_freeze_receiver")) else None)
    finally:
        if getattr(sess, "_a2_recv_frozen", None) is not None:
            sess.event("a2_receiver_released", max_blocked_deg=round(float(np.degrees(sess._a2_recv_blocked)), 1))
            sess._a2_recv_frozen = None
            sess.world.hold_arms = set()
    r["holding"] = sess.holding(sess.side)
    r["gm_giver"] = round(sess.gm(sess.side), 3)
    r["grip_raw"] = round(float(sess.obs.q[F.GRIPS[sess.side]]), 4)
    if sess._a2_unsure:
        r["unsure"] = True
    return r


def a3_recv_shift(sess, act):
    """T043 11-16 (18:03 / 18:06, s1_L28: the receiver closed behind the bow). With the key placed by the real grasp, the
    sim student's receiver still ends 5-10 mm too far into the key (toward the blade). Until the receiver closes, its
    commanded link6 is moved gstkc.a3_recv_bow_shift_m along the key axis toward the bow (ramped over 5 steps); the
    key axis = giver TCP now x the key in the giver hand (measured at the A2 close, else the template)."""
    g = _g(sess)
    st = sess.__dict__.setdefault("_a3shift", dict(n=0, ik_fail=0))
    d = float(g.get("a3_recv_bow_shift_m") or 0.0)
    if not d or sess.__dict__.get("_a3lock", {}).get("frozen") is not None:
        return act
    if "axis" not in st:
        Rk = getattr(sess, "_kin_meas_R", None)
        if Rk is None:
            Rk = nominal_giver_grasp(sess)[:3, :3]
        st["axis"] = sess.tcp(sess.side)[:3, :3] @ Rk[:, 2]          # root -> bow, station frame
        sess.event("a3_recv_shift", shift_mm=round(d * 1e3, 1), axis=np.round(st["axis"], 3).tolist())
    st["n"] += 1
    r = 1 - sess.side
    ri = F.ARM_JOINTS[r]
    act = np.asarray(act, float).copy()
    qa = F.to_raw(act)
    T6 = sess.fk.link6(qa, r)
    T6[:3, 3] += st["axis"] * d * min(1.0, st["n"] / 5.0)
    sol, ep, er = sess.fk.solve_link6(qa, r, T6, margin_rad=float(sess.ik_margin.min()), iters=30)
    if ep > 0.002:          # near a joint limit: take the best solution within the margins (part of the shift), never on / off jumps
        st["ik_fail"] += 1
        if st["ik_fail"] == 1:
            sess.event("a3_recv_shift_ik", err_mm=round(ep * 1e3, 1), rot_err_deg=round(float(np.degrees(er)), 2),
                       why="IK short of the full shift (joint margin): partial shift")
        if float(er) > 0.035 or ep > d + 0.002:
            return act
    act[ri] = F.to_sim(sol)[ri]
    return act


def a3_act_filter(sess, act):
    g = _g(sess)
    if g.get("a3_recv_bow_shift_m"):
        act = a3_recv_shift(sess, act)
    if g["a3x_lock"]:
        act = a3_interlock(sess, act)
    return act


def handover(sess, budget):
    """A3: the receiver takes the key, the giver opens (student_a3, A3X exit / interlock)."""
    g = _g(sess)
    sess._a3x = 0
    sess._a3d = 0
    sess.__dict__.pop("_a3lock", None)       # _a3shift is kept across A3 continuations (no ramp restart = no jump back)
    sess._carry_lifted = False               # the next carry starts with carry_pre_lift
    try:
        r = run_student(sess, sess.c["student_a3"], a3_exit_plug if g["a3x_exit"] else a3_exit, budget, tag="A3",
                        act_filter=a3_act_filter if (g["a3x_lock"] or g.get("a3_recv_bow_shift_m")) else None)
    finally:
        sess.world.hold_arms = set()
    r["lock_state"] = {k: (np.round(v, 4).tolist() if isinstance(v, np.ndarray) else v) for k, v in getattr(sess, "_a3lock", {}).items()}
    r.update(receiver_holding=sess.holding(1 - sess.side), giver_holding=sess.holding(sess.side))
    if r["status"] == "budget" and not r["receiver_holding"] and not r["giver_holding"]:
        r.update(status="failed", why="key dropped during the handover")
    if r["status"] == "ok":
        sess.kt_att = "receiver"
    return r


# ============================================================================ scripts

def exchange_pose(sess, budget, fast: bool):
    """A2.5 (components.exchange): joint lines to the canonical exchange pose; fails if the giver loses the key."""
    g = _g(sess)
    ex = sess.c["exchange"]
    kin = sess.G_nom[:3, 3] if (sess.G_nom is not None and sess.kt_att == "giver") else F.CANON_P
    km = getattr(sess, "_kin_meas", None)
    if g.get("a25_kin_measured") and km is not None:
        # T043 11-16 18:03: with the template the key landed 24 mm off along its axis and the receiver closed 3-4 cm behind
        # the bow; use the grasp as made (A2 assist: FK at the close x the layout key pose)
        sess.event("a25_kin", measured_mm=np.round(km * 1e3, 1).tolist(), template_mm=np.round(np.asarray(kin) * 1e3, 1).tolist())
        kin = km
    try:
        plan = ex.plan(sess, kin, fast, budget)
    except RuntimeError as e:
        return dict(status="failed", steps=0, why=f"A2.5 plan: {e}")
    cap = int(getattr(ex, "budget", int(g["fast_a25_cap"]) if fast else budget))   # the plan's (rate-scaled) step cap
    n = 0
    while n < cap and sess.remaining() > 0:
        cmd, done = ex.act(sess)
        sess.replay(cmd)
        n += 1
        if not sess.holding(sess.side):
            return dict(status="failed", steps=n, why="key lost by the giver during the exchange motion", plan=plan)
        if done:
            return dict(status="ok", steps=n, plan=plan)
    err = ex.joint_err(sess)
    if fast and err < float(g["fast_a25_tol"]):
        return dict(status="ok", steps=n, capped=True, joint_err_rad=round(err, 4), plan=plan)
    return dict(status="budget", steps=n, joint_err_rad=round(err, 4), plan=plan)


def retreat(sess, hold_pose_sim, n_open=4):
    """R1: open the giver (puts a slipping key down), joint-line both arms back to the start pose."""
    g = _g(sess)
    dq0, n0_ = float(g["a2_retreat_dq"]), int(g["a2_retreat_nmax"])
    dq, n_max = sess.rate(dq0), sess.scaled(n0_, dq0)      # simulator .2 rad/step -> the real per-step cap, same travel
    for arm in (0, 1):   # never open a closed gripper on a guess: it may hold the key (11-13 01:44 runs)
        if sess.closed_on_something(arm) and arm not in sess.said_empty:
            name = ("左", "右")[arm]
            k = sess.confirm(f"  回撤要张开{name}手夹爪（读数 {float(sess.obs.q[F.GRIPS[arm]]):.3f}，刻度判"
                             f"{'在握' if sess.holding(arm) else '空夹'}）。c 照样回撤（夹着的钥匙会掉）/ h 结束本局并两臂归零 / q 结束本局（两臂保持，人取钥匙）", "chq",
                             kind="release", options=[("c", "照样回撤（夹着的钥匙会掉）"), ("q", "结束本局（两臂保持，人取钥匙）")],
                             operator_only=[("h", "结束本局并两臂归零（张爪、抬起、回开始位姿）")],
                             moves="c", safe="q", facts=dict(arm_to_open=("left", "right")[arm]),
                             note=f"The script wants to open the {('left', 'right')[arm]} gripper and move both arms back. "
                                  "c is fine when that gripper holds nothing, or when a dropped key would just fall onto "
                                  "the table from a few cm. Choose q when the key would fall from high up, onto the lock, "
                                  "or off the table.")
            if k == "q":
                from zs.ik.session import OperatorStop
                raise OperatorStop("operator ended instead of opening a closed gripper (retreat)")
            if k == "h":
                from zs.ik.session import HomeRequest
                raise HomeRequest("operator chose h instead of the retreat")
    c = sess.hold_cmd()
    c[list(F.GRIPS)] = 1.0
    n0 = sess.step_id
    for _ in range(n_open):
        if sess.remaining() <= 0:
            return
        sess.replay(c)
    tgt = F.to_sim(sess.parking(F.to_raw(hold_pose_sim)))           # the start pose pulled inside the execution margin
    tgt[list(F.GRIPS)] = 1.0
    for _ in range(n_max):
        if sess.remaining() <= 0:
            return
        st = sess.q_sim()
        d = tgt - st
        d[list(F.GRIPS)] = 0.0
        if np.abs(d).max() < 0.01:
            break
        cmd = st + np.clip(d, -dq, dq)
        cmd[list(F.GRIPS)] = 1.0
        sess.replay(cmd)
    for _ in range(3):
        if sess.remaining() > 0:
            sess.replay(tgt)
    sess.recoveries.append(dict(at="retreat", step=sess.step_id, steps=sess.step_id - n0))


def carry_pre_lift(sess):
    """T043 11-16 (user: on the way to the lock the key hit the lock's keyslot every time, too low, and shifted in the
    hand): before the first carry after a handover, the receiver goes straight up gstkc.carry_pre_lift_m (same
    orientation, gripper as it is, <= 3 mm per step); the other arm holds. Once per handover."""
    from zs.ik.session import ClearanceRefused
    g = _g(sess)
    h = float(g.get("carry_pre_lift_m") or 0.0)
    if h <= 0 or getattr(sess, "_carry_lifted", False):
        return None
    sess._carry_lifted = True
    r = sess.receiver
    q = sess.obs.q.copy()
    T6 = sess.fk.link6(q, r)
    z0 = float(sess.tcp(r)[2, 3])
    n = int(np.ceil(h / 0.003))
    why = None
    for k in range(1, n + 1):
        Tk = T6.copy()
        Tk[2, 3] += h * k / n
        sol, ep, _er = sess.fk.solve_link6(q, r, Tk, margin_rad=float(sess.ik_margin.min()), iters=30)
        if ep > 0.002:
            why = f"IK {ep * 1e3:.1f} mm at step {k}/{n}: lifted as far as reachable"
            break
        c = sess.hold_cmd()
        c[F.ARM_JOINTS[r]] = F.to_sim(sol)[F.ARM_JOINTS[r]]
        try:
            sess.replay(c)
        except ClearanceRefused as e:
            why = f"gate refused at step {k}/{n}: {str(e)[:120]}"
            break
        q = sol
    for _ in range(3):                                           # let the arm catch up with the last command
        c = sess.hold_cmd()
        c[F.ARM_JOINTS[r]] = F.to_sim(q)[F.ARM_JOINTS[r]]
        try:
            sess.replay(c)
        except ClearanceRefused:
            break
    up = float(sess.tcp(r)[2, 3]) - z0
    sess.event("carry_pre_lift", want_mm=round(h * 1e3, 1), lifted_mm=round(up * 1e3, 1), steps=n, why=why,
               holding=bool(sess.holding(r)))
    print(f"  [carry] 搬运前接收手先竖直上移 {up * 1e3:.0f} mm（要求 {h * 1e3:.0f} mm）" + (f"：{why}" if why else ""), flush=True)
    return up


def carry_to_lock(sess, budget, rate):
    """carry (components.carry) at the simulator rate limited to the real per-step cap, budget stretched to match."""
    carry_pre_lift(sess)
    return sess.c["carry"].run(sess, sess.scaled(budget, rate), sess.rate(rate))


def insert_and_turn(sess, budget):
    return sess.c["insert"].run(sess, budget)


def survey_lock(sess, frames_max=10, need=3, min_margin_px=40.0):
    """T032 (11-14 19:28 run): measure the keyhole with the receiver's wrist KPNet BEFORE the task, while that arm is
    empty and free: at the insertion hover the hole sits at the edge of the real wrist view (D435 43 deg vertical vs
    62 in the simulator; even the ideal pose has it 7 px from the edge, and no reachable pose near the hover gets it
    beyond ~16 px), so A4 never saw it. Pose = fingers pointing down above the lock, the reachable one (heights 12 /
    16 / 20 cm, yaw every 30 deg, 4 cm offsets) where the calibrated camera puts the hole farthest inside the image;
    joint line there, KPNet frames, joint line back to the start pose (the students start from HOME). The lock does
    not move: sess.lock becomes the measured one (lock_src survey_kpnet); carry aims at it and A4 starts from it."""
    from zs.ik import geom
    r = sess.receiver
    out = dict(status="ok", steps=0, found=False, receiver=F.NM[r])
    kp = sess.c["kpnet"]
    try:
        ready = bool(kp.ready(r).get("ready"))
    except Exception:  # noqa: BLE001
        ready = False
    if not ready:
        out.update(status="failed", why="KPNet not ready for the receiver")
        return out
    fk = sess.fk
    cam = fk.camera(r)
    K, dist = cam["K"], cam["dist"]
    lockT = sess.lock["T"]
    top_z = float(lockT[2, 3] + F.SLOT_TOP)
    hole0 = F.lock_hole(lockT)
    idx = F.ARM_JOINTS[r]

    def margin(q14):
        Tc = fk.T_station_cam(q14, r)
        X = F.lock_points(lockT)[:2]
        _, z = geom.project_norm(Tc, X)
        if (z <= 0.02).any():
            return -1e9
        px = geom.project_px(K, dist, Tc, X)
        return float(np.min(np.minimum(np.minimum(px[:, 0], 639 - px[:, 0]), np.minimum(px[:, 1], 479 - px[:, 1]))))

    def tip_pts(q14):
        """fingertip + the two finger edges (station) of the receiver at q14"""
        T6 = fk.link6(q14, r)
        tcp = F.tcp_of_link6(T6, sess.tcp_off)
        return [tcp[:3, 3], tcp[:3, 3] + T6[:3, 1] * 0.03, tcp[:3, 3] - T6[:3, 1] * 0.03]

    def clear(q14):
        """survey pose keeps the fingers >= 8 cm from the keyhole and >= 5 cm above the lock top, and the joint line
        from the current joints there never brings them below lock top + 4 cm within 8 cm (horizontal) of the lock"""
        for pt in tip_pts(q14):
            if np.linalg.norm(pt - hole0) < 0.08 or pt[2] < top_z + 0.05:
                return False
        q_a = np.asarray(sess.obs.q, float)
        for s_ in np.linspace(0.0, 1.0, 11):
            qq = q_a.copy()
            qq[idx] = q_a[idx] + (np.asarray(q14)[idx] - q_a[idx]) * s_
            for pt in tip_pts(qq):
                if np.linalg.norm(pt[:2] - hole0[:2]) < 0.08 and pt[2] < top_z + 0.04:
                    return False
        return True

    best = None
    n_ok = 0
    # the CAMERA's optical axis (camera z) aimed at the keyhole from above (the wrist camera sits off and at an angle to
    # the fingers: aiming the fingers left the hole <= 32 px from the edge): pitch x azimuth x distance x roll about
    # the optical axis; link6 = camera pose x (link6 -> camera)^-1, the calibrated mount
    T_l6_cam = np.linalg.inv(fk.link6(sess.obs.q, r)) @ fk.T_station_cam(sess.obs.q, r)
    T_cam_l6 = np.linalg.inv(T_l6_cam)
    for pitch in (45.0, 60.0, 75.0, 90.0):
        for az in (range(0, 360, 45) if pitch < 90 else (0,)):
            a, b = math.radians(az), math.radians(pitch)
            zc = np.array([math.cos(b) * math.cos(a), math.cos(b) * math.sin(a), -math.sin(b)])     # optical axis
            ref = np.array([1.0, 0.0, 0.0]) if abs(zc[2]) > 0.99 else np.array([0.0, 0.0, 1.0])
            x0 = np.cross(ref, zc)
            x0 /= np.linalg.norm(x0)
            for dist_m in (0.12, 0.16, 0.20, 0.25):
                p = hole0 - zc * dist_m
                if p[2] < hole0[2] + 0.06:
                    continue
                for roll in range(0, 360, 45):
                    xc = F.from_rotvec(zc * math.radians(roll)) @ x0
                    Tc = F.T_of(p, np.c_[xc, np.cross(zc, xc), zc])
                    q14, ep, er = ik(fk, sess.obs.q, r, Tc @ T_cam_l6,
                                     seeds=[F.recv_entry_raw(r), np.asarray(sess.start_q_raw)[idx]], iters=80,
                                     margin_rad=sess.ik_margin)
                    if ep > 0.002 or er > math.radians(2) or not clear(q14):
                        continue
                    n_ok += 1
                    m = margin(q14)
                    s_ = (min(m, 120.0), dist_m)              # hole well inside the image, then the farther (safer) pose
                    if best is None or s_ > (min(best[0], 120.0), best[3]):
                        best = (m, pitch, az, dist_m, roll, q14)
    out["n_reachable"] = n_ok
    if best is None or best[0] < min_margin_px:
        out.update(status="failed", why=f"no reachable view pose with the keyhole >= {min_margin_px:.0f} px inside the image "
                                        f"(best {None if best is None else round(best[0], 1)})")
        return out
    m, pitch, az, dist_m, roll, q14 = best
    out["view"] = dict(margin_px=round(m, 1), pitch_deg=pitch, azimuth_deg=az, distance_m=dist_m, roll_deg=roll)

    def joint_line(q_tgt, n_max=200):
        b, b_n, n = None, 0, 0
        rate = sess.rate(0.06)
        for _ in range(n_max):
            st_ = sess.q_sim()
            e_v = q_tgt - st_[idx]
            e = float(np.abs(e_v).max())
            if e < 0.02:
                break
            if b is None or e < b - 0.002:
                b, b_n = e, n
            elif n - b_n >= 8:
                break
            cmd = sess.hold_cmd()
            cmd[idx] = st_[idx] + e_v * min(1.0, rate / max(e, 1e-9))
            cmd[list(F.GRIPS)] = 1.0
            sess.replay(cmd)
            n += 1
        out["steps"] += n

    joint_line(F.to_sim(q14)[idx])
    hs, lw = [], []
    for i in range(frames_max):
        rgb, q_img = sess.wrist(r)
        try:
            d = kp.detect(rgb, r)
        except Exception as e:  # noqa: BLE001  (one bad frame / service hiccup: skip it, the arm is out and must come back)
            out["detect_error"] = repr(e)[:120]
            d = None
        sess.run.save_jpg(f"survey_{sess.step_id:04d}_{i}_wrist", rgb)
        if d is None:
            continue
        d = np.asarray(d, float)
        Tc = fk.T_station_cam(q_img, r)
        if d[F.HOLE, 2] >= geom.VIS:
            hpt = geom.plane_point(Tc, geom.undistort(d[[F.HOLE], :2], K, dist)[0], top_z)
            if hpt is not None:
                hs.append(np.asarray(hpt, float))
        if d[F.HOLE, 2] >= geom.VIS and d[F.SLOT, 2] >= geom.VIS:
            lw.append((d, K, dist, Tc))
        if len(hs) >= need and i >= need:
            break
    out["hole_frames"] = len(hs)
    start = F.to_sim(sess.start_q_raw)[idx]
    prev = sess.world.homing(True)              # HOME lies inside the normal filter's margin band (as go_start)
    try:
        joint_line(start)
    finally:
        sess.world.homing(prev)
    if len(hs) < need:
        out.update(status="failed", why=f"keyhole seen in {len(hs)} of {frames_max} survey frames")
        return out
    hole = np.median(np.array(hs), axis=0)
    off_mm = float(np.linalg.norm(hole[:2] - hole0[:2])) * 1e3
    out["offset_from_layout_mm"] = round(off_mm, 1)
    if off_mm > 40.0:
        out.update(status="failed", why=f"surveyed keyhole {off_mm:.0f} mm from the layout lock: not trusted")
        return out
    yaw_l = float(sess.lock["yaw"])
    if len(lw) >= 2:
        try:
            hy = geom.fit_hole(lw, top_z)
            if hy is not None and abs((float(hy[1]) - yaw_l + math.pi) % (2 * math.pi) - math.pi) < math.radians(30):
                yaw_l = float(hy[1])                # slot heading from KPNet (a > 30 deg disagreement keeps the layout)
                out["slot_from_kpnet"] = True
        except Exception:  # noqa: BLE001
            pass
    Tl = F.T_of(np.zeros(3), F.rot_z(yaw_l))
    Tl[:3, 3] = hole - Tl[:3, :3] @ F.LOCKP[0]
    Tl[2, 3] = lockT[2, 3]
    sess.lock, sess.lock_src = dict(xy=list(Tl[:2, 3]), yaw=yaw_l, T=Tl), "survey_kpnet"
    out.update(found=True, hole_xy=np.round(hole[:2], 4).tolist(), yaw_deg=round(math.degrees(yaw_l), 1))
    return out


def kpnet_solve(sess, n_frames=3):
    """T032, after the handover and before carry (no motion): what KPNet (receiver wrist) and the kinematics say, kept in
    sess.kp_facts so that the referee sees it in every later decision (Session.judge_facts -> kpnet_solution).
    Never fails by itself: the referee decides whether carry / A4 go ahead."""
    from zs.ik import geom
    r = sess.receiver
    lock0 = sess.lock
    out = dict(status="ok", steps=0, receiver=F.NM[r], receiver_holding=bool(sess.holding(r)),
               giver_open=bool(sess.gm(sess.side) > 0.5),
               lock_scene=dict(xy=[round(float(x), 4) for x in lock0["xy"]], yaw_deg=round(math.degrees(float(lock0["yaw"])), 1),
                               src=sess.lock_src))
    kp = sess.c["kpnet"]
    try:
        info = kp.ready(r)
    except Exception as e:  # noqa: BLE001
        info = dict(ready=False, why=repr(e)[:120])
    out["kpnet_ready"] = bool(info.get("ready"))
    if info.get("ready"):
        frames = []
        try:
            cam = sess.fk.camera(r)
            for i in range(n_frames):
                rgb, q_img = sess.wrist(r)
                d = kp.detect(rgb, r)
                if d is None:
                    continue
                frames.append((np.asarray(d, float), cam["K"], cam["dist"], sess.fk.T_station_cam(q_img, r)))
                sess.run.save_jpg(f"kpnet_solve_{sess.step_id:04d}_{i}_wrist", rgb)
        except Exception as e:  # noqa: BLE001
            out["kpnet_error"] = repr(e)[:160]
        out["kpnet_frames"] = len(frames)
        if frames:
            d = frames[-1][0]
            out["key_points_visible"] = int((d[:5, 2] >= 0.5).sum())
            out["lock_points_visible"] = int((d[5:, 2] >= 0.5).sum())
            try:
                hy = geom.fit_hole(frames, float(lock0["T"][2, 3] + F.SLOT_TOP))
            except Exception as e:  # noqa: BLE001
                hy = None
                out["lock_fit_error"] = repr(e)[:120]
            if hy is not None:
                hole0 = F.lock_hole(lock0["T"])
                out["lock_kpnet"] = dict(hole_xy=[round(float(x), 4) for x in hy[0][:2]], yaw_deg=round(math.degrees(float(hy[1])), 1),
                                         offset_from_scene_mm=round(float(np.linalg.norm(hy[0][:2] - hole0[:2])) * 1e3, 1))
            else:
                out["lock_kpnet"] = None
                out["lock_note"] = ("keyhole not fitted from this view (often out of the receiver wrist camera right after the "
                                    "handover); carry refines the lock with KPNet on the way")
    try:
        pr = plan_reach(sess)
        room = float(pr.get("turn_room_deg") or 0.0)
        out["reach"] = dict(pre_insert_and_seat_reachable=bool(pr.get("reachable")), clockwise_turn_room_deg=room,
                            ratchet_needed=room < 35,
                            note="ratchet_needed is normal: A4 turns the key in several re-grips when the wrist has < 35 deg "
                                 "of clockwise room; only pre_insert_and_seat_reachable = false is a real problem",
                            joint_margin_rad=pr.get("joint_margin_rad"), ik_err_mm=pr.get("ik_err_mm"))
        if not pr.get("reachable"):
            out["reach"]["why"] = pr.get("why")
            if pr.get("margin_block") is not None:
                out["reach"]["margin_block"] = pr["margin_block"]
        out["reach"]["wrist_view_at_pre_insert"] = {k: pr["pre_view"].get(k) for k in ("key_in_view", "lock_in_view", "all_in_view")}
    except Exception as e:  # noqa: BLE001
        out["reach"] = dict(error=repr(e)[:160])
    sess.kp_facts = {k: v for k, v in out.items() if k not in ("status", "steps")}
    return out


def carry_facts(sess, r):
    """T032: the carry result (KPNet-refined lock, grasp source, keyway branch) added to sess.kp_facts for the A4 gate."""
    f = dict(sess.kp_facts or {})
    f["carry"] = {k: r.get(k) for k in ("status", "why", "steps", "lock_src", "g_src", "kpnet", "teeth_sign", "branch",
                                        "lock_rejected_m", "kp_err", "settled", "joint_err_max_deg", "joint_err_deg",
                                        "tip_err_mm", "tip_err_xy_mm") if r.get(k) is not None}
    if sess.lock is not None:
        f["carry"]["lock_now"] = dict(xy=[round(float(x), 4) for x in sess.lock["xy"]],
                                      yaw_deg=round(math.degrees(float(sess.lock["yaw"])), 1), src=sess.lock_src)
    sess.kp_facts = f
    return f


def key_still_on_table(sess):
    """R1 vision: the head camera still sees the key within 2 cm of its table estimate -> the grasp is empty."""
    if sess.key_T0 is None:
        return False
    v = sess.c["scene"].key_on_table(sess.head(), sess.key_T0[:2, 3])
    return bool(v) if v is not None else False
