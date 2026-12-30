"""A2.5 exchange_pose: the simulator's a2native.A25 (insertkey-a2teacher-20261108/src/a2native.py) on the real FK.

Targets (station frame, converted from the simulator constants with frames.SimStation):
  giver    TCP at CANON_GIVER_TCP / CANON_GIVER_R (mirrored for a right giver), shifted so the key (key root in the
           giver TCP = kin, from the nominal grasp) lands on the canonical key point - a25_rx_bias along the receiver's
           TCP x axis at its entry pose (simulator smoke2b bias); IK from the giver's current joints;
  receiver RECV_ENTRY_Q (right receiver); a left receiver gets the mirrored TCP pose solved by IK.
Motion: direction-preserving joint lines, per-step cap ramping .015 rad / step up to dq (FAST_A25: .12, 1 hold step),
giver gripper squeezed (A25_GRIP 0), receiver open."""
from __future__ import annotations

import math

import numpy as np

from insertkey import frames as F
from insertkey import tools as T
from insertkey.components import ExchangePose


class JointLineA25(ExchangePose):
    """components.exchange: impl joint_line, dq (slow branch, simulator A25_DQ .08), hold (3), grip (A25_GRIP 0),
    max_ik_err_mm (refuse a target the IK cannot reach better than this)."""

    def __init__(self, spec, ctx):
        self.dq_slow = float(spec.take("dq", 0.08))
        self.hold_slow = int(spec.take("hold", 3))
        self.grip = float(spec.take("grip", 0.0))
        # The simulator's canonical giver orientation needs j4 ~150 deg (sim limits +-10 rad); within the real +-90 deg the
        # closest pose is ~9-12 mm / 5-7 deg off (position-only IK: exact position but 61 deg off). Keep the orientation.
        self.max_err = float(spec.take("max_ik_err_mm", 15.0)) / 1e3
        self.w_rot = float(spec.take("w_rot", 1.0))      # orientation weight of the target IK (1 = equal to position in m/rad)
        self.warn_err = float(spec.take("warn_ik_err_mm", 25.0)) / 1e3   # above: plan marked degraded (logged), still run
        spec.done()
        self.ctx = ctx

    def plan(self, sess, kin, fast, budget):
        g_cfg = sess.cfg["gstkc"]
        fk, ss, off = sess.fk, sess.ss, sess.tcp_off
        g, r = sess.side, sess.receiver
        q14 = sess.obs.q.copy()
        # receiver entry: right arm at RECV_ENTRY_Q (left-giver world); left receiver = its TCP pose mirrored, by IK
        qR = q14.copy()
        qR[F.ARM_JOINTS[1]] = F.recv_entry_raw(1)
        T6R = fk.link6(qR, 1)
        recv_x = T6R[:3, 0]
        if r == 1:
            qr = qR[F.ARM_JOINTS[1]].copy()
            rerr = (0.0, 0.0)
        else:
            Ttcp = F.tcp_of_link6(T6R, off)
            Tm = F.T_of(F.MY @ Ttcp[:3, 3], F.MY @ Ttcp[:3, :3] @ F.FY)
            sol, ep, er = T.ik(fk, q14, 0, F.link6_of_tcp(Tm, off), seeds=[F.recv_entry_raw(0)], w_rot=self.w_rot, margin_rad=sess.ik_margin)
            qr, rerr = sol[F.ARM_JOINTS[0]].copy(), (ep, er)
        # giver: key on the canonical point. The simulator's canonical giver orientation needs j4 beyond the real +-90 deg
        # limit (best within limits: 12 mm / 7 deg off) -> position first, orientation as close as the limits allow.
        key_pt = F.canon_key_point(ss, g, recv_x_axis=recv_x, rx_bias=float(g_cfg["a25_rx_bias"]))
        p_g, R_g = F.canon_giver_tcp(ss, g)
        p_t = key_pt - R_g @ np.asarray(kin, float)
        # keep the orientation (w_rot) while the key point is within max_err; else trade orientation for position
        for w in sorted({self.w_rot, 0.5, 0.25, 0.1}, reverse=True):
            if w > self.w_rot:
                continue
            sol, ep, er = T.ik(fk, q14, g, F.link6_of_tcp(F.T_of(p_t, R_g), off), seeds=[np.asarray(sess.start_q_raw)[F.ARM_JOINTS[g]]],
                               w_rot=w, margin_rad=sess.ik_margin)
            if ep <= self.max_err:
                break
        self.w_used = w
        qg = sol[F.ARM_JOINTS[g]].copy()
        if ep > self.max_err or rerr[0] > self.max_err:
            raise RuntimeError(f"A2.5 目标 IK 误差过大：给出手 {ep * 1e3:.1f} mm，接收手 {rerr[0] * 1e3:.1f} mm")
        # targets in sim joints (deltas are identical in raw and sim; keep sim for the command)
        full = np.zeros(14)
        full[F.ARM_JOINTS[g]] = qg
        full[F.ARM_JOINTS[r]] = qr
        tsim = F.to_sim(full)
        self.qg_t, self.qr_t = tsim[F.ARM_JOINTS[g]], tsim[F.ARM_JOINTS[r]]
        self.g, self.r = g, r
        dq0 = float(g_cfg["fast_a25_dq"]) if fast else self.dq_slow
        self.dq = sess.rate(dq0)                         # the real arm does <= sess.step_cap rad per step (TickFilter)
        self.hold = 1 if fast else self.hold_slow
        self.budget = sess.scaled(int(g_cfg["fast_a25_cap"]) if fast else int(budget), dq0)   # same joint travel at the real rate
        self.gcmd = min(float(sess.last_cmd[7 * g + 6]), self.grip)
        self.n = self.held = 0
        return dict(giver_ik_err_mm=round(ep * 1e3, 2), giver_ik_err_deg=round(math.degrees(er), 2),
                    recv_ik_err_mm=round(rerr[0] * 1e3, 2), giver_tcp_target=p_t.round(4).tolist(),
                    qg_target_sim=self.qg_t.round(4).tolist(), qr_target_sim=self.qr_t.round(4).tolist(), fast=fast,
                    giver_joint_margin_deg=round(float(np.degrees(np.min(np.minimum(qg - fk.limits[:, 0], fk.limits[:, 1] - qg)))), 1),
                    dq=round(self.dq, 3), step_cap=self.budget, w_rot_used=self.w_used, degraded=bool(ep > self.warn_err))

    def act(self, sess):
        st = sess.q_sim()
        g, r = self.g, self.r
        qg, qr = st[F.ARM_JOINTS[g]], st[F.ARM_JOINTS[r]]
        lim = min(self.dq, 0.015 * (self.n + 1))
        eg, er = self.qg_t - qg, self.qr_t - qr
        lg = min(lim, max(0.01, 0.5 * np.abs(eg).max()))
        lr = min(lim, max(0.01, 0.5 * np.abs(er).max()))
        cg = qg + eg * min(1.0, lg / max(np.abs(eg).max(), 1e-9))
        cr = qr + er * min(1.0, lr / max(np.abs(er).max(), 1e-9))
        cmd = np.zeros(14)
        cmd[F.ARM_JOINTS[g]] = cg
        cmd[7 * g + 6] = self.gcmd
        cmd[F.ARM_JOINTS[r]] = cr
        cmd[7 * r + 6] = 1.0
        self.n += 1
        if np.abs(eg).max() < 0.01 and np.abs(er).max() < 0.01:
            self.held += 1
        return cmd, (self.held >= self.hold) or self.n >= self.budget

    def joint_err(self, sess):
        st = sess.q_sim()
        return float(max(np.abs(self.qg_t - st[F.ARM_JOINTS[self.g]]).max(), np.abs(self.qr_t - st[F.ARM_JOINTS[self.r]]).max()))


# T028 (2026-11-13, user: A2.5 target = the real teleop handover pose). Median raw joints at the start of A3 (the frame the
# receiver starts to move) over 161 real InsertKey train episodes (pi05ft/ik/data/real-v1/conversion.json, all left giver).
DEMO_GIVER_LEFT_Q_RAW = [1.194, 1.508, 1.416, -1.328, -0.034, -1.617]
DEMO_RECV_RIGHT_Q_RAW = [-1.536, 0.147, 0.088, -0.056, -0.017, -0.056]


class DemoMedianA25(JointLineA25):
    """components.exchange: impl demo_median. Left giver: both arms go (joint lines, same motion as joint_line) to the
    median real-demo handover pose (giver_left_q_raw / receiver_right_q_raw, raw encoder joints), clipped into the IK margin.
    This is the start distribution of the real-data A2+A3 student (T028). Right giver (no real demos): falls back to
    joint_line (simulator canonical pose). Other keys as joint_line."""

    def __init__(self, spec, ctx):
        self.qg_demo = np.asarray(spec.take("giver_left_q_raw", DEMO_GIVER_LEFT_Q_RAW), float)
        self.qr_demo = np.asarray(spec.take("receiver_right_q_raw", DEMO_RECV_RIGHT_Q_RAW), float)
        super().__init__(spec, ctx)

    def plan(self, sess, kin, fast, budget):
        if sess.side != 0:
            return dict(super().plan(sess, kin, fast, budget), target="sim_canonical (right giver: no real demos)")
        g_cfg = sess.cfg["gstkc"]
        lim, m = sess.fk.limits, sess.ik_margin
        qg = np.clip(self.qg_demo, lim[:, 0] + m, lim[:, 1] - m)
        qr = np.clip(self.qr_demo, lim[:, 0] + m, lim[:, 1] - m)
        full = np.asarray(sess.obs.q, float).copy()
        full[F.ARM_JOINTS[0]], full[F.ARM_JOINTS[1]] = qg, qr
        tsim = F.to_sim(full)
        self.qg_t, self.qr_t = tsim[F.ARM_JOINTS[0]], tsim[F.ARM_JOINTS[1]]
        self.g, self.r, self.w_used = 0, 1, None
        dq0 = float(g_cfg["fast_a25_dq"]) if fast else self.dq_slow
        self.dq = sess.rate(dq0)
        self.hold = 1 if fast else self.hold_slow
        self.budget = sess.scaled(int(g_cfg["fast_a25_cap"]) if fast else int(budget), dq0)
        self.gcmd = min(float(sess.last_cmd[6]), self.grip)
        self.n = self.held = 0
        clip = float(np.degrees(max(np.abs(qg - self.qg_demo).max(), np.abs(qr - self.qr_demo).max())))
        q0 = np.asarray(sess.obs.q, float)
        travel = float(np.degrees(max(np.abs(qg - q0[F.ARM_JOINTS[0]]).max(), np.abs(qr - q0[F.ARM_JOINTS[1]]).max())))
        return dict(target="demo_median", qg_target_sim=self.qg_t.round(4).tolist(), qr_target_sim=self.qr_t.round(4).tolist(),
                    clipped_deg=round(clip, 2), max_travel_deg=round(travel, 1), fast=fast, dq=round(self.dq, 3),
                    step_cap=self.budget, degraded=False)
