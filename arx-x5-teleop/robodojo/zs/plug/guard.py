"""zs/plug S3 handover keep-out (T039). Copied (not imported) from franka robodojo/handover_guard.py
md5 b1c842ce084bc3b485d766ddc41fc890, class HandoverGuard (bus T001, user decision 11-11: receiver fingertip
|z| >= 2.0 cm from the giver's jaw plane; no close while measured |z| < 1.7 cm; re-grasp when the receiver closed on
the giver's fingers). Only change: the FK is zs.fk.ArmFK (v3.1 zero offsets inside the chain); shift_link6 is built
on its solve_link6. T002 (upright grasp) and T016 (S1 midline) are not part of T1.
"""
from __future__ import annotations

import numpy as np

from .. import common as C

GRIPS, ARM_JOINTS, ARM_NAMES = C.GRIPS, C.ARM_JOINTS, C.ARM_NAMES
TOOL_M = C.TIP_OFFSET_M


def shift_link6(fk, q14, arm: int, dp, margin_rad: float = np.radians(5.0)):
    """Translate arm's link6 by dp (station frame), orientation kept -> (q14, pos err m, rot err rad)."""
    T = fk.link6(q14, arm).copy()
    T[:3, 3] += np.asarray(dp, np.float64)
    return fk.solve_link6(q14, arm, T, margin_rad=margin_rad, iters=30)


class HandoverGuard:
    def __init__(self, fk, z_min: float = 0.020, close_min: float = 0.017,
                 box_x: tuple = (0.08, 0.19), box_y: float = 0.04, jaw_dot: float = 0.7,
                 mis_band: tuple = (0.5, 0.8), closing_open: float = 0.7, max_regrasp: int = 3,
                 max_ik_err_m: float = 0.003, margin_rad: float = np.radians(5.0)):
        self.fk = fk
        self.z_min, self.close_min = z_min, close_min
        self.box_x, self.box_y, self.jaw_dot = box_x, box_y, jaw_dot
        self.mis_band, self.closing_open = mis_band, closing_open
        self.max_regrasp, self.regrasps = max_regrasp, 0
        self.max_ik_err_m, self.margin_rad = max_ik_err_m, margin_rad
        self.side = {0: 0.0, 1: 0.0}
        self.log: list[dict] = []

    def rel(self, q14, r: int):
        Tr, Tg = self.fk.link6(q14, r), self.fk.link6(q14, 1 - r)
        tip = Tr[:3, 3] + Tr[:3, 0] * TOOL_M
        return Tg[:3, :3].T @ (tip - Tg[:3, 3]), float(Tr[:3, 1] @ Tg[:3, 1]), Tg

    def in_box(self, p, dot) -> bool:
        return bool(self.box_x[0] <= p[0] <= self.box_x[1] and abs(p[1]) <= self.box_y and abs(dot) >= self.jaw_dot)

    @staticmethod
    def receiver(ms):
        if ms is None or ms.giver is None or "S1" not in ms.reached or "S3" in ms.reached:
            return None
        return 1 - ms.giver

    def filter_row(self, row, q_meas, ctx):
        r = self.receiver(ctx.get("ms"))
        if r is None:
            return row, []
        g = 1 - r
        if row[GRIPS[g]] >= 0.5:
            return row, []
        if row[GRIPS[r]] < 0.5 and q_meas[GRIPS[r]] <= self.closing_open:
            return row, []
        p, dot, Tg = self.rel(row, r)
        pm, dotm, _ = self.rel(q_meas, r)
        if self.in_box(pm, dotm) and abs(pm[2]) >= 0.01:
            self.side[r] = float(np.sign(pm[2]))
        if not self.in_box(p, dot) or abs(p[2]) >= self.z_min:
            return row, []
        s = self.side[r] or float(np.sign(pm[2]) or np.sign(p[2]) or 1.0)
        dz = s * self.z_min - p[2]
        new, ep, er = shift_link6(self.fk, row, r, Tg[:3, 2] * dz, self.margin_rad)
        ok = ep <= self.max_ik_err_m and er <= np.radians(1.0)
        how = "shift"
        if not ok:
            new, t = self._pull_back(row, q_meas, r)
            how = f"pull-back t={t:.1f}"
        p2, _, _ = self.rel(new, r)
        self.log.append(dict(kind="keepout", arm=r, how=how, z_cmd=float(p[2]), z_new=float(p2[2]),
                             z_meas=float(pm[2]), x=float(p[0]), y=float(p[1]), ik_err_m=ep, ik_err_rad=er))
        note = f"{ARM_NAMES[r]} handover keep-out z {abs(p[2]) * 100:.1f}->{abs(p2[2]) * 100:.1f} cm"
        if not ok:
            note += f" ({how}, IK {ep * 1000:.0f} mm / {np.degrees(er):.0f} deg)"
        return new, [note]

    def _pull_back(self, row, q_meas, r):
        idx = ARM_JOINTS[r]
        cand = np.asarray(row, np.float64).copy()
        for t in np.linspace(1.0, 0.0, 11):
            cand = np.asarray(row, np.float64).copy()
            cand[idx] = q_meas[idx] + t * (row[idx] - q_meas[idx])
            p, dot, _ = self.rel(cand, r)
            if not self.in_box(p, dot) or abs(p[2]) >= self.z_min:
                return cand, float(t)
        return cand, 0.0

    def gate(self, q_meas, ctx):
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

    def drain_log(self):
        out, self.log = self.log, []
        return out
