"""zs/plug S1..S3 handover seat (win/claude 11-17, user: "交接时左夹爪抵住了充电器 / 夹得过于靠上").

Trials 316-319, receiver fingertip in the giver's link6 frame (x along the giver's fingers, y = its jaw opening, z = the
normal of its jaw plane; the charger sticks out of the giver's jaw along +z about 55 mm):
  * 318 / 319: the fixed recv_dz 4 cm DOWN (world z ~ giver y here) put the receiver 16-25 mm off the charger centre
    in y; one finger landed on the charger's end face (blocked at z ~ +55 mm, command 15-25 mm deeper, 4-5 s) until the
    student lifted it again by eye.
  * all four: the receiver closed with its fingertip at z +25..+40 mm -> only the last 15-30 mm of the charger (the end
    away from the prongs) between the fingers.
This filter replaces recv_dz: while the receiver's gripper is open (measured) and its commanded fingertip is near the
charger (in the guard's box, |z| <= engage_z), the receiver's command is moved in the MEASURED giver frame so that its
fingertip goes to y = 0 (centred on the giver's jaw = the charger) and z = seat_z (just outside the guard's 20 mm
keep-out; deeper = more charger between the fingers). Each correction is capped (max_dy / max_dz) and changes by at
most step_m per row. Once the receiver's gripper has closed (measured < closing_open) the last offset is frozen and kept
until S3 (no jump while both hands hold the charger); it is released again if the receiver opens fully.
The student is given its state WITHOUT this offset (unshift), as for the sag / table offsets, so they never pile up.
Orientation and grippers are kept; an IK miss (> 3 mm / 1 deg) leaves the row as it was.
"""
from __future__ import annotations

import numpy as np

from .. import common as C
from .guard import TOOL_M, shift_link6

GRIPS, ARM_JOINTS, ARM_NAMES = C.GRIPS, C.ARM_JOINTS, C.ARM_NAMES


class HandoverSeat:
    def __init__(self, fk, seat_z: float = 0.022, engage_z: float = 0.075, max_dy: float = 0.025,
                 max_dz: float = 0.035, step_m: float = 0.004, closing_open: float = 0.7, reopen: float = 0.9,
                 box_x: tuple = (0.06, 0.21), box_y: float = 0.05, jaw_dot: float = 0.7,
                 max_ik_err_m: float = 0.003, margin_rad: float = np.radians(5.0)):
        self.fk = fk
        self.seat_z, self.engage_z, self.max_dy, self.max_dz = seat_z, engage_z, max_dy, max_dz
        self.step_m, self.closing_open, self.reopen = step_m, closing_open, reopen
        self.box_x, self.box_y, self.jaw_dot = box_x, box_y, jaw_dot
        self.max_ik_err_m, self.margin_rad = max_ik_err_m, margin_rad
        self.d = np.zeros(3)          # current offset, station frame (applied to the receiver's link6)
        self.frozen = False
        self.arm = None
        self.last_d = np.zeros(3)     # offset in the last row sent (for unshift)
        self.log: list[dict] = []
        self._note_n = 0

    @staticmethod
    def receiver(ms):
        if ms is None or ms.giver is None or "S1" not in ms.reached or "S3" in ms.reached:
            return None
        return 1 - ms.giver

    def _tip(self, q14, a):
        T = self.fk.link6(q14, a)
        return T[:3, 3] + T[:3, 0] * TOOL_M

    def _want(self, row, q_meas, r):
        """Desired offset (station) for this row, or None when the receiver is not at the charger."""
        Tg = self.fk.link6(q_meas, 1 - r)                   # the charger is where the giver really is
        Tr = self.fk.link6(row, r)
        p = Tg[:3, :3].T @ (self._tip(row, r) - Tg[:3, 3])
        dot = float(Tr[:3, 1] @ Tg[:3, 1])
        if not (self.box_x[0] <= p[0] <= self.box_x[1] and abs(p[1]) <= self.box_y and abs(dot) >= self.jaw_dot):
            return None, p
        if abs(p[2]) > self.engage_z:
            return None, p
        s = float(np.sign(p[2]) or 1.0)
        dy = float(np.clip(-p[1], -self.max_dy, self.max_dy))
        dz = 0.0
        if abs(p[2]) > self.seat_z:
            dz = -s * min(abs(p[2]) - self.seat_z, self.max_dz)
        return Tg[:3, :3] @ np.array([0.0, dy, dz]), p

    def filter_row(self, row, q_meas, ctx):
        r = self.receiver(ctx.get("ms"))
        if r is None:
            self.d[:] = 0.0
            self.frozen, self.arm = False, None
            self.last_d = np.zeros(3)
            return row, []
        self.arm = r
        notes = []
        g_meas = float(q_meas[GRIPS[r]])
        if self.frozen and g_meas >= self.reopen and row[GRIPS[r]] >= 0.5:
            self.frozen = False
            notes.append(f"{ARM_NAMES[r]} handover seat released (gripper open again)")
        if not self.frozen:
            if g_meas < self.closing_open:
                self.frozen = True
                self.log.append(dict(kind="seat_freeze", arm=r, d_mm=(self.d * 1000).round(1).tolist()))
                notes.append(f"{ARM_NAMES[r]} handover seat frozen at {np.linalg.norm(self.d) * 1000:.0f} mm")
            else:
                want, p = self._want(row, q_meas, r)
                active = want is not None
                if want is None:
                    want = np.zeros(3)
                step = want - self.d
                n = float(np.linalg.norm(step))
                if n > self.step_m:
                    step *= self.step_m / n
                self.d = self.d + step
                if active:      # never past seat_z (the lagging offset overshot when the student itself moved in)
                    Rg = self.fk.link6(q_meas, 1 - r)[:3, :3]
                    dg = Rg.T @ self.d
                    s = float(np.sign(p[2]) or 1.0)
                    if s * (p[2] + dg[2]) < self.seat_z:
                        dg[2] = s * self.seat_z - p[2]
                        self.d = Rg @ dg
        if float(np.linalg.norm(self.d)) < 1e-4:
            self.last_d = np.zeros(3)
            return row, notes
        new, ep, er = shift_link6(self.fk, row, r, self.d, self.margin_rad)
        if ep > self.max_ik_err_m or er > np.radians(1.0):
            self.log.append(dict(kind="seat_ik_miss", arm=r, ik_err_m=float(ep), ik_err_rad=float(er)))
            self.last_d = np.zeros(3)
            return row, notes + [f"{ARM_NAMES[r]} handover seat IK miss {ep * 1000:.0f} mm"]
        out = np.asarray(row, np.float64).copy()
        out[ARM_JOINTS[r]] = new[ARM_JOINTS[r]]
        self.last_d = self.d.copy()
        self._note_n += 1
        if self._note_n % 5 == 1:
            Tg = self.fk.link6(q_meas, 1 - r)
            dg = Tg[:3, :3].T @ self.d
            self.log.append(dict(kind="seat", arm=r, frozen=self.frozen, d_mm=(self.d * 1000).round(1).tolist(),
                                 d_giver_mm=(dg * 1000).round(1).tolist()))
            notes.append(f"{ARM_NAMES[r]} handover seat y {dg[1] * 1000:+.0f} z {dg[2] * 1000:+.0f} mm"
                         + (" (frozen)" if self.frozen else ""))
        return out, notes

    def unshift(self, q14):
        """q14 with the receiver moved back by the offset of the last row sent (the student's own command)."""
        if self.arm is None or float(np.linalg.norm(self.last_d)) < 1e-4:
            return q14
        new, ep, er = shift_link6(self.fk, q14, self.arm, -self.last_d, self.margin_rad)
        if ep > self.max_ik_err_m:
            return q14
        out = np.asarray(q14, np.float64).copy()
        out[ARM_JOINTS[self.arm]] = new[ARM_JOINTS[self.arm]]
        return out

    def drain_log(self):
        out, self.log = self.log, []
        return out
