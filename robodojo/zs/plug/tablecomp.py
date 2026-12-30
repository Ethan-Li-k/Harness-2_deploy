"""zs/plug z offsets between the sim student and the real arms (T045).

1. Table height (same idea as zs/ik/world_zs.py student_frame, T040): the sim pi05 student was trained with the table
   top at the bases' height (RoboDojo arx_x5: table 0.765 = base); the real table is 10 mm lower (zs.common.TABLE_Z_M =
   -0.010; T044 adapts the SOTA methods by exactly this). to_student(q): link6 raised by dz for the student's state;
   from_student(rows): the student's rows lowered by dz.
2. Per-arm extra z (stages.py): the gravity sag feed-forward (the real arms hang 4-8 mm below their command under the
   charger's load, 11-16 trials 310 / 311) and the receiver's handover offset toward the charger (user 11-16: 4 cm),
   added to the commands only; the student is given the command WITHOUT them (intended_last), so they never pile up.
Both directions use the same FK (zs.fk.ArmFK, v3.1 zero offsets): only z changes, orientation and grippers are kept.
An arm whose IK misses by > 2 mm / 1 deg is left as it was (counted / reported).
"""
from __future__ import annotations

import numpy as np

from .. import common as C


def shift_arms(fk, q14, dzs):
    """Each arm's link6 moved by dzs[arm] in z (orientation kept). Returns (q, ok per arm)."""
    out = np.asarray(q14, np.float64).copy()
    ok = [True, True]
    for a in (0, 1):
        dz = float(dzs[a])
        if abs(dz) < 1e-6:
            continue
        T = fk.link6(q14, a).copy()
        T[2, 3] += dz
        sol, ep, er = fk.solve_link6(out, a, T, margin_rad=0.0, iters=30)
        if ep < 0.002 and er < np.radians(1.0):
            out[C.ARM_JOINTS[a]] = sol[C.ARM_JOINTS[a]]
        else:
            ok[a] = False
    return out, ok


def to_student(fk, q_raw, dz: float):
    """real raw joints -> the student's raw joints (hands raised by dz). Returns (q, misses)."""
    q, ok = shift_arms(fk, q_raw, (dz, dz))
    return q, 2 - sum(ok) if dz else 0


def from_student(fk, rows_raw, dz: float, extra=(0.0, 0.0)):
    """student raw rows (n, 14) -> real raw rows: each arm's hand moved by -dz + extra[arm] in z; grippers unchanged.
    Returns (rows, misses, ok per arm on the last row)."""
    rows = np.asarray(rows_raw, np.float64).copy()
    d = (-dz + float(extra[0]), -dz + float(extra[1]))
    miss, ok = 0, [True, True]
    for k in range(len(rows)):
        g = rows[k, list(C.GRIPS)].copy()
        rows[k], ok = shift_arms(fk, rows[k], d)
        rows[k, list(C.GRIPS)] = g
        miss += 2 - sum(ok)
    return rows, miss, ok
