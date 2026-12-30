"""T023: the student row filters for either grasping hand, without changing s1_midline.py / handover_guard.py /
student_rollout.py.

* S1 midline guard (T016) was written for the right hand only (ARM_R, GRIP_R, cam_right_wrist). ArmS1Midline is the same
  guard for a given arm: that wrist camera and its calibration, that arm's finger ends, gripper and joints. The
  measurement itself (s1_midline.measure: charger mask -> far top edge -> mid plane, station frame) is camera-agnostic.
  Note: the charger mask thresholds were tuned on right-wrist (D435i) images; on the left wrist (D435) it has not been
  checked on real frames. With no measurement the guard does nothing (it never invents a constraint).
* HandoverGuard (T001) and GripLock already work from the giver / receiver the milestones found: both directions.
* UprightGrasp (T002) stays off (left-receiver only, and off in the validated runs).
build_filters() mirrors student_rollout.build_filters (same FK check, same parameters from configs/real_run.yaml) with
the S1 guard on the given picker arm.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

CAMS = ("cam_left_wrist", "cam_right_wrist")
ARM_IDX = (np.arange(0, 6), np.arange(7, 13))
GRIPS = (6, 13)


def _s1_class():
    import s1_midline as s1

    class ArmS1Midline(s1.S1MidlineFilter):
        def __init__(self, fk, arm: int, **kw):
            super().__init__(fk, cam=CAMS[arm], **kw)
            self.arm = arm
            c = fk.camera(arm)
            self.K, self.dist = c["K"], c["dist"]

        def active(self, q_meas, ctx) -> bool:  # noqa: D102  (instance method here; the base has a staticmethod)
            ms = ctx.get("ms")
            if ms is not None and "S1" in ms.reached:
                return False
            return bool(q_meas[GRIPS[self.arm]] > 0.5)

        def excess(self, q14) -> float:
            return float((self.fk.tip(q14, self.arm, s1.TIP_M) - self.est["M"]) @ self.est["s"]) + self.cmd_offset

        def gate(self, q_meas, ctx):
            if not self.active(q_meas, ctx):
                return set(), set(), []
            node = ctx.get("node")
            if node is None:
                return set(), set(), []
            rgb, t, q_img = node.image_obs(self.cam)
            if rgb is None or (self._last_t is not None and t - self._last_t < self.min_interval_s):
                return set(), set(), []
            self._last_t = t
            res, info = s1.measure(rgb, self.fk.T_station_cam(q_img, self.arm), self.K, self.dist)
            entry = dict(kind="s1_midline_measure", arm=self.arm, t=t, ok=res is not None, why=info.get("why"))
            notes = []
            name = ("left_arm", "right_arm")[self.arm]
            if res is not None:
                entry.update(depth=res["depth"], M=res["M"].tolist(), s=res["s"].tolist())
                if res["depth"] > self.depth_max:
                    entry["used"] = False; entry["why"] = f"far ({res['depth'] * 1000:.0f} mm > {self.depth_max * 1000:.0f})"
                elif self.est is None or res["depth"] <= self.est["depth"] + 0.010:
                    if self.est is not None:
                        entry["jump_mm"] = float((res["M"] - self.est["M"]) @ res["s"]) * 1000
                    self.est = dict(M=res["M"], s=res["s"], depth=res["depth"], t=t)
                    entry["used"] = True
                    notes.append(f"{name} S1 midline: charger far edge at {res['depth'] * 1000:.0f} mm,"
                                 f" finger ends now {self.excess(q_meas) * 1000:+.0f} mm past mid")
                else:
                    entry["used"] = False; entry["why"] = "a nearer measurement is kept"
            self.log.append(entry)
            return set(), set(), notes

        def filter_row(self, row, q_meas, ctx):
            if self.est is None or not self.active(q_meas, ctx):
                return row, []
            e = self.excess(row)
            if e <= -self.margin:
                return row, []
            want = e + self.margin
            shift = min(want, self.max_shift)
            new, ep, er = self.fk.shift_link6(row, self.arm, -shift * self.est["s"], self.margin_rad)
            how = "shift" if shift == want else f"shift capped {self.max_shift * 1000:.0f} mm"
            if not (ep <= self.max_ik_err_m and er <= np.radians(1.0)):
                new, t = self._pull_back(row, q_meas, e - self.max_shift)
                how = f"pull-back t={t:.1f}"
            e2 = self.excess(new)
            self.log.append(dict(kind="s1_midline", arm=self.arm, how=how, excess_cmd=e, excess_new=e2, ik_err_m=ep,
                                 ik_err_rad=er, depth=self.est["depth"]))
            note = f"{('left_arm', 'right_arm')[self.arm]} S1 midline {e * 1000:+.0f}->{e2 * 1000:+.0f} mm"
            return new, [note if how == "shift" else note + f" ({how})"]

        def _pull_back(self, row, q_meas, floor):
            idx = ARM_IDX[self.arm]
            cand = np.asarray(row, np.float64).copy()
            for t in np.linspace(1.0, 0.0, 11):
                cand = np.asarray(row, np.float64).copy()
                cand[idx] = q_meas[idx] + t * (row[idx] - q_meas[idx])
                ex = self.excess(cand)
                if ex <= -self.margin or ex <= floor:
                    return cand, float(t)
            return cand, 0.0

    return ArmS1Midline


def build_filters(a, run, kin, q, limits, node, picker: int):
    """student_rollout.build_filters with the S1 midline guard on ``picker`` (0 left, 1 right). Upright grasp off."""
    import student_rollout as sr
    from handover_guard import ArmFK, HandoverGuard, RowFilters
    want_s1 = not getattr(a, "no_s1_midline", False)
    want_ho = not getattr(a, "no_handover_guard", False)
    if not want_s1:
        run.event("s1_midline", on=False, why="--no-s1-midline")
    if not want_ho:
        run.event("handover_guard", on=False, why="--no-handover-guard")
    if not (want_s1 or want_ho):
        return RowFilters([])
    calib = Path(getattr(a, "calib", "") or "")
    fk = ArmFK.from_station(sr.ROOT, np.asarray(limits, np.float64), calib if calib.is_file() else None)
    bent = np.asarray(q, np.float64).copy()
    for idx in ARM_IDX:
        bent[idx] += np.radians([10.0, 40.0, 35.0, -30.0, 15.0, 20.0])
    err = max(float(np.linalg.norm(fk.tip(p, i) - kin.tips(p)[i])) for p in (q, bent) for i in (0, 1))
    if err > 0.001:
        print(f"handover guard OFF, S1 midline guard OFF: their FK differs from EVA's by {err * 1000:.1f} mm (> 1 mm)", flush=True)
        for kind in ("handover_guard", "s1_midline"):
            run.event(kind, on=False, why="fk mismatch", err_m=err)
        return RowFilters([])
    filters = []
    name = ("left_arm", "right_arm")[picker]
    if want_s1:
        why = None
        if fk.calib is None:
            why = f"no calibration file ({calib})"
        else:
            try:
                s1 = _s1_class()(fk, picker, margin=a.s1_midline_margin_m, depth_max=a.s1_midline_depth_max_m,
                                 max_shift=a.s1_midline_max_shift_m, margin_rad=np.radians(a.margin_deg))
            except Exception as e:  # noqa: BLE001
                why = f"{type(e).__name__}: {e}"
        if why is None:
            filters.append(s1)
            print(f"S1 midline guard on ({name}, {CAMS[picker]}): finger ends kept {a.s1_midline_margin_m * 1000:.0f} mm"
                  f" behind the charger's mid plane", flush=True)
            run.event("s1_midline", on=True, arm=name, margin_m=a.s1_midline_margin_m, depth_max_m=a.s1_midline_depth_max_m,
                      max_shift_m=a.s1_midline_max_shift_m, calib=str(calib))
        else:
            print(f"S1 midline guard OFF: {why}", flush=True)
            run.event("s1_midline", on=False, why=why)
    if want_ho:
        guard = HandoverGuard(fk, z_min=a.handover_z_min_m, close_min=a.handover_close_min_m,
                              max_regrasp=a.max_regrasp, margin_rad=np.radians(a.margin_deg))
        print(f"handover guard on: keep-out {a.handover_z_min_m * 100:.1f} cm (either direction)", flush=True)
        run.event("handover_guard", on=True, fk_err_m=err, z_min=a.handover_z_min_m, close_min=a.handover_close_min_m)
        filters.append(guard)
    return RowFilters(filters, fk)
