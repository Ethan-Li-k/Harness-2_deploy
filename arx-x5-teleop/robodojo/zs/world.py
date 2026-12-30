"""zs execution layer (T037): the only code that publishes to the node. Every 30 Hz command: keys -> gate -> record.

step_sim(cmd_sim): one simulator control step (the sim harness' replay op): linear interpolation from the last command
to the 14-D sim-zero target over SIM_DT x slow seconds at 30 Hz, then a fresh observation.
move_raw(target): straight joint line at the gate's speed (mode run / home) until reached.
go_home(): lift each arm's fingertip to >= lift_z (same orientation), then joint line to HOME (mode home).
"""
from __future__ import annotations

import dataclasses
import time

import numpy as np

from . import common as C
from .safety import Gate


class ZsStop(Exception):
    """Base: the trial cannot go on as planned."""


class Refused(ZsStop):
    pass


class SafetyStop(ZsStop):
    pass


class OperatorStop(ZsStop):
    pass


@dataclasses.dataclass
class Obs:
    q: np.ndarray            # raw 14 (grippers 0..1 measured)
    t: float                 # node time (monotonic)
    images: dict             # cam -> RGB
    fault: str


class World:
    def __init__(self, link, gate: Gate, trial, keys, slow: float = 3.0, max_trial_s: float | None = None):
        self.link, self.gate, self.trial, self.keys, self.slow = link, gate, trial, keys, float(slow)
        self.max_trial_s = float(max_trial_s or gate.cfg["max_trial_s"])
        self.t_start = time.monotonic()
        q, _, fault, _, _ = link.snapshot()
        if q is None:
            raise SafetyStop("没有关节观测")
        if fault:
            raise SafetyStop(f"硬件节点报故障: {fault}")
        self.last = q.copy()                                  # the node holds the measured pose until we publish
        self.last[list(C.GRIPS)] = np.clip(q[list(C.GRIPS)], 0, 1)
        self.n_steps = 0

    # ------------------------------------------------------------------ observation
    def observe(self) -> Obs:
        q, t, fault, images, _ = self.link.snapshot()
        return Obs(q, t, images, fault)

    def obs_age(self) -> float:
        return time.monotonic() - self.link.snapshot()[1]

    # ------------------------------------------------------------------ guards
    def _keys(self):
        if self.keys is None:
            return
        if self.keys.quit.is_set():
            self.hold()
            self.trial.event("operator", key="q")
            raise OperatorStop("操作员按 q")
        if self.keys.pause.is_set():
            self.hold()
            self.trial.event("operator", key="space")
            k = self.keys.ask("已暂停（两臂保持）：c 继续 / q 结束本局（两臂保持）", "cq")
            self.trial.event("operator", key=k)
            if k == "q":
                raise OperatorStop("操作员暂停后结束")
            self.keys.pause.clear()
        if time.monotonic() - self.t_start > self.max_trial_s:
            self.hold()
            raise SafetyStop(f"超过单局时长上限 {self.max_trial_s:.0f} s")

    def _send(self, target_raw) -> str:
        """One 30 Hz command through the gate; returns the verdict (raises on refuse / stop)."""
        self._keys()
        q, t, fault, _, _ = self.link.snapshot()
        r = self.gate.check(target_raw, q, self.last, time.monotonic() - t, fault)
        self.trial.tick(time.monotonic(), q, target_raw, r.cmd, r.verdict)
        if r.verdict in ("ok", "clipped"):
            self.link.publish(r.cmd)
            self.last = r.cmd
            return r.verdict
        self.hold()
        self.trial.event("gate_" + r.verdict, reasons=r.reasons, metrics=r.metrics)
        if r.verdict == "stop":
            raise SafetyStop("; ".join(r.reasons))
        raise Refused("; ".join(r.reasons))

    def hold(self):
        if not self.link.read_only:
            self.link.publish(self.last)

    # ------------------------------------------------------------------ motion
    def step_sim(self, cmd_sim) -> Obs:
        target = C.to_raw(cmd_sim)
        target[list(C.GRIPS)] = np.clip(np.asarray(cmd_sim, np.float64)[list(C.GRIPS)], 0, 1)
        n = max(1, int(round(C.SIM_DT * self.slow * C.PUBLISH_HZ)))
        start = self.last.copy()
        t0 = time.monotonic()
        for i in range(1, n + 1):
            self._send(start + (target - start) * (i / n))
            time.sleep(max(0.0, t0 + i / C.PUBLISH_HZ - time.monotonic()))
        self.n_steps += 1
        return self.observe()

    def move_raw(self, target_raw, mode: str = "run", tol_rad: float = np.radians(1.0), timeout_s: float = 30.0) -> bool:
        prev = self.gate.mode
        self.gate.mode = mode
        try:
            target = np.asarray(target_raw, np.float64)
            t0 = time.monotonic()
            k = 0
            while True:
                self._send(target)
                k += 1
                time.sleep(max(0.0, t0 + k / C.PUBLISH_HZ - time.monotonic()))
                q = self.link.snapshot()[0]
                arms = np.r_[C.ARM_JOINTS[0], C.ARM_JOINTS[1]]
                if np.abs(self.last[arms] - target[arms]).max() < 1e-6 and np.abs(q[arms] - target[arms]).max() < tol_rad:
                    return True
                if time.monotonic() - t0 > timeout_s:
                    self.trial.event("move_timeout", err_deg=float(np.degrees(np.abs(q[arms] - target[arms]).max())))
                    return False
        finally:
            self.gate.mode = prev

    def go_home(self, lift_z: float = 0.12, open_grippers: bool = False) -> bool:
        """Lift each fingertip below lift_z straight up (same orientation), then joint line to HOME (mode home)."""
        fk = self.gate.fk
        q = self.last.copy()
        for a in (0, 1):
            tip = fk.tip(q, a)
            if tip[2] < lift_z:
                T = fk.link6(q, a)
                T[2, 3] += lift_z - tip[2]
                q2, ep, _ = fk.solve_link6(q, a, T, margin_rad=np.radians(2.0))
                if ep < 0.01:
                    self.trial.event("home_lift", arm=a, dz_m=round(float(lift_z - tip[2]), 3))
                    if not self.move_raw(q2, mode="home"):
                        return False
                    q = self.last.copy()
        home = C.home_raw()
        home[list(C.GRIPS)] = 1.0 if open_grippers else self.last[list(C.GRIPS)]
        ok = self.move_raw(home, mode="home")
        self.trial.event("home_done" if ok else "home_failed")
        return ok
