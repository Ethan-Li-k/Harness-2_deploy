"""Host-side cup controller. The browser never supplies geometry or hardware claims."""

import time
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from .astra_checks import CheckedSupervisor
from .execution import Executor, Gateway, audit, blockers, pose, require
from .vision import rigid


@dataclass(frozen=True)
class CupFrame:
    """Single calibrated capture tied to a joint frame; all distances in metres."""

    stamp: float
    identity: str
    center: tuple
    radius: float
    same_cup: bool
    path_clear: bool
    stable_contact: bool
    no_contact_verified: bool
    cup_clear_of_table: bool
    stage_verified: bool
    width_m: float
    opening_verified: bool


@dataclass(frozen=True)
class ContactPlan:
    """Metric setpoints from the supervised local planner, never the replay model."""

    arm: str
    identity: str
    stamp: float
    approach: np.ndarray
    align: np.ndarray
    lift_m: float
    open_m: float
    min_width_m: float


class CupProvider:
    def __init__(self, io, guard, station):
        if isinstance(io, Gateway):
            require(isinstance(guard, CheckedSupervisor), "missing SDK supervision")
        self.telemetry = None
        self.io, self.guard, self.station = io, guard, station
        self.timeout_s = station.timeout_s
        self.cancelled = lambda: False
        self.plan = None

    def _hardware_veto(self):
        if self.telemetry is None:
            require(not isinstance(self.io, Gateway), "live hardware feed missing")
            return
        report = self.telemetry.status(self.station.arm)
        require(report["available"] and not report["issues"], "hardware telemetry veto")

    def _check(self, s):
        self._hardware_veto()
        require(
            not self.cancelled() and time.monotonic() < self.deadline,
            "cancelled or expired",
        )
        require(
            self.binding == (s["backendEpoch"], s["robot"]["configRevision"]),
            "robot changed",
        )
        require(
            self.station.operator_enabled_and_off_charge(s, self.plan.arm) is True,
            "station inhibited",
        )
        require(
            not blockers(s, self.plan.arm)
            and self.guard.monitor(s, self.plan.arm) is True,
            "protection unavailable",
        )

    def ready(self, s):
        self._hardware_veto()
        self.plan = None
        if self.cancelled() or audit(s, self.station.arm)["issues"]:
            return False
        if (
            self.station.operator_enabled_and_off_charge(s, self.station.arm)
            is not True
        ):
            return False
        if self.guard.monitor(s, self.station.arm) is not True:
            return False
        self.deadline = time.monotonic() + self.timeout_s
        self.binding = (s["backendEpoch"], s["robot"]["configRevision"])
        p = self.station.locate_and_validate(s)
        require(
            isinstance(p, ContactPlan)
            and p.arm == self.station.arm
            and p.identity
            and p.stamp == s["jointState"]["sampledAtMonotonic"],
            "unbound target",
        )
        (d,) = [
            v
            for v in s["endEffectorDescriptors"]
            if v["arm"] == p.arm and v["kind"] == "width"
        ]
        require(
            d["minWidthM"] <= p.min_width_m < p.open_m <= d["maxOpenWidthM"]
            and np.isfinite(p.lift_m)
            and p.lift_m > 0,
            "invalid grasp envelope",
        )
        if getattr(self, "expected", None) is not None:
            require(
                self.expected == (self.binding, p.identity, p.arm),
                "target changed after confirmation",
            )
        self.plan = p
        self.goals = {
            "approach": rigid(p.approach).copy(),
            "align": rigid(p.align).copy(),
        }
        self.lift = None
        self._check(s)
        verified = self.station.validate_full_path(s, p) is True
        self._check(s)
        return verified

    @contextmanager
    def session(self, s):
        self._check(s)
        ex = Executor(self.io, self.guard, self.plan.arm)

        def before_command(current):
            self._check(current)
            require(
                self.station.motion_permitted(current, self.plan) is True,
                "scene or operator authorization lost",
            )
            require(
                not self.cancelled() and time.monotonic() < self.deadline, "cancelled"
            )

        ex.before_command = before_command
        try:
            with ex:
                yield ex
        finally:
            self.plan = None
            self.lift = None

    def step_budget(self, stage):
        return self.station.step_budget(stage)

    def safe_and_enabled(self, s, ex):
        self._check(s)
        ex._checked(s)
        return True

    def observe(self, s, stage):
        self._check(s)
        f = self.station.observe(s, self.plan, stage)
        require(
            isinstance(f, CupFrame)
            and f.identity == self.plan.identity
            and f.same_cup is True
            and f.path_clear is True,
            "lost cup or scene",
        )
        require(
            np.asarray(f.center).shape == (3,)
            and np.isfinite(f.center).all()
            and np.isfinite(f.radius)
            and f.radius > 0,
            "invalid target geometry",
        )
        require(
            f.stamp == s["jointState"]["sampledAtMonotonic"]
            and np.isfinite(f.width_m)
            and not (f.stable_contact and f.no_contact_verified),
            "inconsistent feedback",
        )
        self._check(s)
        return f

    def next_width_m(self, s, f, stage):
        self._check(s)
        # Keep the original executor 1 mm bound including floating point rounding.
        (w,) = [
            x
            for x in s["endEffectorStatuses"]
            if x["arm"] == self.plan.arm and x["kind"] == "width" and x["available"]
        ]
        require(
            w["values"][0] == f.width_m
            and abs(f.stamp - w["sampledAtMonotonic"]) < 0.25,
            "unmatched width",
        )
        require(
            f.no_contact_verified is True and f.stable_contact is False,
            "contact ambiguous",
        )
        dst = self.plan.open_m if stage == "open" else self.plan.min_width_m
        require(
            (stage == "open" and dst > f.width_m)
            or (stage == "close" and dst < f.width_m),
            "width bound reached",
        )
        return float(f.width_m + np.clip(dst - f.width_m, -0.000999, 0.000999))

    def fresh_checked_goal(self, s, arm, stage, previous):
        require(arm == self.plan.arm, "wrong arm")
        f = self.observe(s, stage)
        require(f.stamp >= previous.stamp, "out-of-order observation")
        t, stamp = pose(s, arm, "flange")
        if stage == "trial_lift":
            require(
                f.stable_contact is True and self.guard.grasp_verified(s, arm) is True,
                "lost grip",
            )
            if self.lift is None:
                self.lift = t @ rigid(self.guard.calibration(s, arm))
                self.lift[2, 3] += self.plan.lift_m
            goal = self.lift.copy()
        else:
            require(
                f.opening_verified is True and f.no_contact_verified is True,
                "not safely open",
            )
            goal = self.goals[stage].copy()
        require(
            self.station.validate_goal(s, self.plan, f, stage, goal.copy()) is True,
            "goal no longer valid",
        )
        return goal, stamp

    def secure_hold_handoff(self, ex, s):
        self._check(s)
        return self.station.confirm_hold_after_release(s, self.plan) is True
