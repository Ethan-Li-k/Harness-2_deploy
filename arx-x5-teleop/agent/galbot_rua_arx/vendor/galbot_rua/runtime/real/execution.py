"""Host-only, bounded G1 execution. Never accept replay plans as authorizations."""

from __future__ import annotations

from threading import Timer
import time
import uuid
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.spatial.transform import Rotation

from .vision import rigid
from .native_gui import Gateway, Inhibit, require


def pose(s, arm, point):
    (p,) = [
        v
        for v in s["armCartesianPoses"]
        if v["activeArm"] == arm and v["controlPoint"] == point
    ]
    q = np.array(p["orientation"], float)
    require(q.shape == (4,) and abs(np.linalg.norm(q) - 1) < 1e-4, "invalid quaternion")
    t = np.eye(4)
    t[:3, :3] = Rotation.from_quat(q).as_matrix()
    t[:3, 3] = p["position"]
    stamp = p["sampledAtMonotonic"]
    require(
        0 < stamp and abs(s["jointState"]["sampledAtMonotonic"] - stamp) < 0.25,
        "stale pose",
    )
    return rigid(t), stamp


def blockers(s, arm="left_arm"):
    out = [
        v.get("faultId") or v.get("status", "unknown")
        for v in s["motionResourceSafety"]
        if v.get("status") != "healthy" or v.get("faultId")
    ]
    if s["platformAuthorityReleasePending"] or s["remoteStopLatch"] is not None:
        out.append("stop or release pending")
    if s["navigationActivity"] is not None or s["chassisPositionExecution"] is not None:
        out.append("base busy")
    if s["robot"]["robotId"] != "G1" or arm not in ("left_arm", "right_arm"):
        out.append("wrong robot or arm")
    for op in [
        "arm_cartesian_servo",
        "arm_cartesian.pose.read",
        "end_effector.width.command",
    ]:
        if op not in s["supportedOperations"]:
            out.append("missing " + op)
    return out


def audit(s, arm="left_arm"):
    reasons = blockers(s, arm)
    if s["lifecycle"] != "ready_no_lease" or s["controlLease"] is not None:
        reasons.append("lease unavailable")
    if (s["armCartesianServo"] or {}).get("state", "stopped") != "stopped":
        reasons.append("servo busy")
    for key in ["flange"]:
        try:
            pose(s, arm, key)
        except (ValueError, KeyError, TypeError, Inhibit):
            reasons.append("missing or stale " + key)
    kinds = [v["kind"] for v in s["endEffectorDescriptors"] if v["arm"] == arm]
    tcp_present = any(
        v["activeArm"] == arm and v["controlPoint"] == "tool_tcp"
        for v in s["armCartesianPoses"]
    )
    return dict(
        tool_tcp_reported=tcp_present,
        revision=s["revision"],
        issues=reasons,
        gripper_interfaces=kinds,
        requires_external=[
            "registered metric RGB-D and calibrated flange/TCP",
            "swept collision checks",
            "hardware grip protection and grasp feedback",
        ],
        can_execute=False,
    )


@dataclass(frozen=True)
class Step:
    axis: int
    signed_amount: float

    def endpoint(self, current):
        t = current.copy()
        if self.axis < 3:
            t[self.axis, 3] += self.signed_amount
        else:
            t[:3, :3] = (
                Rotation.from_rotvec(
                    np.eye(3)[self.axis - 3] * self.signed_amount
                ).as_matrix()
                @ t[:3, :3]
            )
        return t


def next_step(current, goal):
    """Single-axis jog, 1 mm or 0.5 degrees. Recompute from feedback after each."""
    current, goal = rigid(current), rigid(goal)
    d = np.r_[
        goal[:3, 3] - current[:3, 3],
        Rotation.from_matrix(goal[:3, :3] @ current[:3, :3].T).as_rotvec(),
    ]
    quantum = np.repeat([0.001, np.deg2rad(0.5)], 3)
    i = int(np.argmax(abs(d / quantum)))
    if abs(d[i]) <= 0.5 * quantum[i]:
        return None
    return Step(i, float(np.sign(d[i]) * quantum[i]))


class Supervisor(Protocol):
    """Trusted local hardware integration only. No model-supplied safety flags."""

    def calibration(
        self, snapshot, arm
    ): ...  # verified flange_from_tcp, RGBD calibration
    def check_sweep(self, snapshot, arm, start, end): ...  # actual single-axis segment
    def monitor(self, snapshot, arm): ...  # interlocks and active hardware limits
    def check_width(self, snapshot, arm, width): ...  # hardware enforced force limit
    def grasp_verified(self, snapshot, arm): ...


class Executor:
    """One timed operation per call, under an exclusive lease. No autonomous resumption."""

    def __init__(self, io, supervisor: Supervisor, arm="left_arm"):
        from .astra_checks import CheckedSupervisor

        if isinstance(io, Gateway):
            require(
                isinstance(supervisor, CheckedSupervisor), "SDK supervisor required"
            )
        self.io, self.guard, self.arm = io, supervisor, arm
        self.client = "rua-" + uuid.uuid4().hex
        self.active = False
        self.failed = False
        self.unknown = False
        self.possible_load = False
        self.before_command = lambda snapshot: None

    def _checked(self, s, leased=True):
        require(not blockers(s, self.arm), "platform not ready")
        require(
            (s["backendEpoch"], s["robot"]["configRevision"]) == self.binding,
            "robot configuration changed",
        )
        require(
            self.guard is not None and self.guard.monitor(s, self.arm) is True,
            "interlock unavailable",
        )
        if leased:
            lease = s["controlLease"]
            require(
                s["lifecycle"] == "ready_with_lease"
                and lease
                and lease["holderClientId"] == self.client
                and lease["generation"] == self.identity["leaseGeneration"]
                and lease["expiresAtMonotonic"] - s["jointState"]["sampledAtMonotonic"]
                > 1,
                "lease lost or expiring",
            )
        flange, ts = pose(s, self.arm, "flange")
        return flange, ts

    def __enter__(self):
        require(not self.failed and not self.active, "start a new session")
        s = self.io.snapshot()
        require(not audit(s, self.arm)["issues"], "preflight blocked")
        self.binding = (s["backendEpoch"], s["robot"]["configRevision"])
        self._checked(s, False)
        self.offset = rigid(self.guard.calibration(s, self.arm)).copy()
        self._tcp(s)
        self.identity = dict(clientId=self.client, backendEpoch=self.binding[0])
        self.failed = True
        self.before_command(s)
        self.io.post("control-lease/acquire", **self.identity, takeoverExisting=False)
        now = self.io.snapshot()
        lease = now["controlLease"]
        require(
            lease
            and lease["holderClientId"] == self.client
            and now["backendEpoch"] == self.binding[0],
            "ownership unconfirmed",
        )
        self.identity["leaseGeneration"] = lease["generation"]
        self.active = True
        try:
            self._checked(now)
            self._tcp(now)
            self.failed = False
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def _tcp(self, s):
        flange, t = pose(s, self.arm, "flange")
        if not any(
            v["activeArm"] == self.arm and v["controlPoint"] == "tool_tcp"
            for v in s["armCartesianPoses"]
        ):
            require(
                np.allclose(
                    rigid(self.guard.calibration(s, self.arm)),
                    self.offset,
                    atol=1e-7,
                    rtol=0,
                ),
                "external calibration changed",
            )
            return
        tcp, u = pose(s, self.arm, "tool_tcp")
        require(
            t == u and np.allclose(flange @ self.offset, tcp, atol=1e-5, rtol=0),
            "tool binding mismatch",
        )

    def __exit__(self, *exc):
        self.active = False
        self.failed = True
        if self.unknown:
            raise Inhibit(
                "unconfirmed stop or gripper outcome; operator inspection required"
            )
        s = self.io.snapshot()
        lease = s["controlLease"]
        require(
            s["backendEpoch"] == self.binding[0]
            and lease
            and lease["holderClientId"] == self.client
            and lease["generation"] == self.identity["leaseGeneration"]
            and (s["armCartesianServo"] or {}).get("state", "stopped") == "stopped",
            "cannot confirm safe lease release",
        )
        self.io.post("control-lease/release", **self.identity)
        require(self.io.snapshot()["controlLease"] is None, "release unconfirmed")

    def _start(self):
        require(self.active and not self.failed, "inactive session")
        self.failed = True
        s = self.io.snapshot()
        current, t = self._checked(s)
        self._tcp(s)
        require(
            (s["armCartesianServo"] or {}).get("state", "stopped") == "stopped",
            "servo busy",
        )
        return s, current, t

    def _servo(self, s, session):
        a = s["armCartesianServo"]
        require(
            a
            and a["ownerClientId"] == self.client
            and a["sessionId"] == session
            and a["activeArm"] == self.arm
            and a["controlPoint"] == "flange"
            and a["commandFrame"] == "base_link",
            "servo identity mismatch",
        )
        return a

    def advance(self, observe):
        """observe(snapshot,arm) returns a fresh EEF goal and matching pose sample time."""
        s, start, t = self._start()
        deadline = time.monotonic() + 0.25
        goal, stamp = observe(s, self.arm)
        if self.possible_load:
            require(self.guard.grasp_verified(s, self.arm) is True, "grasp unverified")
        require(stamp == t, "unmatched observation")
        target = rigid(goal) @ np.linalg.inv(self.offset)
        step = next_step(start, target)
        if step is None:
            require(time.monotonic() < deadline, "stale goal")
            self.failed = False
            return "at_target"
        end = step.endpoint(start)
        require(
            self.guard.check_sweep(s, self.arm, start.copy(), end.copy()) is True,
            "sweep blocked",
        )
        session = uuid.uuid4().hex
        context = dict(self.identity, sessionId=session, configRevision=self.binding[1])
        twist = [0] * 6
        twist[step.axis] = int(np.sign(step.signed_amount))
        if isinstance(self.io, Gateway):
            self.io.renew(self.identity)
        fresh = self.io.snapshot()
        p, ts = self._checked(fresh)
        self._tcp(fresh)
        require(
            ts >= t
            and np.allclose(p, start, atol=1e-5, rtol=0)
            and time.monotonic() < deadline,
            "start changed",
        )
        require(
            (fresh["armCartesianServo"] or {}).get("state", "stopped") == "stopped",
            "busy",
        )
        self.before_command(fresh)
        # Native GUI fine jog deadline: 1 mm / 20 mm/s or 1/6 s plus 100 ms.
        stop_errors = []
        watchdog = None
        stop_sent = False

        def timed_stop():
            nonlocal stop_sent
            stop_sent = True
            try:
                self.io.post("arm-cartesian-servo/stop", **context)
            except Exception as exc:
                stop_errors.append(exc)

        self.unknown = True
        try:
            self.io.post(
                "arm-cartesian-servo/start",
                **context,
                activeArm=self.arm,
                commandFrame="base_link",
                controlPoint="flange",
                translationSpeedProfile="fine",
                rotationSpeedProfile="fine",
                translationStepMm=1,
                jogTwist=twist,
            )
            if isinstance(self.io, Gateway):
                watchdog = Timer(0.150 if step.axis < 3 else 0.267, timed_stop)
                watchdog.start()
            until = time.monotonic() + 2
            while time.monotonic() < until:
                now = self.io.snapshot()
                measured, u = self._checked(now)
                a = self._servo(now, session)
                if self.possible_load:
                    require(
                        self.guard.grasp_verified(now, self.arm) is True,
                        "grasp feedback lost",
                    )
                if a["state"] == "stopped":
                    require(a["stopReason"] == "jog_completed", "jog interrupted")
                    if u > ts and u >= a["pose"]["sampledAtMonotonic"]:
                        self._tcp(now)
                        require(
                            np.linalg.norm(measured[:3, 3] - end[:3, 3]) < 0.0005
                            and Rotation.from_matrix(
                                measured[:3, :3] @ end[:3, :3].T
                            ).magnitude()
                            < np.deg2rad(0.25),
                            "tracking error",
                        )
                        self.unknown = False
                        self.failed = False
                        return "reobserve"
                else:
                    require(a["state"] == "active", "unexpected servo state")
                time.sleep(0.025)
            raise Inhibit("servo timeout")
        finally:
            if watchdog is not None:
                watchdog.cancel()
                watchdog.join()
            if self.unknown:
                if not stop_sent:
                    self.io.post("arm-cartesian-servo/stop", **context)
                self.unknown = (
                    self._servo(self.io.snapshot(), session)["state"] != "stopped"
                )

            if stop_errors:
                self.failed = True
                raise Inhibit("timed stop unconfirmed") from stop_errors[0]

    def grip(self, width):
        s, _, _ = self._start()
        (d,) = [
            x
            for x in s["endEffectorDescriptors"]
            if x["arm"] == self.arm and x["kind"] == "width"
        ]
        require(d["minWidthM"] <= width <= d["maxOpenWidthM"], "invalid width")

        def feedback(state):
            (v,) = [
                x
                for x in state["endEffectorStatuses"]
                if x["arm"] == self.arm and x["kind"] == "width" and x["available"]
            ]
            require(
                abs(state["jointState"]["sampledAtMonotonic"] - v["sampledAtMonotonic"])
                < 0.25,
                "stale width",
            )
            return v["values"][0], v["sampledAtMonotonic"]

        old, t = feedback(s)
        began = time.monotonic()
        require(
            abs(width - old) <= 0.001
            and self.guard.check_width(s, self.arm, width) is True,
            "width or force protection unavailable",
        )
        if isinstance(self.io, Gateway):
            self.io.renew(self.identity)
        fresh = self.io.snapshot()
        self._checked(fresh)
        self._tcp(fresh)
        w, u = feedback(fresh)
        require(
            time.monotonic() - began < 0.25
            and u >= t
            and abs(w - old) < 0.0001
            and (fresh["armCartesianServo"] or {}).get("state", "stopped") == "stopped",
            "stale grip",
        )
        t = u
        self.before_command(fresh)
        self.possible_load = self.possible_load or width < old
        self.unknown = True
        self.io.post(
            "end-effectors/command",
            **self.identity,
            configRevision=self.binding[1],
            arm=self.arm,
            kind="width",
            widthM=width,
        )
        until = time.monotonic() + 2
        while time.monotonic() < until:
            now = self.io.snapshot()
            self._checked(now)
            actual, u = feedback(now)
            if u > t and abs(actual - width) < 0.0005:
                self.unknown = False
                self.failed = False
                return "width_observed"
            time.sleep(0.05)
        raise Inhibit("width unconfirmed")
