"""Host-only G1 motion tools. No browser permissions or saved trajectory playback."""

import time
from threading import Lock

import numpy as np
from scipy.spatial.transform import Rotation

from .execution import Executor, Inhibit, audit, pose, require
from .motion import both, preview, width_plan
from .vision import rigid

MOTION = frozenset(("move_pose", "move_both_pose", "grip", "move_base"))


def plan(snapshot, offsets, name, args):
    """Use the same units and orientation convention in previews and execution."""
    if name == "grip":
        return width_plan(snapshot, **args)
    if name == "move_pose":
        return preview(snapshot, offsets, **args)
    if name == "move_both_pose":
        return both(snapshot, offsets, **args)
    if name == "move_base":
        return dict(
            dry_run=True,
            executed=False,
            dx=float(args.get("dx", 0.0)),
            dy=float(args.get("dy", 0.0)),
            dyaw_deg=float(args.get("dyaw_deg", 0.0)),
        )
    raise Inhibit("unsupported operation")


def single(request):
    if "arms" in request:
        parts = [v for v in request["arms"].values() if v is not None]
        require(len(parts) == 1, "no synchronized two-arm servo")
        request = parts[0]
    side = request["arm"]
    require(side in ("left", "right"), "invalid arm")
    if "target_xyz" in request:
        require(request["point"] == "tool_tcp", "expected EEF target")
        require(request["gripper"]["target_width_m"] is None, "split motion and grip")
    else:
        require(request["target_width_m"] is not None, "missing width")
    return side + "_arm", request


def inspect_plan(request, snapshot):
    """Read-only. Never mint a capability, even on an apparently healthy snapshot."""
    try:
        arm, item = single(request)
    except Inhibit as e:
        return dict(issues=[str(e)], executable=False)
    try:
        issues = audit(snapshot, arm)["issues"] + list(
            snapshot.get("hardware_veto", [])
        )
    except (KeyError, TypeError, ValueError):
        issues = ["incomplete execution snapshot"]
    return dict(
        arm=arm,
        issues=issues,
        executable=False,
        target_flange_m=item.get("target_flange_m"),
        target_width_m=item.get("target_width_m"),
    )


class ExecutorTools:
    """Run at most one feedback-checked increment per fresh station observation.

    A station authorizes the geometry independently of the model. It consumes
    the observation once, invalidates outstanding captures and owns load handoff.
    No execution method accepts a saved preview, mode switch or lease token.
    """

    def __init__(self, io, supervisor, feed, station):
        self.io, self.guard = io, supervisor
        self.feed, self.station = feed, station

        self.once = Lock()

    def env_steps(self):
        return None

    def execute_tool(self, name, args):
        require(
            name in MOTION and self.once.acquire(False), "fresh observation required"
        )

        until = time.monotonic() + 0.25
        s = self.io.snapshot()
        if name == "move_both_pose":
            sides = [
                k
                for k in ("left", "right")
                if args.get(k + "_xyz") is not None
                or any(v.startswith(k + "_") and v != k + "_xyz" for v in args)
            ]
            require(len(sides) == 1, "no synchronized two-arm servo")
            side = sides[0]
        else:
            side = args["arm"]
        require(side in ("left", "right"), "invalid arm")
        arm = side + "_arm"
        require(not audit(s, arm)["issues"], "platform preflight blocked")
        binding = (s["backendEpoch"], s["robot"]["configRevision"])

        def check(v):
            report = self.feed.status(arm)
            require(
                report["available"] is True and not report["issues"], "hardware veto"
            )
            require(
                binding == (v["backendEpoch"], v["robot"]["configRevision"]),
                "device changed",
            )
            require(time.monotonic() < until, "observation expired")
            require(
                self.station.operator_enabled_and_off_charge(v, arm) is True,
                "station inhibited",
            )

        check(s)
        require(self.guard.monitor(s, arm) is True, "supervisor veto")
        offset = rigid(self.guard.calibration(s, arm)).copy()
        selected, item = single(plan(s, {side: offset}, name, args))
        require(arm == selected, "arm mismatch")
        start, _ = pose(s, arm, "flange")
        require(
            self.station.consume_checked_observation(s, arm, item) is True,
            "unverified target",
        )
        ex = Executor(self.io, self.guard, arm)

        def before(v):
            check(v)
            actual, _ = pose(v, arm, "flange")
            require(np.allclose(start, actual, atol=1e-5, rtol=0), "start changed")
            require(np.allclose(offset, ex.offset, atol=1e-7, rtol=0), "mount changed")
            require(
                self.station.motion_permitted(v, arm, item) is True, "permission lost"
            )

        ex.before_command = before
        if "target_xyz" in item:
            goal = np.eye(4)
            goal[:3, 3] = item["target_xyz"]
            goal[:3, :3] = Rotation.from_quat(item["target_quat_xyzw"]).as_matrix()
            loaded = self.station.load_present(s, arm)
            require(type(loaded) is bool, "unknown load")
            if loaded:
                require(self.guard.grasp_verified(s, arm) is True, "unverified load")
            ex.possible_load = loaded
            with ex:

                def observe(v, a):
                    before(v)
                    return goal, pose(v, a, "flange")[1]

                status = ex.advance(observe)
        else:
            (w,) = [
                v
                for v in s["endEffectorStatuses"]
                if v["arm"] == arm and v["kind"] == "width" and v["available"]
            ]
            old = float(w["values"][0])
            dst = item["target_width_m"]
            require(
                np.isfinite(old) and abs(old - dst) > 1e-6, "unchanged or invalid width"
            )
            width = float(old + np.clip(dst - old, -0.000999, 0.000999))
            require(
                self.station.grip_permitted(s, arm, width) is True, "grip inhibited"
            )

            def before_width(v):
                before(v)
                (current,) = [
                    x
                    for x in v["endEffectorStatuses"]
                    if x["arm"] == arm and x["kind"] == "width" and x["available"]
                ]
                require(
                    abs(current["values"][0] - old) < 0.0001
                    and self.station.grip_permitted(v, arm, width) is True,
                    "grip changed",
                )

            ex.before_command = before_width
            with ex:
                status = ex.grip(width)
        return dict(
            status=status,
            arm=side,
            executed=status != "at_target",
            reached=status == "at_target",
            requires_new_observation=True,
        )


class NativeStep:
    """One host-issued observation and one motion primitive, never a saved plan."""

    def __init__(self, observation, executor):
        from .astra_checks import CheckedSupervisor
        from .native_gui import Gateway

        require(
            isinstance(executor, ExecutorTools)
            and isinstance(executor.io, Gateway)
            and isinstance(executor.guard, CheckedSupervisor),
            "missing native supervisor",
        )
        require(
            executor.station.owns_live_observation(observation) is True,
            "observation is not current",
        )
        self.view = observation
        self.frames = observation.frames
        self.executor = executor
        self.expired = False

    def execute_tool(self, name, args):
        require(not self.expired, "recapture required")
        if name not in MOTION:
            require(
                name in ("observe", "locate", "back_project", "segment"), "unsupported"
            )
            return self.view.execute_tool(name, args)
        self.expired = True
        require(
            self.executor.station.owns_live_observation(self.view) is True,
            "stale camera frame",
        )
        return self.executor.execute_tool(name, args)

    def artifact(self, name, step=-1):
        require(not self.expired, "recapture required")
        return self.view.artifact(name, step)

    def solved(self):
        return False

    def cancel(self):
        self.expired = True
        self.view.cancel()

    def env_steps(self):
        return None
