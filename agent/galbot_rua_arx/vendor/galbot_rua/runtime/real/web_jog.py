"""Host-only bridge from a confirmed single jog to the G1 guarded executor."""

import time

import numpy as np

from .astra_checks import CheckedSupervisor
from .execution import Executor, Gateway, audit, pose, require


class WebJog:
    def __init__(self, gateway, supervisor, interlocks):
        require(
            isinstance(gateway, Gateway) and isinstance(supervisor, CheckedSupervisor),
            "hardware supervision required",
        )
        self.gateway, self.supervisor, self.interlocks = gateway, supervisor, interlocks

    def ready(self, snapshot, arm):
        return (
            not audit(snapshot, arm)["issues"]
            and self.interlocks.operator_enabled_and_off_charge(snapshot, arm) is True
            and self.supervisor.monitor(snapshot, arm) is True
        )

    def dispatch(self, snapshot, request, deadline):
        arm = request["arm"]

        def check(current):
            require(
                time.monotonic() < deadline
                and current["backendEpoch"] == snapshot["backendEpoch"]
                and current["robot"]["configRevision"]
                == snapshot["robot"]["configRevision"]
                and self.interlocks.operator_enabled_and_off_charge(current, arm)
                is True,
                "stale or inhibited",
            )

        fresh = self.gateway.snapshot()
        check(fresh)
        require(self.ready(fresh, arm), "preflight failed")
        start, _ = pose(snapshot, arm, "flange")
        target = start.copy()
        if request["kind"] == "xyz":
            target[:3, 3] = np.asarray(request["target"]) / 1000
            require(
                np.linalg.norm(target[:3, 3] - start[:3, 3]) <= 0.0501,
                "excess displacement",
            )
        with Executor(self.gateway, self.supervisor, arm) as ex:
            if request["kind"] == "width":
                current = self.gateway.snapshot()
                check(current)
                (w,) = [
                    v
                    for v in current["endEffectorStatuses"]
                    if v["arm"] == arm and v["kind"] == "width" and v["available"]
                ]
                require(
                    abs(w["values"][0] * 1000 - request["current"][0]) <= 0.25
                    and self.interlocks.allow_grip(current, arm) is True,
                    "width or grip interlock",
                )
                ex.grip(request["target"][0] / 1000)
                return {"status": "width_feedback_checked"}
            require(request["kind"] == "xyz", "unsupported intent")

            def observe(current, side):
                check(current)
                actual, stamp = pose(current, side, "flange")
                require(
                    np.allclose(actual, start, atol=0.00025, rtol=0), "pose changed"
                )
                return target @ ex.offset, stamp

            # A single confirmed bounded increment. Never loop or resume automatically.
            return {"status": ex.advance(observe)}
