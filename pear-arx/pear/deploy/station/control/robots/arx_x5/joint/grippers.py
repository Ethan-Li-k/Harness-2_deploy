from enum import StrEnum

import numpy as np

from pear.deploy.station.control.joint.operations import GripperEndpointTimeout, GripperOperation
from pear.deploy.station.control.joint.stability import SampleWindow
from pear.deploy.station.control.joint.trajectory import CommandSample
from pear.deploy.station.control.robots.arx_x5.layout import LAYOUT


class GripperOutcome(StrEnum):
    OPEN = "open"
    CLOSED_WITHOUT_CONFIRMED_OBJECT = "closed_without_confirmed_object"
    RESISTANCE_DETECTED = "stopped_before_closed_not_grasp_success"


class ARXX5GripperOperation(GripperOperation):
    """Endpoint commands with measured stall detection; a stall never proves grasp success."""

    def __init__(self, control_config, robot_config, targets, states, gripper_request):
        super().__init__(control_config, robot_config, dict(gripper_request))
        self.profiles = {side: self.new_profile(side, targets[side][-1]) for side in self.opens_by_arm}
        self.windows = {side: SampleWindow(control_config, control_config.settle_window_s) for side in self.profiles}
        self.finished_at, self.outcomes = {}, {}

    def advance(self, now, states, targets):
        position = np.array(LAYOUT.join(targets), dtype=float)
        velocity, acceleration = np.zeros(14), np.zeros(14)
        for side, profile in self.profiles.items():
            if side in self.outcomes:
                continue
            index = LAYOUT.gripper_indices[LAYOUT.arms.index(side)]
            candidate, velocity[index], acceleration[index], finished = profile.advance()
            position[index] = candidate
            profile.accept(candidate)
            if not finished:
                continue
            self.finished_at.setdefault(side, now)
            state = states[side]
            opening = state.position[-1]
            opens = self.opens_by_arm[side]
            if abs(opening - profile.endpoint) <= self.robot_config.gripper_tolerance:
                self.outcomes[side] = GripperOutcome.OPEN if opens else GripperOutcome.CLOSED_WITHOUT_CONFIRMED_OBJECT
            else:
                window = self.windows[side]
                window.add(state.sampled_monotonic_s, state.sample_id, opening)
                complete = SampleWindow.is_complete(
                    window.samples, self.control_config.settle_window_s, self.control_config.rate_hz
                )
                if (
                    not opens
                    and complete
                    and np.ptp([sample.value for sample in window.samples]) <= self.robot_config.gripper_tolerance
                ):
                    self.outcomes[side] = GripperOutcome.RESISTANCE_DETECTED
                    self.blocked_gripper_openings = {**(self.blocked_gripper_openings or {}), side: opening}
                elif now - self.finished_at[side] > self.control_config.settle_timeout_s:
                    raise GripperEndpointTimeout(f"{side}: X5 gripper endpoint not reached")
        return CommandSample(
            position, velocity, acceleration, len(self.outcomes) == len(self.profiles), requested_target=position
        )

    def report(self):
        return {"outcomes": dict(self.outcomes)}
