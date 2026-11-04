"""Closed-loop Robodojo regression on the real config, retargeter, IK and safety layer.

Reproduces the 2026-11-04 fake-stack report: after a long press the arm did not follow.
At HOME (folded, J2/J3 on their 0 lower limit) IK roundoff of the held arm dropped every
tick, and once the target left the workspace teleop froze until the hand retraced it.
"""

import logging

import numpy as np
import pytest

from core.app.handlers import teleop
from core.app.state import RuntimeState
from core.config import load_config
from robots.zoo.arx_x5 import ArxX5, station
from teleop_client.base import CanonicalEefCommand, TeleopResult
from teleop_client.vr import _parse_client_config
from teleop_client.vr.client import _binding
from teleop_client.vr.retarget import VrControllerState, VrPose
from tests.teleop_client.test_robodojo_station import REAL_CFG, UPSTREAM_WS_FROM_XR

RATE = 30


class _Transport:
    def __init__(self, robot):
        self.q = np.asarray(robot.initial_qpos, dtype=np.float32).copy()

    def get_latest_qpos(self):
        return self.q.copy()

    def publish_action(self, action, target=None):
        self.q = np.asarray(action, dtype=np.float32).copy()  # direct dynamics


class _Hand:
    def __init__(self, bindings):
        self.bindings = bindings
        self.position = {"left": np.zeros(3), "right": np.zeros(3)}
        self.engaged = {"left": False, "right": False}

    def poll(self, context):
        targets, active = [], []
        for index, binding in enumerate(self.bindings):
            controller = VrControllerState(
                hand=binding.hand,
                valid=True,
                grip_engaged=self.engaged[binding.hand],
                pose=VrPose(self.position[binding.hand].copy(), np.array([0.0, 0.0, 0.0, 1.0])),
            )
            result = binding.retargeter.update(
                controller, np.asarray(context.measured_eef[index * 8 : index * 8 + 8])
            )
            targets.append(result.target_eef)
            active.append(result.active)
        return TeleopResult.from_command(
            CanonicalEefCommand(np.concatenate(targets).astype(np.float32), tuple(active))
        )


@pytest.fixture(scope="module")
def loop():
    config = load_config(REAL_CFG)
    robot = ArxX5()
    runtime = RuntimeState(robot=robot, transport=_Transport(robot))
    teleop.setup_teleop(config, runtime)
    parsed = _parse_client_config(
        config.collection.teleop.client, arm_group_names=[g.name for g in robot.arm_groups]
    )
    hand = _Hand([_binding(arm) for arm in parsed.arms])
    runtime.teleop_client = hand
    runtime.teleop_execution.active = True
    return config, runtime, hand


def _tip_ws(config, runtime, group):
    index = ("left_arm", "right_arm").index(group)
    eef = teleop.forward_canonical_eef(config, runtime, runtime.transport.q).reshape(-1)
    return station.base_from_workstation(group).T @ eef[index * 8 : index * 8 + 3]


def _move(config, runtime, hand, side, delta_ws, seconds, settle=1.5):
    """Move one hand (workstation frame) and return (tip displacement, dropped ticks)."""
    group = f"{side}_arm"
    start_hand = hand.position[side].copy()
    start_tip = _tip_ws(config, runtime, group)
    state = runtime.teleop_execution
    drops = []
    ticks = int(seconds * RATE)
    for k in range(1, ticks + int(settle * RATE) + 1):
        fraction = min(k / ticks, 1.0)
        hand.position[side] = start_hand + UPSTREAM_WS_FROM_XR.T @ np.asarray(delta_ws) * fraction
        if teleop._step_active_teleop(config, runtime, state, hand, k / RATE) is None:
            drops.append(state.last_fault)
    return _tip_ws(config, runtime, group) - start_tip, drops


@pytest.mark.parametrize("side", ["left", "right"])
def test_arm_follows_from_home_and_recovers_after_leaving_the_box(loop, side) -> None:
    config, runtime, hand = loop
    runtime.transport.q = np.asarray(runtime.robot.initial_qpos, dtype=np.float32).copy()
    runtime.teleop_execution.last_safe_qpos = None
    for binding in hand.bindings:
        binding.retargeter.reset()
    hand.engaged = {"left": side == "left", "right": side == "right"}
    logging.disable(logging.WARNING)
    try:
        forward, drops_forward = _move(config, runtime, hand, side, [0.10, 0, 0], 2.0)
        _, drops_down = _move(config, runtime, hand, side, [0, 0, -0.30], 3.0)
        up, drops_up = _move(config, runtime, hand, side, [0, 0, 0.06], 1.5)
    finally:
        logging.disable(logging.NOTSET)
    # 10 cm of hand at position_scale 0.5 -> about 5 cm of fingertip, forward.
    assert forward[0] > 0.035 and abs(forward[1]) < 0.01
    # Pushing 30 cm down (far past the box floor) then lifting 6 cm moves the arm up at once.
    assert up[2] > 0.015
    assert drops_forward == drops_down == drops_up == []
