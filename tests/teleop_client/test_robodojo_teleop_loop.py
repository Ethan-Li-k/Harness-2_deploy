"""Closed-loop Robodojo regression on the real config, retargeter, IK and safety layer.

Reproduces the 2026-11-04 fake-stack reports:
1. After a long press the arm did not follow. At HOME (folded, J2/J3 on their 0 lower
   limit) IK roundoff of the held arm dropped every tick, and once the target left the
   workspace teleop froze until the hand retraced it.
2. After using it for a while, a new long press no longer started it. An over-rotated
   wrist (J5 past +-90 deg) made the target unreachable; every tick of both arms was
   dropped, and a new engagement kept accumulating onto that unreachable target.
"""

import logging

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from core.app.handlers import teleop
from core.app.state import RuntimeState
from core.config import load_config
from robots.zoo.arx_x5 import ArxX5, station
from teleop_client.base import CanonicalEefCommand, TeleopResult
from teleop_client.vr import _parse_client_config
from teleop_client.vr.client import _binding
from teleop_client.vr.retarget import VrControllerState, VrPose
from tests.teleop_client.test_robodojo_station import FAKE_CFG, REAL_CFG, UPSTREAM_WS_FROM_XR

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
        self.rotation = {"left": Rotation.identity(), "right": Rotation.identity()}
        self.engaged = {"left": False, "right": False}

    def poll(self, context):
        """Same per-arm retargeter calls as VrTeleopClient.poll, minus ZMQ."""
        targets, active, latched, rolls = [], [], [], []
        for index, binding in enumerate(self.bindings):
            controller = VrControllerState(
                hand=binding.hand,
                valid=True,
                grip_engaged=self.engaged[binding.hand],
                pose=VrPose(
                    self.position[binding.hand].copy(), self.rotation[binding.hand].as_quat()
                ),
            )
            result = binding.retargeter.update(
                controller,
                np.asarray(context.measured_eef[index * 8 : index * 8 + 8]),
                rebase=bool(context.rebase_arms and context.rebase_arms[index]),
                now=float(context.now),
            )
            targets.append(result.target_eef)
            active.append(result.active)
            latched.append(bool(result.active and result.latched))
            rolls.append(result.tool_roll if result.active else None)
        return TeleopResult.from_command(
            CanonicalEefCommand(
                np.concatenate(targets).astype(np.float32),
                tuple(active),
                latched_arms=tuple(latched),
                tool_roll=tuple(rolls),
            )
        )


def _make_loop(path):
    config = load_config(path)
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


@pytest.fixture(scope="module")
def loop():
    return _make_loop(REAL_CFG)


@pytest.fixture(scope="module", params=[REAL_CFG, FAKE_CFG], ids=["real", "sim"])
def any_loop(request):
    return _make_loop(request.param)


def _restart(runtime, hand, side):
    runtime.transport.q = np.asarray(runtime.robot.initial_qpos, dtype=np.float32).copy()
    runtime.teleop_execution.last_safe_qpos = None
    runtime.teleop_execution.rebase_arms = ()
    for binding in hand.bindings:
        binding.retargeter.reset()
    hand.position = {"left": np.zeros(3), "right": np.zeros(3)}
    hand.rotation = {"left": Rotation.identity(), "right": Rotation.identity()}
    hand.engaged = {"left": side == "left", "right": side == "right"}


def _tip_ws(config, runtime, group):
    index = ("left_arm", "right_arm").index(group)
    eef = teleop.forward_canonical_eef(config, runtime, runtime.transport.q).reshape(-1)
    return station.base_from_workstation(group).T @ eef[index * 8 : index * 8 + 3]


def _run(config, runtime, hand, seconds, script, moving_until=1.0):
    """Step teleop at 30 Hz, calling script(fraction) first.

    Returns (ticks that moved nothing while the hand still moved, i.e. up to
    ``moving_until``; ticks that held an arm as out of reach). Once the hand stops,
    an arm that has caught up rightly stops too.
    """
    state = runtime.teleop_execution
    ticks = int(seconds * RATE)
    idle = held = 0
    for k in range(1, ticks + 1):
        script(k / ticks)
        before = runtime.transport.q.copy()
        published = teleop._step_active_teleop(config, runtime, state, hand, k / RATE)
        stalled = published is None or np.allclose(runtime.transport.q, before)
        if stalled and k / ticks <= moving_until:
            idle += 1
        if state.rebase_arms:
            held += 1
    return idle, held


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
    _restart(runtime, hand, side)
    logging.disable(logging.WARNING)
    try:
        forward, drops_forward = _move(config, runtime, hand, side, [0.10, 0, 0], 2.0)
        _, drops_down = _move(config, runtime, hand, side, [0, 0, -0.30], 3.0)
        up, drops_up = _move(config, runtime, hand, side, [0, 0, 0.06], 1.5)
    finally:
        logging.disable(logging.NOTSET)
    # 10 cm of hand -> 10 cm of link6 forward (1:1).
    assert forward[0] > 0.09 and abs(forward[1]) < 0.01
    # Pushing 30 cm down (far past the tool floor) then lifting 6 cm moves the arm up at once.
    assert up[2] > 0.015
    assert drops_forward == drops_down == drops_up == []


@pytest.mark.parametrize("side", ["left", "right"])
def test_new_long_press_restarts_after_an_over_rotated_wrist(any_loop, side) -> None:
    config, runtime, hand = any_loop
    group = f"{side}_arm"
    _restart(runtime, hand, side)
    # roll_only (x5_vr.py, 2026-11-06) ignores a yaw: there the over-rotation is a roll
    # about the controller's pointing axis (-Z) far past the J6 range (+-120 deg).
    roll_only = config.collection.teleop.client.get("rotation_mode", "full") in ("roll_only", "roll_pitch", "roll_pitch_yaw")
    axis = "z" if roll_only else "y"
    sign = -1 if roll_only else 1
    logging.disable(logging.WARNING)
    try:
        # Yaw the controller 150 deg (XR +y is up), far past what the wrist can follow.
        def twist(fraction):
            hand.rotation[side] = Rotation.from_euler(axis, sign * 150 * fraction, degrees=True)

        twisting_idle, twisting_held = _run(config, runtime, hand, 3.0, twist)
        _run(config, runtime, hand, 1.0, lambda _f: None)
        # Release, relax the wrist back, long-press again.
        hand.engaged[side] = False

        twisted_j6 = float(runtime.transport.q[5 if side == "left" else 12])

        def relax(fraction):
            hand.rotation[side] = Rotation.from_euler(axis, sign * 150 * (1 - fraction), degrees=True)

        _run(config, runtime, hand, 0.5, relax)
        hand.engaged[side] = True
        start_tip = _tip_ws(config, runtime, group)
        start_hand = hand.position[side].copy()

        def forward(fraction):
            step = UPSTREAM_WS_FROM_XR.T @ np.asarray([0.10 * min(fraction * 1.25, 1.0), 0, 0])
            hand.position[side] = start_hand + step

        forward_idle, forward_held = _run(config, runtime, hand, 2.5, forward, moving_until=0.8)
    finally:
        logging.disable(logging.NOTSET)
    moved = _tip_ws(config, runtime, group) - start_tip
    if roll_only:
        # J6 rolled as far as its 5 deg limit band allows, and no further.
        assert np.degrees(abs(twisted_j6)) == pytest.approx(115.0, abs=1.0)
        assert twisting_held == 0
    else:
        # The twist really went out of reach (the arm was held and re-anchored), yet the
        # arm kept following.
        assert twisting_held >= 1
    assert twisting_idle <= 5
    # After the new long press it follows the hand at once: 10 cm of hand -> almost
    # 10 cm forward (the twisted wrist still sits in its 5 deg limit band, so the best
    # reachable pose falls a little short). The engagement tick itself only anchors
    # (target = measured): an arm already at rest there does not move on it
    # (2026-11-06: with the fingertip pivot the twist ends with the arm settled).
    assert forward_idle <= 1 and forward_held == 0
    assert moved[0] > 0.08
