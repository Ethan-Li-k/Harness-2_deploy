"""Closed-loop 1:1 following and station clearance on the Robodojo configs (no hardware).

2026-11-04 report: "the arm still does not follow well; keep it as close to the hand as
possible, with fewer limits". Fixes: position_scale 1, a light EEF filter, the X5 IK
rest weight, a faster joint cap, and a reach box replaced (for safety) by the
PhysRSI clearance rules: key points above the table, arms >= 0.10 m apart.
"""

import logging

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from core.app.handlers import clearance, teleop
from core.app.handlers.clearance import StationClearance
from robots.safety import bounded_feedback
from robots.zoo.arx_x5 import ArxX5, station
from teleop_client.base import QposCommand, TeleopResult
from tests.teleop_client import test_robodojo_teleop_loop as loop_
from tests.teleop_client.test_robodojo_station import (
    ARM_DISTANCE_CFG,
    FAKE_CFG,
    REAL_CFG,
    SLOW_CFG,
    UPSTREAM_WS_FROM_XR,
)

RATE = 30
GROUPS = ("left_arm", "right_arm")


@pytest.fixture(
    scope="module", params=[REAL_CFG, ARM_DISTANCE_CFG, FAKE_CFG], ids=["real", "arm_distance", "sim"]
)
def any_loop(request):
    return loop_._make_loop(request.param)


def _clearance(config, runtime):
    check = StationClearance.from_config(config.collection.teleop.safety.clearance, GROUPS)
    from core.app.handlers.io import ensure_ik_solver

    return check, ensure_ik_solver(config, runtime)


def _drive(config, runtime, hand, seconds, script, observe=None):
    state = runtime.teleop_execution
    held = 0
    for k in range(1, int(seconds * RATE) + 1):
        script(k / (seconds * RATE))
        teleop._step_active_teleop(config, runtime, state, hand, k / RATE)
        held += bool(state.rebase_arms)
        if observe is not None:
            observe()
    return held


def _ease(fraction):
    s = np.clip(fraction, 0.0, 1.0)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def test_a_fast_reach_from_home_settles_on_the_hand_1_to_1(any_loop) -> None:
    config, runtime, hand = any_loop
    loop_._restart(runtime, hand, "right")
    logging.disable(logging.WARNING)
    try:
        start = loop_._tip_ws(config, runtime, "right_arm")
        reach = np.asarray([0.15, 0.0, 0.0])  # 15 cm forward in 0.5 s, then hold 1 s

        def script(fraction):
            hand.position["right"] = UPSTREAM_WS_FROM_XR.T @ (reach * _ease(fraction * 3))

        held = _drive(config, runtime, hand, 1.5, script)
    finally:
        logging.disable(logging.NOTSET)
    error = np.linalg.norm(loop_._tip_ws(config, runtime, "right_arm") - (start + reach))
    assert held == 0
    assert error < 0.015, error  # was 13 cm (real) / 9 cm (sim) before the fix


def test_pushing_into_the_table_keeps_every_key_point_above_it(any_loop) -> None:
    config, runtime, hand = any_loop
    check, solver = _clearance(config, runtime)
    loop_._restart(runtime, hand, "right")
    lowest = []

    def observe():
        right = check.points(solver, runtime.transport.q.astype(np.float64))[1]
        lowest.append(float(right[:, 2].min()))

    logging.disable(logging.WARNING)
    try:
        # Point the gripper down (pitch 90 deg about the XR x axis), then push the hand
        # 40 cm down and 15 cm forward, far into the table.
        def script(fraction):
            hand.rotation["right"] = Rotation.from_euler("x", -90 * _ease(fraction * 2), degrees=True)
            push = np.asarray([0.15, 0.0, -0.40]) * _ease(fraction * 1.5 - 0.3)
            hand.position["right"] = UPSTREAM_WS_FROM_XR.T @ push

        _drive(config, runtime, hand, 4.0, script, observe)
    finally:
        logging.disable(logging.NOTSET)
    assert min(lowest) >= check.min_z_m - 1e-3, min(lowest)
    assert lowest[-1] < 0.05  # it really went down to the table, not stopped high up


def test_driving_the_arms_into_each_other_keeps_them_apart(any_loop) -> None:
    config, runtime, hand = any_loop
    check, solver = _clearance(config, runtime)
    loop_._restart(runtime, hand, "right")
    hand.engaged = {"left": True, "right": True}
    gaps = []
    margins = []  # per pair: distance - its limit (links 0.08 m; gripper pairs per config)
    grippers = []
    limits = check.pair_limits()

    def observe():
        left, right = check.points(solver, runtime.transport.q.astype(np.float64))
        distance = np.linalg.norm(left[:, None] - right[None], axis=-1)
        gaps.append(float(distance.min()))
        margins.append(float((distance - limits).min()))
        grippers.append(float(distance[-3:, -3:].min()))

    logging.disable(logging.WARNING)
    try:
        # Both hands 15 cm forward, then 45 cm toward each other (past the midline).
        def script(fraction):
            forward = 0.15 * _ease(fraction * 3)
            inward = 0.45 * _ease(fraction * 1.5 - 0.4)
            hand.position["left"] = UPSTREAM_WS_FROM_XR.T @ np.asarray([forward, -inward, 0])
            hand.position["right"] = UPSTREAM_WS_FROM_XR.T @ np.asarray([forward, inward, 0])

        held = _drive(config, runtime, hand, 4.0, script, observe)
    finally:
        logging.disable(logging.NOTSET)
    assert min(margins) >= -1e-3, min(margins)  # no pair ever inside its own limit
    assert held > 0  # the clearance check, not the box, stopped them
    if check.min_gripper_distance_m is not None and check.min_gripper_distance_m < check.min_arm_distance_m:
        # Teleop default (2026-11-06, handovers): the grippers get closer than the links may.
        assert min(grippers) < check.min_arm_distance_m, min(grippers)
    else:
        assert gaps[-1] < check.min_arm_distance_m + 0.03  # they did come close


class _TrailingArm:
    """Real arms trail (and may overshoot) their commands: per tick the joints get a
    velocity kick toward the last command, ``v = damping * v + gain * (cmd - q)``."""

    def __init__(self, robot, gain, damping):
        self.q = np.asarray(robot.initial_qpos, dtype=np.float64).copy()
        self.target = self.q.copy()
        self.v = np.zeros_like(self.q)
        self.gain, self.damping = gain, damping

    def get_latest_qpos(self):
        self.v = self.damping * self.v + self.gain * (self.target - self.q)
        self.q = self.q + self.v
        return self.q.astype(np.float32)

    def publish_action(self, action, target=None):
        self.target = np.asarray(action, dtype=np.float64).copy()


class _BiasedArm:
    """Reaches every command but rests ``bias`` rad off it on J1 (steady-state error)."""

    def __init__(self, robot, bias):
        self.q = np.asarray(robot.initial_qpos, dtype=np.float64).copy()
        self.bias = np.zeros_like(self.q)
        self.bias[[0, 7]] = bias

    def get_latest_qpos(self):
        return self.q.astype(np.float32)

    def publish_action(self, action, target=None):
        self.q = np.asarray(action, dtype=np.float64) + self.bias


@pytest.mark.parametrize("bias", [(0.01, -0.01), (-0.01, 0.01)], ids=["in", "out"])
def test_pulling_the_hands_back_frees_arms_held_in_the_arm_distance_band(bias) -> None:
    """2026-11-06: the arms sat 9.6 cm apart for 74 s, every command refused. A held arm
    was re-anchored at its measured pose every tick, so with the arm resting a little
    deeper than its command the hand pulling back never added up to a passing target."""
    config, runtime, hand = loop_._make_loop(ARM_DISTANCE_CFG)
    runtime.transport = _BiasedArm(runtime.robot, bias)
    check, solver = _clearance(config, runtime)
    loop_._restart(runtime, hand, "right")
    runtime.transport.q = np.asarray(runtime.robot.initial_qpos, dtype=np.float64).copy()
    hand.engaged = {"left": True, "right": True}
    gaps = []

    def observe():
        left, right = check.points(solver, runtime.transport.q)
        gaps.append(float(np.linalg.norm(left[:, None] - right[None], axis=-1).min()))

    def hands(forward, inward):
        hand.position["left"] = UPSTREAM_WS_FROM_XR.T @ np.asarray([forward, -inward, 0])
        hand.position["right"] = UPSTREAM_WS_FROM_XR.T @ np.asarray([forward, inward, 0])

    logging.disable(logging.WARNING)
    try:
        _drive(config, runtime, hand, 4.0, lambda f: hands(0.15 * _ease(f * 3), 0.45 * _ease(f * 1.5 - 0.4)), observe)
        assert gaps[-1] < check.min_arm_distance_m + 0.01  # at the band
        _drive(config, runtime, hand, 1.0, lambda f: hands(0.15, 0.45), observe)  # hold
        stuck = gaps[-1]
        # Pull both hands 15 cm back out, toward their own side.
        _drive(config, runtime, hand, 3.0, lambda f: hands(0.15, 0.45 - 0.15 * _ease(f * 1.5)), observe)
    finally:
        logging.disable(logging.NOTSET)
    assert not any(runtime.teleop_execution.halted) and not runtime.teleop_execution.halted_all
    assert gaps[-1] > stuck + 0.05, (stuck, gaps[-1])


@pytest.mark.parametrize("dynamics", [(0.35, 0.0), (0.45, 0.45)], ids=["trailing", "overshooting"])
def test_a_trailing_or_overshooting_arm_still_keeps_the_station_clearance(dynamics) -> None:
    """Codex round 7: the closed-loop tests used arms that reach every command at once."""
    config, runtime, hand = loop_._make_loop(ARM_DISTANCE_CFG)
    runtime.transport = _TrailingArm(runtime.robot, *dynamics)
    check, solver = _clearance(config, runtime)
    loop_._restart(runtime, hand, "right")
    hand.engaged = {"left": True, "right": True}
    lowest, gaps = [], []

    def observe():
        left, right = check.points(solver, runtime.transport.q)
        lowest.append(float(min(left[:, 2].min(), right[:, 2].min())))
        gaps.append(float(np.linalg.norm(left[:, None] - right[None], axis=-1).min()))

    logging.disable(logging.WARNING)
    try:
        # Grippers down, both hands forward and down into the table, then toward each
        # other past the midline, fast.
        def script(fraction):
            for side, sign in (("left", -1), ("right", 1)):
                hand.rotation[side] = Rotation.from_euler("x", -90 * _ease(fraction * 3), degrees=True)
                push = np.asarray(
                    [0.15 * _ease(fraction * 3), sign * 0.45 * _ease(fraction * 2 - 1), -0.40 * _ease(fraction * 2 - 0.4)]
                )
                hand.position[side] = UPSTREAM_WS_FROM_XR.T @ push

        _drive(config, runtime, hand, 5.0, script, observe)
    finally:
        logging.disable(logging.NOTSET)
    # Commands are checked against where the arm is, not against its momentum: an arm
    # that overshoots its last command (this model: ~20 %, both arms swinging together
    # at ~0.35 m/s each) dips past a line by part of a tick's motion (~4 mm here). The
    # next commands may not be deeper than the last one, so it comes back to the line.
    slack = 1e-3 if dynamics[1] == 0.0 else 5e-3
    assert min(lowest) >= check.min_z_m - slack, min(lowest)
    assert min(gaps) >= check.min_arm_distance_m - slack, min(gaps)
    assert lowest[-1] >= check.min_z_m - 5e-4 and gaps[-1] >= check.min_arm_distance_m - 5e-4
    assert lowest[-1] < 0.06 and gaps[-1] < check.min_arm_distance_m + 0.05  # it really went there


@pytest.mark.parametrize("path", [REAL_CFG, SLOW_CFG], ids=["real", "real_slow"])
@pytest.mark.parametrize("gain", [0.33, 0.8], ids=["lag_70ms", "lag_10ms"])
def test_a_lagging_arm_gets_the_step_or_the_lead_over_lag_speed(path, gain) -> None:
    """The lead cap bounds the push of a blocked joint (0.12 rad since the 2026-11-05 stall
    lock), so a lagging arm moves at most gain * lead per tick; a quick arm still gets the
    full step. Neither cap may throttle the arm below the smaller of the two."""
    config, runtime, hand = loop_._make_loop(path)
    safety = config.collection.teleop.safety
    step = min(safety.max_qpos_step, gain * min(safety.max_command_lead_rad))
    runtime.transport = _TrailingArm(runtime.robot, gain, 0.0)
    loop_._restart(runtime, hand, "right")
    joints = []
    logging.disable(logging.WARNING)
    try:

        def script(fraction):
            forward = np.asarray([0.25, 0.0, 0.10]) * _ease(fraction * 3)
            hand.position["right"] = UPSTREAM_WS_FROM_XR.T @ forward

        _drive(config, runtime, hand, 1.5, script, lambda: joints.append(runtime.transport.q[8]))
    finally:
        logging.disable(logging.NOTSET)
    assert np.abs(np.diff(joints)).max() >= 0.9 * step  # J2 of the right arm


def test_the_clearance_check_fits_in_a_control_tick() -> None:
    """Both arms fast and close, a full lead ahead: all segment pairs took 120 ms."""
    import time

    config = loop_.load_config(ARM_DISTANCE_CFG)
    check = StationClearance.from_config(config.collection.teleop.safety.clearance, GROUPS)
    robot = ArxX5()
    solver = robot.build_kinematics(
        dt=1 / 30, initial_qpos_groups=[[*station.home_qpos(g), 0.0] for g in GROUPS]
    )
    joints = [np.arange(0, 6), np.arange(7, 13)]
    measured = np.asarray(robot.initial_qpos, dtype=np.float64).copy()
    measured[[0, 1, 2, 7, 8, 9]] += [-0.55, 1.0, 0.8, 0.55, 1.0, 0.8]
    lead = 0.40 * np.asarray([1, 1, 1, 0.5, 0.5, 0.5])
    command = measured.copy()
    command[joints[0]] += lead
    command[joints[1]] += lead * [-1, 1, 1, 1, 1, 1]
    check.violations(solver, command, measured, joints, previous=measured)  # compile
    costs = []
    for _ in range(5):
        started = time.perf_counter()
        check.violations(solver, command, measured, joints, previous=measured)
        costs.append(time.perf_counter() - started)
    assert min(costs) < 0.020, costs


class _SaggingArm:
    """Holds the last command minus a constant sag, plus alternating wrist noise."""

    def __init__(self, start, sag, wrist, noise):
        self.target = np.asarray(start, dtype=np.float64).copy()
        self.q = self.target.copy()
        self.sag, self.wrist, self.noise, self.tick = sag, wrist, noise, 0

    def get_latest_qpos(self):
        self.tick += 1
        self.q = self.target + self.sag
        self.q[self.wrist] += self.noise * (-1) ** self.tick
        return self.q.astype(np.float32)

    def publish_action(self, action, target=None):
        self.target = np.asarray(action, dtype=np.float64).copy()


@pytest.fixture
def uncorrected_zero(monkeypatch):
    """Hand-tuned joint values (mm-exact on the uncalibrated chain): build the solver without the joint zero offsets."""
    from robots.zoo.arx_x5 import station as _station
    monkeypatch.setattr(_station, "JOINT_ZERO_CORRECTION", False)


def test_stops_never_ratchet_a_sagging_arm_down_through_a_band(uncorrected_zero) -> None:
    """Codex round 8: with both fingers under the clearance, wrist noise makes the last
    command deeper than measured for one finger or the other, so it failed the
    per-point check every tick and the arm stopped at its lower measured pose, which
    became the next command: 1 mm grew to 9 mm in 80 ticks."""
    config, runtime, hand = loop_._make_loop(ARM_DISTANCE_CFG)
    check, solver = _clearance(config, runtime)
    points = lambda qpos: check.points(solver, qpos)[1]  # noqa: E731
    lowest = lambda qpos: float(points(qpos)[:, 2].min())  # noqa: E731
    q = np.asarray(runtime.robot.initial_qpos, dtype=np.float64).copy()
    # Right arm reached out, gripper level: tip and both finger edges 1 mm under the
    # clearance. +/-0.005 rad of J6 moves the two fingers +/-0.32 mm in opposite ways.
    q[[8, 9, 10, 12]] = [2.21157, 0.9, 0.9, -0.01141]
    np.testing.assert_allclose(points(q)[-3:, 2], -0.001, atol=2e-5)
    sag = np.zeros_like(q)
    sag[8] = 0.0005
    assert lowest(q + sag) < lowest(q) - 2e-4  # ~0.24 mm lower
    runtime.transport = _SaggingArm(q, sag, wrist=12, noise=0.005)
    loop_._restart(runtime, hand, "right")
    runtime.transport.target = q.copy()
    hand.engaged = {"left": False, "right": False}
    state = runtime.teleop_execution
    state.last_safe_qpos = q.astype(np.float32)
    logging.disable(logging.WARNING)
    try:
        for k in range(1, 81):
            teleop._step_active_teleop(config, runtime, state, hand, k / RATE)
            assert lowest(runtime.transport.target) >= lowest(q) - 2e-4, (k, lowest(runtime.transport.target))
    finally:
        logging.disable(logging.NOTSET)


def _far_feedback_arm(q, wrist, jump):
    class _Arm(_SaggingArm):
        def get_latest_qpos(self):
            self.q = self.target.copy()
            self.q[self.wrist] += jump
            return self.q.astype(np.float32)

    return _Arm(q, np.zeros_like(q), wrist, 0.0)


def _right_arm_low():
    """Real X5 FK, right arm reached out with level fingers 1 mm under the clearance."""
    config, runtime, hand = loop_._make_loop(ARM_DISTANCE_CFG)
    check, solver = _clearance(config, runtime)
    lowest = lambda qpos: float(check.points(solver, qpos)[1][:, 2].min())  # noqa: E731
    q = np.asarray(runtime.robot.initial_qpos, dtype=np.float64).copy()
    q[[8, 9, 10, 12]] = [2.21157, 0.9, 0.9, -0.01141]
    return config, runtime, hand, lowest, q


def test_an_arm_running_away_from_its_command_is_not_followed_down() -> None:
    """Codex round 9: feedback a constant 0.40 rad of J6 past the last target walked the
    target from -1 mm to -37 mm in six ticks. It gets one stop, then everything stops."""
    config, runtime, hand, lowest, q = _right_arm_low()
    runtime.transport = _far_feedback_arm(q, 12, 0.40)
    loop_._restart(runtime, hand, "right")
    runtime.transport.target = q.copy()
    hand.engaged = {"left": False, "right": False}
    state = runtime.teleop_execution
    state.last_safe_qpos = q.astype(np.float32)
    published = []
    publish = runtime.transport.publish_action
    runtime.transport.publish_action = lambda a, target=None: (published.append(1), publish(a))
    logging.disable(logging.WARNING)
    try:
        for k in range(1, 9):
            teleop._step_active_teleop(config, runtime, state, hand, k / RATE)
    finally:
        logging.disable(logging.NOTSET)
    assert len(published) == 2 and state.halted_all, (len(published), state.halted_all)


class _AlternatingClient:
    """Idle, then a command raising J2 a hair above the last target, and so on."""

    def __init__(self, runtime, joint):
        self.runtime, self.joint, self.tick = runtime, joint, 0

    def poll(self, _context):
        self.tick += 1
        if self.tick % 2:
            return TeleopResult.idle()
        command = self.runtime.transport.target.copy()
        command[self.joint] -= 1e-5
        return TeleopResult.from_command(QposCommand(command.astype(np.float32)))


def test_accepted_commands_between_stops_cannot_walk_the_target_down() -> None:
    """Codex round 10, on real FK: alternating idle ticks and tiny accepted commands, with
    0.34 rad of J1 error and 0.0005 rad of J2 sag, reached -3.37 mm in 20 ticks."""
    config, runtime, _hand, lowest, q = _right_arm_low()

    class _Arm(_SaggingArm):
        def get_latest_qpos(self):
            self.tick += 1
            self.q = self.target.copy()
            self.q[8] += 0.0005
            self.q[7] += 0.34 * (-1) ** self.tick
            return self.q.astype(np.float32)

    runtime.transport = _Arm(q, np.zeros_like(q), 12, 0.0)
    state = runtime.teleop_execution
    state.active = True
    state.last_safe_qpos = q.astype(np.float32)
    client = _AlternatingClient(runtime, 8)
    logging.disable(logging.WARNING)
    try:
        for k in range(1, 21):
            teleop._step_active_teleop(config, runtime, state, client, k / RATE)
    finally:
        logging.disable(logging.NOTSET)
    assert lowest(runtime.transport.target) >= lowest(q) - 7e-4, lowest(runtime.transport.target)


def test_a_target_the_margin_band_moved_is_checked_as_a_new_command(uncorrected_zero) -> None:
    """Codex round 10, on real FK: moving J3 into its margin band took one finger from
    +16 mm to -1.1 mm while the other improved, so the worst-depth test let it pass."""
    config, runtime, _hand = loop_._make_loop(ARM_DISTANCE_CFG)
    check, solver = _clearance(config, runtime)
    state = runtime.teleop_execution
    previous = np.asarray(runtime.robot.initial_qpos, dtype=np.float64).copy()
    previous[7:13] = [0.4796, 1.8866, 0.01, 0.3978, 1.3617, -1.7720]
    measured = previous.copy()
    measured[9] = 0.2393
    heights = lambda qpos: check.points(solver, qpos)[1][:, 2]  # noqa: E731
    in_band = measured.copy()
    in_band[9] = 0.0872665
    # The scenario: one point drops from > +15 mm to under the clearance, and yet the
    # arm's worst depth does not get worse, so only a per-point check can refuse it.
    assert np.any((heights(measured) > 0.015) & (heights(in_band) < -0.001))
    assert heights(in_band).min() >= heights(measured).min()
    state.last_safe_qpos = previous.astype(np.float32)
    action, _, notes, must_publish = teleop._gate_command(
        config, runtime, state, previous, previous, measured, measured, [False, False]
    )
    assert must_publish and any("right_arm stopped where it is" in note for note in notes)
    assert action[9] == pytest.approx(0.2393)

def test_a_command_jumps_past_the_step_only_toward_the_measured_arm() -> None:
    """Codex round 8 / CLAUDE.md (a joint step <= 0.1 rad). For any state, every joint
    ends within a step of its previous command or between that command and the
    measured joint, and within the lead of the measured joint."""
    config, runtime, _hand = loop_._make_loop(ARM_DISTANCE_CFG)
    state = runtime.teleop_execution
    step, lead = state.max_qpos_step, teleop._lead_vector(runtime, state)
    assert step <= 0.1
    rng = np.random.default_rng(11)
    arm_joints = teleop._arm_joint_indices(runtime)
    all_joints = np.concatenate(arm_joints)
    lower = np.asarray([b[0] for g in GROUPS for b in runtime.robot.joint_position_limits[g].values()])
    upper = np.asarray([b[1] for g in GROUPS for b in runtime.robot.joint_position_limits[g].values()])
    base = np.asarray(runtime.robot.initial_qpos, dtype=np.float64).copy()
    # Reached out and low, so that table and arm-to-arm checks both fire.
    base[[1, 2, 3, 8, 9, 10]] = [2.0, 0.9, 0.9, 2.0, 0.9, 0.9]

    def limited(q):
        out = q.copy()
        out[all_joints] = np.clip(q[all_joints], lower, upper)
        return out

    jumps = stops = 0
    for _ in range(150):
        measured = base.copy()
        measured[all_joints] += rng.uniform(-0.3, 0.3, all_joints.size)
        inward = rng.uniform(0.0, 0.9)
        measured[0] -= inward
        measured[7] += inward
        measured = limited(measured)
        previous = limited(measured + _on_joints(rng, all_joints, measured.size, 0.6))
        solved = limited(previous + _on_joints(rng, all_joints, measured.size, 0.6))
        moving = [bool(rng.integers(0, 2)), bool(rng.integers(0, 2))]
        candidate = teleop._limit_qpos(runtime, state, solved, previous)
        candidate = teleop._freeze_inactive_arm_joints(runtime, candidate, previous, tuple(moving))
        action, _, notes, _ = teleop._gate_command(
            config, runtime, state, candidate, previous, measured, measured, moving
        )
        stops += any("stopped where it is" in note for note in notes)
        for i in all_joints:
            assert abs(action[i] - measured[i]) <= lead[i] + teleop._HOLD_LEAD_SLACK_RAD + 1e-5
            if abs(action[i] - previous[i]) <= step + 1e-5:
                continue
            jumps += 1
            low, high = min(previous[i], measured[i]), max(previous[i], measured[i])
            assert low - 1e-5 <= action[i] <= high + 1e-5, (i, previous[i], action[i], measured[i])
    assert jumps > 50 and stops > 5, (jumps, stops)  # the rule was really exercised


def _on_joints(rng, joints, size, spread):
    out = np.zeros(size)
    out[joints] = rng.uniform(-spread, spread, joints.size)
    return out


def _point_clearance(arms=("left_arm", "right_arm")):
    bases = dict(left_arm=[0, 0.3, 0], right_arm=[0, -0.3, 0])
    return StationClearance.from_config(
        dict(
            links=["a"],
            tool_link="a",
            tool=dict(length_m=0.0, axis=[1, 0, 0], finger_axis=[0, 1, 0], half_span_m=0.0),
            arms={name: dict(base_xyz_m=bases[name], base_yaw_deg=0) for name in arms},
            min_z_m=0.0,
            min_arm_distance_m=0.10,
        ),
        arms,
    )


class _PointSolver:
    """One key point per arm at (x, y, z) = qpos[3i : 3i + 3] (batched like the FK)."""

    def arm_link_matrices(self, arm_index, qpos, names):
        qpos = np.asarray(qpos, dtype=float)
        poses = np.repeat(np.eye(4)[None], len(qpos), axis=0)
        poses[:, :3, 3] = qpos[:, 3 * arm_index : 3 * arm_index + 3]
        return np.repeat(poses[:, None], len(names), axis=1)


_JOINTS = [np.arange(0, 3), np.arange(3, 6)]


def _blamed(check, command, measured, fixed=()):
    found = check.violations(
        _PointSolver(), np.asarray(command, float), np.asarray(measured, float), _JOINTS, fixed
    )
    return [index for index, _ in found], [message for _, message in found]


def test_a_held_arm_is_judged_by_worst_depth_and_a_path_through_a_violation_fails() -> None:
    check = _point_clearance()
    start = np.asarray([0, -0.2, 0.2, 0, 0.2, 0.2])
    # Measured sagged 2 mm under the table, last command 1 mm under: the way back is fine.
    measured = start + [0, 0, -0.202, 0, 0, 0]
    last = start + [0, 0, -0.201, 0, 0, 0]
    found = check.violations(_PointSolver(), last, measured, _JOINTS, holding=[0, 1], previous=last)
    assert found == []
    # Measured above the table, last command 27 mm under it: refused.
    measured = start + [0, 0, -0.198, 0, 0, 0]
    last = start + [0, 0, -0.227, 0, 0, 0]
    found = check.violations(_PointSolver(), last, measured, _JOINTS, holding=[0, 1], previous=last)
    assert [i for i, _ in found] == [0]
    # Codex round 9: the arms 0.09 m apart, their last commands swapped and 0.29 m apart:
    # both ends are fine or better, but the two paths cross.
    left = np.asarray([0.0, -0.255, 0.2])  # station y 0.045
    right = np.asarray([0.0, 0.255, 0.2])  # station y -0.045
    measured = np.concatenate([left, right])
    last = np.concatenate([left + [0, -0.20, 0], right + [0, 0.20, 0]])
    found = check.violations(_PointSolver(), last, measured, _JOINTS, holding=[0, 1], previous=last)
    assert [i for i, _ in found] == [0, 1]


def test_the_bands_are_judged_separately() -> None:
    """Codex round 9: one maximum across both bands let the arm distance shrink until it
    matched an existing table violation. The same for a held arm's path."""
    check = _point_clearance()
    solver = _PointSolver()
    # Both 20 mm under the table, arms 0.099 m apart (1 mm inside that band).
    measured = np.asarray([0.0, -0.2505, -0.02, 0.0, 0.2505, -0.02])
    closer = measured.copy()
    closer[1] -= 0.010  # 0.089 m apart: 11 mm inside, still less than the 20 mm table depth
    found = check.violations(solver, closer, measured, _JOINTS, holding=[0, 1], previous=closer)
    assert [i for i, _ in found] == [0]
    # And the way round: the arms 30 mm inside, the table 28 mm under, only 20 mm now.
    measured = np.asarray([0.0, -0.265, -0.02, 0.0, 0.265, -0.02])
    lower = measured.copy()
    lower[2] -= 0.008
    found = check.violations(solver, lower, measured, _JOINTS, holding=[0, 1], previous=lower)
    assert [i for i, _ in found] == [0]


class _TiltSolver:
    """Arm i at (x, y, z) = qpos[3i : 3i + 3], with x read as a roll angle about +x."""

    def arm_link_matrices(self, arm_index, qpos, names):
        qpos = np.asarray(qpos, dtype=float)
        poses = np.repeat(np.eye(4)[None], len(qpos), axis=0)
        roll = qpos[:, 3 * arm_index]
        poses[:, 1, 1], poses[:, 1, 2] = np.cos(roll), -np.sin(roll)
        poses[:, 2, 1], poses[:, 2, 2] = np.sin(roll), np.cos(roll)
        poses[:, 1:3, 3] = qpos[:, 3 * arm_index + 1 : 3 * arm_index + 3]
        return np.repeat(poses[:, None], len(names), axis=1)


def test_a_stop_moves_an_arm_only_back_to_its_limit_within_feedback_noise() -> None:
    """Codex round 11, on real FK: J3 reads -0.0035, past its 0 limit, and the hold is
    refused. A target past the limit is never published and the old target is refused,
    so the stop ends on the limit. Pin how little that can be."""
    config, runtime, _hand = loop_._make_loop(ARM_DISTANCE_CFG)
    check, solver = _clearance(config, runtime)
    state = runtime.teleop_execution
    assert state.feedback_tolerance_rad <= teleop._HOLD_DEADBAND_RAD
    previous = np.asarray(runtime.robot.initial_qpos, dtype=np.float64).copy()
    previous[7:13] = [1.5707963, 3.0766372, 0.003, -0.5107501, -0.4179578, -0.4616066]
    measured = previous.copy()
    measured[8], measured[9] = 3.0998136, -0.0035
    bounded = bounded_feedback(runtime.robot, measured, state.feedback_tolerance_rad)
    state.last_safe_qpos = previous.astype(np.float32)
    action, _, notes, must_publish = teleop._gate_command(
        config, runtime, state, previous, previous, measured, bounded, [False, False]
    )
    assert must_publish and any("right_arm stopped where it is" in note for note in notes)
    joints = teleop._arm_joint_indices(runtime)[1]
    assert np.max(np.abs(action[joints] - measured[joints])) <= state.feedback_tolerance_rad + 1e-6
    assert action[9] == 0.0
    # Bound for any pose: one joint moved by the whole tolerance moves a key point's height
    # by at most reach x tolerance, about 3 mm at J2 reached out; the clearance is 10 mm
    # above the table. Only a joint at its URDF limit is ever moved, so this is generous.
    rng = np.random.default_rng(2)
    limits = [b for g in GROUPS[1:] for b in runtime.robot.joint_position_limits[g].values()]
    worst = {}
    for _ in range(8):
        poses = np.repeat(np.asarray(runtime.robot.initial_qpos, dtype=np.float64)[None], 32, axis=0)
        poses[:, joints] = rng.uniform([b[0] for b in limits], [b[1] for b in limits], (32, 6))
        heights = check._arm_points(solver, 1, poses)[..., 2]
        for joint in joints:
            moved = poses.copy()
            moved[:, joint] += state.feedback_tolerance_rad
            change = np.abs(check._arm_points(solver, 1, moved)[..., 2] - heights)
            worst[int(joint)] = max(worst.get(int(joint), 0.0), float(change.max()))
    assert max(worst.values()) <= clearance._REACH_M * state.feedback_tolerance_rad, worst
    assert max(worst.values()) > 2e-3, worst  # really sampled poses where the arm is reached out


class _NoisyArm(_SaggingArm):
    """First-order lag, plus 2 mrad of feedback noise and a steady J2 sag on both arms."""

    def __init__(self, start, gain):
        super().__init__(start, np.zeros_like(start), 0, 0.0)
        self.gain, self.rng = gain, np.random.default_rng(5)

    def get_latest_qpos(self):
        self.q = self.q + self.gain * (self.target - self.q)
        out = self.q + self.rng.normal(0, 0.002, self.q.shape)
        out[[1, 8]] += 0.003
        return out.astype(np.float32)


def _hand_path(rng, ticks, low, high):
    """Quintic moves between random points, 0.25 to 0.9 s each."""
    out, here = [], np.zeros(3)
    while len(out) < ticks:
        there = rng.uniform(low, high)
        for s in np.linspace(0, 1, int(RATE * rng.uniform(0.25, 0.9))):
            out.append(here + (there - here) * (10 * s**3 - 15 * s**4 + 6 * s**5))
        here = there
    return np.asarray(out[:ticks])


def test_feedback_noise_at_the_arm_distance_does_not_stop_an_arm() -> None:
    """Found by measuring, not by review: with the hold judged within 0.2 mm, pressing the
    arms together under 2 mrad of noise stopped an arm, and then every arm, in 3.3 s."""
    config, runtime, hand = loop_._make_loop(ARM_DISTANCE_CFG)
    runtime.transport = _NoisyArm(np.asarray(runtime.robot.initial_qpos, dtype=np.float64), 0.40)
    loop_._restart(runtime, hand, "right")
    hand.engaged = {"left": True, "right": True}
    state = runtime.teleop_execution
    rng = np.random.default_rng(3)
    ticks = 150
    low, high = [0.10, 0.10, -0.10], [0.35, 0.60, 0.15]
    right, left = _hand_path(rng, 1800, low, high), _hand_path(rng, 1800, low, high)
    check, solver = _clearance(config, runtime)
    nearest = 9.0
    logging.disable(logging.WARNING)
    try:
        for k in range(ticks):
            hand.position["right"] = UPSTREAM_WS_FROM_XR.T @ right[k]
            hand.position["left"] = UPSTREAM_WS_FROM_XR.T @ (left[k] * [1, -1, 1])
            teleop._step_active_teleop(config, runtime, state, hand, (k + 1) / RATE)
            first, second = check.points(solver, runtime.transport.target)
            gaps = np.linalg.norm(first[:, None] - second[None], axis=-1)
            nearest = min(nearest, float(gaps.min()))
            assert not any(state.halted) and not state.halted_all, (k, state.last_fault)
    finally:
        logging.disable(logging.NOTSET)
    assert nearest < 0.102, nearest  # the arms really were pressed against the limit


def test_a_held_arm_may_trade_one_finger_for_the_other_but_a_new_command_may_not() -> None:
    """Codex round 10: the worst-depth test had no case with distinct key points. Rolling
    from +0.2 to -0.2 rad swaps which finger is 8.9 mm under, with no worse worst depth."""
    check = StationClearance.from_config(
        dict(
            links=["a"],
            tool_link="a",
            tool=dict(length_m=0.0, axis=[1, 0, 0], finger_axis=[0, 1, 0], half_span_m=0.07),
            arms={
                name: dict(base_xyz_m=base, base_yaw_deg=0)
                for name, base in (("left_arm", [0, 0.3, 0]), ("right_arm", [0, -0.3, 0]))
            },
            min_z_m=0.0,
            min_arm_distance_m=0.10,
        ),
        ("left_arm", "right_arm"),
    )
    solver = _TiltSolver()
    measured = np.asarray([0.2, 0.0, 0.005, 0.0, 0.0, 0.2])
    last = np.asarray([-0.2, 0.0, 0.005, 0.0, 0.0, 0.2])
    assert check.violations(solver, last, measured, _JOINTS, holding=[0, 1], previous=last) == []
    found = check.violations(solver, last, measured, _JOINTS, previous=last)
    assert [i for i, _ in found] == [0]

def test_clearance_blames_only_the_arm_that_makes_it_worse() -> None:
    check = _point_clearance()
    start = np.asarray([0, -0.2, 0.2, 0, 0.2, 0.2])  # 0.6 m apart in the station
    # Left dips under the table: only left.
    assert _blamed(check, start + [0, 0, -0.25, 0.1, 0, 0], start)[0] == [0]
    # Already under it and rising: allowed.
    low = start + [0, 0, -0.25, 0, 0, 0]
    assert _blamed(check, low + [0, 0, 0.01, 0, 0, 0], low)[0] == []
    # Codex round 6: the tolerance must not accumulate tick after tick.
    floor = start + [0, 0, -0.2, 0, 0, 0]  # left exactly on z = 0
    assert _blamed(check, floor + [0, 0, -0.00015, 0, 0, 0], floor)[0] == []
    deeper = floor + [0, 0, -0.00015, 0, 0, 0]
    assert _blamed(check, deeper + [0, 0, -0.00015, 0, 0, 0], deeper)[0] == [0]
    # Station y: left 0.3 - 0.22 = 0.08, right -0.3 + 0.25 = -0.05.
    near = np.asarray([0, -0.22, 0.2, 0, 0.25, 0.2])  # 0.13 m apart
    blamed, messages = _blamed(check, near + [0, 0, 0, 0, 0.05, 0], near)
    assert blamed == [1] and "closer than 0.10 m" in messages[0]
    # Each alone stays at 0.11 m, both together reach 0.09 m: both.
    assert _blamed(check, near + [0, -0.02, 0, 0, 0.02, 0], near)[0] == [0, 1]
    # A stopped (fixed) arm is never blamed; the other one is.
    assert _blamed(check, near + [0, -0.02, 0, 0, 0.02, 0], near, fixed=[0])[0] == [1]
    assert _blamed(check, near + [0, -0.02, 0, 0, 0.02, 0], near, fixed=[0, 1])[0] == []
    # Moving apart is always fine.
    assert _blamed(check, near + [0, 0.05, 0, 0, -0.05, 0], near)[0] == []


def test_arm_distance_is_checked_between_samples_too() -> None:
    """Codex round 7: two key points sliding past each other were 0.1001 m apart at
    both path samples and 0.0997 m in between."""
    check = _point_clearance()
    # Left point at station (0, 0.05, 0.2); right sweeps x -0.01 -> +0.01 at y -0.0497
    # in one 0.02 rad path piece (no sample in between).
    measured = np.asarray([0, -0.25, 0.2, -0.01, 0.2503, 0.2])
    command = measured + [0, 0, 0, 0.02, 0, 0]
    assert np.hypot(0.01, 0.0997) > 0.1001  # both ends clear
    assert _blamed(check, command, measured)[0] == [1]  # 0.0997 m in the middle
    # The same sweep 0.2 mm further out stays clear all the way.
    assert _blamed(check, command + [0, 0, 0, 0, -0.0005, 0], measured + [0, 0, 0, 0, -0.0005, 0])[0] == []


def test_clearance_follows_the_joint_space_path_between_commands() -> None:
    """Codex round 6: both ends above the table, the middle of the move below it."""
    check = _point_clearance(("left_arm",))

    class _Arc:  # z dips quadratically in the middle of a q0 sweep
        def arm_link_matrices(self, arm_index, qpos, names):
            poses = np.repeat(np.eye(4)[None], len(qpos), axis=0)
            poses[:, 2, 3] = -0.0005 + 0.8 * np.asarray(qpos)[:, 0] ** 2
            return np.repeat(poses[:, None], len(names), axis=1)

    start, end = np.asarray([-0.05, 0, 0]), np.asarray([0.05, 0, 0])
    assert -0.0005 + 0.8 * 0.05**2 > 0  # both ends 1.5 mm above
    found = check.violations(_Arc(), end, start, [np.arange(3)])
    assert [i for i, _ in found] == [0]


def test_segment_distance_matches_brute_force() -> None:
    from core.app.handlers.clearance import _segment_distance

    rng = np.random.default_rng(7)
    for trial in range(400):
        p0, p1, q0, q1 = rng.normal(size=(4, 3)) * 0.1
        if trial % 4 == 1:
            p1 = p0.copy()  # a point
        if trial % 4 == 2:
            q1 = q0 + (p1 - p0) * rng.uniform(-2, 2) + rng.normal(size=3) * 1e-9  # ~parallel
        s = np.linspace(0, 1, 301)[:, None]
        brute = np.linalg.norm((p0 + s * (p1 - p0))[:, None] - (q0 + s * (q1 - q0))[None], axis=-1)
        got = float(_segment_distance(p0, p1, q0, q1))
        assert brute.min() - 2e-4 <= got <= brute.min() + 1e-12


def test_link_matrices_agree_with_the_eef_fk() -> None:
    robot = ArxX5()
    solver = robot.build_kinematics(
        dt=1 / 30, initial_qpos_groups=[[*station.home_qpos(g), 0.0] for g in GROUPS]
    )
    q = np.asarray(robot.initial_qpos, dtype=np.float64).copy()
    q[[1, 2, 4, 8, 9]] += [0.6, 0.5, 0.3, 0.4, 0.7]
    left, right = solver.link_matrices(q, ["link6"])
    eef = solver.fk_chunk(q.reshape(1, -1))[0]
    np.testing.assert_allclose(left[0][:3, 3], eef[:3], atol=1e-5)
    np.testing.assert_allclose(right[0][:3, 3], eef[8:11], atol=1e-5)
    w, x, y, z = eef[3:7]
    np.testing.assert_allclose(left[0][:3, :3], Rotation.from_quat([x, y, z, w]).as_matrix(), atol=1e-5)


def test_x5_ik_reaches_a_target_far_from_home_exactly() -> None:
    """The PyRoki default rest weight left ~1-2 cm of error per rad away from HOME."""
    robot = ArxX5()
    solver = robot.build_kinematics(
        dt=1 / 30, initial_qpos_groups=[[*station.home_qpos(g), 0.0] for g in GROUPS]
    )
    home = np.asarray(robot.initial_qpos, dtype=np.float64)
    far = home.copy()
    far[[1, 2, 3, 8, 9, 10]] += [1.2, 0.9, -0.4, 1.0, 0.8, 0.3]
    target = solver.fk_chunk(far.reshape(1, -1))[0]
    current = far.copy()
    current[[1, 2, 8, 9]] -= 0.05  # a tick away, as in teleop
    solved = solver.solve_chunk(target.reshape(1, -1), seed_qpos=current)[0]
    reached = solver.fk_chunk(np.asarray(solved, dtype=np.float64).reshape(1, -1))[0]
    for offset in (0, 8):
        assert np.linalg.norm(reached[offset : offset + 3] - target[offset : offset + 3]) < 0.002
