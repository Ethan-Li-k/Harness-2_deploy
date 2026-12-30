"""robodojo/student_rollout.py (2026-11-10): sim student on the real arms. Offline only: fake node, fake
student, fake kinematics, scripted keys."""

from __future__ import annotations

import argparse
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "robodojo"))
import student_rollout as S  # noqa: E402

LIMITS = np.radians([[-150, 180], [0, 210], [0, 180], [-90, 90], [-90, 90], [-120, 120]])


def _home() -> np.ndarray:
    from robots.zoo.arx_x5 import station
    return np.concatenate([np.r_[station.home_qpos(n), 1.0] for n in S.ARM_NAMES])


def test_zero_conversion_maps_home_to_the_sim_zero() -> None:
    from export_plug import apply_zero
    q = _home()
    assert np.abs(S.to_sim(q)[[0, 7]]).max() < 1e-9
    assert np.allclose(S.to_raw(S.to_sim(q)), q)
    assert np.allclose(S.to_sim(q[None])[0], apply_zero(q[None], "sim")[0])


def test_state_gripper_is_the_command_within_02_of_the_measured_opening() -> None:
    meas = np.zeros(14); meas[6], meas[13] = 0.42, 1.0
    cmd = np.zeros(14); cmd[6], cmd[13] = 0.0, 1.0
    s = S.student_state(meas, cmd)
    assert s[6] == pytest.approx(0.22) and s[13] == 1.0 and np.all(s[:6] == 0)


def test_interpolation_runs_through_the_rows() -> None:
    start = np.zeros(14); rows = np.arange(1, 6)[:, None] * np.ones((5, 14))
    assert np.allclose(S.interpolate(start, rows, 0.1, 0.05), 0.5)
    assert np.allclose(S.interpolate(start, rows, 0.1, 0.25), 2.5)
    assert np.allclose(S.interpolate(start, rows, 0.1, 9.0), 5.0)


def test_tick_filter_margin_speed_lead_and_grippers() -> None:
    f = S.TickFilter(LIMITS, np.radians(5), 0.02)
    meas = _home(); last = meas.copy()
    target = meas.copy(); target[1] = -0.3; target[2] = meas[2] + 1.0; target[6] = 1.7
    cmd, notes = f.apply(target, meas, last)
    assert cmd[1] == pytest.approx(meas[1])            # J2 already in the margin band: may stay, not go deeper
    assert cmd[2] == pytest.approx(meas[2] + 0.02)     # speed cap per command
    assert cmd[6] == 1.0 and any("margin" in n for n in notes) and any("speed" in n for n in notes)
    far = meas.copy(); far[3] += 0.5
    cmd, notes = S.TickFilter(LIMITS, np.radians(5), 1.0).apply(far, meas, far)
    assert cmd[3] == pytest.approx(meas[3] + 0.30) and any("lead" in n for n in notes)
    with pytest.raises(ValueError):
        f.apply(np.full(14, np.nan), meas, last)


def test_block_scaling_limits_the_fingertip_motion() -> None:
    start = np.zeros(14); rows = np.ones((5, 14))
    out, fracs = S.scale_block(start, rows, np.array([0.09, 0.01]), np.array([0.1, 0.66]), 0.045, 0.33)
    assert fracs == pytest.approx([0.5, 0.5])
    assert np.allclose(out[:, :6], 0.5) and np.allclose(out[:, 6], 1.0)


def _tips(z_right: float, y_left: float = 0.3, y_right: float = -0.3) -> np.ndarray:
    return np.array([[0.3, y_left, 0.05], [0.3, y_right, z_right]])


def test_milestones_grasp_lift_carry_handover() -> None:
    ms = S.Milestones()
    open_ = np.ones(14)
    for _ in range(3):
        assert ms.update(open_, open_, _tips(0.05)) is None
    cmd = open_.copy(); cmd[13] = 0.0
    meas = open_.copy(); meas[13] = 0.42
    z = 0.05
    for _ in range(12):
        z += 0.005
        ms.update(cmd, meas, _tips(z))
    assert "S1" in ms.reached and ms.giver == 1
    for k in range(3):   # the left hand comes in 1 cm per step: S2 ends once it moved > 2 cm
        ms.update(cmd, meas, _tips(z, y_left=0.3 - 0.01 * (k + 1)))
    assert "S2" in ms.reached
    cmd2 = cmd.copy(); cmd2[6], cmd2[13] = 0.0, 1.0
    meas2 = meas.copy(); meas2[6], meas2[13] = 0.42, 1.0
    for _ in range(9):
        ms.update(cmd2, meas2, _tips(z, y_left=0.1, y_right=-0.2))
    assert "S3" not in ms.reached
    ms.update(cmd2, meas2, _tips(z, y_left=0.1, y_right=-0.2))
    assert "S3" in ms.reached


def test_milestones_drop_after_the_grasp() -> None:
    ms = S.Milestones()
    cmd = np.ones(14); cmd[13] = 0.0
    meas = np.ones(14); meas[13] = 0.42
    z = 0.05
    while "S1" not in ms.reached:
        z += 0.01
        ms.update(cmd, meas, _tips(z))
    assert ms.update(np.ones(14), np.ones(14), _tips(z)) == "drop"


# ---- the loop, with fakes -------------------------------------------------------------------------

class FakeNode:
    def __init__(self, q):
        self.q = q.copy(); self.sent = []
        self.images = {c: np.zeros((480, 640, 3), np.uint8) for c in S.CAMS}

    def snapshot(self):
        return self.q.copy(), 0.0, "", self.images, {c: 0.0 for c in S.CAMS}

    def wait_fresh(self, after, timeout=0.5):
        return self.q.copy(), "", self.images

    def publish(self, q):
        self.sent.append(np.asarray(q, float)); self.q = np.asarray(q, float).copy()


class FakeStudent:
    """Right arm: reach down/forward, close, lift (sim zero, absolute targets around the given state)."""
    def __init__(self):
        self.calls = 0; self.states = []

    def infer(self, images, state):
        assert images.shape == (3, 224, 224, 3) and state.shape == (14,)
        self.states.append(state.copy()); self.calls += 1
        chunk = np.repeat(state[None], 50, axis=0)
        chunk[:, 13] = 0.0 if self.calls > 2 else 1.0
        chunk[:, 8] = state[8] + 0.01 * np.arange(1, 51)   # right J2: in the fake FK, tip z
        chunk[:, 6] = 1.0
        return chunk


class FakeKin:
    def tips(self, q):
        return _tips(0.05 + q[8] * 0.2)

    def link6_rot(self, q, arm):
        return np.eye(3)

    def violations(self, cmd, meas, previous):
        return []


class FakeRun:
    def __init__(self):
        self.events = []
        self.dir = "fake-run"

    def event(self, kind, **f):
        self.events.append((kind, f))

    def save_block(self, n, raw_images, **arrays):
        pass


class FakeKeys:
    def __init__(self, answers):
        self.pause, self.quit = threading.Event(), threading.Event(); self.answers = list(answers)

    def ask(self, prompt, choices):
        k = self.answers.pop(0)
        assert k in choices
        return k


def _args(**kw):
    a = dict(exec=5, slow=0.25, max_steps=60, stop_after="S1", no_open_first=False, block_tip_m=0.045, block_rot_rad=0.33,
             anchor="measured", anchor_tol_deg=3.0)
    a.update(kw)
    return argparse.Namespace(**a)


def test_rollout_grasps_lifts_and_stops_after_s1(monkeypatch) -> None:
    monkeypatch.setattr(S, "letterbox_all", lambda images: np.zeros((3, 224, 224, 3), np.uint8))
    q0 = _home(); q0[[6, 13]] = 0.0
    node, student, run = FakeNode(q0), FakeStudent(), FakeRun()

    def follow(q):  # the gripper closes onto the charger: measured opening 0.42 once commanded closed
        FakeNode.publish(node, q)
        node.q[13] = 0.42 if q[13] < 0.5 else q[13]
    node.publish = follow
    tick = S.TickFilter(LIMITS, np.radians(5), 0.6 / S.PUBLISH_HZ)
    assert S.rollout(_args(), run, node, student, FakeKin(), tick, FakeKeys("yygo")) == 0
    result = [f for k, f in run.events if k == "result"][0]
    assert result["result"] == "reached S1" and result["giver"] == 1 and result["verdict"] == "g"
    assert student.states[0][6] == 1.0 and student.states[0][13] == 1.0   # grippers opened first
    assert student.states[-1][13] == pytest.approx(0.22)                  # closed command clamped to 0.42 - 0.2
    sent = np.array(node.sent)
    assert np.abs(np.diff(sent[:, :6], axis=0)).max() <= 0.6 / S.PUBLISH_HZ + 1e-9
    assert np.all(sent[:, [6, 13]] >= 0) and np.all(sent[:, [6, 13]] <= 1)
    assert np.all(np.abs(sent[:, 7] - q0[7]) < 1e-9)                      # J1 untouched, raw zero kept
    # 'o': grippers open, then back along the driven path to the start joints, <= 0.3 rad/s
    joints = np.r_[0:6, 7:13]
    assert np.abs(node.q[joints] - q0[joints]).max() < 1e-6 and node.q[13] == 1.0
    back = sent[np.argmax(sent[:, 8]):]
    assert np.abs(np.diff(back[:, joints], axis=0)).max() <= 0.3 / S.PUBLISH_HZ + 1e-9
    assert [f for k, f in run.events if k == "return_end"][0]["status"] == "done"


def test_rollout_pauses_on_a_clearance_violation_and_quits(monkeypatch) -> None:
    monkeypatch.setattr(S, "letterbox_all", lambda images: np.zeros((3, 224, 224, 3), np.uint8))

    class Blocked(FakeKin):
        def violations(self, cmd, meas, previous):
            return [(1, "fingertip below the table")] if cmd[8] > meas[8] + 1e-9 else []
    node, run = FakeNode(_home()), FakeRun()
    tick = S.TickFilter(LIMITS, np.radians(5), 0.6 / S.PUBLISH_HZ)
    assert S.rollout(_args(), run, node, FakeStudent(), Blocked(), tick, FakeKeys("yqss")) == 0
    blocks = [f for k, f in run.events if k == "block"]
    assert blocks[0]["stop"].startswith("clearance")
    assert [f for k, f in run.events if k == "result"][0]["result"] == "operator_quit"
    assert all(s[8] == pytest.approx(_home()[8]) for s in node.sent)     # the violating command never went out


def test_return_is_offered_after_a_quit_and_can_be_declined(monkeypatch) -> None:
    monkeypatch.setattr(S, "letterbox_all", lambda images: np.zeros((3, 224, 224, 3), np.uint8))
    node, run = FakeNode(_home()), FakeRun()
    keys = FakeKeys("ygs")
    keys.quit.set()   # q pressed: the run stops at once, the verdict and the return prompt still come
    tick = S.TickFilter(LIMITS, np.radians(5), 0.6 / S.PUBLISH_HZ)
    assert S.rollout(_args(), run, node, FakeStudent(), FakeKin(), tick, keys) == 0
    assert [f for k, f in run.events if k == "result"][0]["verdict"] == "g" and not keys.answers


def test_eva_detection_reads_the_process_table(monkeypatch) -> None:
    assert S.eva_running() in (True, False)


def test_return_from_rebuilds_the_sent_path_of_the_last_real_run(tmp_path) -> None:
    import time as _t
    q0 = _home()
    sent = [np.stack([q0 + 0.01 * k for k in range(1, 4)]), np.stack([q0 + 0.01 * k for k in range(4, 6)])]
    real = tmp_path / "20261110_200000"; (real / "blocks").mkdir(parents=True)
    for n, s in enumerate(sent):
        np.savez(real / "blocks" / f"{n:04d}.npz", sent=s, meas=q0 if n == 0 else s[0])
    dry = tmp_path / "20261110_210000"; (dry / "blocks").mkdir(parents=True)
    np.savez(dry / "blocks" / "0000.npz", meas=q0)
    (tmp_path / "20261110_220000" / "blocks").mkdir(parents=True)   # the --return-from run's own empty dir
    assert S.latest_real_run(tmp_path) == real
    path, start = S.load_path(real)
    assert len(path) == 5 and np.allclose(path[-1], q0 + 0.05) and np.allclose(start, q0)
    with pytest.raises(RuntimeError):
        S.load_path(dry)


def test_direct_home_follows_the_checked_plan_and_opens_the_grippers(monkeypatch) -> None:
    q0 = _home(); q = q0.copy(); q[1] += 0.5; q[8] += 0.8; q[13] = 0.42
    node, run = FakeNode(q), FakeRun()
    monkeypatch.setattr(S, "plan_direct_home",
                        lambda kin, q, home, step: ("left arm, then right arm",
                                                    np.linspace(q, home, 101)[1:], np.zeros(3), np.zeros(3)))
    back = S.TickFilter(LIMITS, 0.0, 0.3 / S.PUBLISH_HZ)
    assert S.direct_home(node, FakeKin(), back, FakeKeys("o"), q0, run)
    sent = np.array(node.sent)
    assert np.all(sent[:, 13] == 1.0)                                       # opened before anything moves
    assert np.abs(np.diff(sent[:, :6], axis=0)).max() <= 0.3 / S.PUBLISH_HZ + 1e-9
    assert np.allclose(node.q[:6], q0[:6]) and np.allclose(node.q[7:13], q0[7:13])
    assert [f for k, f in run.events if k == "direct_home_end"][0]["status"] == "done"


def test_command_anchor_keeps_the_gravity_sag_out_of_the_student_state(monkeypatch) -> None:
    monkeypatch.setattr(S, "letterbox_all", lambda images: np.zeros((3, 224, 224, 3), np.uint8))
    q0 = _home()

    def run_with(anchor):
        node, student = FakeNode(q0), FakeStudent()

        def sag(q):   # the right J2 settles 0.01 rad short of every command
            FakeNode.publish(node, q)
            node.q[8] = q[8] - 0.01
            node.q[13] = 0.42 if q[13] < 0.5 else q[13]
        node.publish = sag
        tick = S.TickFilter(LIMITS, np.radians(5), 0.6 / S.PUBLISH_HZ)
        S.rollout(_args(anchor=anchor, anchor_tol_deg=3.0, slow=1.0, max_steps=30), FakeRun(), node, student, FakeKin(), tick,
                  FakeKeys("ygs"))
        return student.states
    measured, command = run_with("measured"), run_with("command")
    # FakeStudent asks right J2 +0.05 rad per 5-step block; anchored on the measurement it loses the sag each block
    assert np.diff([s[8] for s in command])[1:] == pytest.approx(0.05, abs=1e-6)
    assert np.all(np.diff([s[8] for s in measured])[1:] < 0.05 - 0.005)


def _row(gl, gr):
    r = np.zeros(14); r[6], r[13] = gl, gr
    return r


FAR = np.array([[0.3, 0.3, 0.1], [0.3, -0.3, 0.1]])
NEAR = np.array([[0.3, 0.02, 0.15], [0.3, -0.02, 0.15]])


def test_grip_lock_makes_flicker_binary_and_steady() -> None:
    lock = S.GripLock(min_closed=15, open_confirm=3)
    meas = _row(1.0, 1.0)
    lock.start(meas)
    out = [lock.step(_row(r, 1.0), meas, FAR)[0][6] for r in (0.9, 0.3, 0.7, 0.9, 0.9, 0.2, 0.95, 0.95, 0.95)]
    assert out == [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]       # closes at once, stays (dwell 15)
    for _ in range(12):
        lock.step(_row(0.0, 1.0), meas, FAR)
    seq = [lock.step(_row(0.9, 1.0), meas, FAR)[0][6] for _ in range(4)]
    assert seq == [0.0, 0.0, 1.0, 1.0]                                  # open after 3 steps of > 0.8
    assert lock.step(_row(0.3, 1.0), meas, FAR)[0][6] == 1.0            # min 5 steps open before re-closing


def test_grip_interlock_keeps_the_giver_closed_until_the_receiver_holds() -> None:
    lock = S.GripLock(min_closed=1, open_confirm=1, settle=1)
    holding_r = _row(1.0, 0.42)
    lock.start(_row(1.0, 0.0))                                            # right locked closed, holds the charger
    row, notes = lock.step(_row(1.0, 1.0), holding_r, NEAR)               # left still open: right may not let go
    assert row[13] == 0.0 and any("interlock" in n for n in notes)
    lock.step(_row(0.0, 0.0), holding_r, NEAR)                            # left closes ...
    row, _ = lock.step(_row(0.0, 1.0), _row(0.06, 0.42), NEAR)            # ... on nothing: still no release
    assert row[13] == 0.0
    row, _ = lock.step(_row(0.0, 1.0), _row(0.15, 0.42), NEAR)            # passing 0.15 is not a grasp either
    assert row[13] == 0.0
    lock.seen = [_row(0.15, 0.42)]                                        # one block ago the left read 0.15
    lock.observe(_row(0.42, 0.42))
    row, _ = lock.step(_row(0.0, 1.0), _row(0.42, 0.42), NEAR)            # in the band once: not yet
    assert row[13] == 0.0
    lock.observe(_row(0.42, 0.42))
    row, _ = lock.step(_row(0.0, 1.0), _row(0.42, 0.42), NEAR)            # twice in a row: right opens
    assert row[13] == 1.0
    row, _ = lock.step(_row(1.0, 1.0), _row(0.42, 1.0), NEAR)             # receiver may not drop it now
    assert row[6] == 0.0
    row, _ = lock.step(_row(1.0, 1.0), _row(0.42, 1.0), FAR)              # away from the handover: free
    assert row[6] == 1.0


def test_rollout_with_the_grip_lock_still_grasps_and_lifts(monkeypatch) -> None:
    monkeypatch.setattr(S, "letterbox_all", lambda images: np.zeros((3, 224, 224, 3), np.uint8))
    node, student, run = FakeNode(_home()), FakeStudent(), FakeRun()

    def follow(q):
        FakeNode.publish(node, q)
        node.q[13] = 0.42 if q[13] < 0.5 else q[13]
    node.publish = follow
    tick = S.TickFilter(LIMITS, np.radians(5), 0.6 / S.PUBLISH_HZ)
    args = _args(no_grip_lock=False, grip_min_closed=15, grip_open_confirm=3, handover_zone_m=0.15,
                 no_release_interlock=False, hold_band=(0.3, 0.6))
    assert S.rollout(args, run, node, student, FakeKin(), tick, FakeKeys("ygs")) == 0
    assert [f for k, f in run.events if k == "result"][0]["result"] == "reached S1"


class FakeRTCStudent(FakeStudent):
    def __init__(self):
        super().__init__(); self.rtc_calls = []

    def infer_rtc(self, images, state, prev, d, s, beta=5.0):
        assert prev.shape == (50, 14) and 1 <= d <= 5 and 0 <= s <= 45 and beta > 0
        self.rtc_calls.append((d, s))
        return self.infer(images, state)


def test_rtc_rollout_keeps_moving_between_chunks_and_stops_after_s1(monkeypatch) -> None:
    monkeypatch.setattr(S, "letterbox_all", lambda images: np.zeros((3, 224, 224, 3), np.uint8))
    node, student, run = FakeNode(_home()), FakeRTCStudent(), FakeRun()
    saved = []
    run.save_block = lambda n, images, **arrays: saved.append(arrays)

    def follow(q):
        FakeNode.publish(node, q)
        node.q[13] = 0.42 if q[13] < 0.5 else q[13]
    node.publish = follow
    tick = S.TickFilter(LIMITS, np.radians(5), 0.6 / S.PUBLISH_HZ)
    args = _args(rtc=True, slow=1.0, max_steps=80, no_grip_lock=False, grip_min_closed=15, grip_open_confirm=3,
                 handover_zone_m=0.15, no_release_interlock=False, hold_band=(0.3, 0.6))
    assert S.rollout(args, run, node, student, FakeKin(), tick, FakeKeys("ygs")) == 0
    assert [f for k, f in run.events if k == "result"][0]["result"] == "reached S1"
    assert len(student.rtc_calls) >= 2 and all(s >= 5 for _, s in student.rtc_calls)
    blocks = [f for k, f in run.events if k == "block"]
    assert len(blocks) == student.calls and blocks[-1]["stop"] == "reached S1"
    sent = np.array(node.sent)
    assert np.abs(np.diff(sent[:, :6], axis=0)).max() <= 0.6 / S.PUBLISH_HZ + 1e-9
    assert all({"sent", "prev", "rtc", "meas"} <= set(b) for b in saved)
