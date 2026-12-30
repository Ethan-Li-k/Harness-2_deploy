"""robodojo/real_to_s13.py (2026-11-10): real plug teleop -> s13 student npz. Stage split, pause cut + stride,
letterbox, frame decoding, sim joint zero."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "robodojo"))
import real_to_s13 as R  # noqa: E402


def _episode(T: int = 400):
    """Right hand grasps at 50, lifts 70-90, the left hand comes in from 150, takes it at 200, the right lets go at
    230 and backs off, the left releases at 330."""
    state = np.zeros((T, 14)); action = np.zeros((T, 14))
    state[:, [6, 13]] = 1.0; action[:, [6, 13]] = 1.0
    action[50:, 13] = 0.0; state[55:, 13] = 0.42          # right closes on the charger
    action[230:, 13] = 1.0; state[235:, 13] = 1.0         # right lets go
    action[200:, 6] = 0.0; state[205:, 6] = 0.42          # left takes it
    action[330:, 6] = 1.0; state[335:, 6] = 1.0           # left releases
    right = np.tile([0.3, -0.3, 0.05], (T, 1)); left = np.tile([0.3, 0.3, 0.05], (T, 1))
    right[70:, 2] += np.clip((np.arange(70, T) - 70) / 20, 0, 1) * 0.05  # lift 5 cm over 70-90
    left[150:, 1] -= np.clip((np.arange(150, T) - 150) * 0.01, 0, 0.5)   # left comes in, 1 cm / frame
    right[240:, 1] -= np.clip((np.arange(240, T) - 240) * 0.01, 0, 0.2)  # right backs off
    for t in range(T):  # joints follow the hands so nothing looks idle while the hands move
        action[t, [0, 7]] = [left[t, 1], right[t, 2]]
    return state, action, {"L": left, "R": right}


def test_segment_finds_the_handover_stages_in_order() -> None:
    state, action, tips = _episode()
    seg = R.segment(state, action, tips)
    assert seg["kind"] == "handover" and seg["giver"] == "R"
    assert seg["t_hold"] == 55
    assert 82 <= seg["t1"] <= 90                     # lifted 3 cm, held 5 frames
    assert 150 <= seg["t2"] <= 155                   # the receiving hand started to move
    assert 240 <= seg["t3"] <= 270                   # left holds, right open, > 10 cm apart, 10 frames
    assert 335 <= seg["t45"] <= 345                  # left released
    codes = R.stage_codes(400, seg)
    assert codes[0] == 0 and codes[seg["t1"]] == 1 and codes[seg["t2"]] == 2 and codes[seg["t3"]] == 3 and codes[-1] == 5
    assert np.all(np.diff(codes.astype(int)) >= 0)


def test_a_release_before_the_other_hand_holds_is_not_a_handover() -> None:
    state, action, tips = _episode()
    action[120:, 13] = 1.0; state[125:, 13] = 1.0    # right lets go long before the left closes
    assert R.segment(state, action, tips)["kind"] == "relocate_or_drop"


def test_pauses_are_cut_to_idle_keep_then_strided() -> None:
    T = 100
    state = np.zeros((T, 14)); state[:, [6, 13]] = 1.0
    action = np.zeros((T, 14)); action[:, 0] = np.arange(T) * 0.01
    action[40:70, 0] = action[40, 0]                 # 30 still frames (no action, gripper or tip motion)
    tips = {"L": np.zeros((T, 3)), "R": np.zeros((T, 3))}
    tips["L"][:, 0] = action[:, 0] * 0.1
    kept = R.keep_frames(state, action, tips, 0, T, idle_keep=4, stride=1)
    # frames 41..69 do not move (frame 40 still differs from 39): 29 idle frames, the first 4 stay
    assert len(kept) == T - 25 and 44 in kept and 45 not in kept and 69 not in kept and 70 in kept
    assert np.array_equal(R.keep_frames(state, action, tips, 0, T, idle_keep=4, stride=2), kept[::2])


def test_letterbox_matches_the_student_input() -> None:
    frame = np.full((480, 640, 3), 200, np.uint8)
    out = R.letterbox224(frame)
    assert out.shape == (224, 224, 3)
    assert out[:28].max() == 0 and out[-28:].max() == 0 and out[28:196].min() == 200


def test_decode_returns_the_requested_frames(tmp_path) -> None:
    av = pytest.importorskip("av")
    path = tmp_path / "v.mp4"
    with av.open(str(path), "w") as c:
        s = c.add_stream("libx264", rate=25); s.width, s.height, s.pix_fmt = 640, 480, "yuv420p"
        for i in range(10):
            img = np.zeros((480, 640, 3), np.uint8); img[:, :, 0] = i * 25
            for p in s.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                c.mux(p)
        for p in s.encode():
            c.mux(p)
    got = R.decode(path, np.array([2, 7]))
    assert got.shape == (2, 224, 224, 3)
    assert abs(int(got[0, 112, 112, 0]) - 50) <= 6 and abs(int(got[1, 112, 112, 0]) - 175) <= 6


def test_states_are_in_the_sim_zero() -> None:
    home_raw = np.zeros((1, 14)); home_raw[0, 0], home_raw[0, 7] = np.pi / 2, -np.pi / 2
    assert np.allclose(R.apply_zero(home_raw, "sim"), 0.0)
    assert R.stage_scores({"scores": [2, 3, 4.5]}) == [2.0, 3.0, 4.5] and R.stage_scores({"scores": [2]}) is None


def test_state_gripper_is_the_previous_command_within_02_of_the_measured_opening() -> None:
    state = np.ones((6, 14)); action = np.ones((6, 14))
    action[2:, 13] = 0.0; state[4:, 13] = 0.42            # closes at 2, measured closed on the charger from 4
    frames = np.array([0, 2, 3, 5])
    s = R.student_states(state, action, frames)
    assert s[0, 13] == 1.0                                  # previous command (frame 0 itself): open
    assert s[1, 13] == 1.0                                  # previous kept frame 0: still open
    assert s[2, 13] == pytest.approx(0.8)                   # command 0 (frame 2), measured 1.0 -> 0.8
    assert s[3, 13] == pytest.approx(0.22)                  # command 0, measured 0.42 -> 0.22
    assert np.array_equal(s[:, :13], state[frames, :13])
