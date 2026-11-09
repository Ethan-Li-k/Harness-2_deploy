from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROBODOJO = Path(__file__).resolve().parents[2] / "robodojo"
sys.path.insert(0, str(ROBODOJO))
import export_plug as ex  # noqa: E402

FPS = ex.FPS


def test_profiles_differ_only_where_the_two_consumers_differ() -> None:
    p1, p2 = ex.PROFILES["p1"], ex.PROFILES["p2"]
    assert (p1.zero, p1.version, p1.eef, p1.hardware, p1.require_green, p1.trim_idle) == ("sim", "v30", False, False, False, False)
    assert (p2.zero, p2.version, p2.eef, p2.hardware, p2.require_green, p2.trim_idle) == ("raw", "v21", True, True, True, True)


def test_zero_raw_is_identity_and_sim_moves_only_the_two_j1() -> None:
    q = np.arange(28, dtype=np.float64).reshape(2, 14) / 10
    np.testing.assert_array_equal(ex.apply_zero(q, "raw"), q)
    sim = ex.apply_zero(q, "sim")
    delta = sim - q
    assert delta[0, 0] == pytest.approx(-np.pi / 2) and delta[0, 7] == pytest.approx(np.pi / 2)
    delta[:, [0, 7]] = 0
    assert np.all(delta == 0)
    with pytest.raises(ValueError):
        ex.apply_zero(q, "official")


def test_eef_is_reordered_to_xyzw_and_keeps_the_pose_under_raw_zero() -> None:
    wxyz = np.zeros((1, 16))
    wxyz[0, :8] = [0.1, 0.2, 0.3, 0.5, 0.1, 0.2, 0.3, 0.9]  # qw qx qy qz
    wxyz[0, 8:] = [-0.1, -0.2, 0.3, 0.7, 0.0, 0.0, 0.7, 0.4]
    out = ex.eef_xyzw(wxyz, "raw")
    np.testing.assert_allclose(out[0, :8], [0.1, 0.2, 0.3, 0.1, 0.2, 0.3, 0.5, 0.9])
    np.testing.assert_allclose(out[0, 8:], [-0.1, -0.2, 0.3, 0.0, 0.0, 0.7, 0.7, 0.4])
    assert len(ex.EEF_NAMES_XYZW) == 16 and ex.EEF_NAMES_XYZW[3:7] == ["left.qx", "left.qy", "left.qz", "left.qw"]
    # the gripper entry can be replaced by the matching qpos column
    swapped = ex.eef_xyzw(wxyz, "raw", np.asarray([[0.25, 0.75]]))
    assert swapped[0, 7] == 0.25 and swapped[0, 15] == 0.75


def test_eef_under_sim_zero_turns_about_each_base_z_like_the_j1_offset() -> None:
    """sim = raw + [-pi/2 left J1, +pi/2 right J1]; J1 turns about the base z, so the pose turns the same angle
    (checked against the arm's FK to 3e-7 when this was written)."""
    wxyz = np.zeros((1, 16))
    wxyz[0, :8] = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    wxyz[0, 8:] = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    out = ex.eef_xyzw(wxyz, "sim")
    np.testing.assert_allclose(out[0, :3], [0.0, -1.0, 0.0], atol=1e-12)    # left: Rz(-90)
    np.testing.assert_allclose(out[0, 8:11], [0.0, 1.0, 0.0], atol=1e-12)   # right: Rz(+90)
    left = Rotation.from_quat(out[0, 3:7])
    np.testing.assert_allclose(left.as_euler("zyx", degrees=True), [-90, 0, 0], atol=1e-9)
    np.testing.assert_allclose(np.linalg.norm(out[0, 3:7]), 1.0)


def _action(head: int, body: int, tail: int) -> np.ndarray:
    moving = np.cumsum(np.full((body, 14), 0.01), axis=0)
    return np.vstack([np.zeros((head, 14)), moving, np.repeat(moving[-1:], tail, axis=0)])


def test_idle_span_uses_the_checker_definition() -> None:
    # check_realdata.py: head = argmax(moving) -> the frame before the first change (one less than the still frames)
    assert ex.idle_span(_action(30, 100, 40)) == (29, 40)
    assert ex.idle_span(np.zeros((50, 14))) == (50, 0)


def test_idle_cut_keeps_one_second_only_when_idle_exceeds_two() -> None:
    assert ex.idle_cut(_action(30, 100, 40)) == (0, 170)               # 1.2 s / 1.6 s idle: untouched
    data = _action(75, 100, 100)                                      # 3 s head, 4 s tail
    start, end = ex.idle_cut(data)
    head, tail = ex.idle_span(data[start:end])
    assert abs(head - FPS) <= 1 and abs(tail - FPS) <= 1              # cut to 1 s, well under the spec's 2 s
    assert start > 0 and end < len(data)


def test_end_home_deviation_is_zero_at_home_and_grows_with_the_pose() -> None:
    state = np.zeros((3, 14))
    state[:, :6], state[:, 7:13] = ex.HOME_Q_RAD[0], ex.HOME_Q_RAD[1]
    assert ex.end_home_deviation(state) == pytest.approx(0.0)
    state[-1, 3] += 0.2
    assert ex.end_home_deviation(state) == pytest.approx(0.2)


def _raw(tmp_path: Path, *rows: tuple[int, str, dict]) -> Path:
    (tmp_path / "meta" / "annotations").mkdir(parents=True)
    for index, annotation, _ in rows:
        if annotation:
            (tmp_path / "meta" / "annotations" / f"episode_{index:06d}.json").write_text(annotation)
    return tmp_path


def test_select_needs_success_and_green_for_p2_but_not_for_p1(tmp_path) -> None:
    raw = _raw(tmp_path,
               (0, json.dumps({"success": True}), {}),                         # old annotation format
               (3, json.dumps({"outcome": "success", "success": True}), {}),
               (5, json.dumps({"outcome": "success"}), {}),
               (6, json.dumps({"outcome": "failure", "success": False}), {}),
               (7, "", {}))
    args = SimpleNamespace(episodes=None, include_red=False)
    green, red = {"quality": "green"}, {"quality": "red", "quality_issues": [{"code": "image_skew_exceeded"}]}
    p1, p2 = ex.PROFILES["p1"], ex.PROFILES["p2"]
    assert ex.select(raw, {"episode_index": 0, **green}, p2, args) is None
    assert ex.select(raw, {"episode_index": 3, **green}, p2, args) is None
    assert "image_skew_exceeded" in ex.select(raw, {"episode_index": 5, **red}, p2, args)
    assert ex.select(raw, {"episode_index": 5, **red}, p1, args) is None       # p1 never looked at quality
    assert ex.select(raw, {"episode_index": 5, **red}, p2, SimpleNamespace(episodes=None, include_red=True)) is None
    assert ex.select(raw, {"episode_index": 6, **green}, p2, args) == "failure"
    assert ex.select(raw, {"episode_index": 7, **green}, p2, args) == "unannotated"
    assert ex.select(raw, {"episode_index": 3, **green}, p2, SimpleNamespace(episodes={5}, include_red=False)) == "not in --episodes"


def test_readme_states_zero_gripper_and_quaternion_conventions() -> None:
    delivered = [{"collected_at": "2026-11-06T20:18:10+08:00"}, {"collected_at": "2026-11-07T15:58:34+08:00"}]
    text = ex.readme(Path("."), "raw", delivered)
    for needle in ("raw(真机控制器零位)", "1 = 张开", "xyzw", "cam_left_wrist", "2026-11-06T20:18:10", "2026-11-07T15:58:34"):
        assert needle in text
    assert "sim(官方 arx_x5_sim 零位)" in ex.readme(Path("."), "sim", delivered)


def _red(*ranges, n=3721, code="image_skew_exceeded"):
    issues = [{"severity": "red", "code": code,
               "detail": f"camera {cam} skew exceeds 0.035000s on {last - first + 1} frames ({first}-{last}); max 0.062000s"}
              for first, last in ranges for cam in ("cam_high", "cam_left_wrist", "cam_right_wrist")]
    return {"episode_index": 1, "quality": "red", "quality_issues": issues, "length": n}


def test_skew_rescue_drops_only_the_bad_edge_frames_and_nothing_in_the_middle() -> None:
    # ep1 of 2026-11-08: one stalled tick at frame 6, all three cameras
    assert ex.skew_rescue(_red((6, 6)), 3721) == (7, 3721)
    assert ex.skew_rescue(_red((0, 4), (6, 6)), 3721) == (7, 3721)
    assert ex.skew_rescue(_red((3700, 3720)), 3721) == (0, 3700)
    assert ex.skew_rescue(_red((6, 6), (3715, 3716)), 3721) == (7, 3715)
    assert ex.skew_rescue(_red((6, 6), (1500, 1500)), 3721) is None            # a bad frame in the middle: not rescuable
    assert ex.skew_rescue(_red((6, 6), code="alignment_gap"), 3721) is None    # another kind of issue
    assert ex.skew_rescue({"quality": "green", "quality_issues": [], "length": 100}, 100) is None
    assert ex.skew_rescue({"quality": "red", "quality_issues": [{"code": "image_skew_exceeded"}], "length": 100}, 100) is None


def test_select_exports_a_rescuable_red_episode_unless_rescue_is_off(tmp_path) -> None:
    raw = _raw(tmp_path, (1, json.dumps({"outcome": "success", "labels": ["2", "2", "3"], "scores": [2.0, 2.0, 3.0]}), {}))
    p2 = ex.PROFILES["p2"]
    on, off = SimpleNamespace(episodes=None, include_red=False), SimpleNamespace(episodes=None, include_red=False, no_skew_rescue=True)
    assert ex.select(raw, _red((6, 6)), p2, on) is None
    assert "image_skew_exceeded" in ex.select(raw, _red((6, 6)), p2, off)
    assert "image_skew_exceeded" in ex.select(raw, _red((6, 6), (1500, 1500)), p2, on)   # middle: still excluded
    assert ex.annotation_extras(raw, 1) == {"labels": ["2", "2", "3"], "scores": [2.0, 2.0, 3.0]}
    assert ex.annotation_extras(raw, 9) == {}


def test_raw_fingerprint_ignores_new_episodes_and_global_meta_but_sees_a_changed_episode(tmp_path) -> None:
    raw = tmp_path
    for sub in ("data/chunk-000", "meta/annotations", "meta/hardware", "videos/chunk-000/cam"):
        (raw / sub).mkdir(parents=True)
    (raw / "data/chunk-000/episode_000000.parquet").write_bytes(b"a")
    (raw / "meta/annotations/episode_000000.json").write_text("{}")
    (raw / "meta/episodes.jsonl").write_text("one\n")
    assert ex.episode_ids(raw) == [0]
    before = ex.raw_fingerprint(raw, {0})
    # collection goes on: a new episode and the global meta change, episode 0 does not
    (raw / "data/chunk-000/episode_000001.parquet").write_bytes(b"b")
    (raw / "videos/chunk-000/cam/episode_000001.mp4").write_bytes(b"v")
    (raw / "meta/episodes.jsonl").write_text("one\ntwo\n")
    assert ex.raw_fingerprint(raw, {0}) == before and before["scope_episodes"] == [0]
    # ... but an edit of an exported episode's own files is noticed (annotation, data)
    (raw / "meta/annotations/episode_000000.json").write_text('{"outcome": "failure"}')
    assert ex.raw_fingerprint(raw, {0}) != before
    assert ex.raw_fingerprint(raw)["files"] > before["files"]            # the whole-raw form still sees everything
