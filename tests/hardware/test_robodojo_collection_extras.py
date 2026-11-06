"""Robodojo collection data (2026-11-05): fps 25, the charger task, gripper calibration,
raw joint currents and measured gripper per hardware frame, operator annotations."""

import collections
import types

import numpy as np
import pytest

from core.app.console.server import collection_annotation_path, collection_annotation_record
from core.config import load_config
from core.recorder.collection import CollectionEpisodeWriter
from core.recorder.episode import hardware_sidecar_path
from core.types import CollectionRawBatch, CollectionRawSample
from core.registry import ROBOT_REGISTRY
from tests.comms.test_wire import _build_collection_reader
from tests.hardware.test_arx_x5_robot import _build_robot
from tests.teleop_client.test_robodojo_station import REAL_CFG
from transport.zmq import (
    EXTRA_STATE_PREFIX,
    WireObservation,
    pack_observation,
    unpack_observation,
)

TASK = "Plug the charger into the power strip."


@pytest.mark.parametrize("path", ["configs/02_collection/arx_x5_vr.py", str(REAL_CFG)])
def test_collection_records_at_25_fps_with_the_charger_task(path) -> None:
    config = load_config(path)
    assert config.collection.storage.fps == 25
    prompts = [entry[0] for entries in config.collection.tasks.values() for entry in entries]
    assert prompts == [TASK]


def test_the_gripper_state_is_the_measured_position_not_the_command(monkeypatch) -> None:
    """2026-11-06 delivery spec (gripper.echo): the 7th state value was the cached
    command; it is now the measured SDK gripper position, normalised."""
    robot, arms = _build_robot(monkeypatch)
    robot.read_state()
    open_pos, close_pos = robot._gripper_open_pos, robot._gripper_close_pos
    halfway = close_pos + 0.25 * (open_pos - close_pos)
    arms[0].positions = np.asarray([0, 0, 0, 0, 0, 0, halfway])
    assert robot.read_state()["left_arm"][6] == pytest.approx(0.25, abs=1e-6)
    arms[0].positions = np.asarray([0, 0, 0, 0, 0, 0, open_pos + 1.0])  # past open: clipped
    assert robot.read_state()["left_arm"][6] == pytest.approx(1.0)


def test_robot_reports_currents_and_the_measured_gripper_of_the_last_read(monkeypatch) -> None:
    robot, arms = _build_robot(monkeypatch)
    robot.read_state()  # connects the fake arms
    arms[0].positions = np.asarray([0, 0, 0, 0, 0, 0, 3.25])  # 7th: measured gripper (SDK)
    arms[0].currents = np.asarray([0.1, -4.2, 0.3, 0.0, 0.0, 0.0])
    robot.read_state()
    extra = robot.extra_state()
    np.testing.assert_allclose(extra["left_arm.gripper_pos_sdk"], [3.25])
    np.testing.assert_allclose(extra["left_arm.joint_current"], arms[0].currents, atol=1e-6)
    assert "right_arm.gripper_pos_sdk" not in extra  # the fake right arm returns 6 values
    assert "gripper_sdk=3.25" in robot.hardware_status()["left_arm"]

    def failing():
        raise OSError("CAN read failed")

    arms[0].get_joint_currents = failing
    robot.read_state()
    assert "left_arm.joint_current" not in robot.extra_state()  # never a stale value


def test_extra_state_roundtrips_and_reaches_the_raw_collection_batch() -> None:
    robot = ROBOT_REGISTRY.build("agilex_piper")
    state = {group.name: np.zeros(group.dof, dtype=np.float32) for group in robot.actuator_groups}
    extra = {"left_arm.joint_current": np.arange(6, dtype=np.float32)}
    obs = WireObservation(t=1.5, images={}, state=state, extra_state=extra)
    back = unpack_observation(pack_observation(obs))
    np.testing.assert_array_equal(back.extra_state["left_arm.joint_current"], np.arange(6))
    assert unpack_observation(pack_observation(WireObservation(t=1, images={}, state=state))).extra_state is None

    reader = _build_collection_reader(robot, [pack_observation(obs)], preserve_collection_backlog=True)
    reader._raw_collection_queue = collections.deque()
    reader._collection_journal_dir = None
    batch = reader.acquire_collection_raw().decode_raw()
    samples = batch.vectors[f"{EXTRA_STATE_PREFIX}left_arm.joint_current"]
    assert samples[0].timestamp == 1.5
    np.testing.assert_array_equal(samples[0].value, np.arange(6))


def test_hardware_rows_cover_the_aligned_episode_one_row_per_frame() -> None:
    batch = CollectionRawBatch()
    for t in (0.5, 1.0, 1.5, 2.5):
        batch.vectors.setdefault(f"{EXTRA_STATE_PREFIX}left_arm.joint_current", []).append(
            CollectionRawSample(t, np.full(6, t, dtype=np.float32))
        )
    batch.vectors[f"{EXTRA_STATE_PREFIX}left_arm.gripper_pos_sdk"] = [
        CollectionRawSample(1.0, np.asarray([4.0], dtype=np.float32))
    ]
    batch.vectors["state_qpos:left_arm"] = [CollectionRawSample(1.0, np.zeros(7))]
    writer = types.SimpleNamespace(
        _raw_batch=batch, _alignment_report=types.SimpleNamespace(grid_start=1.0, grid_end=2.0)
    )
    rows = CollectionEpisodeWriter._hardware_rows(writer)
    assert rows["capture_time"] == [1.0, 1.5]
    assert rows["left_arm.joint_current"] == [[1.0] * 6, [1.5] * 6]
    assert rows["left_arm.gripper_pos_sdk"] == [[4.0], None]
    assert "state_qpos:left_arm" not in rows
    writer._raw_batch = CollectionRawBatch()
    assert CollectionEpisodeWriter._hardware_rows(writer) is None
    assert hardware_sidecar_path("/d", 7).as_posix() == "/d/meta/hardware/episode_000007.parquet"


def test_annotation_record_validates_and_names_its_file() -> None:
    """2026-11-06: no giver; success / failure / invalid (失效); optional labels."""
    good = {"episode": "3", "stage_id": "2", "outcome": "success"}
    record, error = collection_annotation_record(good)
    assert not error
    assert record == {"episode_index": 3, "stage_id": 2, "outcome": "success", "success": True}
    record, _ = collection_annotation_record({**good, "outcome": "invalid", "giver": "x"})
    assert record["success"] is None and record["outcome"] == "invalid" and "giver" not in record
    record, _ = collection_annotation_record({**good, "outcome": "failure", "labels": "交接, 重试，交接"})
    assert record["success"] is False and record["labels"] == ["交接", "重试"]
    record, _ = collection_annotation_record({"episode": "1", "success": False})  # an old client
    assert record["outcome"] == "failure" and record["stage_id"] == 0
    for bad, message in (
        ({**good, "episode": "x"}, "episode"),
        ({**good, "episode": "-1"}, "episode"),
        ({**good, "stage_id": "a"}, "stage_id"),
        ({**good, "stage_id": True}, "stage_id"),
        ({**good, "outcome": "maybe"}, "outcome"),
        ({"episode": "3"}, "outcome"),
        ({**good, "labels": 5}, "labels"),
        ({**good, "labels": ["x" * 65]}, "labels"),
    ):
        assert message in collection_annotation_record(bad)[1]
    assert collection_annotation_path("/d", 3).as_posix() == "/d/meta/annotations/episode_000003.json"


def test_recording_without_a_picked_task_uses_the_only_configured_one() -> None:
    """2026-11-06: an A-button recording without a Console task pick was saved as task
    "unset" in a dataset named "unset"."""
    from core.app.handlers.recording import _ensure_collect_task
    from core.app.state import SessionState
    from core.config import load_config

    config = load_config(REAL_CFG)
    session = SessionState()
    assert _ensure_collect_task(config, session)
    assert session.selected_collect_task == "Plug the charger into the power strip."
    assert session.selected_collect_set == "ArxX5_PlugCharger_PowerStrip_v1"
    assert session.selected_collect_task_index == 0
    config.collection.tasks["Other"] = [("Another task.", 1)]
    session = SessionState()
    assert not _ensure_collect_task(config, session)
    assert "Select a collection task" in session.last_error
