"""Robodojo collection data (2026-11-05): fps 25, the charger task, gripper calibration,
raw joint currents and measured gripper per hardware frame, operator annotations."""

import collections
import json
import types
from pathlib import Path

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
KEY_TASK = "Pick up the key, hand it over to the other hand, insert it into the keyhole, then turn it."


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("configs/02_collection/arx_x5_vr.py", {"ArxX5_PlugCharger_PowerStrip_v1": [TASK]}),
        # 2026-11-10: insert key added to the Robodojo console.
        (
            str(REAL_CFG),
            {
                "ArxX5_PlugCharger_PowerStrip_v1": [TASK],
                "ArxX5_InsertKey_v1": [KEY_TASK],
                "ArxX5_FillEggsHolder_v1": ["Fill the eggs holder."],
            },
        ),
    ],
)
def test_collection_records_at_25_fps_with_the_configured_tasks(path, expected) -> None:
    config = load_config(path)
    assert config.collection.storage.fps == 25
    tasks = {name: [entry[0] for entry in entries] for name, entries in config.collection.tasks.items()}
    assert tasks == expected


def test_insert_key_prompt_is_the_physrsi_task_instruction() -> None:
    task_file = Path.home() / "Robodojo" / "physrsi_real" / "tasks" / "insert_key.json"  # other repo
    if not task_file.exists():
        pytest.skip("physrsi_real/tasks/insert_key.json not available")
    assert json.loads(task_file.read_text())["native_instruction"] == KEY_TASK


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
    assert record["success"] is False and record["labels"] == ["交接", "重试", "交接"]  # nothing is merged
    assert "scores" not in record and record["labels_text"] == "交接, 重试，交接"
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

    config = load_config("configs/02_collection/arx_x5_vr.py")
    session = SessionState()
    assert _ensure_collect_task(config, session)
    assert session.selected_collect_task == "Plug the charger into the power strip."
    assert session.selected_collect_set == "ArxX5_PlugCharger_PowerStrip_v1"
    assert session.selected_collect_task_index == 0
    # Robodojo (plug + insert key, 2026-11-10): the operator must pick one on the Console.
    session = SessionState()
    assert not _ensure_collect_task(load_config(REAL_CFG), session)
    assert "Select a collection task" in session.last_error


def test_annotation_labels_keep_every_entry_in_order_and_never_drop_the_last() -> None:
    """2026-11-08: a score typed as 2,2,3 used to be saved as ["2", "3"] (repeats merged)."""
    base = {"episode": "0", "stage_id": "0", "outcome": "success"}
    cases = (
        ("2,2,2", ["2", "2", "2"], [2.0, 2.0, 2.0]),
        ("2,2.8,3", ["2", "2.8", "3"], [2.0, 2.8, 3.0]),
        ("2.0,3.0,4.9", ["2.0", "3.0", "4.9"], [2.0, 3.0, 4.9]),
        ("2.0/3.0,5.0", ["2.0", "3.0", "5.0"], [2.0, 3.0, 5.0]),
        ("2，2；3、4", ["2", "2", "3", "4"], [2.0, 2.0, 3.0, 4.0]),
        ("  2 , 2 / 3  ,", ["2", "2", "3"], [2.0, 2.0, 3.0]),          # trailing separator: no empty entry, no loss
        ("2,2,3,5.0,", ["2", "2", "3", "5.0"], [2.0, 2.0, 3.0, 5.0]),
    )
    for text, labels, scores in cases:
        record, error = collection_annotation_record({**base, "labels": text})
        assert not error, (text, error)
        assert record["labels"] == labels and record["scores"] == scores and record["labels_text"] == text.strip(), text
    # a list (an older page) is read the same way, numbers included
    record, _ = collection_annotation_record({**base, "labels": [2, 2.8, "3", "2.0/3.0"]})
    assert record["labels"] == ["2", "2.8", "3", "2.0", "3.0"] and "labels_text" not in record
    # mixed text keeps the entries but is not a score list
    record, _ = collection_annotation_record({**base, "labels": "2,2,重试"})
    assert record["labels"] == ["2", "2", "重试"] and "scores" not in record
    # nothing typed: no labels key at all
    assert "labels" not in collection_annotation_record({**base, "labels": " , / "})[0]
    # the limits still hold, counted on entries
    assert "labels" in collection_annotation_record({**base, "labels": ",".join(["1"] * 17)})[1]
    assert collection_annotation_record({**base, "labels": ",".join(["1"] * 16)})[1] == ""
    assert "labels" in collection_annotation_record({**base, "labels": [True]})[1]


def test_annotation_labels_with_object_motion_codes() -> None:
    """2026-11-10: three scores then two 2-character motion codes (w a s d q e, 0 = placeholder)."""
    base = {"episode": "0", "stage_id": "0", "outcome": "success"}
    record, error = collection_annotation_record({**base, "labels": "2.0,3.0,5.0,wq,as"})
    assert not error
    assert record["labels"] == ["2.0", "3.0", "5.0", "wq", "as"] and record["scores"] == [2.0, 3.0, 5.0]
    assert record["motions"] == ["wq", "as"] and record["labels_text"] == "2.0,3.0,5.0,wq,as"
    assert record["motions_detail"][0] == {"code": "wq", "moved": True, "translate": ["up"], "rotate": "clockwise"}
    assert record["motions_detail"][1]["translate"] == ["left", "down"]  # typed order and record["motions_detail"][1]["rotate"] is None
    # "00" is a placeholder (it must not be read as the number 0): the object did not move
    record, error = collection_annotation_record({**base, "labels": "2.0,3.0,5.0,00,wq"})
    assert not error and record["scores"] == [2.0, 3.0, 5.0] and record["motions"] == ["00", "wq"]
    assert record["motions_detail"][0] == {"code": "00", "moved": False, "translate": [], "rotate": None}
    # a half placeholder, upper case and full-width commas
    record, error = collection_annotation_record({**base, "labels": "2，3，5，W0，0E"})
    assert not error and record["motions"] == ["w0", "0e"] and record["motions_detail"][1]["rotate"] == "counterclockwise"
    assert record["labels"] == ["2", "3", "5", "w0", "0e"]
    # malformed codes are rejected, never saved as free text
    for bad in (
        "2.0,3.0,5.0,w,as", "2.0,3.0,5.0,wqa,as", "2.0,3.0,5.0,ws,as", "2.0,3.0,5.0,ww,as", "2.0,3.0,5.0,qe,as",
        "2.0,3.0,5.0,wq", "2.0,3.0,5.0,wq,as,dd", "2.0,3.0,wq,as", "2.0,3.0,5.0,wq,5.0,as", "00,wq",
    ):
        assert collection_annotation_record({**base, "labels": bad})[1], bad
    # older labels are untouched: all numbers, free text, a lone 0
    assert collection_annotation_record({**base, "labels": "2,3,5,0"})[0]["scores"] == [2.0, 3.0, 5.0, 0.0]
    record, _ = collection_annotation_record({**base, "labels": "交接,重试"})
    assert record["labels"] == ["交接", "重试"] and "motions" not in record
    assert "motions" not in collection_annotation_record({**base, "labels": "2,3,5"})[0]


def test_annotation_endpoint_writes_every_entry_to_the_json_and_echoes_it(tmp_path) -> None:
    """The file the console writes keeps repeats and the last entry; the answer shows what was stored."""
    import json

    from core.app.console.server import ConsoleRequestHandler

    dataset = tmp_path / "ds"
    (dataset / "data" / "chunk-000").mkdir(parents=True)
    (dataset / "data" / "chunk-000" / "episode_000004.parquet").write_bytes(b"x")
    sent: list[tuple[int, dict]] = []
    handler = object.__new__(ConsoleRequestHandler)
    handler._active_collection_dataset = lambda body: dataset
    handler._send_json = lambda code, payload: sent.append((code, payload))
    ConsoleRequestHandler._post_collect_annotation(handler, {
        "episode": "4", "stage_id": "1", "outcome": "success", "labels": "2,2,3", "task": "t", "dataset": "d"})
    code, answer = sent[-1]
    assert code == 200 and answer["labels"] == ["2", "2", "3"] and answer["scores"] == [2.0, 2.0, 3.0]
    saved = json.loads((dataset / "meta" / "annotations" / "episode_000004.json").read_text())
    assert saved["labels"] == ["2", "2", "3"] and saved["scores"] == [2.0, 2.0, 3.0] and saved["labels_text"] == "2,2,3"
    ConsoleRequestHandler._post_collect_annotation(handler, {
        "episode": "4", "stage_id": "1", "outcome": "success", "labels": "2.0/3.0,5.0"})
    saved = json.loads((dataset / "meta" / "annotations" / "episode_000004.json").read_text())  # resubmit overwrites
    assert saved["labels"] == ["2.0", "3.0", "5.0"] and saved["scores"] == [2.0, 3.0, 5.0]
