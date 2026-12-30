"""robodojo/move_episodes.py (2026-11-10): insert-key episodes recorded under the plug task
move to their own dataset, renumbered, nothing deleted."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

SCRIPT = Path(__file__).resolve().parents[2] / "robodojo" / "move_episodes.py"
PLUG, KEY = "Plug the charger into the power strip.", "Insert the key."
CAMS = ("observation.images.cam_high", "observation.images.cam_left_wrist")
FLOATS = ("observations.state.qpos", "action.qpos")


def _stats(values) -> dict:
    v = np.asarray(values, dtype=np.float64)
    if v.ndim == 1:
        v = v[:, None]
    return {"min": v.min(0).tolist(), "max": v.max(0).tolist(), "mean": v.mean(0).tolist(),
            "std": v.std(0).tolist(), "count": [len(v)]}


def _dataset(raw: Path, indices: list[int], lengths: list[int]) -> None:
    rows, stats, start = [], [], 0
    for index, n in zip(indices, lengths):
        qpos = np.random.default_rng(index).normal(size=(n, 3))
        table = pa.table({
            "observations.state.qpos": pa.array(qpos.tolist(), pa.list_(pa.float64())),
            "action.qpos": pa.array((qpos + 1).tolist(), pa.list_(pa.float64())),
            "timestamp": np.arange(n) / 25.0,
            "frame_index": np.arange(n, dtype=np.int64),
            "episode_index": np.full(n, index, dtype=np.int64),
            "index": np.arange(start, start + n, dtype=np.int64),
            "task_index": np.zeros(n, dtype=np.int64),
        })
        start += n
        name = f"episode_{index:06d}"
        (raw / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
        pq.write_table(table, raw / "data" / "chunk-000" / f"{name}.parquet")
        for cam in CAMS:
            (raw / "videos" / "chunk-000" / cam).mkdir(parents=True, exist_ok=True)
            (raw / "videos" / "chunk-000" / cam / f"{name}.mp4").write_bytes(f"{cam}{index}".encode())
        (raw / "meta" / "hardware").mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({"capture_time": np.arange(3.0)}), raw / "meta" / "hardware" / f"{name}.parquet")
        if index % 2 == 0:
            (raw / "meta" / "annotations").mkdir(parents=True, exist_ok=True)
            (raw / "meta" / "annotations" / f"{name}.json").write_text(json.dumps(
                {"episode_index": index, "outcome": "success", "task": PLUG, "dataset": raw.parent.name}))
        rows.append({"episode_index": index, "tasks": [PLUG], "length": n, "video_keys": list(CAMS)})
        stats.append({"episode_index": index, "stats": {
            **{c: _stats(np.stack(table.column(c).to_pylist())) for c in FLOATS},
            **{c: _stats(table.column(c).to_numpy()) for c in ("frame_index", "episode_index", "index", "task_index")},
        }})
    meta = raw / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (meta / "episodes_stats.jsonl").write_text("".join(json.dumps(r) + "\n" for r in stats))
    (meta / "tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": PLUG, "required_episodes": 1}) + "\n")
    features = {c: {"dtype": "video"} for c in CAMS}
    features.update({c: {"dtype": "float32", "shape": [3]} for c in FLOATS})
    features["timestamp"] = {"dtype": "float32", "shape": [1]}
    (meta / "info.json").write_text(json.dumps({"total_episodes": len(rows), "features": features}))


def _move(src: Path, dst: Path, episodes: str, archive: Path, *, apply: bool = True) -> str:
    cmd = [sys.executable, str(SCRIPT), str(src), str(dst), "--episodes", episodes, "--task", KEY,
           "--archive-root", str(archive)] + (["--apply"] if apply else [])
    env = {**os.environ, "FORCE_LIVE": "1"}
    return subprocess.run(cmd, check=True, capture_output=True, text=True, env=env).stdout


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_moves_renumbers_and_keeps_the_originals(tmp_path) -> None:
    src = tmp_path / "Plug" / "raw"
    dst = tmp_path / "Key" / "raw"
    _dataset(src, [0, 1, 3, 4, 6], [5, 6, 7, 8, 9])  # gap at 2 and 5, like cancelled episodes
    before = (src / "data" / "chunk-000" / "episode_000004.parquet").read_bytes()

    assert "dry run" in _move(src, dst, "3-", tmp_path / "archive", apply=False)
    assert not dst.exists()

    _move(src, dst, "3-", tmp_path / "archive")
    key_rows = _jsonl(dst / "meta" / "episodes.jsonl")
    assert [r["episode_index"] for r in key_rows] == [0, 1, 2]
    assert [r["migrated_from"]["episode_index"] for r in key_rows] == [3, 4, 6]
    assert all(r["tasks"] == [KEY] for r in key_rows)
    assert _jsonl(dst / "meta" / "tasks.jsonl") == [{"task_index": 0, "task": KEY, "required_episodes": 1}]
    start = 0
    for row in key_rows:
        table = pq.read_table(dst / "data" / "chunk-000" / f"episode_{row['episode_index']:06d}.parquet")
        n = table.num_rows
        assert n == row["length"]
        assert table.column("episode_index").to_pylist() == [row["episode_index"]] * n
        assert table.column("index").to_pylist() == list(range(start, start + n))
        assert table.column("task_index").to_pylist() == [0] * n
        start += n
        for cam in CAMS:
            video = dst / "videos" / "chunk-000" / cam / f"episode_{row['episode_index']:06d}.mp4"
            assert video.read_bytes() == f"{cam}{row['migrated_from']['episode_index']}".encode()
    ann = json.loads((dst / "meta" / "annotations" / "episode_000001.json").read_text())  # was 4
    assert ann["episode_index"] == 1 and ann["task"] == KEY and ann["dataset"] == "Key"
    assert not (dst / "meta" / "annotations" / "episode_000000.json").exists()  # 3 had none
    info = json.loads((dst / "meta" / "info.json").read_text())
    assert (info["total_episodes"], info["total_frames"], info["total_videos"]) == (3, 24, 6)
    stats = json.loads((dst / "meta" / "stats.json").read_text())
    assert set(stats) == set(FLOATS) and stats["action.qpos"]["min"]
    assert _jsonl(dst / "meta" / "episodes_stats.jsonl")[1]["stats"]["index"]["min"] == [7.0]

    plug_rows = _jsonl(src / "meta" / "episodes.jsonl")
    assert [r["episode_index"] for r in plug_rows] == [0, 1]
    assert [r["episode_index"] for r in _jsonl(src / "meta" / "episodes_stats.jsonl")] == [0, 1]
    assert json.loads((src / "meta" / "info.json").read_text())["total_frames"] == 11
    assert not (src / "data" / "chunk-000" / "episode_000004.parquet").exists()
    (archive,) = (tmp_path / "archive").iterdir()
    assert (archive / "moved_originals" / "data" / "chunk-000" / "episode_000004.parquet").read_bytes() == before
    assert json.loads((archive / "mapping.json").read_text())["episodes"] == {"3": 0, "4": 1, "6": 2}
    assert len(_jsonl(archive / "source_meta_before" / "episodes.jsonl")) == 5


def test_a_second_move_appends_after_the_destination(tmp_path) -> None:
    src = tmp_path / "Plug" / "raw"
    dst = tmp_path / "Key" / "raw"
    _dataset(src, [0, 1, 2, 3], [4, 4, 4, 4])
    _move(src, dst, "2", tmp_path / "a1")
    _move(src, dst, "3-", tmp_path / "a2")
    rows = _jsonl(dst / "meta" / "episodes.jsonl")
    assert [(r["episode_index"], r["migrated_from"]["episode_index"]) for r in rows] == [(0, 2), (1, 3)]
    second = pq.read_table(dst / "data" / "chunk-000" / "episode_000001.parquet")
    assert second.column("index").to_pylist() == [4, 5, 6, 7]
    assert len(_jsonl(dst / "meta" / "tasks.jsonl")) == 1
