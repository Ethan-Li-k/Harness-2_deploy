"""End to end through the real recorder (EpisodeLogger, alignment, parquet, mp4): a VR
teleop recording keeps everything up to the moment the operator stops it.

2026-11-06: one raw observation was taken per published action; with ticks that publish
nothing (grip released, hand still) and the in-flight backlog at the start, the raw
stream lagged 16-22 s and every episode lost that much of its end at stop. ``simulate``
replays that timing: 30 Hz observations, a stale backlog at the start, idle stretches
without a published action, the 30 Hz control loop with jitter, stop. Each camera frame
carries its own capture time in its pixels, so the saved video shows what it covers.
"""

from __future__ import annotations

import collections
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq

from core.app.handlers.recording import (
    drain_client_collection_snapshots,
    flush_client_collection_snapshots,
    ingest_client_teleop_action,
)
from core.app.handlers.teleop import PublishedTeleopAction
from core.config import ConfigDict
from core.recorder.episode import EpisodeLogger
from core.types import CollectionRawBatch, CollectionRawSample, RawCollectionSnapshot
from robots.base import ActuatorGroup, CameraSpec, ObservationSchema, Robot

CAMS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
OBS_HZ, LOOP_HZ, FPS = 30.0, 30.0, 25


class _Fk:
    def fk_chunk(self, qpos):
        qpos = np.asarray(qpos, dtype=np.float32)
        return np.stack([[row[0], row[1], row[2], 1, 0, 0, 0, row[3]] for row in qpos]).astype(np.float32)


class _Robot(Robot):
    def __init__(self) -> None:
        super().__init__(
            name="fake",
            actuator_groups=(ActuatorGroup("arm", 4, ("x", "y", "z", "gripper"), gripper_index=3),),
            initial_qpos=np.zeros(4, dtype=np.float32),
            observation_schema=ObservationSchema(
                cameras=tuple(CameraSpec(name, name) for name in CAMS), state_composition=("arm",)
            ),
        )

    def build_kinematics(self, **kwargs):
        return _Fk()


def _logger(root: Path, size: tuple[int, int]) -> EpisodeLogger:
    collection = ConfigDict(
        enabled=True,
        teleop=ConfigDict(control_source="client"),
        storage=ConfigDict(fps=FPS, image_skew_tolerance_sec=0.035),
        schema=ConfigDict(
            robot_type="fake",
            min_episode_frames=1,
            arms={"arm": "arm"},
            cameras={name: f"observation.images.{name}" for name in CAMS},
            columns={"qpos": "observations.state.qpos", "eef": "observations.state.eef",
                     "action_qpos": "action.qpos", "action_eef": "action.eef"},
        ),
    )
    return EpisodeLogger(
        root, _Robot(), fps=FPS,
        dataset_keys=ConfigDict(state_key="observations.state.qpos", eef_key="observations.state.eef",
                                action_key="action", video_keys={}),
        collection=collection, async_save=False,
    )


def _image(t: float, size: tuple[int, int], draw) -> np.ndarray:
    """A frame whose top-left gray block is 10 x (seconds since the start), clipped to
    0..255, so the time survives the lossy mp4; ``draw`` may add a readable label."""
    h, w = size
    image = np.zeros((h, w, 3), dtype=np.uint8)
    image[: h // 2, : w // 2] = int(np.clip(round((t - 1000.0) * 10), 0, 255))
    if draw is not None:
        image = draw(image, t)
    return image


def simulate(root: Path, *, record_s: float = 40.0, backlog_s: float = 15.0,
             idle: tuple[tuple[float, float], ...] = ((5.0, 8.0), (20.0, 24.0), (36.0, 40.0)),
             size: tuple[int, int] = (24, 32), draw=None, old_rule: bool = False):
    """Record ``record_s`` seconds of VR teleop; return (recorded span, saved table)."""
    fifo: collections.deque = collections.deque()
    start = 1000.0

    def observation(t: float) -> RawCollectionSnapshot:
        def decode() -> CollectionRawBatch:
            return CollectionRawBatch(
                images={cam: [CollectionRawSample(t, _image(t, size, draw))] for cam in CAMS},
                vectors={"state_qpos": [CollectionRawSample(t, np.asarray([t, 0, 0, 1], np.float32))]},
            )  # like the ZMQ reader's decode_raw: no batch start/end time
        return RawCollectionSnapshot(timestamp=t, decode_raw=decode)

    clock = [start]

    class _Transport:
        def acquire_collection_raw(self):
            return fifo.popleft() if fifo and fifo[0].timestamp <= clock[0] else None

    logger = _logger(root, size)
    runtime = SimpleNamespace(episode_logger=logger, transport=_Transport())
    # In flight when the recording starts: older frames the backlog clear did not see.
    for k in range(int(backlog_s * OBS_HZ)):
        fifo.append(observation(start - backlog_s + k / OBS_HZ))
    for k in range(int((record_s + 2) * OBS_HZ)):
        fifo.append(observation(start + k / OBS_HZ))
    logger.start_episode(task="task", collection_min_capture_time=start)
    rng = np.random.default_rng(0)
    tick = 0
    while clock[0] < start + record_s:
        clock[0] = start + tick / LOOP_HZ + float(rng.uniform(0, 0.006))
        t = clock[0] - start
        publish = not any(a <= t < b for a, b in idle)
        if publish:
            published = PublishedTeleopAction(np.asarray([t, 0, 0, 1], np.float32), timestamp=clock[0])
            if old_rule:  # the 2026-11-06 behaviour, for comparison
                logger.ingest_collection_action(published.timestamp, published.qpos)
                snapshot = runtime.transport.acquire_collection_raw()
                if snapshot is not None:
                    logger.ingest_collection_client_snapshot(snapshot)
            else:
                ingest_client_teleop_action(None, runtime, published)
        elif not old_rule:
            drain_client_collection_snapshots(runtime)
        tick += 1
    stop = clock[0]

    def wait(dt: float) -> None:
        clock[0] += dt

    if not old_rule:
        flush_client_collection_snapshots(runtime, stop_time=stop, timeout_s=1.0,
                                          clock=lambda: clock[0], sleep=wait)
    assert logger.end_episode()
    logger.finalize()
    table = pq.read_table(root / "task" / "raw" / "data" / "chunk-000" / "episode_000000.parquet")
    return stop - start, table


def _saved_span(table) -> tuple[float, float]:
    state_t = np.asarray(table.column("observations.state.qpos").to_pylist(), dtype=np.float64)[:, 0]
    return float(state_t[0] - 1000.0), float(state_t[-1] - 1000.0)


def test_the_saved_episode_covers_the_recording_up_to_the_stop(tmp_path) -> None:
    recorded, table = simulate(tmp_path / "new")
    first, last = _saved_span(table)
    assert first < 0.1 and last > recorded - 0.1, (first, last, recorded)
    assert table.num_rows >= int(recorded * FPS) - 2
    # The same timing with the old rule (one snapshot per published action) loses the end.
    recorded_old, old = simulate(tmp_path / "old", old_rule=True)
    assert _saved_span(old)[1] < recorded_old - 10.0


def test_the_saved_videos_run_to_the_stop_too(tmp_path) -> None:
    import imageio.v2 as imageio

    recorded, table = simulate(tmp_path, record_s=12.0, idle=((3.0, 6.0),), size=(48, 64))
    for cam in CAMS:
        path = tmp_path / "task" / "raw" / "videos" / "chunk-000" / f"observation.images.{cam}" / "episode_000000.mp4"
        frames = imageio.mimread(str(path), memtest=False)
        assert len(frames) == table.num_rows
        seconds = float(frames[-1][4:20, 4:28].mean()) / 10.0
        assert abs(seconds - recorded) < 0.5, (cam, seconds, recorded)
