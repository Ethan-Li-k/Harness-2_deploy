from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from core.app import handlers as recording_handlers
from core.app.handlers.recording import ingest_client_teleop_action
from core.app.handlers.teleop import PublishedTeleopAction
from core.app.state import SessionState
from core.config import ConfigDict


class _Logger:
    is_collection_enabled = True

    def __init__(self, active: bool) -> None:
        self.has_active_episode = active
        self.actions: list[tuple[float, np.ndarray]] = []
        self.snapshots: list[object] = []

    def ingest_collection_action(self, timestamp, action_qpos) -> None:
        self.actions.append((float(timestamp), np.asarray(action_qpos).copy()))

    def ingest_collection_client_snapshot(self, snapshot) -> None:
        self.snapshots.append(snapshot)


class _Transport:
    def __init__(self, snapshot) -> None:
        self.snapshot = snapshot
        self.calls = 0

    def acquire_collection_raw(self):
        self.calls += 1
        return self.snapshot

    def supports_collection(self):
        return True

    def clear_collection_backlog(self):
        return 0.0


def _published() -> PublishedTeleopAction:
    return PublishedTeleopAction(np.asarray([1.0, 2.0], dtype=np.float32), timestamp=12.5)


def _runtime(logger: object, transport: object) -> SimpleNamespace:
    return SimpleNamespace(episode_logger=logger, transport=transport)


def test_client_collection_does_not_read_snapshot_outside_recording() -> None:
    logger = _Logger(active=False)
    transport = _Transport(object())
    runtime = _runtime(logger, transport)

    assert not ingest_client_teleop_action(None, runtime, _published())
    assert transport.calls == 0


def test_client_collection_reads_the_arrived_snapshot_and_pairs_published_qpos() -> None:
    snapshot = SimpleNamespace(timestamp=12.0)
    logger = _Logger(active=True)
    transport = _Fifo([snapshot])
    runtime = _runtime(logger, transport)

    published = _published()
    assert ingest_client_teleop_action(None, runtime, published)
    assert logger.snapshots == [snapshot]
    assert logger.actions[0][0] == 12.5
    np.testing.assert_allclose(logger.actions[0][1], published.qpos)


class _Fifo:
    """Observations arriving in order; acquire pops the oldest (the collection reader
    keeps its backlog)."""

    def __init__(self, snapshots=()) -> None:
        self.queue = list(snapshots)
        self.calls = 0

    def acquire_collection_raw(self):
        self.calls += 1
        return self.queue.pop(0) if self.queue else None


def test_every_tick_drains_all_arrived_snapshots_with_or_without_an_action() -> None:
    """2026-11-06: one snapshot per published action fell 16-22 s behind and the tail
    of every episode was lost at stop."""
    from core.app.handlers.recording import drain_client_collection_snapshots

    logger = _Logger(active=True)
    transport = _Fifo(SimpleNamespace(timestamp=t / 30) for t in range(7))
    runtime = _runtime(logger, transport)
    assert drain_client_collection_snapshots(runtime) == 7
    assert [s.timestamp for s in logger.snapshots] == [t / 30 for t in range(7)]
    transport.queue = [SimpleNamespace(timestamp=t) for t in range(100)]
    assert drain_client_collection_snapshots(runtime, max_snapshots=64) == 64  # bounded per tick
    idle = _Logger(active=False)
    assert drain_client_collection_snapshots(_runtime(idle, _Fifo([object()]))) == 0


def test_stop_flush_takes_in_the_observations_up_to_the_stop_time() -> None:
    from core.app.handlers.recording import flush_client_collection_snapshots

    logger = _Logger(active=True)
    transport = _Fifo()
    runtime = _runtime(logger, transport)
    now = [100.0]
    arriving = [SimpleNamespace(timestamp=100.0 + k * 0.033) for k in range(-30, 4)]

    def sleep(dt):  # frames keep arriving while the flush waits
        now[0] += dt
        while arriving and arriving[0].timestamp <= now[0] - 0.01:
            transport.queue.append(arriving.pop(0))

    transport.queue = [arriving.pop(0) for _ in range(20)]  # 20 already queued
    count = flush_client_collection_snapshots(
        runtime, stop_time=100.0, timeout_s=1.0, clock=lambda: now[0], sleep=sleep
    )
    assert logger.snapshots[-1].timestamp >= 100.0 and count == 31
    # Nothing new arriving: it gives up after the timeout instead of hanging.
    logger2 = _Logger(active=True)
    count = flush_client_collection_snapshots(
        _runtime(logger2, _Fifo()), stop_time=5.0, timeout_s=0.05, clock=lambda: now[0], sleep=sleep
    )
    assert count == 0


def test_client_collection_keeps_action_when_snapshot_is_not_ready() -> None:
    logger = _Logger(active=True)
    transport = _Transport(None)
    runtime = _runtime(logger, transport)

    assert not ingest_client_teleop_action(None, runtime, _published())
    assert transport.calls == 1
    assert logger.snapshots == []
    assert logger.actions[0][0] == 12.5
    np.testing.assert_allclose(logger.actions[0][1], [1.0, 2.0])


def test_client_collection_start_does_not_start_background_capture(monkeypatch) -> None:
    calls: list[str] = []

    class _EpisodeLogger:
        is_collection_enabled = True
        has_active_episode = False

        def is_queue_full(self):
            return False

        def start_episode(self, **_kwargs):
            calls.append("episode")

    class _Transport:
        def clear_collection_backlog(self):
            calls.append("clear")
            return 1.0

    runtime = type("Runtime", (), {})()
    runtime.episode_logger = _EpisodeLogger()
    runtime.transport = _Transport()
    runtime.collection_replay_qpos = None
    runtime.collection_replay_episode = None
    runtime.collection_teleop_armed = True
    runtime.collection_teleop_active = True
    session = SessionState(selected_collect_task="task")
    config = ConfigDict(
        collection=ConfigDict(teleop=ConfigDict(control_source="client")),
    )

    monkeypatch.setattr(recording_handlers, "activate_teleop", lambda *_args: True)
    monkeypatch.setattr(
        recording_handlers,
        "start_collection_capture",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("client collection must not start CollectionCaptureRunner")
        ),
    )

    assert recording_handlers.collect_start(config, runtime, session)
    assert calls == ["clear", "episode"]
