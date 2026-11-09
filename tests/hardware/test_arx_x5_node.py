from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from examples.hardware.arx_x5.node import ArxX5ZmqNode
from transport.zmq import unpack_observation


def test_arx_x5_hardware_logging_keeps_native_output_visible() -> None:
    code = """
import os
from examples.hardware.arx_x5.node import configure_hardware_logging

stream = configure_hardware_logging("INFO")
os.write(1, b"native stdout hidden\\n")
os.write(2, b"native stderr visible\\n")
stream.close()
"""

    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )

    assert "native stdout hidden" in result.stdout + result.stderr
    assert "native stderr visible" in result.stderr


def test_arx_x5_initializes_fk_before_native_hardware_workers(monkeypatch) -> None:
    events: list[str] = []

    class FakeFkSolver:
        def fk_chunk(self, qpos: np.ndarray) -> np.ndarray:
            events.append("fk-warmup")
            assert qpos.shape == (1, 14)
            return np.zeros((1, 16), dtype=np.float32)

    class FakeSocket:
        def bind(self, endpoint: str) -> None:
            return

        def setsockopt(self, option: int, value: object) -> None:
            return

    context = SimpleNamespace(socket=lambda socket_type: FakeSocket())
    fake_zmq = SimpleNamespace(
        Context=SimpleNamespace(instance=lambda: context),
        PUB=1,
        SUB=2,
        SUBSCRIBE=3,
        RCVTIMEO=4,
    )
    monkeypatch.setitem(sys.modules, "zmq", fake_zmq)
    build_fk_solver = ArxX5ZmqNode._build_fk_solver
    monkeypatch.setattr(
        ArxX5ZmqNode,
        "_build_fk_solver",
        staticmethod(lambda: events.append("fk-build") or build_fk_solver()),
    )
    monkeypatch.setattr(
        "core.registry.ROBOT_REGISTRY.build",
        lambda name: SimpleNamespace(build_kinematics=lambda **kwargs: FakeFkSolver()),
    )
    monkeypatch.setattr(
        "examples.hardware.arx_x5.node.ArxX5DualArm",
        lambda config: events.append("robot") or object(),
    )
    monkeypatch.setattr(
        ArxX5ZmqNode,
        "_build_camera_cache",
        lambda self, config: events.append("cameras") or object(),
    )

    config = SimpleNamespace(
        observation_endpoint="inproc://arx_x5-test-observation",
        action_endpoint="inproc://arx_x5-test-action",
        can_ports={},
        realsense_cameras=(),
        publish_rate_hz=100.0,
        status_log_interval_s=0.0,
        disabled_groups=(),
    )
    ArxX5ZmqNode(config)

    assert events == ["fk-build", "fk-warmup", "robot", "cameras"]


def test_arx_x5_fk_solver_can_be_seeded_from_both_live_arm_states(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class FakeFkSolver:
        def fk_chunk(self, qpos: np.ndarray) -> np.ndarray:
            return np.zeros((qpos.shape[0], 16), dtype=np.float32)

    monkeypatch.setattr(
        "core.registry.ROBOT_REGISTRY.build",
        lambda name: SimpleNamespace(
            build_kinematics=lambda **kwargs: captured.update(kwargs) or FakeFkSolver()
        ),
    )
    left = np.asarray([0.1, 1.2, 0.3, 1.4, 0.5, 0.6, 1.0], dtype=np.float32)
    right = np.asarray([-0.1, 1.1, 0.4, 1.3, -0.5, -0.6, 0.0], dtype=np.float32)

    ArxX5ZmqNode._build_fk_solver([left, right])

    seeded_groups = captured["initial_qpos_groups"]
    assert isinstance(seeded_groups, list)
    np.testing.assert_array_equal(seeded_groups[0], left)
    np.testing.assert_array_equal(seeded_groups[1], right)


def test_arx_x5_observation_publishes_state_at_full_rate_and_each_camera_frame_once() -> None:
    node = object.__new__(ArxX5ZmqNode)
    left = np.arange(7, dtype=np.float32)
    right = np.arange(7, 14, dtype=np.float32)
    frame = np.full((8, 12, 3), 127, dtype=np.uint8)
    node._config = SimpleNamespace(passive_collection=False)
    node._collection_active = False
    node._collection_control_source = "transport"
    node._last_published_seqs = {}
    node._robot = SimpleNamespace(
        read_state=lambda: {"left_arm": left, "right_arm": right},
        hardware_status=lambda: {"left_arm": "online", "right_arm": "online(current_max=1.0@J1)"},
    )
    node._cameras = SimpleNamespace(
        snapshot_versioned=lambda: ({"cam_high": 1}, {"cam_high": frame})
    )
    node._hil_active = False
    node._hil_error = ""
    node._published_observations = 0
    published: list[bytes] = []
    node._obs_pub = SimpleNamespace(send=published.append)

    node._publish_observation()
    node._publish_observation()

    observation = unpack_observation(published[0])
    next_observation = unpack_observation(published[1])
    np.testing.assert_array_equal(observation.state["left_arm"], left)
    np.testing.assert_array_equal(observation.state["right_arm"], right)
    np.testing.assert_array_equal(observation.images["cam_high"], frame)
    np.testing.assert_array_equal(next_observation.state["left_arm"], left)
    assert next_observation.images == {}
    assert node._published_observations == 2
    assert observation.hardware_fault == ""


def test_arx_x5_observation_reports_arms_that_cannot_follow() -> None:
    """2026-11-05: the SDK stall lock put the right arm in damping and EVA, not told,
    kept commanding it for 80 s. Every non-online enabled arm is now in the frame."""
    from examples.hardware.arx_x5.node import arm_fault

    assert arm_fault({"left_arm": "online", "right_arm": "disabled"}) == ""
    assert arm_fault({"left_arm": "online(current_max=4.83@J3)"}) == ""
    for state in (
        "fault(关节 joint1 (CAN ID 1) 堵转)",
        "offline(J2)",
        "gripper_fault(12:coil overtemperature)",
        "connecting",
        "retrying(2.0s)",
        "online_but_unknown",
    ):
        assert arm_fault({"left_arm": "online", "right_arm": state}) == f"right_arm={state}"
    status = {"left_arm": "offline(J2)", "right_arm": "fault(stall)"}
    assert arm_fault(status) == "left_arm=offline(J2); right_arm=fault(stall)"

    node = object.__new__(ArxX5ZmqNode)
    node._config = SimpleNamespace(passive_collection=False)
    node._collection_active = False
    node._collection_control_source = "transport"
    node._last_published_seqs = {}
    state = {"left_arm": np.zeros(7, np.float32), "right_arm": np.zeros(7, np.float32)}
    node._robot = SimpleNamespace(read_state=lambda: state, hardware_status=lambda: status)
    node._cameras = SimpleNamespace(snapshot_versioned=lambda: ({}, {}))
    node._hil_active = False
    node._hil_error = ""
    node._published_observations = 0
    published: list[bytes] = []
    node._obs_pub = SimpleNamespace(send=published.append)

    node._publish_observation()

    assert unpack_observation(published[0]).hardware_fault == arm_fault(status)


class _RefusingRobot:
    def __init__(self, exc):
        self.exc = exc

    def ensure_home(self, should_stop=None, check_path=None):
        raise self.exc


def _bare_node(robot):
    import threading

    from examples.hardware.arx_x5 import node as node_mod

    node = object.__new__(node_mod.ArxX5ZmqNode)
    node._robot = robot
    node._stop = threading.Event()
    return node


def test_a_refused_auto_home_keeps_holding_until_ctrl_c(caplog) -> None:
    import threading

    from examples.hardware.arx_x5.robot import ManualInterventionRequired

    node = _bare_node(_RefusingRobot(ManualInterventionRequired("path refused", holding=True)))
    worker = threading.Thread(target=node.serve_forever)
    worker.start()
    worker.join(0.5)
    assert worker.is_alive()  # still holding: closing now would let the arms sink
    node._stop.set()
    worker.join(2.0)
    assert not worker.is_alive()
    assert "MANUAL INTERVENTION: path refused. The arms are held" in caplog.text


def test_a_refusal_before_any_hold_exits_and_says_support_the_arms(caplog) -> None:
    from examples.hardware.arx_x5.robot import ManualInterventionRequired

    node = _bare_node(_RefusingRobot(ManualInterventionRequired("J2 beyond its limits")))
    with pytest.raises(ManualInterventionRequired):
        node.serve_forever()
    assert "MANUAL INTERVENTION: J2 beyond its limits. No position command" in caplog.text


def test_auto_home_path_keeps_the_arm_distance_teleop_dropped() -> None:
    """2026-11-06: teleop lets the grippers meet (handovers) and keeps links 0.08 m apart;
    the unattended startup HOME checks every key point pair at the PhysRSI 0.10 m."""
    from pathlib import Path

    from core.config import load_config
    from examples.hardware.arx_x5 import node as node_mod

    path = Path(__file__).resolve().parents[2] / "robodojo" / "configs" / "x5_vr.py"
    teleop_check = load_config(path).collection.teleop.safety.clearance
    assert teleop_check.min_arm_distance_m == 0.08 and teleop_check.min_gripper_distance_m == 0.0
    check = node_mod.load_clearance(str(path))
    assert check.min_arm_distance_m == node_mod.HOME_PATH_MIN_ARM_DISTANCE_M == 0.10
    assert check.min_gripper_distance_m is None
    assert (check.pair_limits() == 0.10).all()
    assert check.min_z_m == 0.0


def test_auto_home_path_ignores_the_teleop_pair_relaxation_of_the_steady_preset() -> None:
    """x5_vr_steady.py lets the left finger edges come to 2 cm of the right link6 in teleop; the
    unattended startup HOME must still keep 0.10 m for every key point pair."""
    from pathlib import Path

    from core.config import load_config
    from examples.hardware.arx_x5 import node as node_mod

    path = Path(__file__).resolve().parents[2] / "robodojo" / "configs" / "x5_vr_steady.py"
    assert load_config(path).collection.teleop.safety.clearance.pair_limits_m[0].min_m == 0.02
    check = node_mod.load_clearance(str(path))
    assert check.pair_overrides == ()
    assert (check.pair_limits() == 0.10).all()


def test_actions_are_applied_on_arrival_between_ticks() -> None:
    """2026-11-06 latency: an EVA action waited up to one 33 ms tick before reaching the
    SDK. Between ticks the node now waits on the action socket and applies at once."""
    import threading
    import time as time_

    node = object.__new__(ArxX5ZmqNode)
    node._stop = threading.Event()
    arrivals = [0.010, 0.020]  # seconds after the wait starts
    started = time_.monotonic()
    applied: list[float] = []

    class _Sub:
        def poll(self, timeout, flags):
            due = [t for t in arrivals if started + t <= time_.monotonic() + timeout / 1000.0]
            if not due:
                time_.sleep(timeout / 1000.0)
                return 0
            wait = started + due[0] - time_.monotonic()
            if wait > 0:
                time_.sleep(wait)
            arrivals.remove(due[0])
            return 1

    node._action_sub = _Sub()
    node._zmq = SimpleNamespace(POLLIN=1)
    node._drain_actions = lambda: applied.append(time_.monotonic() - started)
    node._apply_actions_until(started + 0.033)
    assert len(applied) == 2
    assert applied[0] < 0.016 and applied[1] < 0.026  # at arrival, not at the next tick
    assert time_.monotonic() - started >= 0.033 - 1e-3  # and the tick still ends on time
