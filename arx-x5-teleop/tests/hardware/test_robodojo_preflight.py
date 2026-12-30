"""robodojo/preflight.py: the start-up self-check, and the launchers that run it.

No hardware: parsing and decisions on given inputs, and the launcher scripts run on a
copy of robodojo/ with stub interpreters (never the SDK, never the real run directory).
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("robodojo_preflight", ROOT / "robodojo" / "preflight.py")
preflight = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = preflight  # dataclasses look the module up
SPEC.loader.exec_module(preflight)

PID = 4242
EPOCH = 1_793_000_000.0  # independent of the parser: 2026-10-26, any time zone


def _local(epoch: float, shift_h: float = 0.0) -> str:
    """How the node's logging writes ``epoch`` if its TZ is ``shift_h`` hours off ours."""
    stamp = dt.datetime.fromtimestamp(epoch) + dt.timedelta(hours=shift_h)
    return stamp.strftime("%Y-%m-%d %H:%M:%S,") + f"{int(round(epoch * 1000)) % 1000:03d}"


STATUS_OK = (
    "Hardware status: arms=[left_arm=online(current_max=0.12@J2) right_arm=online] "
    "cameras=[cam_high=online(age=0.0s) cam_left_wrist=online(age=0.0s) cam_right_wrist=online(age=0.1s)] "
    "rates=[obs=30.0Hz actions=0.0Hz]"
)


def _run_log(*events, pid=PID, shift_h=0.0, start=EPOCH) -> str:
    """A hardware.log run: the start marker, then (seconds after it, text) lines."""
    lines = [f"{_local(start, shift_h)} INFO __main__: ARX X5 hardware node starting: pid={pid} epoch={start:.3f}"]
    for offset, text in events:
        if offset is None:  # an unstamped continuation line
            lines.append(text)
        else:
            lines.append(f"{_local(start + offset, shift_h)} INFO x: {text}")
    return "\n".join(lines) + "\n"


GOOD = [
    (1, "ARX X5 ZMQ node ready: obs_pub=tcp://127.0.0.1:5555"),
    (3, "left_arm live joints (deg) [90.1, 0.2]; max HOME error 0.40 deg at J4"),
    (4, "ARX X5 arms verified at HOME and holding position: ['left_arm', 'right_arm']"),
    (5, STATUS_OK),
]
FAILED = [
    (1, "ARX X5 ZMQ node ready: obs_pub=tcp://127.0.0.1:5555"),
    (40, "ARX X5 left_arm offline; using cached qpos for 5.0 s: 启动失败: 有电机不在线。"),
    (None, "逐电机点名: joint1(ID1)✗  joint2(ID2)✗  gripper(ID8)✗"),
    (None, "全部电机无应答 —— 整臂没上电 / CAN 线没接"),
    (40, "ARX X5 hardware node failed"),
    (None, "Traceback (most recent call last):"),
    (None, '  File "node.py", line 815, in main'),
    (None, "RuntimeError: Cannot start with offline ARX X5 arm: left_arm"),
]


def _check_node(capsys, tmp_path, text, *, now=EPOCH + 6, nodes=(PID,), started=EPOCH - 30):
    log = tmp_path / "hardware.log"
    log.write_text(text)
    report = preflight.Report()
    preflight.check_node(report, now=now, log=log, nodes=list(nodes), started=lambda pid: started)
    return report, capsys.readouterr().out


# ------------------------------------------------------------------ never talks to the arms


def test_never_talks_to_the_arms() -> None:
    """The agent-safe guarantee: no SDK, no sending on CAN, no arm objects."""
    source = (ROOT / "robodojo" / "preflight.py").read_text()
    for forbidden in ("import bimanual", "from bimanual", "SingleArm", "BimanualArm",
                      "cansend", "import can", "socket.socket", "go_home", "set_joint"):
        assert forbidden not in source, forbidden
    executed = set(re.findall(r'(?:subprocess\.run|_run|run)\(\s*\[\s*"([\w.-]+)"', source))
    # journalctl: reads the kernel log only (kernel_oops, 2026-11-15).
    assert executed == {"git", "bash", "udevadm", "timeout", "adb", "journalctl"}, executed
    assert re.findall(r'"timeout", "[\d.]+", "(\w+)"', source) == ["candump"]  # listen only
    assert "Popen" not in source and "os.system" not in source


# ------------------------------------------------------------------ CAN


def test_can_map_comes_from_the_lab_setup_script() -> None:
    text = """declare -A MAP=(
  [001D00224C48570920373330]=can1   # 左臂
  [002400354C48570E20353734]=can3   # 右臂
)"""
    assert preflight.parse_can_map(text) == {
        "can1": "001D00224C48570920373330", "can3": "002400354C48570E20353734",
    }


def test_receive_lists_count_real_and_wildcard_entries() -> None:
    text = """receive list 'rx_all':
  (any: no entry)
  device   can_id   can_mask      function          userdata       matches  ident
   can3      000    00000000  0000000000000000  0000000000000000         0  raw
   any       000    00000000  0000000000000000  0000000000000000         0  raw
  (can1: no entry)
"""
    assert preflight.parse_rcvlist(text) == {"can3": 1, "any": 1}


def test_a_slcand_older_than_its_adapter_is_stale() -> None:
    """2026-11-04: slcand from 15:08 still held can1 after the adapter re-enumerated at 16:52."""
    assert preflight.stale_slcand(started=1000.0, tty_changed=7000.0)
    assert preflight.stale_slcand(started=6999.0, tty_changed=7000.0)
    assert not preflight.stale_slcand(started=7030.0, tty_changed=7000.0)
    assert not preflight.stale_slcand(started=6999.8, tty_changed=7000.0)  # clock granularity


def test_slcand_must_attach_this_adapter_as_this_interface() -> None:
    """Codex 13: `slcand /dev/arxcan3 can1` matched can1 by its interface alone."""
    links = {"/dev/arxcan1": "/dev/ttyACM2", "/dev/arxcan3": "/dev/ttyACM0"}
    resolve = lambda device: links.get(device, device)  # noqa: E731
    good = [
        (10, ["slcand", "-o", "-f", "-s8", "/dev/arxcan1", "can1"]),
        (12, ["/usr/sbin/slcand", "-o", "-f", "-s8", "/dev/arxcan3", "can3"]),
        (13, ["vim", "/dev/arxcan1"]),
    ]
    assert preflight.slcand_matches("/dev/ttyACM2", "can1", good, resolve) == ([10], [])
    assert preflight.slcand_matches("/dev/ttyACM0", "can3", good, resolve) == ([12], [])
    wrong_adapter = [(11, ["slcand", "-o", "-s8", "/dev/arxcan3", "can1"])]
    mine, crossed = preflight.slcand_matches("/dev/ttyACM2", "can1", wrong_adapter, resolve)
    assert mine == [] and "pid 11" in crossed[0]
    wrong_iface = [(14, ["slcand", "-o", "-s8", "/dev/ttyACM2", "can5"])]
    assert preflight.slcand_matches("/dev/ttyACM2", "can1", wrong_iface, resolve)[1]
    same_tty_twice = good + [(15, ["slcand", "-o", "/dev/ttyACM2", "can1"])]
    assert preflight.slcand_matches("/dev/ttyACM2", "can1", same_tty_twice, resolve)[0] == [10, 15]


@pytest.mark.parametrize(
    "code, stdout, stderr, state",
    [
        (124, "", "", "silent"),
        (0, "  can1  201   [8]  00 01 02 03 04 05 06 07\n", "", "frame"),
        (127, "", "timeout: failed to run command 'candump'", "missing"),
        (1, "", "SIOCGIFINDEX: No such device", "error"),
        (124, "can1  201 [8] 00\n", "", "error"),
        (0, "", "", "error"),
        (124, "", "read: Network is down", "error"),  # Codex 14
    ],
)
def test_candump_results_never_read_as_silence_by_mistake(code, stdout, stderr, state) -> None:
    """Codex 13: an error such as "No such device" counted as an idle bus."""
    result, detail = preflight.classify_candump(code, stdout, stderr)
    assert result == state
    if state == "error":
        assert f"退出码 {code}" in detail


def _idle(capsys, ifaces, listen, listeners):
    report = preflight.Report()
    preflight.check_can_idle(report, ifaces, listen=listen, listeners=listeners)
    return report, capsys.readouterr().out


def test_bus_idle_check_fails_closed(capsys) -> None:
    silent = lambda iface: ("silent", "")  # noqa: E731
    report, out = _idle(capsys, ["can1", "can3"], silent, ({}, True))
    assert report.failures == 0 and out.count("[通过]") == 2
    report, out = _idle(capsys, ["can1"], silent, ({"any": 2}, True))
    assert report.failures == 1 and "any" in out
    report, out = _idle(capsys, ["can1"], silent, ({}, False))
    assert report.failures == 1 and "rcvlist" in out
    report, out = _idle(capsys, ["can1", "can3"], silent, ({"can3": 1}, True))
    assert report.failures == 1 and "can3 上打开了 CAN 套接字" in out
    for state, detail in (("missing", ""), ("error", "退出码 1: No such device"), ("frame", "can1 201")):
        report, out = _idle(capsys, ["can1"], lambda iface: (state, detail), ({}, True))
        assert report.failures == 1, (state, out)
        assert "[注意]" not in out


# ------------------------------------------------------------------ processes


@pytest.mark.parametrize(
    "argv, program",
    [
        (["/env/bin/python", "-X", "faulthandler", "examples/hardware/arx_x5/node.py", "--rate", "30"],
         "examples/hardware/arx_x5/node.py"),
        (["python", "-m", "physrsi_real", "--x"], "physrsi_real"),
        (["python3", "-mphysrsi_real"], "physrsi_real"),
        (["python3", "-u", "scripts/arx_keyboard_teleop.py"], "scripts/arx_keyboard_teleop.py"),
        (["python", "-c", "import physrsi_real"], "-c import physrsi_real"),
        (["bash", "-c", "python -m physrsi_real"], "bash"),
        (["bash", "robodojo/run_hardware.sh"], "robodojo/run_hardware.sh"),
        (["vim", "physrsi_real/hardware.py"], "vim"),
        (["/opt/arx/bin/arx_v"], "/opt/arx/bin/arx_v"),
    ],
)
def test_the_program_of_a_process_is_what_it_runs(argv, program) -> None:
    assert preflight.program_of(argv) == program


def test_conflicts_are_found_by_program_and_by_sdk_files() -> None:
    """Codex 13: a native controller, an SDK outside ARX5_beta, unreadable maps."""
    sdk = ["7f0000 r-xp 0 08:01 1 /opt/lib/bimanual/single_arm.cpython-312-x86_64-linux-gnu.so\n"]
    procs = [
        (1, ["/opt/arx/bin/arx_v"]),  # native
        (2, ["python", "-m", "physrsi_real"]),
        (3, ["vim", "physrsi_real/hardware.py"]),  # mentions it, does not run it
        (4, ["python", "tools/other.py"]),  # maps the SDK from elsewhere
        (5, ["python", "tools/secret.py"]),  # own, maps unreadable
        (6, ["python", "/usr/bin/networkd-dispatcher"]),  # root, maps unreadable
        (7, ["/env/bin/python", "examples/hardware/arx_x5/node.py"]),  # the allowed node
        (8, ["bash", "-c", "python -m physrsi_real"]),  # its child is pid 2
        (9, ["python", "preflight.py"]),  # me
    ]
    maps = {4: sdk, 5: None, 6: None}
    found, unreadable = preflight.find_conflicts(
        procs, allowed=[7], me=9, uid=1000,
        maps=lambda pid: maps.get(pid, []), owner=lambda pid: 0 if pid == 6 else 1000,
    )
    assert [line.split(":")[0].split("(")[0] for line in found] == ["pid 1", "pid 2", "pid 4"]
    assert "ARX SDK" in found[2]
    assert unreadable == ["pid 5: python tools/secret.py"]
    found, _ = preflight.find_conflicts(procs, allowed=[], me=9, uid=1000,
                                        maps=lambda pid: maps.get(pid, []), owner=lambda pid: 1000)
    assert any(line.startswith("pid 7") for line in found)


def test_only_one_identified_node_is_exempt(monkeypatch, capsys) -> None:
    node = ["/env/bin/python", "-X", "faulthandler", "examples/hardware/arx_x5/node.py"]
    monkeypatch.setattr(preflight, "processes", lambda: [(7, node), (8, list(node))])
    monkeypatch.setattr(preflight, "_maps", lambda pid: [])
    report = preflight.Report()
    preflight.check_conflicts(report, allow_node=True)
    out = capsys.readouterr().out
    assert report.failures == 1 and "pid 7" in out and "pid 8" in out
    monkeypatch.setattr(preflight, "processes", lambda: [(7, node)])
    report = preflight.Report()
    preflight.check_conflicts(report, allow_node=True)
    assert report.failures == 0 and "pid 7" in capsys.readouterr().out
    assert preflight.node_pids([(7, node), (3, ["vim", "examples/hardware/arx_x5/node.py"])]) == [7]


# ------------------------------------------------------------------ hardware node


def test_a_failed_node_run_reports_the_motor_by_motor_reason(capsys, tmp_path) -> None:
    report, out = _check_node(capsys, tmp_path, _run_log(*FAILED), nodes=())
    assert report.failures == 1
    assert "逐电机点名: joint1(ID1)✗" in out and "全部电机无应答" in out
    assert dt.datetime.fromtimestamp(EPOCH).strftime("%m-%d %H:%M") in out  # which run
    assert out.count("Cannot start with offline ARX X5 arm: left_arm") == 1


def test_failures_before_node_ready_belong_to_their_own_run(capsys, tmp_path) -> None:
    """Codex 13: a run that failed before "node ready" was read as the previous run."""
    good = _run_log(*GOOD, pid=1, start=EPOCH - 600)
    refused = _run_log((2, "Initializing ARX X5 forward kinematics"),
                       (3, "ARX X5 hardware node failed"),
                       (None, "RuntimeError: Refusing to take control: arms must rest at the Robodojo HOME"),
                       pid=2)
    report, out = _check_node(capsys, tmp_path, good + refused, nodes=())
    assert report.failures == 1 and "Refusing to take control" in out


def test_a_verified_node_with_everything_online_passes(capsys, tmp_path) -> None:
    report, out = _check_node(capsys, tmp_path, _run_log(*GOOD))
    assert report.failures == 0 and report.warnings == 0, out
    assert "left_arm live joints" in out and f"pid {PID}" in out


def test_time_stamps_from_another_time_zone_are_compared_correctly(capsys, tmp_path) -> None:
    """Codex 13: a node started from a terminal with another TZ looked hours stale or ahead."""
    for shift in (-8.0, 8.0):
        report, out = _check_node(capsys, tmp_path, _run_log(*GOOD, shift_h=shift))
        assert report.failures == 0, (shift, out)
    report, out = _check_node(capsys, tmp_path, _run_log(*GOOD, shift_h=8.0), now=EPOCH + 60)
    assert report.failures == 1 and "卡住" in out


def test_the_log_must_belong_to_the_running_node(capsys, tmp_path) -> None:
    report, out = _check_node(capsys, tmp_path, _run_log(*GOOD), nodes=(999,))
    assert report.failures == 1 and "没有它的启动记录" in out
    report, out = _check_node(capsys, tmp_path, _run_log(*GOOD), started=EPOCH + 100)
    assert report.failures == 1 and "对不上" in out  # an old run of a reused pid
    report, out = _check_node(capsys, tmp_path, _run_log(*GOOD), nodes=(PID, 5))
    assert report.failures == 1 and "2 个硬件节点" in out
    old = _run_log(*GOOD).replace(" epoch=", " stale=")  # no start marker: an old node
    report, out = _check_node(capsys, tmp_path, old)
    assert report.failures == 1 and "没有它的启动记录" in out


def test_an_unreadable_process_start_fails_closed(capsys, tmp_path) -> None:
    """Codex 14: without the process start time the log was not bound to the process."""
    log = tmp_path / "hardware.log"
    log.write_text(_run_log(*GOOD))
    report = preflight.Report()

    def gone(pid):
        raise OSError("No such process")

    preflight.check_node(report, now=EPOCH + 6, log=log, nodes=[PID], started=gone)
    assert report.failures == 1 and "无法确认日志属于这个进程" in capsys.readouterr().out


def test_a_status_from_the_future_fails(capsys, tmp_path) -> None:
    report, out = _check_node(capsys, tmp_path, _run_log(*GOOD), now=EPOCH - 3600)
    assert report.failures == 1
    ahead = [*GOOD[:-1], (3605, STATUS_OK)]  # an hour after the start marker
    report, out = _check_node(capsys, tmp_path, _run_log(*ahead), now=EPOCH + 6)
    assert report.failures == 1 and "比现在晚" in out


@pytest.mark.parametrize(
    "old, new, expected",
    [
        ("right_arm=online", "right_arm=offline(J3)", "右臂: offline(J3)"),
        ("right_arm=online", "right_arm=fault(关节 joint1 (CAN ID 1) 堵转: 力矩 -27.17Nm 已达上限 27.0Nm)",
         "右臂: fault(关节 joint1 (CAN ID 1) 堵转: 力矩 -27.17Nm 已达上限 27.0Nm)"),
        (" right_arm=online", "", "右臂: 状态里没有这台臂"),
        ("cam_left_wrist=online(age=0.0s)", "cam_left_wrist=retrying", "左腕: retrying"),
        ("cam_high=online(age=0.0s)", "cam_high=online(age=3.2s)", "第三视角: 3.2 s 没有新画面"),
        ("cam_high=online(age=0.0s)", "cam_high=online", "第三视角: 状态里没有画面时间"),
        (" cam_right_wrist=online(age=0.1s)", "", "右腕: 未启动"),
        ("obs=30.0Hz", "obs=12.0Hz", "观测发布 12.0 Hz"),
    ],
)
def test_a_running_node_with_a_problem_fails_with_the_part(capsys, tmp_path, old, new, expected) -> None:
    good = [(t, text.replace(old, new) if text == STATUS_OK else text) for t, text in GOOD]
    report, out = _check_node(capsys, tmp_path, _run_log(*good))
    assert report.failures == 1 and expected in out, out


def test_a_node_still_starting_or_stuck_is_not_ready(capsys, tmp_path) -> None:
    report, out = _check_node(capsys, tmp_path, _run_log(GOOD[0]))
    assert report.failures == 1 and "verified at HOME" in out
    report, out = _check_node(capsys, tmp_path, _run_log(*GOOD), now=EPOCH + 40)
    assert report.failures == 1 and "卡住" in out
    report, out = _check_node(capsys, tmp_path, _run_log(*GOOD), nodes=())
    assert report.failures == 1 and "没有在运行" in out


def test_an_arm_that_dropped_out_needs_a_newer_healthy_status(capsys, tmp_path) -> None:
    """Codex 13: a healthy status followed by an offline warning passed as recovered."""
    dropped = (6, "ARX X5 right_arm offline; using cached qpos for 5.0 s: joint3 timeout")
    report, out = _check_node(capsys, tmp_path, _run_log(*GOOD, dropped), now=EPOCH + 7)
    assert report.failures == 1 and "还没有新的状态" in out and "joint3 timeout" in out
    recovered = (8, STATUS_OK.replace("age=0.1s", "age=0.0s"))
    report, out = _check_node(capsys, tmp_path, _run_log(*GOOD, dropped, recovered), now=EPOCH + 9)
    assert report.failures == 0 and report.warnings == 1 and "joint3 timeout" in out


# ------------------------------------------------------------------ cameras


def _usb(port, name, speed="5000", serial=""):
    model = {"orbbec": ("2bc5", "0804"), "d435": ("8086", "0b07"), "d435i": ("8086", "0b3a"),
             "d405": ("8086", "0b5b")}[name]
    return {"port": port, "idVendor": model[0], "idProduct": model[1], "speed": speed,
            "serial": serial, "product": name}


ALL_CAMERAS = [_usb("2-8", "orbbec", serial="CP28563000VV"), _usb("2-9.1", "d435"), _usb("2-9.2", "d435i")]


def _cameras(capsys, devices):
    report = preflight.Report()
    preflight.check_cameras(report, devices)
    return report, capsys.readouterr().out


def test_cameras_all_present_on_usb3(capsys) -> None:
    report, out = _cameras(capsys, ALL_CAMERAS)
    assert report.failures == 0 and out.count("[通过]") == 3, out
    assert "左腕 RealSense D435 261922074923: USB 3,端口 2-9.1" in out
    assert "右腕 RealSense D435i 243522074886: USB 3,端口 2-9.2" in out


def test_unrelated_usb_devices_do_not_matter(capsys) -> None:
    """Codex 13: an extra USB 2 D405 failed two healthy configured cameras."""
    report, out = _cameras(capsys, ALL_CAMERAS + [_usb("1-3", "d405", "480")])
    assert report.failures == 0, out


@pytest.mark.parametrize(
    "devices, expected",
    [
        (ALL_CAMERAS[1:], "第三视角 Orbbec Gemini 335L CP28563000VV: 不在 USB 上"),
        ([_usb("2-8", "orbbec", "480", "CP28563000VV"), *ALL_CAMERAS[1:]], "USB 2 速率(480"),
        ([ALL_CAMERAS[0], _usb("2-9.1", "d435"), _usb("2-9.2", "d405")], "右腕 RealSense D435i 243522074886: 不在 USB 上"),
        ([ALL_CAMERAS[0], _usb("2-9.1", "d405"), _usb("2-9.2", "d405")], "左腕"),
        ([*ALL_CAMERAS[:2], _usb("2-9.2", "d435i", "480")], "端口 2-9.2"),
        ([*ALL_CAMERAS, _usb("2-9.3", "d435")], "有 2 台 RealSense D435"),
        ([_usb("2-8", "orbbec", serial="OTHER"), *ALL_CAMERAS[1:]], "OTHER(端口 2-8)"),
    ],
)
def test_a_camera_problem_names_the_camera(capsys, devices, expected) -> None:
    report, out = _cameras(capsys, devices)
    assert report.failures >= 1 and expected in out, out


# ------------------------------------------------------------------ tests cache


def test_the_test_cache_covers_the_lab_station_json(monkeypatch, tmp_path, capsys) -> None:
    """The station tests compare src/robots/zoo/arx_x5/station.py with PhysRSI's config."""
    seen = []
    monkeypatch.setattr(preflight, "code_key", lambda repo, env, extra=(): seen.append(list(extra)) or "k")
    monkeypatch.setattr(preflight, "TESTS_STAMP", tmp_path / "stamp.json")
    (tmp_path / "stamp.json").write_text('{"key": "k", "passed": 1, "when": "now"}')
    report = preflight.Report()
    preflight.check_tests(report)
    assert report.failures == 0 and "不重跑" in capsys.readouterr().out
    assert seen == [[preflight.STATION_JSON]]
    assert preflight.STATION_JSON == preflight.LAB_DIR / "physrsi_real" / "config.json"


def test_pytest_summaries_are_parsed() -> None:
    out = "....F.\nFAILED tests/a.py::test_x - assert 1 == 2\n1 failed, 5 passed in 1.0s\n"
    assert preflight.parse_pytest(out) == (5, 1, ["FAILED tests/a.py::test_x - assert 1 == 2"])
    assert preflight.parse_pytest("303 passed in 60.68s") == (303, 0, [])
    assert preflight.parse_pytest("2 passed, 1 error in 3s")[1] == 1


# 2026-11-15: a kernel oops 4 min after boot, then the offline tests segfaulted twice and the
# self-check said only "0 项失败、0 项通过(退出码 139)".
_SEGFAULT_OUTPUT = """........
Fatal Python error: Segmentation fault

Current thread 0x00007f98b660e4c0 (most recent call first):
  File "/home/franka/arx-x5-teleop/src/robots/kinematics/pyroki.py", line 88 in solve
  File "/home/franka/arx-x5-teleop/tests/teleop_client/test_robodojo_follow.py", line 412 in test_x
  File "/home/franka/anaconda3/envs/eva-teleop/lib/python3.11/site-packages/_pytest/python.py", line 159 in call

Extension modules: numpy.core._multiarray_umath, zmq.backend.cython._zmq (total: 157)
robodojo/verify.sh: line 24: 19364 Segmentation fault      (core dumped) python -m pytest -q tests
"""
_OOPS_LOG = (
    "2026-11-15T01:18:08+0800 franka kernel: EDAC MC: Ver: 3.0.0\n"
    "2026-11-15T01:22:41+0800 franka kernel: kernel tried to execute NX-protected page - exploit attempt? (uid: 1000)\n"
    "2026-11-15T01:22:41+0800 franka kernel: BUG: unable to handle page fault for address: ffff934bc9cb6000\n"
)


def _journal(stdout: str):
    return lambda argv, timeout: subprocess.CompletedProcess(argv, 0, stdout, "")


def test_kernel_oops_reads_the_taint_flag_and_names_the_log_line(tmp_path) -> None:
    tainted = tmp_path / "tainted"
    tainted.write_text("12289\n")  # P + O + E: an out-of-tree driver, no oops
    assert preflight.kernel_oops(tainted, _journal(_OOPS_LOG)) is None
    tainted.write_text("12417\n")  # ... + D: the kernel died since boot
    found = preflight.kernel_oops(tainted, _journal(_OOPS_LOG))
    assert found.startswith("2026-11-15T01:22:41+0800 kernel tried to execute NX-protected page"), found
    assert "tainted" in preflight.kernel_oops(tainted, _journal(""))  # log unreadable: still found
    assert preflight.kernel_oops(tmp_path / "missing") is None


def test_the_hardware_stage_refuses_after_a_kernel_oops(monkeypatch, capsys) -> None:
    monkeypatch.setattr(preflight, "kernel_oops", lambda: "01:22:41 kernel tried to execute NX-protected page")
    report = preflight.Report()
    preflight.check_kernel(report)
    out = capsys.readouterr().out
    assert report.failures == 1 and "重启电脑" in out and "NX-protected" in out, out
    monkeypatch.setattr(preflight, "kernel_oops", lambda: None)
    report = preflight.Report()
    preflight.check_kernel(report)
    assert report.failures == 0


@pytest.mark.parametrize("oops", [None, "01:22:41 kernel tried to execute NX-protected page"])
def test_a_crashed_test_run_says_it_crashed_where_and_why(monkeypatch, tmp_path, capsys, oops) -> None:
    monkeypatch.setattr(preflight, "code_key", lambda *a, **k: "k")
    monkeypatch.setattr(preflight, "TESTS_STAMP", tmp_path / "stamp.json")
    monkeypatch.setattr(preflight, "kernel_oops", lambda: oops)
    monkeypatch.setattr(
        preflight.subprocess, "run",
        lambda argv, **k: subprocess.CompletedProcess(argv, 139, _SEGFAULT_OUTPUT, ""),
    )
    report = preflight.Report()
    preflight.check_tests(report, force=True)
    out = capsys.readouterr().out
    assert report.failures == 1 and not (tmp_path / "stamp.json").exists()
    assert "测试进程崩溃(SIGSEGV,退出码 139)" in out, out
    assert "test_robodojo_follow.py\", line 412 in test_x" in out, out
    assert ("重启电脑" in out) is bool(oops), out
    assert "0 项失败" not in out


def test_crash_location_without_a_faulthandler_dump_is_empty() -> None:
    assert preflight.crash_location("Segmentation fault (core dumped)") == ""


def _replace(path: Path, text: str) -> None:
    fresh = path.with_suffix(".new")
    fresh.write_text(text)
    os.utime(fresh, ns=(1, 1))
    fresh.replace(path)


def test_the_test_cache_key_follows_code_env_and_station(tmp_path) -> None:
    repo, env, station = tmp_path / "repo", tmp_path / "env", tmp_path / "config.json"
    repo.mkdir()

    def git(*args):
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)

    def key():
        return preflight.code_key(repo, env, [station])

    git("init", "-q")
    (repo / "a.py").write_text("x = 1\n")
    (tmp_path / "target.txt").write_text("one")
    (repo / "link").symlink_to(tmp_path / "target.txt")
    git("add", "a.py", "link")
    (env / "conda-meta").mkdir(parents=True)
    (env / "bin").mkdir()
    site = env / "lib" / "python3.11" / "site-packages"
    site.mkdir(parents=True)
    (site / "numpy-1.26.4.dist-info").mkdir()
    station.write_text('{"cameras": 1}')
    seen = [key()]
    assert key() == seen[0]
    for change in (
        lambda: (repo / "a.py").write_text("x = 2\n"),  # tracked, uncommitted
        lambda: (repo / "b.py").write_text("y = 1\n"),  # untracked
        lambda: (tmp_path / "target.txt").write_text("two"),  # a symlink's target
        lambda: station.write_text('{"cameras": 2}'),  # the lab station JSON
        lambda: (site / "numpy-1.26.4.dist-info").rename(site / "numpy-2.0.0.dist-info"),  # pip
        lambda: (env / "conda-meta" / "python-3.11.json").write_text("{}"),  # conda
        lambda: (env / "bin" / "python").write_text("interpreter 1"),
        lambda: _replace(env / "bin" / "python", "interpreter 2"),  # same path, new file
    ):
        change()
        seen.append(key())
    assert len(set(seen)) == len(seen)
    (repo / "robodojo" / "logs").mkdir(parents=True)
    (repo / "robodojo" / "logs" / "eva.log").write_text("noise")
    assert key() == seen[-1]  # logs do not count
    assert preflight.code_key(repo, tmp_path / "other-env", [station]) != seen[-1]


# ------------------------------------------------------------------ PICO


def _frame(seq, left="(-0.29,+0.87,-0.41)", right="(+0.24,+0.77,-0.49)"):
    return f"VR RX seq={seq} | rate=71.2Hz | dropped=0 | L={left} t=0.00 off | R={right} t=0.00 off "


CONNECTED = "2026-11-05 15:51:50,545 INFO eva.vr_webxr_node: WebXR connected session=abc remote=('127.0.0.1', 1)\n"


def test_controllers_must_be_tracked_in_the_new_session() -> None:
    assert preflight.controllers_tracked(CONNECTED + _frame(1) + "\r" + _frame(5) + "\r") == (True, "71.2 Hz", 5)
    # Frames written without a separator still count; the last one may be cut off.
    joined = CONNECTED + _frame(1) + _frame(5) + _frame(9)[:30]
    assert preflight.controllers_tracked(joined) == (True, "71.2 Hz", 5)
    done, detail, _ = preflight.controllers_tracked(_frame(1) + "\r" + _frame(5) + "\r")
    assert not done and "WebXR connected session" in detail  # an old headset's frames
    done, detail, _ = preflight.controllers_tracked(CONNECTED + _frame(1, left="invalid") + "\r" + _frame(2, left="invalid") + "\r")
    assert not done and "左手柄" in detail
    done, detail, _ = preflight.controllers_tracked(CONNECTED + _frame(3) + "\r" + _frame(3) + "\r")
    assert not done and "没有更新" in detail
    cut = CONNECTED + _frame(1) + "\r" + _frame(5).split("| R=")[0] + "\r"
    assert not preflight.controllers_tracked(cut)[0]  # a frame without the right controller
    gone = CONNECTED + _frame(1) + "\r" + _frame(5) + "\r" + CONNECTED.replace("connected", "disconnected") + "\n"
    assert not preflight.controllers_tracked(gone)[0]
    assert not preflight.controllers_tracked("")[0]


class _Feed:
    """webxr.log as it grows probe by probe, and EVA's view of the input."""

    def __init__(self, texts, age_ms=20.0):
        self.texts, self.age_ms, self.reads = list(texts), age_ms, 0

    def read(self, path, offset):
        self.reads += 1
        return self.texts[min(self.reads - 1, len(self.texts) - 1)]

    def status(self):
        return {"teleop": {"connected": True, "input_age_ms": self.age_ms}}


def _pico_connected(monkeypatch, capsys, tmp_path, feed, since=None):
    monkeypatch.setattr(preflight, "LOG_DIR", tmp_path)
    (tmp_path / "webxr.log").write_text("")
    monkeypatch.setattr(preflight, "read_from", feed.read)
    monkeypatch.setattr(preflight, "eva_status", feed.status)
    report = preflight.Report()
    preflight.check_pico_connected(report, since=since, timeout_s=0.3, period_s=0.01)
    return report, capsys.readouterr().out


def test_tracking_needs_frames_that_keep_arriving_and_fresh_eva_input(monkeypatch, capsys, tmp_path) -> None:
    """Codex 14: two old frames passed forever, and EVA's `connected` stays true on the
    bridge heartbeat (seen live: input_age_ms 4246417 with connected=true)."""
    growing = [CONNECTED + "".join(_frame(seq) + "\r" for seq in range(1, n + 2)) for n in range(1, 60)]
    report, out = _pico_connected(monkeypatch, capsys, tmp_path, _Feed(growing))
    assert report.failures == 0 and "EVA 输入延迟 20 ms" in out, out
    stalled = [CONNECTED + _frame(1) + "\r" + _frame(2) + "\r"]
    report, out = _pico_connected(monkeypatch, capsys, tmp_path, _Feed(stalled))
    assert report.failures == 0 and report.warnings == 1 and "没有继续更新" in out, out
    report, out = _pico_connected(monkeypatch, capsys, tmp_path, _Feed(growing, age_ms=4246417.0))
    assert report.failures == 0 and report.warnings == 1 and "4246417 ms 前" in out, out


def test_the_log_offset_from_before_the_page_opened_is_used(monkeypatch, tmp_path, capsys) -> None:
    """Codex 14: the offset was taken after open_pico.sh, so an early connect was missed."""
    asked = []
    feed = _Feed([CONNECTED + "".join(_frame(seq) + "\r" for seq in range(1, 9))])
    monkeypatch.setattr(preflight, "LOG_DIR", tmp_path)
    (tmp_path / "webxr.log").write_text("x" * 50)
    monkeypatch.setattr(preflight, "read_from", lambda path, offset: asked.append(offset) or feed.read(path, offset))
    monkeypatch.setattr(preflight, "eva_status", feed.status)
    preflight.check_pico_connected(preflight.Report(), since=7, timeout_s=0.05, period_s=0.01)
    assert set(asked) == {7}
    asked.clear()
    preflight.check_pico_connected(preflight.Report(), since=None, timeout_s=0.05, period_s=0.01)
    assert set(asked) == {50}
    assert preflight._since(["--since", "123"]) == 123 and preflight._since([]) is None
    capsys.readouterr()


def test_a_truncated_log_is_read_from_the_start(tmp_path) -> None:
    log = tmp_path / "webxr.log"
    log.write_text("x" * 100)
    assert preflight.read_from(log, 90) == "x" * 10
    log.write_text("new")
    assert preflight.read_from(log, 90) == "new"


def test_adb_device_states_are_parsed() -> None:
    out = "List of devices attached\nPA9410MGL5060088G\tdevice\nX\tunauthorized\n\n"
    assert preflight.parse_adb_devices(out) == [("PA9410MGL5060088G", "device"), ("X", "unauthorized")]


def _adb(devices="List of devices attached\nPA1\tdevice\n", wake=0, power=(0, "mWakefulness=Awake\n")):
    calls = []

    def run(argv, timeout):
        calls.append(list(argv))
        if argv[1] == "devices":
            return SimpleNamespace(returncode=0, stdout=devices, stderr="")
        if "keyevent" in argv:
            return SimpleNamespace(returncode=wake, stdout="", stderr="error: closed" if wake else "")
        return SimpleNamespace(returncode=power[0], stdout=power[1], stderr="")

    return run, calls


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        (dict(), None),
        (dict(wake=1), "唤醒失败(退出码 1): error: closed"),
        (dict(power=(1, "")), "读取电源状态失败"),
        (dict(power=(0, "")), "没有 mWakefulness"),
        (dict(power=(0, "mWakefulness=Asleep\n")), "在休眠"),
        (dict(devices="List of devices attached\nPA1\tunauthorized\n"), "unauthorized"),
    ],
)
def test_the_headset_must_be_affirmatively_awake(capsys, kwargs, expected) -> None:
    """Codex 13: failed adb commands with empty output passed as awake."""
    run, calls = _adb(**kwargs)
    report = preflight.Report()
    serial = preflight.check_pico(report, None, run=run)
    out = capsys.readouterr().out
    if expected is None:
        assert serial == "PA1" and report.failures == 0, out
        assert calls[1] == ["adb", "-s", "PA1", "shell", "input", "keyevent", "KEYCODE_WAKEUP"]
    else:
        assert serial is None and report.failures == 1 and expected in out, out


@pytest.mark.parametrize("code, ok", [(204, True), (401, False), (404, False), (200, False)])
def test_the_token_is_checked_on_the_auth_path(monkeypatch, tmp_path, capsys, code, ok) -> None:
    """Codex 13: '/' serves the page whatever the token."""
    asked = []
    monkeypatch.setenv("VR_TOKEN", "t-1")
    monkeypatch.setattr(preflight, "_get", lambda url, timeout=2.0: asked.append(url) or (code, b""))
    report = preflight.Report()
    assert preflight.check_webxr_token(report) is ok
    assert asked == ["http://127.0.0.1:43876/auth?token=t-1"]
    capsys.readouterr()


def test_a_check_that_crashes_stops_the_start(monkeypatch, capsys) -> None:
    def boom(report, args):
        raise RuntimeError("broken")

    monkeypatch.setitem(preflight.STAGES, "tests", ("x", boom))
    assert preflight.main(["tests"]) == 1
    assert "自检程序本身出错" in capsys.readouterr().out
    assert preflight.main(["no-such-stage"]) == 2


def test_the_eva_stage_also_rechecks_the_hardware_node(monkeypatch, capsys) -> None:
    """Codex 13: EVA receiving observations did not prove the arms and cameras were fine."""
    called = []
    monkeypatch.setattr(preflight, "check_eva", lambda report: called.append("eva"))
    monkeypatch.setattr(preflight, "check_node", lambda report: called.append("node") or report.fail("x", "y"))
    assert preflight.main(["eva"]) == 1
    assert called == ["eva", "node"]
    capsys.readouterr()


# ------------------------------------------------------------------ the launchers, run


def _stub(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/usr/bin/env bash\n" + textwrap.dedent(body))
    path.chmod(0o755)


def _sandbox(tmp_path: Path, preflight_exit: dict[str, int]) -> tuple[Path, dict[str, str]]:
    """A copy of robodojo/ whose env prefix holds stub python/eva/ss: nothing real runs,
    and the run/log directories are the copy's own."""
    root = tmp_path / "repo"
    (root / "robodojo").mkdir(parents=True)
    for name in ("env.sh", "start_stack.sh", "stop_stack.sh", "run_hardware.sh", "connect_pico.sh",
                 "start_real.sh", "stop_real.sh"):
        shutil.copy(ROOT / "robodojo" / name, root / "robodojo" / name)
    calls = tmp_path / "calls.log"
    codes = " ".join(f"[{stage}]={code}" for stage, code in preflight_exit.items())
    python = f"""
        echo "python $*" >>"{calls}"
        declare -A codes=({codes})
        if [[ "$1" == */preflight.py ]]; then exit "${{codes[$2]:-0}}"; fi
        if [[ "$1" == -c && "$2" == *secrets* ]]; then echo token; exit 0; fi
        # start_service's own SIGINT reset, by a real interpreter, then the "service"
        if [[ "$1" == -c ]]; then exec /usr/bin/python3 "$@"; fi
        for _ in $(seq 150); do sleep 0.2; done  # a "service": at most 30 s
    """
    env = tmp_path / "env"
    _stub(env / "bin" / "python", python)
    _stub(env / "bin" / "eva", "for _ in $(seq 150); do sleep 0.2; done\n")
    # Ports in $STUB_LISTEN listen, every other port is free and never starts listening.
    _stub(env / "bin" / "ss", 'for p in $STUB_LISTEN; do [[ "$*" == *":$p"* ]] && echo LISTEN; done; exit 0\n')
    _stub(root / "examples" / "hardware" / "arx_x5" / "run_fake.sh", "for _ in $(seq 150); do sleep 0.2; done\n")
    hw = tmp_path / "hw"
    _stub(hw / "bin" / "python", f'echo "hw-python $*" >>"{calls}"\nexit 0\n')
    (tmp_path / "sdk" / "bimanual").mkdir(parents=True)
    environ = {
        "PATH": f"{env / 'bin'}:/usr/bin:/bin", "HOME": str(tmp_path), "EVA_ENV_PREFIX": str(env),
        "HW_ENV_PREFIX": str(hw), "ARX_SDK_DIR": str(tmp_path / "sdk"), "START_TIMEOUT_S": "2",
    }
    return root, environ


@pytest.fixture()
def sandbox(tmp_path):
    """Whatever a launcher test (or a broken launcher) started in the sandbox is stopped."""
    yield tmp_path
    root = tmp_path / "repo" / "robodojo"
    if (root / "stop_stack.sh").exists():
        subprocess.run(["bash", str(root / "stop_stack.sh")], capture_output=True, timeout=30,
                       env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path),
                            "EVA_ENV_PREFIX": str(tmp_path / "env")})
    left = subprocess.run(["pgrep", "-f", str(tmp_path)], capture_output=True, text=True).stdout.split()
    for pid in left:
        subprocess.run(["kill", "-TERM", pid], capture_output=True)


def _calls(tmp_path: Path) -> list[str]:
    path = tmp_path / "calls.log"
    return path.read_text().splitlines() if path.exists() else []


def test_run_hardware_stops_before_the_sdk_when_the_self_check_fails(sandbox) -> None:
    tmp_path = sandbox
    root, environ = _sandbox(tmp_path, {"hardware": 1})
    result = subprocess.run(["bash", str(root / "robodojo" / "run_hardware.sh")], env=environ,
                            capture_output=True, text=True, timeout=30, input="yes\n")
    assert result.returncode == 1 and "the arms were not enabled" in result.stderr
    calls = _calls(tmp_path)
    assert len(calls) == 1 and calls[0].endswith("/robodojo/preflight.py hardware"), calls


def test_run_hardware_starts_the_node_without_asking(sandbox) -> None:
    """User, 2026-11-06: no "yes" prompt; every automatic check still runs first."""
    tmp_path = sandbox
    root, environ = _sandbox(tmp_path, {})
    result = subprocess.run(["bash", str(root / "robodojo" / "run_hardware.sh")], env=environ,
                            capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL)
    assert result.returncode == 0, result.stderr
    calls = _calls(tmp_path)
    assert calls[0].endswith("preflight.py hardware")
    assert calls[1].startswith("hw-python -c import bimanual")
    assert "node.py" in calls[2] and "--arm-type 0" in calls[2], calls


def _live_session(*argv: str) -> subprocess.Popen:
    """A stand-in process leading its own session, killed by SIGINT like the node."""
    return subprocess.Popen(["/usr/bin/python3", "-c", "import time; time.sleep(30)", *argv],
                            start_new_session=True)


def test_start_real_refuses_when_a_node_or_the_stack_is_already_running(sandbox) -> None:
    tmp_path = sandbox
    root, environ = _sandbox(tmp_path, {})
    run = root / "robodojo" / "run"
    run.mkdir(parents=True)
    other = _live_session("x")
    try:
        for name in ("hardware", "eva"):
            for stale in run.glob("*.pid"):
                stale.unlink()
            (run / f"{name}.pid").write_text(f"{other.pid}\n")
            result = subprocess.run(["bash", str(root / "robodojo" / "start_real.sh")], env=environ,
                                    capture_output=True, text=True, timeout=30)
            assert result.returncode == 1 and "already running" in result.stderr, (name, result.stderr)
            assert _calls(tmp_path) == []  # not even the self-check started
    finally:
        other.kill()
        other.wait()


def test_start_real_stops_after_a_node_that_exited_and_starts_no_services(sandbox) -> None:
    tmp_path = sandbox
    root, environ = _sandbox(tmp_path, {"wait-node": 1})
    result = subprocess.run(["bash", str(root / "robodojo" / "start_real.sh")], env=environ,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 1 and "没有启动成功" in result.stderr, result.stderr
    calls = _calls(tmp_path)
    assert any(c.endswith("preflight.py hardware") for c in calls)
    assert any("preflight.py wait-node" in c for c in calls)
    assert not any("preflight.py stack" in c or "vr_webxr" in c for c in calls), calls
    assert not (root / "robodojo" / "run" / "hardware.pid").exists()


def test_start_real_never_stops_a_node_that_may_hold_the_arms(sandbox) -> None:
    """MANUAL INTERVENTION / timeout: the node keeps holding (stopping = damping)."""
    tmp_path = sandbox
    root, environ = _sandbox(tmp_path, {"wait-node": 1})
    calls = tmp_path / "calls.log"
    _stub(Path(environ["HW_ENV_PREFIX"]) / "bin" / "python",
          f'echo "hw-python $*" >>"{calls}"\n[[ "$*" == *node.py* ]] && sleep 30\nexit 0\n')
    result = subprocess.run(["bash", str(root / "robodojo" / "start_real.sh")], env=environ,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 1 and "stop_real.sh --force" in result.stderr, result.stderr
    pid = int((root / "robodojo" / "run" / "hardware.pid").read_text())
    os.kill(pid, 0)  # still running
    assert not any("preflight.py stack" in c for c in _calls(tmp_path))


def _stop_real(root, environ, *args):
    return subprocess.run(["bash", str(root / "robodojo" / "stop_real.sh"), *args], env=environ,
                          capture_output=True, text=True, timeout=60)


@pytest.mark.parametrize("at_home, args, stopped", [
    (1, (), False),           # off HOME: refused, nothing stopped
    (0, (), True),            # at HOME: stack, then the node
    (1, ("--force",), True),  # forced: no HOME check at all
])
def test_stop_real_stops_the_node_only_at_home_or_forced(sandbox, at_home, args, stopped) -> None:
    tmp_path = sandbox
    root, environ = _sandbox(tmp_path, {"at-home": at_home})
    run = root / "robodojo" / "run"
    run.mkdir(parents=True)
    node = _live_session("examples/hardware/arx_x5/node.py")
    try:
        (run / "hardware.pid").write_text(f"{node.pid}\n")
        result = _stop_real(root, environ, *args)
        if stopped:
            assert result.returncode == 0, result.stdout + result.stderr
            assert node.wait(timeout=10) != 0 and not (run / "hardware.pid").exists()
        else:
            assert result.returncode == 1 and "先在 EVA 里 HOME" in result.stdout, result.stdout
            assert node.poll() is None and (run / "hardware.pid").exists()
        checked = [c for c in _calls(tmp_path) if "preflight.py at-home" in c]
        assert checked == ([] if args else [checked[0]]) and (args or checked[0].endswith(f"at-home {node.pid}"))
    finally:
        node.kill()
        node.wait()


def test_stop_real_ignores_a_pid_file_of_an_unrelated_process(sandbox) -> None:
    tmp_path = sandbox
    root, environ = _sandbox(tmp_path, {})
    run = root / "robodojo" / "run"
    run.mkdir(parents=True)
    other = _live_session("not-the-node")
    try:
        (run / "hardware.pid").write_text(f"{other.pid}\n")
        result = _stop_real(root, environ, "--force")
        assert other.poll() is None  # never signalled
        assert "stale pid file" in result.stdout and not (run / "hardware.pid").exists()
    finally:
        other.kill()
        other.wait()


@pytest.mark.parametrize("stage", ["tests", "stack"])
def test_start_stack_starts_nothing_when_the_self_check_fails(sandbox, stage) -> None:
    tmp_path = sandbox
    root, environ = _sandbox(tmp_path, {stage: 1})
    mode = "fake" if stage == "tests" else "real"
    environ["STUB_LISTEN"] = "5555 5556"  # a hardware node is up: only the check can stop it
    result = subprocess.run(["bash", str(root / "robodojo" / "start_stack.sh"), mode], env=environ,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 1
    assert not list((root / "robodojo" / "run").glob("*.pid"))
    assert not any("vr_webxr" in call or "bin/eva" in call for call in _calls(tmp_path))


def test_start_stack_cleans_up_when_startup_times_out(sandbox) -> None:
    """Codex 13: the timeout path exited with the services still running."""
    tmp_path = sandbox
    root, environ = _sandbox(tmp_path, {})
    result = subprocess.run(["bash", str(root / "robodojo" / "start_stack.sh"), "fake"], env=environ,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 1 and "Timed out waiting for port 43876" in result.stderr
    run = root / "robodojo" / "run"
    assert not list(run.glob("*.pid")) and not (run / "vr_token").exists()
    started = [c for c in _calls(tmp_path) if "vr_webxr/node.py" in c]
    assert started, _calls(tmp_path)  # the services really were started
    leftovers = subprocess.run(["pgrep", "-f", str(tmp_path)], capture_output=True, text=True)
    assert leftovers.stdout.strip() == "", leftovers.stdout


def test_connect_pico_stops_when_the_headset_check_fails(sandbox) -> None:
    tmp_path = sandbox
    root, environ = _sandbox(tmp_path, {"pico": 1})
    _stub(Path(environ["EVA_ENV_PREFIX"]) / "bin" / "adb", "exit 0\n")
    environ["VR_TOKEN"] = "t"
    _stub(root / "examples" / "input_sources" / "vr_webxr" / "open_pico.sh",
          f'echo "open_pico $*" >>"{tmp_path / "calls.log"}"\n')
    result = subprocess.run(["bash", str(root / "robodojo" / "connect_pico.sh")], env=environ,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 1
    assert not any(call.startswith("open_pico") for call in _calls(tmp_path))


def test_connect_pico_takes_the_log_offset_before_opening_the_page(sandbox) -> None:
    tmp_path = sandbox
    root, environ = _sandbox(tmp_path, {})
    _stub(Path(environ["EVA_ENV_PREFIX"]) / "bin" / "adb", "exit 0\n")
    environ["VR_TOKEN"] = "t"
    log = root / "robodojo" / "logs" / "webxr.log"
    log.parent.mkdir(parents=True)
    log.write_text("before\n")
    _stub(root / "examples" / "input_sources" / "vr_webxr" / "open_pico.sh",
          f'echo "open_pico $*" >>"{tmp_path / "calls.log"}"\necho "page connected" >>"{log}"\n')
    result = subprocess.run(["bash", str(root / "robodojo" / "connect_pico.sh")], env=environ,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    calls = _calls(tmp_path)
    order = [c.split()[0] if c.startswith("open_pico") else c.split()[-3:] for c in calls]
    assert order[0][-1] == "pico" and calls[1].startswith("open_pico")
    assert calls[2].endswith(f"preflight.py pico-connected --since {len('before') + 1}"), calls


def test_the_pico_connected_stage_passes_the_offset_on(monkeypatch, capsys) -> None:
    seen = []
    monkeypatch.setattr(preflight, "check_pico_connected", lambda report, since: seen.append(since))
    assert preflight.main(["pico-connected", "--since", "42"]) == 0
    assert preflight.main(["pico-connected"]) == 0
    assert seen == [42, None]
    capsys.readouterr()


def test_an_auto_home_in_progress_or_refused_is_named(capsys, tmp_path) -> None:
    moving = (2, "ARX X5 auto HOME: moving ['right_arm'] to HOME over 9.4 s (largest joint "
                 "change 30.0 deg); Ctrl+C holds the arms where they are")
    report, out = _check_node(capsys, tmp_path, _run_log(GOOD[0], moving))
    assert report.failures == 1 and "正在自动回零" in out
    refused = (3, "MANUAL INTERVENTION: Automatic HOME refused, the arms hold where they are: "
                  "right_arm: a key point would be 0.0120 m below the table clearance. The arms "
                  "are held in place. Support both arms")
    report, out = _check_node(capsys, tmp_path, _run_log(GOOD[0], moving, refused))
    assert report.failures == 1 and "需要人工处理" in out
    assert "0.0120 m below the table clearance" in out and "Support both" not in out



# ------------------------------------------------------------------ start_real / stop_real stages

HOME = {"left_arm": (90.0, 0.2, 0.5, -3.2, 0.9, -1.1), "right_arm": (-90.0, 0.3, 0.3, -5.4, -1.5, -4.1)}


def _status_with_joints(left, right) -> str:
    fmt = lambda q: ",".join(f"{v:.1f}" for v in q)  # noqa: E731
    return STATUS_OK + f" joints_deg=[left_arm=({fmt(left)}) right_arm=({fmt(right)})]"


def test_joints_are_read_from_the_status_line() -> None:
    status = _status_with_joints(HOME["left_arm"], HOME["right_arm"])
    assert preflight.joints_deg(status)["right_arm"][0] == -90.0
    assert preflight.home_problems(status, HOME) == []
    assert preflight.parse_status(status)["obs_hz"] == 30.0  # the joints do not break the rest


def test_stop_needs_both_arms_within_5_deg_of_home_in_a_fresh_status(capsys, tmp_path) -> None:
    log = tmp_path / "hardware.log"
    off = list(HOME["right_arm"])
    off[1] += 7.0
    cases = [
        (_status_with_joints(HOME["left_arm"], HOME["right_arm"]), EPOCH + 6, None),
        (_status_with_joints(HOME["left_arm"], [v + 4.0 for v in HOME["right_arm"]]), EPOCH + 6, None),
        (_status_with_joints(HOME["left_arm"], off), EPOCH + 6, "右臂: J2 离零位 7.0°"),
        (STATUS_OK, EPOCH + 6, "左臂: 状态里没有关节角"),
        (_status_with_joints(HOME["left_arm"], HOME["right_arm"]), EPOCH + 60, "无法确认"),
    ]
    for status, now, expected in cases:
        log.write_text(_run_log(*GOOD[:3], (5, status)))
        report = preflight.Report()
        preflight.check_at_home(report, PID, now=now, log=log, home=HOME)
        out = capsys.readouterr().out
        if expected is None:
            assert report.failures == 0, out
        else:
            assert report.failures == 1 and expected in out and "--force" in out, out
    report = preflight.Report()
    preflight.check_at_home(report, 999, now=EPOCH + 6, log=log, home=HOME)  # another pid's log
    assert report.failures == 1
    capsys.readouterr()


def _wait(tmp_path, text, *, alive=True, ticks=5, **kwargs):
    log = tmp_path / "hardware.log"
    log.write_text(text)
    clock = iter(range(0, 10_000, 10))
    report = preflight.Report()
    preflight.wait_node(report, PID, log=log, alive=lambda pid: alive, clock=lambda: next(clock),
                        sleep=lambda s: None, **kwargs)
    return report


def test_wait_node_passes_only_on_home_verified_by_this_pid(capsys, tmp_path) -> None:
    assert _wait(tmp_path, _run_log(*GOOD)).failures == 0
    assert _wait(tmp_path, _run_log(*GOOD, pid=PID + 1), alive=False).failures == 1
    moving = (2, "ARX X5 auto HOME: moving ['right_arm'] to HOME")
    refused = (3, "MANUAL INTERVENTION: Automatic HOME refused: right_arm blocked. The arms are held")
    report = _wait(tmp_path, _run_log(GOOD[0], moving, refused))
    out = capsys.readouterr().out
    assert report.failures == 1 and "right_arm blocked" in out and "stop_real.sh --force" in out
    assert _wait(tmp_path, _run_log(*FAILED)).failures == 1
    # Started but never verified: a timeout, not a pass; never started and gone: a failure.
    report = _wait(tmp_path, _run_log(GOOD[0], moving), ready_timeout_s=50)
    assert report.failures == 1 and "仍未确认零位" in capsys.readouterr().out
    report = _wait(tmp_path, "", alive=False)
    assert report.failures == 1 and "已退出" in capsys.readouterr().out
    report = _wait(tmp_path, "", start_timeout_s=50)
    assert report.failures == 1 and "没有启动" in capsys.readouterr().out


def test_the_new_stages_need_a_pid(capsys) -> None:
    for stage in ("wait-node", "at-home"):
        assert preflight.main([stage]) == 1
    assert "需要硬件节点的 pid" in capsys.readouterr().out


STATUS_WARMING = (
    "Hardware status: arms=[left_arm=online right_arm=online] "
    "cameras=[cam_high=online cam_left_wrist=online(age=0.0s) cam_right_wrist=online] "
    "rates=[obs=0.5Hz actions=0.0Hz]"
)


def test_wait_node_waits_for_cameras_and_observations_after_home(capsys, tmp_path) -> None:
    """2026-11-06 19:02:25: HOME verified, the first status had two cameras without a
    frame yet and obs 0.5 Hz; start_stack's check read it and stopped. One second later
    everything was fine. wait-node now waits for a healthy status."""
    verified = GOOD[:3]
    assert _wait(tmp_path, _run_log(*verified, (5, STATUS_WARMING), (6, STATUS_OK))).failures == 0
    report = _wait(tmp_path, _run_log(*verified, (5, STATUS_WARMING)), warmup_s=50)
    out = capsys.readouterr().out
    assert report.failures == 1 and "状态仍不正常" in out and "观测发布 0.5 Hz" in out


def test_start_real_resumes_with_the_node_it_started(sandbox) -> None:
    """A re-run after a later step failed reuses the running node: no second self-check
    or connection, and a failure after that still never stops it."""
    tmp_path = sandbox
    root, environ = _sandbox(tmp_path, {"stack": 1})
    run = root / "robodojo" / "run"
    run.mkdir(parents=True)
    node = _live_session("examples/hardware/arx_x5/node.py")
    try:
        (run / "hardware.pid").write_text(f"{node.pid}\n")
        environ["STUB_LISTEN"] = "5555 5556"
        result = subprocess.run(["bash", str(root / "robodojo" / "start_real.sh")], env=environ,
                                capture_output=True, text=True, timeout=60)
        assert result.returncode == 1 and "遥操作服务没有启动" in result.stderr, result.stderr
        assert "已在运行" in result.stdout
        calls = _calls(tmp_path)
        assert not any(c.endswith("preflight.py hardware") for c in calls), calls
        assert any(c.endswith(f"preflight.py wait-node {node.pid}") for c in calls), calls
        assert any(c.endswith("preflight.py stack") for c in calls), calls
        assert node.poll() is None  # still holding
        assert "cd ~/arx-x5-teleop && bash robodojo/start_real.sh" in result.stderr
    finally:
        node.kill()
        node.wait()


# ------------------------------------------------------------------ power loss (2026-11-06)

LOW_VOLTAGE = ("Hardware status: arms=[left_arm=fault(电机故障: 关节 joint1 (CAN ID 1) 故障码 0x4 (电压过低)) "
               "right_arm=fault(电机故障: 关节 joint1 (CAN ID 1) 故障码 0x4 (电压过低))] "
               "cameras=[cam_high=online(age=0.0s) cam_left_wrist=online(age=0.0s) cam_right_wrist=online(age=0.0s)] "
               "rates=[obs=30.0Hz actions=0.0Hz]")


def test_a_low_voltage_fault_is_explained_as_a_power_loss_with_the_recovery() -> None:
    problems = preflight.status_problems(LOW_VOLTAGE, ["left_arm", "right_arm"], [])
    hints = [p for p in problems if "掉电" in p]
    assert len(hints) == 1  # once, not per arm
    assert "stop_real.sh --force" in hints[0] and "check_hw.sh" in hints[0] and "start_real.sh" in hints[0]
    assert any("过热" in h for h in preflight.fault_hints("故障码 0x1 (电机过热)"))
    assert preflight.fault_hints("online") == []


def test_the_last_run_reports_a_power_loss_and_lost_cameras(capsys, tmp_path) -> None:
    log = tmp_path / "hardware.log"
    log.write_text(_run_log(*GOOD, (60, LOW_VOLTAGE),
                            (90, "examples.hardware.arx_x5.camera: RealSense camera cam_left_wrist stopped; "
                                 "retrying in 5.0 s: No device connected")))
    session = preflight.parse_node_session(log.read_text())
    assert session.power_loss_at == pytest.approx(EPOCH + 60, abs=2)
    assert session.cameras_lost == ["cam_left_wrist"]
    report = preflight.Report()
    preflight.check_last_run(report, log=log)
    out = capsys.readouterr().out
    assert report.failures == 0 and report.warnings == 2
    assert "机械臂掉电" in out and "cam_left_wrist" in out
    log.write_text(_run_log(*GOOD))
    report = preflight.Report()
    preflight.check_last_run(report, log=log)
    assert report.warnings == 0 and "没有掉电" in capsys.readouterr().out


def test_diagnose_is_read_only_and_allows_bus_traffic_while_the_node_runs(monkeypatch, capsys) -> None:
    calls = []
    monkeypatch.setattr(preflight, "node_pids", lambda procs: [PID])
    monkeypatch.setattr(preflight, "processes", lambda: [])
    monkeypatch.setattr(preflight, "check_conflicts", lambda r, allow_node: calls.append(("conflicts", allow_node)))
    monkeypatch.setattr(preflight, "check_can", lambda r, idle_required=True: calls.append(("can", idle_required)))
    monkeypatch.setattr(preflight, "check_cameras", lambda r: calls.append(("cameras",)))
    monkeypatch.setattr(preflight, "check_node", lambda r: calls.append(("node",)))
    monkeypatch.setattr(preflight, "check_pico", lambda r, serial: calls.append(("pico",)))
    assert preflight.main(["diagnose"]) == 0
    assert ("conflicts", True) in calls and ("can", False) in calls and ("node",) in calls
    monkeypatch.setattr(preflight, "node_pids", lambda procs: [])
    monkeypatch.setattr(preflight, "check_last_run", lambda r: calls.append(("last",)))
    calls.clear()
    assert preflight.main(["diagnose"]) == 0
    assert ("can", True) in calls and ("last",) in calls and ("node",) not in calls
    capsys.readouterr()


def test_check_hw_script_runs_the_diagnosis_and_gives_the_recovery_steps() -> None:
    text = (ROOT / "robodojo" / "check_hw.sh").read_text()
    assert 'preflight.py" diagnose' in text
    for step in ("stop_real.sh --force", "setup_arx_can.sh --up-only", "check_hw.sh", "start_real.sh"):
        assert step in text, step
    for forbidden in ("bimanual", "slcand -", "ip link set", "run_hardware.sh"):
        assert forbidden not in text.split("set -uo pipefail", 1)[1], forbidden


def test_can_module_not_loaded_after_reboot_means_no_socket(tmp_path) -> None:
    """2026-11-07: after a reboot can.ko is not loaded yet, /proc/net/can is missing; that is
    not a failure (no process can have a CAN socket). Missing rcvlist with the module loaded is."""
    proc, module = tmp_path / "proc_net_can", tmp_path / "sys_module_can"
    assert preflight.can_listeners(proc, module) == ({}, True)
    module.mkdir()
    assert preflight.can_listeners(proc, module) == ({}, False)
    proc.mkdir()
    (proc / "rcvlist_all").write_text(
        "receive list 'rx_all':\n  device   can_id   can_mask      function          userdata       matches  ident\n"
        "   can1      000    00000000  0000000000000000  0000000000000000         0  raw\n")
    counts, readable = preflight.can_listeners(proc, module)
    assert readable and counts.get("can1") == 1


def test_a_run_appended_to_an_unfinished_line_keeps_its_own_clock() -> None:
    """2026-11-07: the run before a power loss died mid-line (no newline); the next run's
    start record was glued to that line, its time offset came from the old stamp, and
    the fresh status read as 17329 s in the future."""
    old = _run_log((5, LOW_VOLTAGE), pid=PID + 1, start=EPOCH - 5 * 3600).rstrip("\n")[:-40]  # cut mid-line
    new = _run_log(*GOOD)
    session = preflight.parse_node_session(old + new, pid=PID)
    assert session.started and session.verified
    assert session.started_at == pytest.approx(EPOCH)
    assert session.status_time == pytest.approx(EPOCH + 5, abs=0.01)
    assert session.power_loss_at is None  # the old run's fault is not this run's


def test_run_hardware_starts_the_log_on_a_new_line() -> None:
    text = (ROOT / "robodojo" / "run_hardware.sh").read_text(encoding="utf-8")
    guard, tee = text.index('tail -c 1 "$ROBODOJO_LOG_DIR/hardware.log"'), text.index("exec tee -a")
    assert guard < tee
