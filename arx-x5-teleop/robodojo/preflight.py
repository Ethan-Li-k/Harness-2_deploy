#!/usr/bin/env python3
"""Robodojo start-up self-check. It never loads the ARX SDK, never sends on a CAN bus and
never sends a command to an arm, so anyone may run it, also while the arms are on.

    python robodojo/preflight.py tests [--force]   offline software tests (cached per code)
    python robodojo/preflight.py hardware          run_hardware.sh, before enabling the arms
    python robodojo/preflight.py stack             start_stack.sh real, before the services
    python robodojo/preflight.py eva               start_stack.sh real, after EVA is up
    python robodojo/preflight.py pico [SERIAL]     connect_pico.sh, before opening the page
    python robodojo/preflight.py pico-connected [--since BYTES]
                                                   connect_pico.sh, after opening the page
    python robodojo/preflight.py wait-node PID     start_real.sh: wait for HOME verified
    python robodojo/preflight.py at-home PID       stop_real.sh: both arms within 5 deg of HOME
    python robodojo/preflight.py diagnose          check_hw.sh: read-only connection diagnosis
                                                   (power loss, CAN, cameras, node, headset)

Each check prints [通过] / [失败] / [注意] with the concrete reason and what to do.
Exit status 1 if anything failed: the calling script then stops.

What it does besides reading (none of it reaches an arm): `tests` runs the offline test
suite (pytest writes temporary files) and writes robodojo/run/tests_passed.json; the CAN
check listens with candump for 0.5 s per bus; `pico` may start the adb server and sends
a wake-up key to the headset; the token check asks the WebXR node's /auth path.

What it cannot see: a program that only transmits on CAN and is not recognisable by its
name or by the ARX SDK files it maps, and other users' processes beyond their command
line. The tty age check uses the tty's ctime, which a later chmod also moves (that fails
safe: it reports a stale slcand that is not).
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

ROBODOJO_DIR = Path(__file__).resolve().parent
REPO_DIR = ROBODOJO_DIR.parent
LAB_DIR = Path(os.environ.get("ROBODOJO_LAB_DIR", str(Path.home() / "Robodojo")))
RUN_DIR = Path(os.environ.get("ROBODOJO_RUN_DIR", str(ROBODOJO_DIR / "run")))
LOG_DIR = Path(os.environ.get("ROBODOJO_LOG_DIR", str(ROBODOJO_DIR / "logs")))
SETUP_CAN = LAB_DIR / "scripts" / "setup_arx_can.sh"
STATION_JSON = LAB_DIR / "physrsi_real" / "config.json"  # the station tests compare it
TESTS_STAMP = RUN_DIR / "tests_passed.json"
ARM_NAMES = {"left_arm": "左臂", "right_arm": "右臂"}
CAMERA_NAMES = {"cam_high": "第三视角", "cam_left_wrist": "左腕", "cam_right_wrist": "右腕"}
NODE_SCRIPT = "examples/hardware/arx_x5/node.py"
# Programs that drive the arms, matched against what a process runs (the script or -m
# module of an interpreter, the executable otherwise), never against its arguments.
CONTROLLER_PATTERNS = (
    NODE_SCRIPT,
    "physrsi_real",
    "arx_readonly_check",
    "arx_keyboard_teleop",
    "single_arm_demo",
    "dual_arm_demo",
    "bimanual_demo",
    "arx_v",
)
SHELLS = ("sh", "bash", "dash", "zsh")
TEST_TIMEOUT_S = 600
SLCAND_STALE_SLACK_S = 0.5
STATUS_MAX_AGE_S = 5.0
CLOCK_SLACK_S = 2.0
MIN_OBS_HZ = 25.0
MAX_IMAGE_AGE_S = 1.0
MAX_INPUT_AGE_MS = 500.0
UP_FLAG = 0x1


@dataclasses.dataclass
class Report:
    failures: int = 0
    warnings: int = 0

    def ok(self, title: str, detail: str = "") -> None:
        _say("通过", title, detail)

    def fail(self, title: str, detail: str, fix: str = "") -> None:
        self.failures += 1
        _say("失败", title, detail, fix)

    def warn(self, title: str, detail: str, fix: str = "") -> None:
        self.warnings += 1
        _say("注意", title, detail, fix)


def _say(tag: str, title: str, detail: str, fix: str = "") -> None:
    line = f"  [{tag}] {title}"
    if detail:
        line += f": {detail}"
    print(line, flush=True)
    for number, part in enumerate(fix.splitlines()):
        print(("         处理: " if number == 0 else "               ") + part, flush=True)


def _run(argv: Sequence[str], timeout: float) -> subprocess.CompletedProcess:
    return subprocess.run(list(argv), capture_output=True, text=True, timeout=timeout)


# ------------------------------------------------------------------------- software tests


def source_files(repo: Path) -> list[Path]:
    """Tracked and untracked (not ignored) files: what the tests actually test."""
    out = subprocess.run(
        ["git", "-C", str(repo), "ls-files", "-z", "-co", "--exclude-standard"],
        check=True, capture_output=True,
    ).stdout
    skip = ("robodojo/logs/", "robodojo/run/", "robodojo/.cache/")
    names = sorted({n for n in out.decode().split("\0") if n and not n.startswith(skip)})
    return [repo / n for n in names]


def _hash_path(digest, path: Path) -> None:
    if path.is_symlink():
        digest.update(b"link:" + os.readlink(path).encode() + b"\0")
    if path.is_file():  # a symlink to a file: its target's content too
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    else:  # deleted but still tracked, a submodule directory, a dangling link
        digest.update(b"<not a file>")


def installed_packages(env_prefix: Path) -> list[str]:
    """What the test env has installed: conda records and pip dist-info names (versions)."""
    names = [f"conda:{p.name}" for p in (env_prefix / "conda-meta").glob("*.json")]
    for site in env_prefix.glob("lib/python*/site-packages"):
        names += [f"pip:{p.name}" for p in site.iterdir()
                  if p.name.endswith((".dist-info", ".egg-info", ".egg-link", ".pth"))]
    return sorted(names)


def code_key(repo: Path, env_prefix: Path | None, extra: Sequence[Path] = ()) -> str:
    """Hash of every source file, the external files the tests read, the test env's
    interpreter and its installed packages."""
    digest = hashlib.sha256()
    for path in source_files(repo):
        digest.update(str(path.relative_to(repo)).encode() + b"\0")
        _hash_path(digest, path)
    for path in extra:
        digest.update(str(path).encode() + b"\0")
        _hash_path(digest, path)
    if env_prefix is not None:
        python = (env_prefix / "bin" / "python").resolve()
        try:  # replaced in place: same path, another file
            info = python.stat()
            identity = f"{info.st_size}:{info.st_mtime_ns}:{info.st_ino}"
        except OSError:
            identity = "<missing>"
        digest.update(f"env:{env_prefix.resolve()}\0python:{python}:{identity}\0".encode())
        digest.update("\n".join(installed_packages(env_prefix)).encode())
    return digest.hexdigest()


def parse_pytest(output: str) -> tuple[int, int, list[str]]:
    """(passed, failed + errors, FAILED/ERROR lines) from pytest output."""
    passed = failed = 0
    for count, kind in re.findall(r"(\d+) (passed|failed|errors?)\b", output):
        if kind == "passed":
            passed = max(passed, int(count))
        else:
            failed += int(count)
    lines = [line.strip() for line in output.splitlines() if line.startswith(("FAILED ", "ERROR "))]
    return passed, failed, lines


# Kernel taint flag D (bit 7): the kernel oopsed since boot (Documentation/admin-guide/tainted-kernels).
TAINT_DIED = 1 << 7
TAINTED_FILE = Path("/proc/sys/kernel/tainted")
# Exit codes of a process killed by a signal, as bash reports them (128 + signal).
CRASH_SIGNALS = {4: "SIGILL", 6: "SIGABRT", 7: "SIGBUS", 8: "SIGFPE", 11: "SIGSEGV"}


def kernel_oops(tainted: Path = TAINTED_FILE,
                run: Callable[[Sequence[str], float], subprocess.CompletedProcess] | None = None) -> str | None:
    """None, or what the kernel log says about an oops since boot.

    2026-11-15: 4 min after boot the kernel oopsed in its page-fault path ("kernel tried to
    execute NX-protected page"); afterwards the offline tests segfaulted twice, while the same
    tests pass on a clean boot. After an oops kernel memory may be corrupt: anything can crash.
    """
    try:
        value = int(tainted.read_text().strip())
    except (OSError, ValueError):
        return None
    if not value & TAINT_DIED:
        return None
    run = run or _run
    try:
        out = run(["journalctl", "-k", "-b", "--no-pager", "-o", "short-iso"], 10.0).stdout
    except (OSError, subprocess.TimeoutExpired):
        out = ""
    keys = ("Oops", "BUG:", "general protection fault", "kernel tried to execute", "Bad rss-counter")
    hits = [line for line in out.splitlines() if any(key in line for key in keys)]
    if not hits:
        return "内核本次开机后出过错(/proc/sys/kernel/tainted 含 D 标志)"
    first = hits[0]
    stamp, _, text = first.partition(" kernel: ")
    when = stamp.split(" ")[0] if stamp else ""
    return f"{when} {text.strip() or first.strip()}".strip()


def crash_location(output: str) -> str:
    """The innermost test frame of pytest's faulthandler dump ("Fatal Python error"), if any."""
    block = output.split("Fatal Python error", 1)
    if len(block) < 2:
        return ""
    frames = [line.strip() for line in block[1].splitlines() if line.strip().startswith('File "')]
    tests = [frame for frame in frames if "/tests/" in frame]
    return (tests or frames or [""])[0]


def check_kernel(report: Report) -> None:
    title = "内核状态"
    oops = kernel_oops()
    if oops is None:
        report.ok(title, "本次开机后内核没有出过错")
        return
    report.fail(
        title,
        f"本次开机后内核出过错: {oops}",
        "内核内存可能已经损坏,之后任何程序(包括硬件节点)都可能随机崩溃,不能上真机。\n"
        "先重启电脑,再重新运行启动脚本。\n"
        "重启后如果还出现:做内存检测(memtest86+),并检查 NVIDIA 驱动(内核模块和用户态版本不一致)。",
    )


def check_tests(report: Report, *, force: bool = False) -> None:
    title = "离线软件测试(robodojo/verify.sh)"
    env_prefix = Path(os.environ.get("EVA_ENV_PREFIX", ""))
    key = code_key(REPO_DIR, env_prefix if env_prefix.name else None, [STATION_JSON])
    if not force and TESTS_STAMP.is_file():
        try:
            stamp = json.loads(TESTS_STAMP.read_text())
        except (OSError, ValueError):
            stamp = {}
        if stamp.get("key") == key:
            report.ok(title, f"{stamp.get('passed', '?')} 项通过,代码、测试环境和工位配置与 "
                      f"{stamp.get('when', '?')} 测过的完全一致,不重跑")
            return
    print(f"  [....] {title}: 代码有改动或从未测过,正在运行(约 1 分钟)...", flush=True)
    started = time.monotonic()
    try:
        result = subprocess.run(
            ["bash", str(ROBODOJO_DIR / "verify.sh"), "-p", "no:cacheprovider", "-rfE", "--tb=line"],
            cwd=REPO_DIR, capture_output=True, text=True, timeout=TEST_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        TESTS_STAMP.unlink(missing_ok=True)
        report.fail(title, f"{TEST_TIMEOUT_S} s 内没有跑完", "单独运行 cd ~/arx-x5-teleop && bash robodojo/verify.sh 看卡在哪")
        return
    output = result.stdout + result.stderr
    passed, failed, lines = parse_pytest(output)
    if result.returncode == 0 and failed == 0:
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        TESTS_STAMP.write_text(json.dumps({
            "key": key, "passed": passed, "when": dt.datetime.now().strftime("%m-%d %H:%M"),
        }))
        report.ok(title, f"{passed} 项通过,用时 {time.monotonic() - started:.0f} s")
        return
    TESTS_STAMP.unlink(missing_ok=True)
    signal_name = CRASH_SIGNALS.get(-result.returncode) or CRASH_SIGNALS.get(result.returncode - 128)
    if signal_name:
        where = crash_location(output)
        oops = kernel_oops()
        detail = f"测试进程崩溃({signal_name},退出码 {result.returncode}),不是测试没通过"
        if where:
            detail += f";崩溃位置 {where}"
        if oops:
            fix = (f"本次开机后内核出过错: {oops}\n内核内存可能已经损坏,程序会随机崩溃,不能上真机。"
                   "先重启电脑再运行启动脚本;重启后还出现就做内存检测(memtest86+)并检查 NVIDIA 驱动。")
        else:
            fix = ("再运行一次启动脚本;同一位置反复崩溃就把这段输出发给维护者。\n"
                   "完整输出: cd ~/arx-x5-teleop && bash robodojo/verify.sh")
        report.fail(f"{title}", detail, fix)
        return
    tail = output.strip().splitlines()[-3:]
    shown = "\n".join(lines[:12] or tail or ["(没有输出)"])
    report.fail(
        title,
        f"{failed} 项失败、{passed} 项通过(退出码 {result.returncode})",
        "代码或环境有问题,修好之前不要上真机。失败的测试:\n" + shown
        + "\n完整输出: cd ~/arx-x5-teleop && bash robodojo/verify.sh",
    )


# ------------------------------------------------------------------------- processes


def processes() -> list[tuple[int, list[str]]]:
    out = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            argv = (entry / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        argv = [a.decode(errors="replace") for a in argv if a]
        if argv:
            out.append((int(entry.name), argv))
    return out


def _is_python(argv: Sequence[str]) -> bool:
    return Path(argv[0]).name.startswith("python")


def program_of(argv: Sequence[str]) -> str:
    """What a process runs: an interpreter's script or -m module, else the executable."""
    name = Path(argv[0]).name
    python = name.startswith("python")
    if not python and name not in SHELLS:
        return argv[0]
    args = list(argv[1:])
    index = 0
    while index < len(args):
        arg = args[index]
        if arg == "-m" and python:
            return args[index + 1] if index + 1 < len(args) else arg
        if arg.startswith("-m") and python and len(arg) > 2:
            return arg[2:]
        if arg == "-c":  # Python code may import a controller; a shell's children show up
            return "-c " + (args[index + 1] if index + 1 < len(args) else "") if python else argv[0]
        if python and arg in ("-X", "-W", "-Q"):
            index += 2
            continue
        if arg == "--" or not arg.startswith("-"):
            if arg == "--":
                index += 1
            return args[index] if index < len(args) else argv[0]
        index += 1
    return argv[0]


def node_pids(procs: Iterable[tuple[int, list[str]]]) -> list[int]:
    return sorted(pid for pid, argv in procs
                  if _is_python(argv) and program_of(argv).endswith(NODE_SCRIPT))


def _maps(pid: int) -> list[str] | None:
    try:
        with open(f"/proc/{pid}/maps", encoding="utf-8", errors="replace") as maps:
            return maps.readlines()
    except OSError:
        return None


def maps_sdk(lines: Iterable[str]) -> bool:
    """The ARX SDK is a set of Cython modules in a ``bimanual`` package."""
    return any("ARX5_beta" in line or "/bimanual/" in line for line in lines)


def _owner(pid: int) -> int | None:
    try:
        return os.stat(f"/proc/{pid}").st_uid
    except OSError:
        return None


def find_conflicts(procs: Iterable[tuple[int, list[str]]], *, allowed: Sequence[int] = (),
                   me: int | None = None, uid: int | None = None,
                   maps: Callable[[int], list[str] | None] | None = None,
                   owner: Callable[[int], int | None] | None = None) -> tuple[list[str], list[str]]:
    """(processes that may drive an arm, own Python processes that could not be inspected)."""
    me = os.getpid() if me is None else me
    uid = os.getuid() if uid is None else uid
    maps = _maps if maps is None else maps
    owner = _owner if owner is None else owner
    found, unreadable = [], []
    for pid, argv in procs:
        if pid == me or pid in allowed:
            continue
        program = program_of(argv)
        line = " ".join(argv)[:110]
        if any(pattern in program for pattern in CONTROLLER_PATTERNS):
            found.append(f"pid {pid}: {line}")
            continue
        mapped = maps(pid)
        if mapped is None:
            if _is_python(argv) and owner(pid) == uid:
                unreadable.append(f"pid {pid}: {line}")
        elif maps_sdk(mapped):
            found.append(f"pid {pid}(加载了 ARX SDK): {line}")
    return found, unreadable


def check_conflicts(report: Report, *, allow_node: bool) -> None:
    procs = processes()
    nodes = node_pids(procs)
    # Only one hardware node may run; check_node fails on more than one.
    allowed = nodes if allow_node and len(nodes) == 1 else []
    found, unreadable = find_conflicts(procs, allowed=allowed)
    title = "没有其他控制程序"
    if found:
        report.fail(title, f"{len(found)} 个可能在控制机械臂的进程:\n         " + "\n         ".join(found),
                    "先在它自己的终端正常退出(Ctrl+C);不确定是什么就先断电再查")
    elif unreadable:
        report.fail(title, "这些 Python 进程无法检查是否加载了 ARX SDK:\n         "
                    + "\n         ".join(unreadable), "确认它们不控制机械臂后关掉,再重新运行")
    else:
        extra = f"(本次的硬件节点 pid {allowed[0]} 除外)" if allowed else ""
        report.ok(title, f"未发现 physrsi_real、点动、只读检查、其他硬件节点或加载了 ARX SDK 的进程{extra}")


# ------------------------------------------------------------------------- CAN


def parse_can_map(text: str) -> dict[str, str]:
    """{can iface: adapter serial} from setup_arx_can.sh's MAP."""
    return {iface: serial for serial, iface in re.findall(r"\[([0-9A-Fa-f]+)\]=(can\d+)", text)}


def parse_rcvlist(text: str) -> dict[str, int]:
    """Receive filters per CAN iface ("any": sockets bound to every iface) in one
    /proc/net/can/rcvlist_* file."""
    counts: dict[str, int] = {}
    for line in text.splitlines():
        match = re.match(r"\s+(can\d+|any)\s+[0-9A-Fa-f]+\s+[0-9A-Fa-f]+\s", line)
        if match:
            counts[match.group(1)] = counts.get(match.group(1), 0) + 1
    return counts


def boot_time() -> float:
    for line in Path("/proc/stat").read_text().splitlines():
        if line.startswith("btime "):
            return float(line.split()[1])
    raise RuntimeError("no btime in /proc/stat")


def process_start(pid: int, btime: float | None = None, ticks: float | None = None) -> float:
    btime = boot_time() if btime is None else btime
    ticks = float(os.sysconf("SC_CLK_TCK")) if ticks is None else ticks
    stat = Path(f"/proc/{pid}/stat").read_text()
    fields = stat[stat.rindex(")") + 2 :].split()
    return btime + float(fields[19]) / ticks


def slcand_args(argv: Sequence[str]) -> tuple[str, str] | None:
    """(tty device, iface) of a slcand command line, None for anything else."""
    if Path(argv[0]).name != "slcand":
        return None
    positional = [a for a in argv[1:] if not a.startswith("-")]
    if not positional:
        return None
    return positional[0], positional[1] if len(positional) > 1 else ""


def slcand_matches(tty: str, iface: str, procs: Iterable[tuple[int, list[str]]],
                   resolve: Callable[[str], str] = os.path.realpath) -> tuple[list[int], list[str]]:
    """(slcand pids attaching exactly this tty as this iface, slcand that use one of the
    two with something else)."""
    mine, crossed = [], []
    for pid, argv in procs:
        args = slcand_args(argv)
        if args is None:
            continue
        device, name = args
        same_tty, same_iface = resolve(device) == tty, name == iface
        if same_tty and same_iface:
            mine.append(pid)
        elif same_tty or same_iface:
            crossed.append(f"pid {pid}: {' '.join(argv)}(-> {resolve(device)})")
    return sorted(mine), crossed


def stale_slcand(started: float, tty_changed: float) -> bool:
    """slcand attached before the adapter's tty node was (re)created: a dead device."""
    return started < tty_changed - SLCAND_STALE_SLACK_S


def _clock(t: float) -> str:
    return dt.datetime.fromtimestamp(t).strftime("%m-%d %H:%M:%S")


def check_can(report: Report, *, idle_required: bool = True) -> None:
    try:
        expected = parse_can_map(SETUP_CAN.read_text())
    except OSError as error:
        report.fail("CAN 映射", f"读不到 {SETUP_CAN}: {error}", "确认 ~/Robodojo 在本机")
        return
    station = load_station()
    procs = processes()
    restart = "sudo bash ~/Robodojo/scripts/setup_arx_can.sh --up-only"
    healthy = []
    for group, iface in station.CAN_PORTS.items():
        device = station.CAN_DEVICES[group]
        title = f"{iface}({ARM_NAMES[group]}) CAN"
        want = expected.get(iface)
        if not want:
            report.fail(title, f"{SETUP_CAN} 的 MAP 里没有 {iface},无法确认是哪个适配器",
                        "在 MAP 里登记这台臂的 USB-CAN 适配器序列号")
            continue
        if not os.path.exists(device):
            report.fail(title, f"{device} 不存在,USB-CAN 适配器没有被识别",
                        f"检查{ARM_NAMES[group]} USB-CAN 线;插好后仍没有就重写 udev 规则: "
                        "sudo bash ~/Robodojo/scripts/setup_arx_can.sh")
            continue
        tty = os.path.realpath(device)
        serial = _udev_serial(tty)
        if serial is None:
            report.fail(title, f"读不到 {tty} 的 USB 序列号(udevadm info),无法确认是{ARM_NAMES[group]}的适配器",
                        f"udevadm info -q property -n {tty} | grep ID_SERIAL_SHORT")
            continue
        if serial != want:
            report.fail(title, f"{device} -> {tty} 的适配器序列号是 {serial},MAP 里 {iface} 应为 {want}",
                        "左右臂的 USB-CAN 适配器对调或换过: 拔插确认后改 setup_arx_can.sh 的 MAP")
            continue
        pids, crossed = slcand_matches(tty, iface, procs)
        if crossed:
            report.fail(title, f"有 slcand 把 {tty} 或 {iface} 和别的设备/网卡挂在一起:\n         "
                        + "\n         ".join(crossed),
                        f"sudo kill 这些 slcand\n{restart}")
            continue
        if not pids:
            report.fail(title, f"没有 slcand 进程把 {device}({tty})挂成 {iface}", restart)
            continue
        if len(pids) > 1:
            report.fail(title, f"有 {len(pids)} 个 slcand 同时挂在 {iface}(pid {' '.join(map(str, pids))})",
                        f"sudo kill {' '.join(map(str, pids))}\n"
                        f"ip -br link show {iface}   # 应提示设备不存在\n{restart}")
            continue
        started = process_start(pids[0])
        changed = os.stat(tty).st_ctime
        if stale_slcand(started, changed):
            report.fail(title, f"slcand(pid {pids[0]})启动于 {_clock(started)},早于适配器 {tty} "
                        f"重新枚举的时间 {_clock(changed)},挂在已失效的设备上"
                        "(USB-CAN 适配器断开重连过,通常是断电、急停或拔线)",
                        f"sudo kill {pids[0]}\nip -br link show {iface}   # 应提示设备不存在\n{restart}")
            continue
        flags_path = Path(f"/sys/class/net/{iface}/flags")
        if not flags_path.exists():
            report.fail(title, f"网卡 {iface} 不存在(slcand 在跑但没建出网卡)",
                        f"sudo kill {pids[0]}\n{restart}")
            continue
        if not int(flags_path.read_text().strip(), 16) & UP_FLAG:
            report.fail(title, f"网卡 {iface} 没有 UP", f"sudo ip link set {iface} up")
            continue
        report.ok(title, f"{device} -> {tty}(序列号 {serial}),slcand pid {pids[0]},网卡 UP")
        healthy.append(iface)
    if idle_required:
        check_can_idle(report, healthy)


def _udev_serial(tty: str) -> str | None:
    try:
        out = _run(["udevadm", "info", "-q", "property", "-n", tty], timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    match = re.search(r"^ID_SERIAL_SHORT=(\S+)$", out, re.M)
    return match.group(1) if match else None


def can_listeners(proc: Path = Path("/proc/net/can"),
                  module: Path = Path("/sys/module/can")) -> tuple[dict[str, int], bool]:
    """Receive filters per interface, and whether that is known. Right after a reboot the
    af_can module (can.ko) is not loaded until the first PF_CAN socket is opened, so
    /proc/net/can does not exist: then no process can hold a CAN socket, which is known."""
    listeners: dict[str, int] = {}
    readable = False
    for path in proc.glob("rcvlist_*"):
        try:
            text = path.read_text()
        except OSError:
            continue
        readable = True
        for iface, count in parse_rcvlist(text).items():
            listeners[iface] = listeners.get(iface, 0) + count
    if not readable and not proc.exists() and not module.exists():
        return {}, True
    return listeners, readable


def check_can_idle(report: Report, ifaces: Sequence[str],
                   listen: Callable[[str], tuple[str, str]] | None = None,
                   listeners: tuple[dict[str, int], bool] | None = None) -> None:
    """Before the hardware node starts, nothing may listen on or talk over the bus. A
    program that only transmits, and not during the 0.5 s, is left to the process scan."""
    listen = _first_frame if listen is None else listen
    counts, readable = can_listeners() if listeners is None else listeners
    if not readable:
        report.fail("CAN 无人占用", "读不到 /proc/net/can/rcvlist_*,无法确认没有程序打开了 CAN 套接字",
                    "ls -l /proc/net/can/ /sys/module/can   # can 模块已加载但读不到接收列表")
        return
    if counts.get("any"):
        report.fail("CAN 无人占用", f"有程序在所有 CAN 网卡上监听(any,{counts['any']} 条接收过滤)",
                    "关掉其他连着 CAN 的程序(candump any、physrsi_real、点动、只读检查、另一个硬件节点)")
        return
    for iface in ifaces:
        title = f"{iface} 无人占用"
        if counts.get(iface):
            report.fail(title, f"已有程序在 {iface} 上打开了 CAN 套接字({counts[iface]} 条接收过滤)",
                        "关掉其他连着机械臂的程序(physrsi_real、键盘点动、只读检查、另一个硬件节点、candump)")
            continue
        state, detail = listen(iface)
        if state == "silent":
            report.ok(title, "没有程序打开它的 CAN 套接字,0.5 s 内无流量")
        elif state == "frame":
            report.fail(title, f"{iface} 上已经有 CAN 流量(例: {detail}),另一个程序正在控制这台臂",
                        "找到并关掉它;不确定就先断电")
        elif state == "missing":
            report.fail(title, "没装 candump,无法确认总线空闲", "sudo apt install -y can-utils")
        else:
            report.fail(title, f"candump 出错,无法确认总线空闲: {detail}", f"candump {iface}   # 看报错")


def _first_frame(iface: str) -> tuple[str, str]:
    """('silent', ''), ('frame', first frame), ('missing', ''), or ('error', why)."""
    try:
        result = _run(["timeout", "0.5", "candump", "-n", "1", iface], timeout=5)
    except (OSError, subprocess.TimeoutExpired) as error:
        return "error", str(error)
    return classify_candump(result.returncode, result.stdout, result.stderr)


def classify_candump(code: int, stdout: str, stderr: str) -> tuple[str, str]:
    if code == 124 and not stdout.strip() and not stderr.strip():  # timeout(1): silent bus
        return "silent", ""
    if code == 0 and stdout.strip():
        return "frame", stdout.strip().splitlines()[0]
    if code == 127:
        return "missing", ""
    return "error", f"退出码 {code}: {(stderr or stdout).strip()[:200] or '(没有输出)'}"


# ------------------------------------------------------------------------- cameras


def usb_devices(root: Path = Path("/sys/bus/usb/devices")) -> list[dict[str, str]]:
    out = []
    for entry in sorted(root.iterdir()) if root.is_dir() else []:
        fields = {}
        for name in ("idVendor", "idProduct", "speed", "serial", "product"):
            try:
                fields[name] = (entry / name).read_text().strip()
            except OSError:
                fields[name] = ""
        if fields["idVendor"]:
            fields["port"] = entry.name
            out.append(fields)
    return out


def check_cameras(report: Report, devices: list[dict[str, str]] | None = None) -> None:
    """Each configured camera on USB 3, found by model (USB product id) and, for the
    Orbbec, its serial. Whether it streams is checked from the node's status (stack)."""
    station = load_station()
    devices = usb_devices() if devices is None else devices

    def usb3(device) -> bool:
        try:
            return float(device["speed"]) >= 5000
        except ValueError:
            return False

    models = list(station.CAMERA_MODELS.values())
    for name, (kind, serial, _rotate) in station.CAMERAS.items():
        model, vendor, product = station.CAMERA_MODELS[name]
        title = f"{CAMERA_NAMES.get(name, name)} {model} {serial}"
        same = [d for d in devices if (d["idVendor"], d["idProduct"]) == (vendor, product)]
        if kind == "orbbec":
            match = [d for d in same if d["serial"] == serial]
            need = 1
        else:  # a RealSense USB serial string is not its device serial
            match = same
            need = models.count((model, vendor, product))
        if not match:
            seen = ", ".join(f"{d['serial'] or '?'}(端口 {d['port']})" for d in same) or "没有"
            report.fail(title, f"不在 USB 上(找到的同型号设备: {seen})", "检查这台相机的 USB 线和供电")
        elif len(match) != need:
            report.fail(title, f"USB 上有 {len(match)} 台 {model},应为 {need} 台,分不出哪台是{CAMERA_NAMES.get(name, name)}",
                        "拔掉多余的同型号相机")
        elif not all(usb3(d) for d in match):
            slow = [d for d in match if not usb3(d)][0]
            report.fail(title, f"接在 USB 2 速率({slow['speed']} Mbit/s,端口 {slow['port']})",
                        "换到 USB 3 口或换 USB 3 线")
        else:
            note = "" if kind == "orbbec" else "(机身序列号由硬件节点打开相机时核对)"
            report.ok(title, f"USB 3,端口 {match[0]['port']}{note}")


# ------------------------------------------------------------------------- hardware node


_STAMP = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),(\d{3}) ")
_NODE_START = re.compile(r"ARX X5 hardware node starting: pid=(\d+) epoch=([\d.]+)")
# A log record that begins mid-line: the previous run died (power loss, reboot, kill)
# before finishing its last line, and the next run's first record was appended to it.
_GLUED_RECORD = re.compile(r"(?<=.)(?=\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3} (?:DEBUG|INFO|WARNING|ERROR|CRITICAL) )")


def _stamp(line: str) -> float | None:
    """A log line's local time stamp as epoch seconds, in this process's time zone."""
    match = _STAMP.match(line)
    if not match:
        return None
    return dt.datetime.strptime(match.group(1), "%Y-%m-%d %H:%M:%S").timestamp() + int(match.group(2)) / 1e3


@dataclasses.dataclass
class NodeSession:
    started: bool = False
    pid: int | None = None
    started_at: float | None = None  # epoch
    verified: bool = False
    failed: bool = False
    failure: list[str] = dataclasses.field(default_factory=list)  # why it failed / went offline
    failure_time: float | None = None  # last one, epoch
    status: str = ""
    status_time: float | None = None  # epoch
    home: list[str] = dataclasses.field(default_factory=list)
    homing: bool = False  # the startup auto HOME began
    manual: str = ""  # why the auto HOME needs a person (node logged MANUAL INTERVENTION)
    power_loss_at: float | None = None  # epoch of the first motor low-voltage fault (0x4)
    power_loss: str = ""  # its text
    cameras_lost: list[str] = dataclasses.field(default_factory=list)  # "No device connected"


def parse_node_session(text: str, pid: int | None = None) -> NodeSession:
    """The latest hardware node run in hardware.log (of process ``pid`` if given).

    A run starts at the node's "starting: pid=... epoch=..." line. The epoch there gives
    the offset between the node's local time stamps and this process's time zone."""
    lines = _GLUED_RECORD.sub("\n", text).splitlines()
    starts = [(i, m) for i, line in enumerate(lines) if (m := _NODE_START.search(line))]
    if pid is not None:
        starts = [(i, m) for i, m in starts if int(m.group(1)) == pid]
    session = NodeSession()
    if not starts:
        return session
    start, match = starts[-1]
    epoch = float(match.group(2))
    local = _stamp(lines[start])
    offset = 0.0 if local is None else epoch - local
    session.started, session.pid, session.started_at = True, int(match.group(1)), epoch

    def when(line: str) -> float | None:
        stamp = _stamp(line)
        return None if stamp is None else stamp + offset

    end = next((i for i, _m in starts if i > start), len(lines))
    last_when = epoch
    for index in range(start + 1, end):
        line = lines[index]
        if _NODE_START.search(line):
            break
        last_when = when(line) or last_when
        if session.power_loss_at is None and ("电压过低" in line or "under voltage" in line.lower()):
            session.power_loss_at = last_when
            session.power_loss = line.split("Hardware status:", 1)[-1].strip()[:240]
        if "stopped; retrying" in line and "No device connected" in line:
            match = re.search(r"camera (\w+) stopped", line)
            if match and match.group(1) not in session.cameras_lost:
                session.cameras_lost.append(match.group(1))
        if "verified at HOME and holding position" in line:
            session.verified = True
        elif "ARX X5 auto HOME: moving" in line:
            session.homing = True
        elif "MANUAL INTERVENTION:" in line:
            text_ = line.split("MANUAL INTERVENTION:", 1)[1]
            for tail in (". The arms are held", ". No position command"):
                text_ = text_.split(tail, 1)[0]
            session.manual = text_.strip()
        elif "live joints (deg)" in line:
            session.home.append(line.split(": ", 1)[-1])
        elif "Hardware status:" in line:
            session.status = line.split("Hardware status:", 1)[1].strip()
            session.status_time = when(line)
        elif "hardware node failed" in line:
            session.failed = True
            session.failure_time = when(line) or session.failure_time
        elif "offline; using cached" in line or line.startswith("RuntimeError"):
            session.failure_time = when(line) or session.failure_time
            reason = [line.split(": ", 1)[-1] if _stamp(line) else line]
            follow = index + 1
            while (follow < len(lines) and not _stamp(lines[follow])
                   and not lines[follow].startswith(("Traceback", "  "))):
                reason.append(lines[follow].strip())
                follow += 1
            session.failure.extend(r for r in reason if r and r not in session.failure)
    return session


def _entries(body: str) -> dict[str, str]:
    """'a=online b=fault(x (CAN ID 1) y)' -> {a: online, b: fault(x (CAN ID 1) y)}."""
    parts, current, depth = [], [], 0
    for char in body:
        if char == "(":
            depth += 1
        elif char == ")":
            depth = max(0, depth - 1)
        if char == " " and depth == 0:
            if current:
                parts.append("".join(current))
            current = []
        else:
            current.append(char)
    if current:
        parts.append("".join(current))
    out = {}
    for part in parts:
        name, sep, state = part.partition("=")
        if sep and re.fullmatch(r"\w+", name):
            out[name] = state
    return out


def parse_status(status: str) -> dict[str, dict[str, str] | float]:
    """'arms=[a=x b=y] cameras=[...] rates=[obs=30.0Hz actions=0.0Hz]' -> parts."""
    out: dict[str, dict[str, str] | float] = {}
    for part, body in re.findall(r"(arms|cameras|rates)=\[(.*?)\](?= \w+=\[|$)", status):
        if part == "rates":
            match = re.search(r"obs=([\d.]+)Hz", body)
            out["obs_hz"] = float(match.group(1)) if match else 0.0
        else:
            out[part] = _entries(body) if body != "none" else {}
    return out


POWER_RECOVERY = (
    "托住两臂 → cd ~/arx-x5-teleop && bash robodojo/stop_real.sh --force → 检查并恢复机械臂供电"
    "(电源适配器、电源线、急停) → bash robodojo/check_hw.sh(按提示处理 CAN) → bash robodojo/start_real.sh"
)


def fault_hints(state: str) -> list[str]:
    """What an arm fault text means and what to do (2026-11-06: a power loss showed up only
    as "故障码 0x4 (电压过低)" on J1-J3 and was taken for a software problem)."""
    hints = []
    if "电压过低" in state or "0x4" in state:
        hints.append("故障码 0x4 电压过低 = 机械臂掉电或供电不足。SDK 已锁定在阻尼(不抗重力、不会自动恢复),"
                     "必须重启硬件节点: " + POWER_RECOVERY)
    if "过热" in state or "0x1" in state:
        hints.append("故障码 0x1 电机过热: 停止使用,断电冷却后再启动;查看是否有关节长时间顶住")
    if "不在线" in state or "offline" in state or "不应答" in state:
        hints.append("电机不应答: 机械臂没上电、急停被按下,或 CAN 线松动;恢复后重启硬件节点")
    return hints


def status_problems(status: str, arms: Sequence[str], cameras: Sequence[str]) -> list[str]:
    parts = parse_status(status)
    problems = []
    states = dict(parts.get("arms", {}))
    for group in arms:
        state = states.get(group, "状态里没有这台臂")
        if not (state == "online" or state.startswith("online(")):
            problems.append(f"{ARM_NAMES.get(group, group)}: {state}")
            for hint in fault_hints(state):
                if hint not in problems:
                    problems.append(hint)
    cams = dict(parts.get("cameras", {}))
    for name in cameras:
        state = cams.get(name, "未启动")
        label = CAMERA_NAMES.get(name, name)
        if not state.startswith("online"):
            problems.append(f"{label}: {state}")
            continue
        match = re.search(r"age=([\d.]+)s", state)
        if match is None:
            problems.append(f"{label}: 状态里没有画面时间 ({state})")
        elif float(match.group(1)) > MAX_IMAGE_AGE_S:
            problems.append(f"{label}: {match.group(1)} s 没有新画面")
    obs_hz = float(parts.get("obs_hz", 0.0))
    if obs_hz < MIN_OBS_HZ:
        problems.append(f"观测发布 {obs_hz:.1f} Hz(应约 30 Hz)")
    return problems


def check_node(report: Report, *, now: float | None = None, log: Path | None = None,
               nodes: Sequence[int] | None = None,
               started: Callable[[int], float] = process_start) -> None:
    now = time.time() if now is None else now
    log = LOG_DIR / "hardware.log" if log is None else log
    nodes = node_pids(processes()) if nodes is None else list(nodes)
    try:
        text = log.read_text(errors="replace")
    except OSError:
        text = ""
    if not nodes:
        last = parse_node_session(text)
        why = "\n         ".join(last.failure[:6])
        if last.failed or last.failure:
            when = _clock(last.started_at) if last.started_at else "?"
            report.fail("硬件节点", f"没有在运行,上次启动({when})报错:\n         "
                        + (why or "见 robodojo/logs/hardware.log"),
                        "按报错处理后,终端 A: cd ~/arx-x5-teleop && bash robodojo/run_hardware.sh")
        else:
            report.fail("硬件节点", "没有在运行", "终端 A: cd ~/arx-x5-teleop && bash robodojo/run_hardware.sh")
        return
    if len(nodes) > 1:
        report.fail("硬件节点", f"有 {len(nodes)} 个硬件节点在运行(pid {' '.join(map(str, nodes))})",
                    "只能有一个: 在多余的那个终端按 Ctrl+C;不确定就先断电")
        return
    pid = nodes[0]
    session = parse_node_session(text, pid=pid)
    if not session.started:
        report.fail("硬件节点", f"pid {pid} 在运行,但 {log} 里没有它的启动记录"
                    "(不是用 run_hardware.sh 启动的,或是旧版本的节点)",
                    "在它的终端按 Ctrl+C,再用 cd ~/arx-x5-teleop && bash robodojo/run_hardware.sh 启动")
        return
    try:
        process_started = started(pid)
    except (OSError, ValueError, IndexError) as error:
        report.fail("硬件节点", f"读不到 pid {pid} 的启动时间({error}),无法确认日志属于这个进程",
                    "看终端 A;重启硬件节点")
        return
    if (session.started_at < process_started - CLOCK_SLACK_S
            or session.started_at > now + CLOCK_SLACK_S):
        report.fail("硬件节点", f"日志里 pid {pid} 的启动时间({_clock(session.started_at)})与这个进程"
                    f"({_clock(process_started)})对不上,可能是 pid 复用的旧记录", "重启硬件节点")
        return
    why = "\n         ".join(session.failure[:6])
    if session.failed or (session.failure and not session.verified):
        report.fail("硬件节点", "本次启动报错:\n         " + (why or "见 robodojo/logs/hardware.log"),
                    "按报错处理后在终端 A 按 Ctrl+C,再重新运行 run_hardware.sh")
        return
    if session.manual:
        report.fail("硬件节点", "自动回零没有完成,需要人工处理:\n         " + session.manual,
                    "托住两臂,排除原因后在终端 A 按 Ctrl+C(臂随后进入阻尼会下沉),"
                    "手动放回零位附近,再重新运行 run_hardware.sh")
        return
    if not session.verified:
        if session.homing:
            report.fail("硬件节点", "正在自动回零,还没有到位", "等终端 A 打印 verified at HOME "
                        "and holding position 再运行")
            return
        report.fail("硬件节点", "还没有确认两臂在零位(日志里没有 verified at HOME)",
                    "等终端 A 打印 verified at HOME and holding position 再运行")
        return
    if session.status_time is None:
        report.fail("硬件节点", "还没有状态输出", "看终端 A")
        return
    if session.status_time > now + CLOCK_SLACK_S:
        report.fail("硬件节点", f"最近一次状态的时间比现在晚 {session.status_time - now:.0f} s,时钟或日志不对",
                    "看终端 A;重启硬件节点")
        return
    if now - session.status_time > STATUS_MAX_AGE_S:
        report.fail("硬件节点", f"最近一次状态输出是 {now - session.status_time:.0f} s 前,节点可能卡住了",
                    "看终端 A;异常就断电")
        return
    if session.failure_time is not None and session.status_time <= session.failure_time:
        report.fail("硬件节点", "掉线之后还没有新的状态输出,不能确认已恢复:\n         " + why,
                    "等几秒再运行;仍不行就看终端 A")
        return
    station = load_station()
    problems = status_problems(session.status, list(station.CAN_PORTS), list(station.CAMERAS))
    if problems:
        report.fail("硬件节点", "运行中但有问题:\n         " + "\n         ".join(problems),
                    "按提示检查对应的臂或相机;臂报 fault(如堵转保护)要重启硬件节点;臂异常先断电")
        return
    if session.failure:
        report.warn("硬件节点", "本次运行中出现过掉线,现在已恢复:\n         " + why,
                    "留意线缆和供电;再出现就停下检查")
    report.ok("硬件节点", f"pid {pid},两臂已确认在零位并保持;{session.status}")
    for line in session.home:
        print(f"         {line}", flush=True)


# ------------------------------------------------------------------------- EVA / PICO


def _get(url: str, timeout: float = 2.0) -> tuple[int, bytes]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, b""


def wait_for(probe: Callable[[], tuple[bool, str]], timeout_s: float, period_s: float = 0.5) -> tuple[bool, str]:
    deadline = time.monotonic() + timeout_s
    while True:
        done, detail = probe()
        if done or time.monotonic() >= deadline:
            return done, detail
        time.sleep(period_s)


def eva_status() -> dict:
    code, body = _get("http://127.0.0.1:8080/api/status")
    if code != 200:
        raise RuntimeError(f"HTTP {code}")
    return json.loads(body)


def check_eva(report: Report, timeout_s: float = 20.0) -> None:
    def probe():
        try:
            status = eva_status()
        except (OSError, RuntimeError, ValueError) as error:
            return False, f"EVA 状态接口不可用: {error}"
        if not status.get("transport_connected"):
            return False, "EVA 收不到硬件节点的观测(transport_connected=false)"
        return True, f"robot_type={status.get('robot_type')}"

    done, detail = wait_for(probe, timeout_s)
    if done:
        report.ok("EVA 与硬件节点", f"已连上,{detail}")
    else:
        report.fail("EVA 与硬件节点", f"{timeout_s:.0f} s 内没有连上: {detail}",
                    "看 robodojo/logs/eva.log 末尾和终端 A")


def parse_adb_devices(text: str) -> list[tuple[str, str]]:
    return [tuple(line.split()[:2]) for line in text.splitlines()[1:] if len(line.split()) >= 2]


def check_pico(report: Report, serial: str | None,
               run: Callable[[Sequence[str], float], subprocess.CompletedProcess] = _run) -> str | None:
    """Returns the headset serial to use, or None if a check failed."""
    title = "PICO 头显"
    try:
        listed = run(["adb", "devices"], 15)
    except (OSError, subprocess.TimeoutExpired) as error:
        report.fail(title, f"adb 不可用: {error}", "sudo apt install -y adb")
        return None
    if listed.returncode != 0:
        report.fail(title, f"adb devices 失败(退出码 {listed.returncode}): {listed.stderr.strip()[:200]}",
                    "adb kill-server 后重新运行")
        return None
    devices = parse_adb_devices(listed.stdout)
    if serial:
        devices = [d for d in devices if d[0] == serial] or [(serial, "missing")]
    if not devices:
        report.fail(title, "adb 没有看到任何设备", "用 USB 线连上头显,开机,并在头显里允许 USB 调试")
        return None
    if len(devices) > 1:
        report.fail(title, "有多台 adb 设备: " + ", ".join(f"{s}({st})" for s, st in devices),
                    "运行 cd ~/arx-x5-teleop && bash robodojo/connect_pico.sh <序列号> 指定一台")
        return None
    serial, state = devices[0]
    if state != "device":
        fix = {"unauthorized": "戴上头显,在弹出的 USB 调试提示里点允许",
               "offline": "拔插 USB 线;仍不行就重启头显",
               "missing": "确认序列号和 USB 线"}.get(state, "拔插 USB 线")
        report.fail(title, f"{serial} 状态是 {state},不能用", fix)
        return None
    try:
        wake = run(["adb", "-s", serial, "shell", "input", "keyevent", "KEYCODE_WAKEUP"], 10)
        power = run(["adb", "-s", serial, "shell", "dumpsys", "power"], 10)
    except (OSError, subprocess.TimeoutExpired) as error:
        report.fail(title, f"{serial} 的 adb 命令失败: {error}", "拔插 USB 线后重新运行")
        return None
    for name, result in (("唤醒", wake), ("读取电源状态", power)):
        if result.returncode != 0:
            report.fail(title, f"{serial} {name}失败(退出码 {result.returncode}): "
                        f"{(result.stderr or result.stdout).strip()[:200] or '(没有输出)'}",
                        "拔插 USB 线;仍不行就重启头显")
            return None
    match = re.search(r"mWakefulness=(\w+)", power.stdout)
    if match is None:
        report.fail(title, f"{serial} 的 dumpsys power 里没有 mWakefulness,无法确认已唤醒",
                    "按头显电源键唤醒并戴上,然后重新运行 connect_pico.sh")
        return None
    if match.group(1) != "Awake":
        report.fail(title, f"{serial} 在休眠(mWakefulness={match.group(1)}),远程唤醒没成功",
                    "按头显电源键唤醒并戴上,然后重新运行 connect_pico.sh")
        return None
    report.ok(title, f"{serial} 已连接并唤醒")
    return serial


def check_webxr_token(report: Report) -> bool:
    token = os.environ.get("VR_TOKEN", "")
    try:
        token = token or (RUN_DIR / "vr_token").read_text().strip()
    except OSError:
        report.fail("WebXR 节点", "没有 robodojo/run/vr_token", "先运行 cd ~/arx-x5-teleop && bash robodojo/start_stack.sh real")
        return False
    try:
        code, _ = _get(f"http://127.0.0.1:43876/auth?token={urllib.parse.quote(token)}")
    except OSError as error:
        report.fail("WebXR 节点", f"43876 端口连不上: {error}", "先运行 cd ~/arx-x5-teleop && bash robodojo/start_stack.sh real")
        return False
    if code == 401:
        report.fail("WebXR 节点", "token 被拒绝(HTTP 401): robodojo/run/vr_token 不是当前节点的",
                    "cd ~/arx-x5-teleop && bash robodojo/stop_stack.sh,再重新 start_stack.sh")
        return False
    if code == 404:
        report.fail("WebXR 节点", "节点没有 /auth 接口,是更新前启动的旧进程",
                    "cd ~/arx-x5-teleop && bash robodojo/stop_stack.sh,再重新 start_stack.sh")
        return False
    if code != 204:
        report.fail("WebXR 节点", f"/auth 返回 HTTP {code}", "看 robodojo/logs/webxr.log")
        return False
    report.ok("WebXR 节点", "运行中,token 有效")
    return True


_EVENTS = re.compile(
    r"WebXR (connected|disconnected) session=(\w+)"
    r"|VR RX seq=(\d+)(.*?)(?=VR RX seq=|[\r\n]|\Z)"
)
_POSE = r"\(([-+\d.]+),([-+\d.]+),([-+\d.]+)\)"


def controllers_tracked(text: str) -> tuple[bool, str, int | None]:
    """From webxr.log text written since the page was opened: a headset session that
    connected in it and is still connected, then complete frames with both controllers
    tracked and an advancing sequence number. Frame lines are rewritten in place with
    \r and sometimes run together, so frames are found by their "VR RX seq=" prefix.
    Returns (tracked, detail, the newest complete frame's seq)."""
    session, frames = None, []
    for match in _EVENTS.finditer(text):
        kind, sid, seq, body = match.groups()
        if kind == "connected":
            session, frames = sid, []
        elif kind == "disconnected":
            if sid == session:
                session, frames = None, []
        elif session is not None and match.end() < len(text):  # the last one may be cut
            frames.append((int(seq), body))
    if session is None:
        return False, "头显还没有连上 WebXR 节点(日志里没有新的 WebXR connected session)", None
    if not frames:
        return False, "还没有收到手柄数据(还没点 ENTER MR?)", None
    seq, body = frames[-1]
    missing = [name for tag, name in (("L", "左手柄"), ("R", "右手柄"))
               if not re.search(rf"\| {tag}={_POSE} t=", body)]
    if missing:
        return False, "、".join(missing) + " 没有被追踪", seq
    if len(frames) < 2 or not seq > frames[0][0]:
        return False, "手柄数据没有更新(序号不变)", seq
    rate = re.search(r"rate=([\d.]+)Hz", body)
    return True, f"{rate.group(1)} Hz" if rate else "", seq


def read_from(path: Path, offset: int) -> str:
    """Text appended to ``path`` after ``offset``; all of it if the log was truncated."""
    with open(path, "rb") as handle:
        size = os.fstat(handle.fileno()).st_size
        handle.seek(offset if offset <= size else 0)
        return handle.read().decode(errors="replace")


def check_pico_connected(report: Report, since: int | None = None, timeout_s: float = 60.0,
                         period_s: float = 0.5) -> None:
    """``since``: webxr.log's size before the page was opened (connect_pico.sh passes it,
    so a page that connects while open_pico.sh still runs is not missed)."""
    log = LOG_DIR / "webxr.log"
    if since is None:
        try:
            since = log.stat().st_size
        except OSError:
            since = 0

    def since_open() -> str:
        return read_from(log, since)

    def connected():
        try:
            done, detail, _seq = controllers_tracked(since_open())
        except OSError as error:
            return False, f"读不到 webxr.log: {error}"
        if not done and "WebXR connected" in detail:
            return False, detail
        try:
            teleop = eva_status().get("teleop") or {}
        except (OSError, RuntimeError, ValueError) as error:
            return False, f"EVA 状态接口不可用: {error}"
        return bool(teleop.get("connected")), "EVA 还没有收到 WebXR 节点的数据"

    done, detail = wait_for(connected, 20.0, period_s)
    if not done:
        try:
            rejected = "rejected a second headset" in since_open()
        except OSError:
            rejected = False
        hint = "\n已经有另一个头显或旧页面占着 WebXR 节点: 关掉它,或 stop_stack.sh 后重新启动" if rejected else ""
        report.fail("PICO 页面", f"20 s 内: {detail}",
                    "戴上头显看页面是否打开、是否报错;再看 robodojo/logs/webxr.log" + hint)
        return
    report.ok("PICO 页面", "这次打开的页面已连上 WebXR 节点")
    print("         请戴上头显,面朝工位正前方(烤面包机方向)点 ENTER MR,并拿起两个手柄...", flush=True)
    previous: list[int | None] = [None]

    def tracked():
        """Frames must keep arriving between two probes, and EVA must see fresh input:
        two old frames in the log, or EVA's bridge heartbeat, are not enough."""
        try:
            done, detail, seq = controllers_tracked(since_open())
        except OSError as error:
            return False, f"读不到 webxr.log: {error}"
        last, previous[0] = previous[0], seq
        if not done:
            return False, detail
        if last is None or not seq > last:
            return False, "手柄数据没有继续更新"
        try:
            age = (eva_status().get("teleop") or {}).get("input_age_ms")
        except (OSError, RuntimeError, ValueError) as error:
            return False, f"EVA 状态接口不可用: {error}"
        if age is None or float(age) > MAX_INPUT_AGE_MS:
            shown = "没有" if age is None else f"{float(age):.0f} ms 前"
            return False, f"EVA 收到的手柄数据是{shown}的"
        return True, f"{detail},EVA 输入延迟 {float(age):.0f} ms"

    done, detail = wait_for(tracked, timeout_s, period_s)
    if done:
        report.ok("PICO 手柄", f"两个手柄都在追踪中,{detail}")
    else:
        # The page is connected (checked above): the operator may simply not have put
        # the headset on / pressed ENTER MR yet (2026-11-06 19:4x). Not a failure; EVA
        # needs no controllers until ARM is on.
        report.warn("PICO 手柄", f"{timeout_s:.0f} s 内: {detail}",
                    "页面已连上:戴上头显点 ENTER MR、打开两个手柄即可,不用重启;"
                    "页面不见了再运行 cd ~/arx-x5-teleop && bash robodojo/connect_pico.sh")


def _since(args: Sequence[str]) -> int | None:
    if "--since" in args:
        return int(args[args.index("--since") + 1])
    return None


# ------------------------------------------------------------------------- start_real / stop_real

# start_real.sh: the background run_hardware.sh first runs `preflight.py hardware` (the
# offline tests may take minutes when the code changed), then the node connects and HOMEs.
NODE_START_TIMEOUT_S = TEST_TIMEOUT_S + 120.0
NODE_READY_TIMEOUT_S = 180.0
# After "verified at HOME" the cameras deliver their first frames and the observation
# rate (counted from the node start) settles within ~1-2 s (2026-11-06 19:02:25: the
# first status had no frame age on two cameras and obs 0.5 Hz, the next one was fine).
NODE_WARMUP_S = 20.0
# stop_real.sh stops the node (PROTECT/damping) only with every joint this close to HOME.
STOP_HOME_TOLERANCE_DEG = 5.0


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def wait_node(report: Report, pid: int, *, log: Path | None = None,
              alive: Callable[[int], bool] = _alive, clock: Callable[[], float] = time.monotonic,
              sleep: Callable[[float], None] = time.sleep,
              start_timeout_s: float = NODE_START_TIMEOUT_S,
              ready_timeout_s: float = NODE_READY_TIMEOUT_S,
              warmup_s: float = NODE_WARMUP_S) -> None:
    """Wait until the hardware node of process ``pid`` verified both arms at HOME and then
    reports both arms and every camera healthy (frames, ~30 Hz observations)."""
    log = LOG_DIR / "hardware.log" if log is None else log
    begun = clock()
    started_at = None
    verified_at = None
    station = load_station()
    while True:
        try:
            text = log.read_text(errors="replace")
        except OSError:
            text = ""
        session = parse_node_session(text, pid=pid)
        now = clock()
        if session.started and started_at is None:
            started_at = now
        if session.verified and not session.manual and not session.failed:
            problems = (
                status_problems(session.status, list(station.CAN_PORTS), list(station.CAMERAS))
                if session.status
                else ["还没有状态输出 / no status yet"]
            )
            if not problems:
                report.ok("硬件节点", f"pid {pid}: 两臂已确认在零位并保持,相机和观测正常 / "
                          "both arms verified at HOME, cameras and observations healthy")
                return
            verified_at = now if verified_at is None else verified_at
            if now - verified_at > warmup_s:
                report.fail("硬件节点", f"两臂已在零位保持,但 {warmup_s:.0f} s 后状态仍不正常:\n         "
                            + "\n         ".join(problems),
                            "检查相机 USB 线后重启: cd ~/arx-x5-teleop && bash robodojo/stop_real.sh,"
                            "再 cd ~/arx-x5-teleop && bash robodojo/start_real.sh")
                return
            sleep(0.5)
            continue
        if session.manual:
            report.fail("硬件节点", "自动回零没有完成,需要人工处理 / MANUAL INTERVENTION:\n         "
                        + session.manual,
                        "节点仍在保持两臂: 先托住两臂,再运行 cd ~/arx-x5-teleop && bash robodojo/stop_real.sh --force")
            return
        if session.failed or (session.failure and not session.verified):
            why = "\n         ".join(session.failure[:6]) or "见 robodojo/logs/hardware.log"
            report.fail("硬件节点", "启动报错 / node failed:\n         " + why,
                        "按报错处理;臂若处于阻尼请托住")
            return
        if not alive(pid):
            report.fail("硬件节点", f"pid {pid} 已退出,没有完成启动 / exited before HOME was verified",
                        "看上方输出和 robodojo/logs/hardware.log")
            return
        if started_at is None and now - begun > start_timeout_s:
            report.fail("硬件节点", f"{start_timeout_s:.0f} s 内节点没有启动 / node did not start",
                        "看上方输出;节点进程仍在,运行 cd ~/arx-x5-teleop && bash robodojo/stop_real.sh --force 停止")
            return
        if started_at is not None and now - started_at > ready_timeout_s:
            report.fail("硬件节点", f"启动后 {ready_timeout_s:.0f} s 仍未确认零位 / HOME not verified",
                        "节点可能在保持两臂: 先托住两臂,再运行 cd ~/arx-x5-teleop && bash robodojo/stop_real.sh --force")
            return
        sleep(0.5)


def joints_deg(status: str) -> dict[str, list[float]]:
    """'... joints_deg=[left_arm=(90.0,0.1,...) right_arm=(...)]' -> {arm: [deg, ...]}."""
    match = re.search(r"joints_deg=\[(.*?)\]", status)
    if not match:
        return {}
    out = {}
    for name, values in re.findall(r"(\w+)=\(([^)]*)\)", match.group(1)):
        try:
            out[name] = [float(v) for v in values.split(",")]
        except ValueError:
            continue
    return out


def home_problems(status: str, home: dict[str, Sequence[float]],
                  tolerance_deg: float = STOP_HOME_TOLERANCE_DEG) -> list[str]:
    joints = joints_deg(status)
    problems = []
    for group, target in home.items():
        values = joints.get(group)
        label = ARM_NAMES.get(group, group)
        if values is None or len(values) < len(target):
            problems.append(f"{label}: 状态里没有关节角")
            continue
        errors = [abs(v - t) for v, t in zip(values, target)]
        worst = max(range(len(errors)), key=errors.__getitem__)
        if errors[worst] > tolerance_deg:
            problems.append(f"{label}: J{worst + 1} 离零位 {errors[worst]:.1f}° (> {tolerance_deg:.0f}°)")
    return problems


def check_at_home(report: Report, pid: int, *, now: float | None = None, log: Path | None = None,
                  home: dict[str, Sequence[float]] | None = None) -> None:
    """stop_real.sh: the node of ``pid`` reported, just now, both arms within 5 deg of HOME."""
    now = time.time() if now is None else now
    log = LOG_DIR / "hardware.log" if log is None else log
    home = dict(load_station().HOME_Q_DEG) if home is None else home
    try:
        text = log.read_text(errors="replace")
    except OSError:
        text = ""
    session = parse_node_session(text, pid=pid)
    fix = "先在 EVA 里 HOME(关 ARM 后点 RESET/HOME,或按左手 X),等两臂回零后再停;" \
          "或托住两臂后用 cd ~/arx-x5-teleop && bash robodojo/stop_real.sh --force"
    if not session.started or session.status_time is None:
        report.fail("两臂在零位", f"日志里没有 pid {pid} 的状态,无法确认两臂在零位", fix)
        return
    if abs(now - session.status_time) > STATUS_MAX_AGE_S:
        report.fail("两臂在零位", f"最近一次状态是 {now - session.status_time:.0f} s 前,无法确认", fix)
        return
    problems = home_problems(session.status, home)
    if problems:
        report.fail("两臂在零位", "停止后会进入阻尼、臂会下沉:\n         " + "\n         ".join(problems), fix)
        return
    report.ok("两臂在零位", f"两臂各关节都在零位 {STOP_HOME_TOLERANCE_DEG:.0f}° 以内")


def _pid_arg(args: Sequence[str]) -> int:
    if not args or not args[0].isdigit():
        raise ValueError("需要硬件节点的 pid")
    return int(args[0])


# ------------------------------------------------------------------------- main


def load_station():
    path = REPO_DIR / "src" / "robots" / "zoo" / "arx_x5" / "station.py"
    spec = importlib.util.spec_from_file_location("robodojo_station", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_last_run(report: Report, *, log: Path | None = None) -> None:
    """No node running: what the last run ended with (power loss, lost cameras)."""
    log = LOG_DIR / "hardware.log" if log is None else log
    try:
        text = log.read_text(errors="replace")
    except OSError:
        report.ok("上次运行", "没有 hardware.log(还没运行过硬件节点)")
        return
    session = parse_node_session(text)
    if not session.started:
        report.ok("上次运行", "日志里没有硬件节点的运行记录")
        return
    when = _clock(session.started_at) if session.started_at else "?"
    if session.power_loss_at is not None:
        report.warn("上次运行", f"pid {session.pid}(启动于 {when})在 {_clock(session.power_loss_at)} "
                    f"出现机械臂掉电(电机电压过低,故障码 0x4),之后一直处于阻尼:\n         {session.power_loss}",
                    "确认两臂已恢复供电、急停已松开;上面的 CAN 检查失败就按提示重拉 CAN;然后 start_real.sh")
    if session.cameras_lost:
        report.warn("上次运行相机", "运行中断开过: " + ", ".join(session.cameras_lost)
                    + "(USB 断开,常与断电或线缆松动同时出现)", "确认上面的相机检查通过")
    if session.power_loss_at is None and not session.cameras_lost:
        report.ok("上次运行", f"pid {session.pid}(启动于 {when})没有掉电或相机断开的记录")


def check_services(report: Report) -> None:
    names = {"eva": "bin/eva", "webxr": "vr_webxr/node.py"}
    running = [name for name, mark in names.items()
               if any(mark in " ".join(argv) for _pid, argv in processes())]
    if running:
        report.ok("遥操作服务", "在运行: " + ", ".join(running))
    else:
        report.ok("遥操作服务", "没有在运行(start_real.sh 会启动)")


def diagnose(report: Report) -> None:
    """Read-only: why a start fails or the arms do not answer (check_hw.sh)."""
    node_running = bool(node_pids(processes()))
    check_conflicts(report, allow_node=True)
    check_can(report, idle_required=not node_running)
    check_cameras(report)
    if node_running:
        check_node(report)
    else:
        report.ok("硬件节点", "没有在运行")
        check_last_run(report)
    check_services(report)
    check_pico(report, None)


STAGES = {
    "tests": ("离线软件测试", lambda r, a: check_tests(r, force="--force" in a)),
    "hardware": ("使能机械臂前", lambda r, a: (check_kernel(r), check_tests(r), check_conflicts(r, allow_node=False),
                                           check_can(r), check_cameras(r))),
    "stack": ("启动遥操作服务前", lambda r, a: (check_tests(r), check_conflicts(r, allow_node=True),
                                             check_node(r))),
    "eva": ("EVA 启动后", lambda r, a: (check_eva(r), check_node(r))),
    "pico": ("连接 PICO 前", lambda r, a: (check_webxr_token(r), check_pico(r, a[0] if a else None))),
    "pico-connected": ("打开 PICO 页面后", lambda r, a: check_pico_connected(r, _since(a))),
    "wait-node": ("等待硬件节点确认零位", lambda r, a: wait_node(r, _pid_arg(a))),
    "at-home": ("停止硬件节点前", lambda r, a: check_at_home(r, _pid_arg(a))),
    "diagnose": ("连接诊断(只读,不使能机械臂)", lambda r, a: diagnose(r)),
}


def main(argv: Sequence[str]) -> int:
    if not argv or argv[0] not in STAGES:
        print(__doc__, file=sys.stderr)
        return 2
    title, run = STAGES[argv[0]]
    print(f"[robodojo 自检] {title}", flush=True)
    report = Report()
    try:
        run(report, list(argv[1:]))
    except Exception as error:  # a broken check must stop the start, not wave it through
        report.fail("自检程序本身出错", f"{type(error).__name__}: {error}", "把这段输出发给维护者")
    if report.failures:
        print(f"[robodojo 自检] {report.failures} 项失败:未就绪,不继续。", flush=True)
        return 1
    extra = f",{report.warnings} 项注意" if report.warnings else ""
    print(f"[robodojo 自检] 全部通过{extra}。", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
