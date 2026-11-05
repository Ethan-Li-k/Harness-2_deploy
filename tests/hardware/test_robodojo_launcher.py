"""Robodojo launcher contract. Text checks only: these scripts are never executed in tests."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = REPO_ROOT / "examples" / "hardware" / "arx_x5" / "run_hardware.sh"
ROBODOJO = REPO_ROOT / "robodojo" / "run_hardware.sh"
FAKE = REPO_ROOT / "robodojo" / "start_stack.sh"


def _code_lines(path: Path) -> list[str]:
    return [
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def test_upstream_launcher_refuses_before_any_action() -> None:
    lines = _code_lines(UPSTREAM)
    assert lines[0] == "set -euo pipefail"
    assert lines[1].startswith("printf") and "robodojo/run_hardware.sh" in lines[1]
    assert lines[2] == "exit 2"


def test_robodojo_launcher_uses_station_settings() -> None:
    script = ROBODOJO.read_text()
    for flag in (
        "--arm-type 0",
        '--gripper-open-pos "$GRIPPER_OPEN_POS"',
        '--gripper-close-pos "$GRIPPER_CLOSE_POS"',
        'GRIPPER_OPEN_POS="${GRIPPER_OPEN_POS:-4.0}"',
        'GRIPPER_CLOSE_POS="${GRIPPER_CLOSE_POS:-0.0}"',
        "need 0 <= close < open <= 5",
        "--left-can-port can1",
        "--right-can-port can3",
        "--rate 30",
        "--eva-config robodojo/configs/x5_vr.py",
        "--realsense-native-resolution 848x480",
    ):
        assert flag in script, flag
    assert "ref/repo/ARX5_beta" in script
    assert 'read -r -p \'Type "yes" to continue: \'' in script


def test_robodojo_launcher_never_configures_can_or_moves_at_startup() -> None:
    code = "\n".join(_code_lines(ROBODOJO))
    for forbidden in (
        "sudo",
        "slcand",
        "modprobe",
        "ip link set",
        "reset_hardware",
        "clear_gripper_error",
        "--start-at-zero",
        "--initial-gripper-scalar",
        "--arm-type 2",
        "-3.4",
    ):
        assert forbidden not in code, forbidden


def test_stack_script_never_starts_hardware_or_loads_the_sdk() -> None:
    lines = _code_lines(FAKE)
    started = [line for line in lines if line.startswith("start_service ")]
    assert [line.split()[1] for line in started] == ["fake", "webxr", "eva"]
    assert started[0] == "start_service fake bash examples/hardware/arx_x5/run_fake.sh"
    code = "\n".join(lines)
    for forbidden in ("bimanual", "ARX_SDK_DIR", "eva-x5", "slcand", "sudo", "exec "):
        assert forbidden not in code, forbidden
    assert not any(line.startswith(("bash robodojo/run_hardware", "run_hardware")) for line in lines)


def test_node_defaults_are_robodojo() -> None:
    from examples.hardware.arx_x5 import node

    args = node.build_arg_parser().parse_args([])
    assert args.arm_type == 0
    assert (args.gripper_open_pos, args.gripper_close_pos) == (4.0, 0.0)
    assert args.initial_gripper_scalar is None
    assert not args.start_at_zero
    assert args.realsense_profile == "auto"
    assert args.realsense_native_resolution == "848x480"


def test_start_stack_restores_sigint_so_stop_stack_can_interrupt_services() -> None:
    """Background jobs of a non-interactive shell ignore SIGINT; without the reset,
    stop_stack.sh's INT is a no-op and services only die on the TERM fallback."""
    text = FAKE.read_text()
    body = text[text.index("start_service() {") :]
    body = body[: body.index("\n}\n")]
    assert "signal.SIG_DFL" in body and "signal.SIGINT" in body
    assert "os.execvp(sys.argv[1], sys.argv[1:])" in body  # exec keeps pid == session id
    assert 'setsid python -c' in body


def test_webxr_token_is_passed_with_equals_since_it_may_start_with_a_dash() -> None:
    text = FAKE.read_text()
    assert '--token="$(cat "$ROBODOJO_RUN_DIR/vr_token")"' in text
    assert '--token "' not in text
