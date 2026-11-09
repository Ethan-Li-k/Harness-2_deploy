#!/usr/bin/env bash
# Stop what robodojo/start_real.sh started: the WebXR + EVA services, then the hardware node.
#
#   bash robodojo/stop_real.sh           only if the node's latest status (< 5 s old) has
#                                        every joint of both arms within 5 deg of HOME
#   bash robodojo/stop_real.sh --force   skip that check: SUPPORT BOTH ARMS FIRST
#
# Stopping the node puts the arms in PROTECT/damping (no gravity hold): off HOME they sink.
# So without --force it refuses and says to HOME first (EVA: ARM off, RESET/HOME, or the
# left X button). Order: stop_stack.sh (services; it never signals the hardware node), then
# SIGINT to the node's own session (its PROTECT + close shutdown), wait for it to exit.
# A node started by hand in a terminal (run_hardware.sh) is not touched: Ctrl+C it there.
# Anything abnormal: cut power first.
set -euo pipefail
FORCE=0
case "${1:-}" in
  "") ;;
  --force) FORCE=1 ;;
  *) echo "Usage: $0 [--force]" >&2; exit 2 ;;
esac
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/env.sh"
cd "$ARX_REPO_DIR"
say() { printf '[stop_real] %s\n' "$*"; }

HW_PID_FILE="$ROBODOJO_RUN_DIR/hardware.pid"
# Trusted only if that pid still leads its own session and runs the hardware launcher or
# node, so a stale file never signals an unrelated process group.
ours() {
  local pid="$1" sid
  sid="$(ps -o sid= -p "$pid" 2>/dev/null | tr -d ' ')" || return 1
  [[ "$sid" == "$pid" ]] || return 1
  tr '\0' ' ' <"/proc/$pid/cmdline" 2>/dev/null | grep -q -e 'examples/hardware/arx_x5/node.py' -e 'run_hardware.sh'
}

stop_pico_logcat() { bash "$ROBODOJO_DIR/stop_pico_logcat.sh" || true; }

# Any process of that session still running (an exited, not yet reaped one does not count).
session_alive() { ps -o stat= --sid "$1" 2>/dev/null | grep -qv '^Z'; }

HW_PID=""
if [[ -f "$HW_PID_FILE" ]]; then
  HW_PID="$(cat "$HW_PID_FILE")"
  if ! [[ "$HW_PID" =~ ^[0-9]+$ ]] || ! ours "$HW_PID"; then
    say "robodojo/run/hardware.pid ($HW_PID) 不是正在运行的硬件节点,忽略 / stale pid file"
    rm -f "$HW_PID_FILE"
    HW_PID=""
  fi
fi

if [[ -z "$HW_PID" ]]; then
  bash "$ROBODOJO_DIR/stop_stack.sh"
  if pgrep -f 'examples/hardware/arx_x5/node.py' >/dev/null 2>&1; then
    say "有一个不是 start_real.sh 启动的硬件节点在运行:在它自己的终端按 Ctrl+C(先 HOME)。"
    say "A hardware node not started by start_real.sh is running: Ctrl+C it in its terminal (HOME first)."
    exit 1
  fi
  stop_pico_logcat
  say "没有由 start_real.sh 启动的硬件节点 / no hardware node to stop"
  exit 0
fi

if (( FORCE )); then
  say "--force: 不检查零位。两臂随后进入阻尼、会下沉,请托住两臂。 / not checking HOME: support both arms."
elif ! python "$ROBODOJO_DIR/preflight.py" at-home "$HW_PID"; then
  say "没有停止任何东西 / nothing was stopped."
  say "先在 EVA 里 HOME(关 ARM 后点 RESET/HOME,或按左手 X),再运行 cd ~/arx-x5-teleop && bash robodojo/stop_real.sh;"
  say "或托住两臂后: cd ~/arx-x5-teleop && bash robodojo/stop_real.sh --force"
  exit 1
fi

bash "$ROBODOJO_DIR/stop_stack.sh"
say "停止硬件节点 (session $HW_PID) / stopping the hardware node"
kill -INT -- "-$HW_PID" 2>/dev/null || true
for _ in $(seq 1 200); do
  session_alive "$HW_PID" || break
  sleep 0.1
done
if session_alive "$HW_PID"; then
  say "硬件节点 20 s 内没有退出 (session $HW_PID)。看 robodojo/logs/hardware.log;异常先断电。"
  say "The hardware node did not exit within 20 s; check the log, cut power if anything is abnormal."
  exit 1
fi
rm -f "$HW_PID_FILE"
stop_pico_logcat
say "全部已停止;两臂处于阻尼 / everything stopped; the arms are in damping."
