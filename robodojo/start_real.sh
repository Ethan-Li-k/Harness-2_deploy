#!/usr/bin/env bash
# One command for the real Robodojo PICO teleop (user, 2026-11-06: no "yes", at most one or
# two commands). Only a person standing at the arms runs this, after putting both arms
# roughly at HOME (J1 = +90 left / -90 right, folded) and clearing 1.5 m around them.
#
#   bash robodojo/start_real.sh          hardware node + WebXR + EVA + PICO page
#   bash robodojo/start_real.sh slow     same with x5_vr_slow.py (lower speed limits)
#   env: GRIP_MODE=hold|toggle  PICO_SERIAL=<adb serial>  GRIPPER_OPEN_POS / GRIPPER_CLOSE_POS
#        OPEN_CONSOLE=0 (do not open the EVA console in Firefox on this desktop)
# Runs from any directory. Re-running it after a failure resumes: a hardware node it
# started that still runs is reused (no new connection), a running WebXR + EVA too.
# Browser pages open only once their backend is up: the EVA console after EVA passed its
# check (an early or reloaded console page used to switch EVA out of COLLECT), the PICO
# page last.
#
# Steps, each stopping with the reason on failure:
#   1. robodojo/run_hardware.sh in the background, in its own session (pid file
#      robodojo/run/hardware.pid; its console in robodojo/run/hardware.console, the node log
#      in robodojo/logs/hardware.log). It runs every automatic preflight check before the
#      SDK is loaded, then the node connects, holds, and HOMEs an arm off HOME by itself.
#   2. preflight.py wait-node: wait for "verified at HOME and holding position" of THIS pid.
#   3. robodojo/start_stack.sh real [slow], then robodojo/connect_pico.sh.
# A failure after the node holds the arms never stops the node (stopping = damping = the
# arms sink): support the arms first, then bash robodojo/stop_real.sh --force.
# Ctrl+C here only stops this script; the node keeps holding. Stop everything:
#   bash robodojo/stop_real.sh   (refuses unless both arms are at HOME; --force skips that)
set -euo pipefail
SPEED="${1:-}"
[[ -z "$SPEED" || "$SPEED" == slow || "$SPEED" == fast ]] || { echo "Usage: $0 [slow]" >&2; exit 2; }
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/env.sh"
cd "$ARX_REPO_DIR"
umask 077
mkdir -p "$ROBODOJO_RUN_DIR" "$ROBODOJO_LOG_DIR"
say() { printf '[start_real] %s\n' "$*"; }
die() { printf '[start_real] 错误 / ERROR: %s\n' "$*" >&2; exit 1; }

HW_PID_FILE="$ROBODOJO_RUN_DIR/hardware.pid"
# Headset log recorder in the background (robodojo/logs/pico/); stop_real.sh stops it.
# It waits for the headset and survives headset restarts / adb drops.
if [[ -f "$ROBODOJO_RUN_DIR/pico_logcat.pid" ]] && kill -0 "$(cat "$ROBODOJO_RUN_DIR/pico_logcat.pid")" 2>/dev/null; then
  :
elif command -v adb >/dev/null 2>&1; then
  setsid bash "$ROBODOJO_DIR/pico_logcat.sh" ${PICO_SERIAL:+"$PICO_SERIAL"} >>"$ROBODOJO_LOG_DIR/pico_logcat.console" 2>&1 </dev/null &
  echo "$!" >"$ROBODOJO_RUN_DIR/pico_logcat.pid"
fi
STOP_HINT="cd ~/arx-x5-teleop && bash robodojo/stop_real.sh"
running() { [[ -f "$ROBODOJO_RUN_DIR/$1.pid" ]] && kill -0 "$(cat "$ROBODOJO_RUN_DIR/$1.pid")" 2>/dev/null; }
# A node this script started: the pid leads its own session and runs the launcher/node.
our_node() {
  local pid="$1" sid
  sid="$(ps -o sid= -p "$pid" 2>/dev/null | tr -d ' ')" || return 1
  [[ "$sid" == "$pid" ]] || return 1
  tr '\0' ' ' <"/proc/$pid/cmdline" 2>/dev/null | grep -q -e 'examples/hardware/arx_x5/node.py' -e 'run_hardware.sh'
}

RESUME_NODE=0
if running hardware; then
  if our_node "$(cat "$HW_PID_FILE")"; then
    RESUME_NODE=1
  else
    die "robodojo/run/hardware.pid (pid $(cat "$HW_PID_FILE")) 仍在运行但不是硬件节点 / already running and not a hardware node. 检查后删除该文件"
  fi
fi
if (( ! RESUME_NODE )); then
  for name in fake webxr eva; do
    running "$name" && die "$name 已在运行 (pid $(cat "$ROBODOJO_RUN_DIR/$name.pid")) / already running. 停止: $STOP_HINT"
  done
fi
running fake && die "模拟节点在运行 / the fake node is running. 停止: cd ~/arx-x5-teleop && bash robodojo/stop_stack.sh"

CONSOLE="$ROBODOJO_RUN_DIR/hardware.console"
if (( RESUME_NODE )); then
  HW_PID="$(cat "$HW_PID_FILE")"
  say "1/4 硬件节点已在运行 (pid $HW_PID),接着往下 / the hardware node is already running, resuming"
else
rm -f "$HW_PID_FILE"
: >"$CONSOLE"
say "1/4 启动硬件节点(先自检;代码改过时离线测试约 2 分钟)/ starting the hardware node"
# Own session (setsid), SIGINT/SIGQUIT back to default as in start_stack.sh start_service,
# so stop_real.sh's INT reaches the node's PROTECT + close shutdown. The pid stays the
# session leader through run_hardware.sh's exec of node.py.
setsid python -c 'import os, signal, sys
for s in (signal.SIGINT, signal.SIGQUIT):
    signal.signal(s, signal.SIG_DFL)
os.execvp(sys.argv[1], sys.argv[1:])' bash "$ROBODOJO_DIR/run_hardware.sh" >>"$CONSOLE" 2>&1 </dev/null &
HW_PID=$!
echo "$HW_PID" >"$HW_PID_FILE"
fi

# A resumed node: show only what it prints from now on.
if (( RESUME_NODE )); then TAIL_FROM=0; else TAIL_FROM=+1; fi
tail -n "$TAIL_FROM" -F "$CONSOLE" 2>/dev/null &
TAIL_PID=$!
stop_tail() { kill "$TAIL_PID" 2>/dev/null || true; wait "$TAIL_PID" 2>/dev/null || true; }
on_interrupt() {
  stop_tail
  printf '\n[start_real] 已中断本脚本;硬件节点 (pid %s) 仍在后台运行、保持两臂。\n' "$HW_PID" >&2
  printf '[start_real] 停止: cd ~/arx-x5-teleop && bash robodojo/stop_real.sh(不在零位时先 HOME,或托住两臂后加 --force)\n' >&2
  exit 130
}
trap on_interrupt INT TERM

if ! python "$ROBODOJO_DIR/preflight.py" wait-node "$HW_PID"; then
  stop_tail
  # A node that is about to exit gets a moment; one still running after that holds the arms.
  for _ in $(seq 30); do kill -0 "$HW_PID" 2>/dev/null || break; sleep 0.1; done
  if kill -0 "$HW_PID" 2>/dev/null; then
    die "硬件节点仍在运行并保持两臂(没有自动停止:停止会进入阻尼、臂会下沉)。
    先托住两臂,再运行: bash robodojo/stop_real.sh --force
    The node is still holding the arms (not stopped automatically: stopping means damping).
    Support both arms, then run: cd ~/arx-x5-teleop && bash robodojo/stop_real.sh --force"
  fi
  rm -f "$HW_PID_FILE"
  die "硬件节点没有启动成功,已退出(见上方输出和 robodojo/logs/hardware.log)。
    完整诊断(只读): cd ~/arx-x5-teleop && bash robodojo/check_hw.sh
    若臂处于阻尼(无力),请托住。 / The node exited; if an arm is limp (damping), support it."
fi
stop_tail
trap - INT TERM

RETRY_HINT="cd ~/arx-x5-teleop && bash robodojo/start_real.sh${SPEED:+ $SPEED}"
if running webxr && running eva; then
  say "2/4 WebXR + EVA 已在运行,检查 / the teleop services are already running, checking"
  if ! python "$ROBODOJO_DIR/preflight.py" eva; then
    die "遥操作服务运行中但未就绪;硬件节点仍在零位保持。重启服务: cd ~/arx-x5-teleop && bash robodojo/stop_stack.sh && $RETRY_HINT
    或停止全部: $STOP_HINT"
  fi
elif running webxr || running eva; then
  die "WebXR / EVA 只有一个在运行 / only one of WebXR and EVA runs. 重启服务: cd ~/arx-x5-teleop && bash robodojo/stop_stack.sh && $RETRY_HINT"
else
  say "2/4 启动 WebXR + EVA(后端)/ starting the teleop services (backend)"
  if ! bash "$ROBODOJO_DIR/start_stack.sh" real ${SPEED:+"$SPEED"}; then
    die "遥操作服务没有启动;硬件节点仍在零位保持。修好后重新运行: $RETRY_HINT
    或停止全部: $STOP_HINT"
  fi
fi

# Front ends only now, once EVA answered its check: first the console on this desktop.
EVA_URL="http://127.0.0.1:8080/"
say "3/4 打开 EVA 控制台 / opening the EVA console: $EVA_URL"
# Firefox (user, 2026-11-06): a new tab in the running Firefox, or a new Firefox; in its
# own session so it outlives this script and never gets its Ctrl+C.
if [[ "${OPEN_CONSOLE:-1}" != 0 && -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]] && command -v firefox >/dev/null 2>&1; then
  setsid firefox --new-tab "$EVA_URL" >/dev/null 2>&1 </dev/null &
  say "    已在 Firefox 打开(若已有旧的控制台标签页,请关掉旧的)/ opened in Firefox"
else
  say "    没有自动打开(无图形界面、没装 firefox 或 OPEN_CONSOLE=0),请用 Firefox 打开 $EVA_URL"
fi

say "4/4 连接 PICO,打开头显页面 / connecting the headset and opening its page"
if ! bash "$ROBODOJO_DIR/connect_pico.sh" ${PICO_SERIAL:+"$PICO_SERIAL"}; then
  die "PICO 没有连上(服务和硬件节点都在运行)。检查头显(开机、USB 调试已允许)后重新运行: $RETRY_HINT
    或停止全部: $STOP_HINT"
fi

cat <<EOF
[start_real] 就绪 / ready.
  EVA 控制台: http://127.0.0.1:8080/
  头显: 进入 MR,开 ARM(B),握住 Grip 跟随;握住时看向工位正前方。
  ARM 开着时不要刷新或新开控制台页面(会被拒绝切换,先关 ARM)。
  日志: $ROBODOJO_LOG_DIR/{hardware,eva,webxr}.log  头显: $ROBODOJO_LOG_DIR/pico/
  停止: $STOP_HINT   (先 HOME;异常先断电)
EOF
