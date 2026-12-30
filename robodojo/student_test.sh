#!/usr/bin/env bash
# Real-robot test of the sim S1-S3 plug student (s13s-1600). Only a person standing at the arms runs
# the commands that can move them (s1 / s2 / s3 / run; node startup HOMEs an arm that is off HOME).
# Full procedure: robodojo/STUDENT_REAL_TEST.md
#
#   bash robodojo/student_test.sh up        hardware node only (no EVA) + student server on lzk5090 + ssh tunnel + check
#   bash robodojo/student_test.sh check     read-only: node healthy, at HOME, cameras fresh, EVA off, student reachable
#   bash robodojo/student_test.sh dry       read-only: live view -> student -> printed plan (nothing is sent)
#   bash robodojo/student_test.sh s1        MOVES: grasp + lift, stop (then retrace back to the start pose)
#   bash robodojo/student_test.sh s2        MOVES: grasp, lift, carry to the handover pose
#   bash robodojo/student_test.sh s3        MOVES: grasp, lift, carry, hand over to the other arm
#   bash robodojo/student_test.sh run S1 [student_rollout.py options]   e.g. --slow 4 --max-vel 0.4
#   bash robodojo/student_test.sh back [RUN_DIR]   MOVES: after 's' (stay), retrace the last real run (or RUN_DIR) to HOME
#   bash robodojo/student_test.sh direct-home   MOVES: straight to HOME one arm at a time (after S3 / handover), plan checked first
#   bash robodojo/student_test.sh rtc-up    RTC student server (rtc_server.py, port 26521, GPU1) + its tunnel
#   bash robodojo/student_test.sh rtc S3 [student_rollout.py options]   MOVES: real-time chunking run
#   bash robodojo/student_test.sh rtc-stop  stop the RTC student server
#   bash robodojo/student_test.sh home      start EVA (WebXR + EVA) to HOME from its console, when a retrace failed
#   bash robodojo/student_test.sh unhome    stop EVA again (the hardware node keeps holding)
#   bash robodojo/student_test.sh down      close the tunnel; stop the hardware node (only at HOME, stop_real.sh)
#   bash robodojo/student_test.sh server-stop   stop the student server on lzk5090 (frees its GPU)
#
# env: STUDENT_HOST (lzk5090) STUDENT_PORT (26520) STUDENT_GPU (1) STUDENT_CKPT (s13s-1600 on lzk5090)
#      STUDENT_OPTS: options for every moving run, default = the 2026-11-10 21:36 validated set
#      (gravity-sag anchor on the last command + gripper lock with handover interlock); later options override
set -euo pipefail
CMD="${1:-}"
[[ -n "$CMD" ]] || { sed -n '2,23p' "$0"; exit 2; }
shift || true
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/env.sh"
cd "$ARX_REPO_DIR"
umask 077
mkdir -p "$ROBODOJO_RUN_DIR" "$ROBODOJO_LOG_DIR"

HOST="${STUDENT_HOST:-lzk5090}"
PORT="${STUDENT_PORT:-26520}"
GPU="${STUDENT_GPU:-1}"
CKPT="${STUDENT_CKPT:-/lizekai/RSIws/experiments/plug-sameside-teacher-20261108/student-ckpts/s13s-1600.npz}"
REMOTE=/lizekai/RSIws/experiments/plug-real-s13-20261110/deploy
RTC_PORT="${STUDENT_RTC_PORT:-26521}"
# 2026-11-10 21:36 validated: --anchor command (deltas on the last command: no gravity-sag build-up per block) +
# gripper lock (binary, close at < 0.5, open after 3 steps > 0.8, closed >= 15 steps) + handover release interlock
# 2026-11-11 (T001): hold band 0.3-0.5 (a receiver closed on the giver's fingers reads 0.52-0.67); the S3 handover
# keep-out / close gate / re-grasp (handover_guard.py) is on by default, --no-handover-guard turns it off
STUDENT_OPTS="${STUDENT_OPTS:---anchor command --anchor-tol-deg 3 --grip-min-closed 15 --grip-open-confirm 3 --handover-zone-m 0.15 --hold-band 0.3 0.5}"
SERVER_SCRIPT=run_student.sh
SESSION_PREFIX=real-student
if [[ "$CMD" == rtc* ]]; then PORT="$RTC_PORT"; SERVER_SCRIPT=run_student_rtc.sh; SESSION_PREFIX=real-student-rtc; fi
URL="http://127.0.0.1:$PORT/"
PY="$EVA_ENV_PREFIX/bin/python"
ROLLOUT="$ROBODOJO_DIR/student_rollout.py"
TUNNEL_PID="$ROBODOJO_RUN_DIR/student_tunnel_$PORT.pid"
[[ "$PORT" == 26520 && -f "$ROBODOJO_RUN_DIR/student_tunnel.pid" ]] && TUNNEL_PID="$ROBODOJO_RUN_DIR/student_tunnel.pid"
HW_PID_FILE="$ROBODOJO_RUN_DIR/hardware.pid"

say() { printf '[student_test] %s\n' "$*"; }
die() { printf '[student_test] 错误 / ERROR: %s\n' "$*" >&2; exit 1; }
running() { [[ -f "$ROBODOJO_RUN_DIR/$1.pid" ]] && kill -0 "$(cat "$ROBODOJO_RUN_DIR/$1.pid")" 2>/dev/null; }
listening() { [[ -n "$(ss -H -ltn "sport = :$1")" ]]; }
student_ready() { curl -s -m 5 "$URL" 2>/dev/null | grep -q '"ready": true'; }
eva_up() { pgrep -f '^([^ ]*python[^ ]* )?([^ ]*/bin/)?eva --config' >/dev/null 2>&1; }  # argv, not a substring (an ssh shell grepping for it is not EVA)
our_node() {
  local pid="$1" sid
  sid="$(ps -o sid= -p "$pid" 2>/dev/null | tr -d ' ')" || return 1
  [[ "$sid" == "$pid" ]] || return 1
  tr '\0' ' ' <"/proc/$pid/cmdline" 2>/dev/null | grep -q -e 'examples/hardware/arx_x5/node.py' -e 'run_hardware.sh'
}

start_node() {
  if running hardware; then
    our_node "$(cat "$HW_PID_FILE")" || die "robodojo/run/hardware.pid 在运行但不是硬件节点,检查后删除该文件"
    say "硬件节点已在运行 (pid $(cat "$HW_PID_FILE"))"
    return
  fi
  if pgrep -f 'examples/hardware/arx_x5/node.py' >/dev/null; then
    die "有一个不是本脚本/start_real.sh 启动的硬件节点在运行(手动终端里?)。用那个终端,或先停掉它"
  fi
  if running eva || running webxr || eva_up; then
    die "EVA/WebXR 在运行。先停: bash robodojo/stop_stack.sh(不会停硬件节点)"
  fi
  say "启动硬件节点(自检后连接两臂;不在零位的臂会自动慢速回零)。人站在急停旁。"
  local console="$ROBODOJO_RUN_DIR/hardware.console"
  rm -f "$HW_PID_FILE"
  : >"$console"
  # same launch as start_real.sh step 1: own session, default SIGINT so stop_real.sh reaches its shutdown
  setsid python -c 'import os, signal, sys
for s in (signal.SIGINT, signal.SIGQUIT):
    signal.signal(s, signal.SIG_DFL)
os.execvp(sys.argv[1], sys.argv[1:])' bash "$ROBODOJO_DIR/run_hardware.sh" >>"$console" 2>&1 </dev/null &
  local pid=$!
  echo "$pid" >"$HW_PID_FILE"
  tail -n +1 -F "$console" 2>/dev/null &
  local tail_pid=$!
  if ! python "$ROBODOJO_DIR/preflight.py" wait-node "$pid"; then
    kill "$tail_pid" 2>/dev/null || true
    if kill -0 "$pid" 2>/dev/null; then
      die "硬件节点仍在运行并保持两臂。先托住两臂再: bash robodojo/stop_real.sh --force"
    fi
    rm -f "$HW_PID_FILE"
    die "硬件节点没有启动成功(见上方输出、robodojo/logs/hardware.log;只读诊断 bash robodojo/check_hw.sh)"
  fi
  kill "$tail_pid" 2>/dev/null || true
  wait "$tail_pid" 2>/dev/null || true
  say "硬件节点就绪:两臂在零位保持 (pid $pid)"
}

start_server() {
  say "学生服务 ($HOST GPU$GPU, port $PORT, $(basename "$CKPT"))"
  ssh -o BatchMode=yes "$HOST" "curl -s -m 5 http://127.0.0.1:$PORT/ | grep -q '\"ready\": true'" && { say "  已在运行"; return; }
  ssh -o BatchMode=yes "$HOST" "tmux has-session -t $SESSION_PREFIX-$PORT 2>/dev/null || tmux new -d -s $SESSION_PREFIX-$PORT 'bash $REMOTE/$SERVER_SCRIPT $GPU $PORT $CKPT > $REMOTE/logs/student-$PORT.log 2>&1'"
  say "  启动中(加载 12 GB 底座 + 编译,约 2-4 分钟)..."
  for _ in $(seq 60); do
    sleep 5
    ssh -o BatchMode=yes "$HOST" "curl -s -m 5 http://127.0.0.1:$PORT/ | grep -q '\"ready\": true'" && { say "  就绪"; return; }
  done
  die "学生服务 5 分钟内没有就绪: ssh $HOST tail -30 $REMOTE/logs/student-$PORT.log"
}

start_tunnel() {
  if listening "$PORT"; then
    student_ready && { say "隧道已通 (127.0.0.1:$PORT)"; return; }
    die "本机端口 $PORT 已被占用但不是学生服务: ss -ltnp | grep $PORT"
  fi
  setsid ssh -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -N \
    -L "$PORT:127.0.0.1:$PORT" "$HOST" >>"$ROBODOJO_LOG_DIR/student_tunnel.log" 2>&1 </dev/null &
  echo "$!" >"$TUNNEL_PID"
  for _ in $(seq 20); do
    sleep 0.5
    student_ready && { say "隧道已通 (127.0.0.1:$PORT -> $HOST)"; return; }
  done
  die "隧道不通: 见 $ROBODOJO_LOG_DIR/student_tunnel.log"
}

check() {
  local ok=0
  say "检查(只读)"
  if running hardware && our_node "$(cat "$HW_PID_FILE")"; then say "  硬件节点: 运行中 (pid $(cat "$HW_PID_FILE"))"
  elif pgrep -f 'examples/hardware/arx_x5/node.py' >/dev/null; then say "  硬件节点: 运行中(手动启动)"
  else say "  硬件节点: 没有运行 -> bash robodojo/student_test.sh up"; ok=1; fi
  if eva_up; then say "  EVA 客户端: 在运行 -> bash robodojo/stop_stack.sh(会和学生抢着发指令)"; ok=1
  else say "  EVA 客户端: 已停"; fi
  if student_ready; then say "  学生服务: $(curl -s -m 5 "$URL" | python -c 'import json,sys; print(json.load(sys.stdin)["trained"].rsplit("/",1)[-1])')"
  else say "  学生服务: 连不上 $URL -> bash robodojo/student_test.sh up"; ok=1; fi
  if (( ok == 0 )); then
    "$PY" "$ROLLOUT" --probe || ok=1
  fi
  (( ok == 0 )) && say "可以开始" || say "未就绪,见上"
  return $ok
}

run_stage() {
  local stage="$1"; shift
  check || die "检查没通过"
  say "即将让机械臂运动($stage)。确认: 1.5 m 内无人;急停/电源在手边;充电器和插排已摆好;手放在急停上。"
  say "学生参数: $STUDENT_OPTS $*"
  # shellcheck disable=SC2086
  "$PY" "$ROLLOUT" --stop-after "$stage" $STUDENT_OPTS "$@"
}

case "$CMD" in
  up) start_node; start_server; start_tunnel; check ;;
  node) start_node ;;
  server) start_server ;;
  tunnel) start_tunnel ;;
  check) check ;;
  dry) check || die "检查没通过"; "$PY" "$ROLLOUT" --dry-run "$@" ;;
  s1) run_stage S1 "$@" ;;
  s2) run_stage S2 "$@" ;;
  s3) run_stage S3 "$@" ;;
  run) [[ $# -ge 1 ]] || die "用法: run S1|S2|S3 [选项]"; st="$1"; shift; run_stage "$st" "$@" ;;
  back)
    running hardware || pgrep -f 'examples/hardware/arx_x5/node.py' >/dev/null || die "硬件节点没有运行"
    eva_up && die "EVA 客户端在运行,先 bash robodojo/stop_stack.sh"
    say "沿上一次运行的路径退回起始零位。先用手取下夹爪里的充电器;人站在急停旁。"
    "$PY" "$ROLLOUT" --return-from "${1:-last}" "${@:2}" ;;
  direct-home)
    running hardware || pgrep -f 'examples/hardware/arx_x5/node.py' >/dev/null || die "硬件节点没有运行"
    eva_up && die "EVA 客户端在运行,先 bash robodojo/stop_stack.sh"
    say "直线回零(一只臂一只臂地走,先离线检查整条路径)。先用手取下夹爪里的充电器;人站在急停旁。"
    "$PY" "$ROLLOUT" --direct-home "$@" ;;
  home)
    say "启动 WebXR + EVA 用于回零。浏览器打开 http://127.0.0.1:8080/ ,在控制台点 HOME(RESET);完成后运行 bash robodojo/student_test.sh unhome"
    bash "$ROBODOJO_DIR/start_stack.sh" real ;;
  unhome) bash "$ROBODOJO_DIR/stop_stack.sh"; say "EVA 已停,硬件节点仍在保持" ;;
  down)
    if [[ -f "$TUNNEL_PID" ]] && kill -0 "$(cat "$TUNNEL_PID")" 2>/dev/null; then kill "$(cat "$TUNNEL_PID")"; say "隧道已关"; fi
    rm -f "$TUNNEL_PID"
    bash "$ROBODOJO_DIR/stop_real.sh" ;;
  rtc-up) start_server; start_tunnel; check ;;
  rtc) [[ $# -ge 1 ]] || die "用法: rtc S1|S2|S3 [选项]"; st="$1"; shift; run_stage "$st" --rtc --url "$URL" "$@" ;;
  rtc-stop)
    if [[ -f "$TUNNEL_PID" ]] && kill -0 "$(cat "$TUNNEL_PID")" 2>/dev/null; then kill "$(cat "$TUNNEL_PID")"; say "RTC 隧道已关"; fi
    rm -f "$TUNNEL_PID"
    ssh -o BatchMode=yes "$HOST" "tmux kill-session -t $SESSION_PREFIX-$PORT 2>/dev/null && echo stopped || echo 'not running'" ;;
  server-stop) ssh -o BatchMode=yes "$HOST" "tmux kill-session -t real-student-$PORT 2>/dev/null && echo stopped || echo 'not running'" ;;
  *) sed -n '2,23p' "$0"; exit 2 ;;
esac
