#!/usr/bin/env bash
# T024 InsertKey 学生服务（仿真 A2 dagr1-w05-3k-s41 + A3 edge0-6k，仿真 batch_server 协议，一个进程两个 ckpt）。
#   bash robodojo/ik_student.sh up       lzk5090 tmux real-ik-student-$PORT（GPU $IK_GPU）+ ssh 隧道 127.0.0.1:$PORT
#   bash robodojo/ik_student.sh status   只读：服务是否就绪、加载的 ckpt
#   bash robodojo/ik_student.sh down     关隧道、停这个实例
# 换权重：IK_CKPT_A2=/path/final.npz IK_CKPT_A3=/path/final.npz bash robodojo/ik_student.sh up（先 down）；
#         configs/insertkey.yaml 的 components.student_a2/a3.expect 要跟着改。不碰 26520 / 26521 等其他实例。
set -euo pipefail
CMD="${1:-}"; [[ -n "$CMD" ]] || { sed -n '2,7p' "$0"; exit 2; }
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/env.sh"
mkdir -p "$ROBODOJO_RUN_DIR" "$ROBODOJO_LOG_DIR"
HOST="${IK_HOST:-lzk5090}"; PORT="${IK_STUDENT_PORT:-26540}"; GPU="${IK_GPU:-3}"
E=/lizekai/RSIws/experiments
REMOTE=$E/insertkey-real-20261112
A2="${IK_CKPT_A2:-$E/insertkey-dagger-20261110/ckpt/dagr1-w05-3k-s41/final.npz}"
A3="${IK_CKPT_A3:-$E/insertkey-a2teacher-20261108/run/h200new-a23full-edge0-6k/final.npz}"
SESSION="real-ik-student-$PORT"
PIDF="$ROBODOJO_RUN_DIR/ik_student_tunnel.pid"; URL="http://127.0.0.1:$PORT/"
ready() { curl -s -m 3 "$URL" 2>/dev/null | grep -q '"ready": true'; }
case "$CMD" in
  up)
    ssh -o BatchMode=yes "$HOST" "test -f $REMOTE/code/run_student.sh || { echo '缺少 $REMOTE/code/run_student.sh'; exit 3; }; curl -s -m 3 http://127.0.0.1:$PORT/ | grep -q '\"ready\": true' || { tmux kill-session -t $SESSION 2>/dev/null; mkdir -p $REMOTE/logs; rm -f $REMOTE/logs/student-$PORT.ready; tmux new -d -s $SESSION 'bash $REMOTE/code/run_student.sh $GPU $PORT $A2 $A3 > $REMOTE/logs/student-$PORT.log 2>&1'; for i in \$(seq 300); do sleep 2; test -s $REMOTE/logs/student-$PORT.ready && break; done; }"
    if ! ready; then
      [[ -f "$PIDF" ]] && kill "$(cat "$PIDF")" 2>/dev/null || true
      setsid ssh -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -N -L "$PORT:127.0.0.1:$PORT" "$HOST" \
        >>"$ROBODOJO_LOG_DIR/ik_student_tunnel.log" 2>&1 </dev/null & echo $! >"$PIDF"
      for _ in $(seq 60); do sleep 0.5; ready && break; done
    fi
    if ready; then echo "[ik_student] 就绪 $URL"; curl -s -m 3 "$URL"; echo
    else echo "[ik_student] 服务不可达: ssh $HOST tail $REMOTE/logs/student-$PORT.log"; exit 1; fi ;;
  status)
    if ready; then curl -s -m 3 "$URL"; echo; else echo "没有运行（或隧道没开）"; fi ;;
  down)
    [[ -f "$PIDF" ]] && kill "$(cat "$PIDF")" 2>/dev/null || true; rm -f "$PIDF"
    ssh -o BatchMode=yes "$HOST" "tmux kill-session -t $SESSION 2>/dev/null || true"; echo "[ik_student] 已关闭" ;;
  *) sed -n '2,7p' "$0"; exit 2 ;;
esac
