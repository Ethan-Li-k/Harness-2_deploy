#!/usr/bin/env bash
# T030（2026-11-14）InsertKey A2/A3 真机微调学生服务：T028 A final（ikft-a-lr2.5e-5/final，A2 和 A3 共用一个模型，
# SigLIP + 动作专家用真机示教微调，v3.1 零位，只有左手给出的示教）。仿真 batch_server 协议，服务里的名字 ft。
# 和仿真学生 26540（a2 / a3）并存；configs/insertkey.yaml 里左手给出用它、右手给出用仿真学生（impl pi05_by_giver）。
#   bash robodojo/ik_student_ft.sh up       lzk5090 tmux real-ik-student-ft-$PORT（GPU $GPU）+ ssh 隧道 127.0.0.1:$PORT
#   bash robodojo/ik_student_ft.sh status   只读
#   bash robodojo/ik_student_ft.sh down     关隧道、停这个实例（不碰 26540）
# 换权重：IK_FT_CKPT=/lizekai/.../final.npz bash robodojo/ik_student_ft.sh up（先 down），configs/insertkey.yaml 的 expect 跟着改。
set -euo pipefail
CMD="${1:-}"; [[ -n "$CMD" ]] || { sed -n '2,8p' "$0"; exit 2; }
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/env.sh"
mkdir -p "$ROBODOJO_RUN_DIR" "$ROBODOJO_LOG_DIR"
HOST="${IK_FT_HOST:-lzk5090}"; PORT="${IK_FT_PORT:-26543}"; GPU="${IK_FT_GPU:-2}"
E=/lizekai/RSIws/experiments; REMOTE=$E/insertkey-real-20261112
CKPT="${IK_FT_CKPT:-$REMOTE/ckpt/t028-ikft-a-lr2.5e-5/final.npz}"
SESSION="real-ik-student-ft-$PORT"
PIDF="$ROBODOJO_RUN_DIR/ik_student_ft_tunnel.pid"; URL="http://127.0.0.1:$PORT/"
ready() { curl -s -m 5 "$URL" 2>/dev/null | grep -q '"ready": true'; }
# 同 insertkey-real-20261112/code/run_student.sh，只是一个 ckpt、名字 ft
LAUNCH="XLA_PYTHON_CLIENT_MEM_FRACTION=.45 bash $E/insertkey-rgb-distill-20261107/src/student/run_openpi.sh $GPU $E/insertkey-hv2-20261110/src/batch_server.py --trained ft=$CKPT --port $PORT --ready $REMOTE/logs/student-$PORT.ready --max_batch 1 --max_wait_ms 1"
case "$CMD" in
  up)
    echo "[ik_ft] 服务 $HOST:$PORT（GPU $GPU）：$CKPT"
    ssh -o BatchMode=yes "$HOST" "test -f $CKPT || { echo '缺少 $CKPT'; exit 3; }; curl -s -m 3 http://127.0.0.1:$PORT/ | grep -q '\"ready\": true' || { tmux kill-session -t $SESSION 2>/dev/null; mkdir -p $REMOTE/logs; rm -f $REMOTE/logs/student-$PORT.ready; tmux new -d -s $SESSION '$LAUNCH > $REMOTE/logs/student-$PORT.log 2>&1'; echo '[ik_ft] 加载中（约 1–3 分钟）...'; for i in \$(seq 300); do sleep 2; test -s $REMOTE/logs/student-$PORT.ready && break; tmux has-session -t $SESSION 2>/dev/null || { tail -20 $REMOTE/logs/student-$PORT.log; exit 4; }; done; }"
    if ! ready; then
      [[ -f "$PIDF" ]] && kill "$(cat "$PIDF")" 2>/dev/null || true
      setsid ssh -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -N -L "$PORT:127.0.0.1:$PORT" "$HOST" \
        >>"$ROBODOJO_LOG_DIR/ik_student_ft_tunnel.log" 2>&1 </dev/null & echo $! >"$PIDF"
      for _ in $(seq 60); do sleep 0.5; ready && break; done
    fi
    if ready; then echo "[ik_ft] 就绪 $URL"; curl -s -m 5 "$URL"; echo
    else echo "[ik_ft] 服务不可达: ssh $HOST tail $REMOTE/logs/student-$PORT.log"; exit 1; fi ;;
  status)
    if ready; then curl -s -m 5 "$URL"; echo; else echo "没有运行（或隧道没开）"; fi ;;
  down)
    [[ -f "$PIDF" ]] && kill "$(cat "$PIDF")" 2>/dev/null || true; rm -f "$PIDF"
    ssh -o BatchMode=yes "$HOST" "tmux kill-session -t $SESSION 2>/dev/null || true"; echo "[ik_ft] 已关闭" ;;
  *) sed -n '2,8p' "$0"; exit 2 ;;
esac
