#!/usr/bin/env bash
# T030（2026-11-14）插头 S1-S3 真机微调学生服务：T027 B-4000（rft-b-lr5e-5/final，SigLIP + 动作专家用真机示教微调，v3.1 零位）。
# 和仿真学生 26520（s13s-1600）并存，互不影响；pipeline 的 opposite 布局用它（configs/pipeline.yaml components.student.by_layout）。
#   bash robodojo/plug_student_ft.sh up       lzk5090 tmux real-student-ft-$PORT（GPU $GPU）+ ssh 隧道 127.0.0.1:$PORT
#   bash robodojo/plug_student_ft.sh status   只读：服务是否就绪、加载的 ckpt
#   bash robodojo/plug_student_ft.sh down     关隧道、停这个实例（不碰 26520 / 26521）
# 换权重：PLUG_FT_CKPT=/lizekai/.../final.npz bash robodojo/plug_student_ft.sh up（先 down），configs/pipeline.yaml 的 expect 跟着改。
set -euo pipefail
CMD="${1:-}"; [[ -n "$CMD" ]] || { sed -n '2,7p' "$0"; exit 2; }
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/env.sh"
mkdir -p "$ROBODOJO_RUN_DIR" "$ROBODOJO_LOG_DIR"
HOST="${PLUG_FT_HOST:-lzk5090}"; PORT="${PLUG_FT_PORT:-26522}"; GPU="${PLUG_FT_GPU:-4}"
REMOTE=/lizekai/RSIws/experiments/plug-real-s13-20261110/deploy
CKPT="${PLUG_FT_CKPT:-/lizekai/RSIws/experiments/plug-real-s13-20261110/ckpt/t027-rft-b-lr5e-5/final.npz}"
SESSION="real-student-ft-$PORT"
PIDF="$ROBODOJO_RUN_DIR/plug_student_ft_tunnel.pid"; URL="http://127.0.0.1:$PORT/"
ready() { curl -s -m 5 "$URL" 2>/dev/null | grep -q '"ready": true'; }
case "$CMD" in
  up)
    echo "[plug_ft] 服务 $HOST:$PORT（GPU $GPU）：$CKPT"
    ssh -o BatchMode=yes "$HOST" "test -f $CKPT || { echo '缺少 $CKPT'; exit 3; }; curl -s -m 3 http://127.0.0.1:$PORT/ | grep -q '\"ready\": true' || { tmux kill-session -t $SESSION 2>/dev/null; rm -f $REMOTE/logs/student-$PORT.ready; tmux new -d -s $SESSION 'bash $REMOTE/run_student.sh $GPU $PORT $CKPT > $REMOTE/logs/student-$PORT.log 2>&1'; echo '[plug_ft] 加载中（约 1–3 分钟）...'; for i in \$(seq 300); do sleep 2; test -s $REMOTE/logs/student-$PORT.ready && break; tmux has-session -t $SESSION 2>/dev/null || { tail -20 $REMOTE/logs/student-$PORT.log; exit 4; }; done; }"
    if ! ready; then
      [[ -f "$PIDF" ]] && kill "$(cat "$PIDF")" 2>/dev/null || true
      setsid ssh -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -N -L "$PORT:127.0.0.1:$PORT" "$HOST" \
        >>"$ROBODOJO_LOG_DIR/plug_student_ft_tunnel.log" 2>&1 </dev/null & echo $! >"$PIDF"
      for _ in $(seq 60); do sleep 0.5; ready && break; done
    fi
    if ready; then echo "[plug_ft] 就绪 $URL"; curl -s -m 5 "$URL"; echo
    else echo "[plug_ft] 服务不可达: ssh $HOST tail $REMOTE/logs/student-$PORT.log"; exit 1; fi ;;
  status)
    if ready; then curl -s -m 5 "$URL"; echo; else echo "没有运行（或隧道没开）"; fi ;;
  down)
    [[ -f "$PIDF" ]] && kill "$(cat "$PIDF")" 2>/dev/null || true; rm -f "$PIDF"
    ssh -o BatchMode=yes "$HOST" "tmux kill-session -t $SESSION 2>/dev/null || true"; echo "[plug_ft] 已关闭" ;;
  *) sed -n '2,7p' "$0"; exit 2 ;;
esac
