#!/usr/bin/env bash
# T023 右腕 KPNet 实例（2026-11-12，win/claude/750c0992）：权重 / 标定由 lzk5090 plug-real-kp-arm-20261112/code/run_kp_arm.sh 的默认值决定（T025 起 KPNet v5 + v3.1_kpv5），
# 几何用右腕内外参 + 右臂 FK，充电器关键点用翻转推理（见 measure_arm.py）。换权重用 kp_model.sh。不碰 26531。
#   bash robodojo/kp_right.sh up       lzk5090 tmux real-kp-right-26532（GPU $KP_GPU）+ ssh 隧道 127.0.0.1:26532
#   bash robodojo/kp_right.sh status   只读：服务是否就绪、用的标定
#   bash robodojo/kp_right.sh down     关隧道、停这个实例
set -euo pipefail
CMD="${1:-}"; [[ -n "$CMD" ]] || { sed -n '2,6p' "$0"; exit 2; }
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/env.sh"
mkdir -p "$ROBODOJO_RUN_DIR" "$ROBODOJO_LOG_DIR"
HOST="${KP_HOST:-lzk5090}"; PORT="${KP_RIGHT_PORT:-26532}"; GPU="${KP_GPU:-6}"
REMOTE=/lizekai/RSIws/experiments/plug-real-kp-arm-20261112
SESSION="real-kp-right-$PORT"
PIDF="$ROBODOJO_RUN_DIR/kp_right_tunnel.pid"; URL="http://127.0.0.1:$PORT/"
ready() { curl -s -m 3 "$URL" 2>/dev/null | grep -q '"ready": true'; }
case "$CMD" in
  up)
    ssh -o BatchMode=yes "$HOST" "test -f $REMOTE/code/kp_server_arm.py || { echo '缺少 $REMOTE/code/kp_server_arm.py'; exit 3; }; curl -s -m 3 http://127.0.0.1:$PORT/ | grep -q '\"ready\": true' || { tmux kill-session -t $SESSION 2>/dev/null; tmux new -d -s $SESSION 'bash $REMOTE/code/run_kp_arm.sh $GPU $PORT right > $REMOTE/logs/kp-$PORT.log 2>&1'; for i in \$(seq 30); do sleep 2; curl -s -m 3 http://127.0.0.1:$PORT/ | grep -q ready && break; done; }"
    if ! ready; then
      [[ -f "$PIDF" ]] && kill "$(cat "$PIDF")" 2>/dev/null || true
      setsid ssh -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -N -L "$PORT:127.0.0.1:$PORT" "$HOST" \
        >>"$ROBODOJO_LOG_DIR/kp_right_tunnel.log" 2>&1 </dev/null & echo $! >"$PIDF"
      for _ in $(seq 60); do sleep 0.5; ready && break; done
    fi
    if ready && curl -s -m 3 "$URL" | grep -q '"arm": "right"'; then echo "[kp_right] KPNet 右腕实例就绪 $URL"
    else echo "[kp_right] 服务不可达或不是右腕实例: ssh $HOST tail $REMOTE/logs/kp-$PORT.log"; exit 1; fi ;;
  status)
    if ready; then curl -s -m 3 "$URL" | python3 -c 'import json,sys; d=json.load(sys.stdin); print("就绪 | arm", d.get("arm"), "| calib", d.get("calib"), "| seat bias", d.get("seat_bias_strip_mm"), "| strip", d.get("strip_locked"))'
    else echo "没有运行"; fi ;;
  down)
    [[ -f "$PIDF" ]] && kill "$(cat "$PIDF")" 2>/dev/null || true; rm -f "$PIDF"
    ssh -o BatchMode=yes "$HOST" "tmux kill-session -t $SESSION 2>/dev/null || true"; echo "[kp_right] 已关闭" ;;
  *) sed -n '2,6p' "$0"; exit 2 ;;
esac
