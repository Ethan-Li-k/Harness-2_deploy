#!/usr/bin/env bash
# T020 镜像模式的 KPNet 实例（2026-11-12，win/claude/1fb48433）：同一个 v3A 权重和服务代码，标定换成虚拟标定
# real_calib_mirror.json（左腕 / 左臂 = 真实右腕 / 右臂的镜像，见 robodojo/mirror_geom.py）。不碰正常模式的 26530。
#   bash robodojo/mirror_kp.sh up       lzk5090 tmux real-kp-mirror-26531（GPU $KP_GPU）+ ssh 隧道 127.0.0.1:26531
#   bash robodojo/mirror_kp.sh status   只读：服务是否就绪、用的标定
#   bash robodojo/mirror_kp.sh down     关隧道、停这个实例
set -euo pipefail
CMD="${1:-}"; [[ -n "$CMD" ]] || { sed -n '2,6p' "$0"; exit 2; }
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/env.sh"
mkdir -p "$ROBODOJO_RUN_DIR" "$ROBODOJO_LOG_DIR"
HOST="${KP_HOST:-lzk5090}"; PORT="${KP_MIRROR_PORT:-26531}"; GPU="${KP_GPU:-6}"
REMOTE=/lizekai/RSIws/experiments/plug-real-kp-20261111
CALIB="$REMOTE/calib/real_calib_mirror.json"; CKPT="$REMOTE/models/kpnet_real_v3A.pt"
SESSION="real-kp-mirror-$PORT"
PIDF="$ROBODOJO_RUN_DIR/kp_mirror_tunnel.pid"; URL="http://127.0.0.1:$PORT/"
ready() { curl -s -m 3 "$URL" 2>/dev/null | grep -q '"ready": true'; }
case "$CMD" in
  up)
    ssh -o BatchMode=yes "$HOST" "test -f $CALIB || { echo '缺少 $CALIB'; exit 3; }; curl -s -m 3 http://127.0.0.1:$PORT/ | grep -q '\"ready\": true' || { tmux kill-session -t $SESSION 2>/dev/null; tmux new -d -s $SESSION 'bash $REMOTE/code/run_kp_server.sh $GPU $PORT $CKPT $CALIB > $REMOTE/logs/kp-$PORT.log 2>&1'; for i in \$(seq 30); do sleep 2; curl -s -m 3 http://127.0.0.1:$PORT/ | grep -q ready && break; done; }"
    if ! ready; then
      [[ -f "$PIDF" ]] && kill "$(cat "$PIDF")" 2>/dev/null || true
      setsid ssh -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -N -L "$PORT:127.0.0.1:$PORT" "$HOST" \
        >>"$ROBODOJO_LOG_DIR/kp_mirror_tunnel.log" 2>&1 </dev/null & echo $! >"$PIDF"
      for _ in $(seq 60); do sleep 0.5; ready && break; done
    fi
    if ready && curl -s -m 3 "$URL" | grep -q MIRROR; then echo "[mirror_kp] KPNet 镜像实例就绪 $URL"
    else echo "[mirror_kp] 服务不可达或标定不是镜像的: ssh $HOST tail $REMOTE/logs/kp-$PORT.log"; exit 1; fi ;;
  status)
    if ready; then curl -s -m 3 "$URL" | python3 -c 'import json,sys; d=json.load(sys.stdin); print("就绪 | calib", d.get("calib"), "| strip", d.get("strip_locked"))'
    else echo "没有运行"; fi ;;
  down)
    [[ -f "$PIDF" ]] && kill "$(cat "$PIDF")" 2>/dev/null || true; rm -f "$PIDF"
    ssh -o BatchMode=yes "$HOST" "tmux kill-session -t $SESSION 2>/dev/null || true"; echo "[mirror_kp] 已关闭" ;;
  *) sed -n '2,6p' "$0"; exit 2 ;;
esac
