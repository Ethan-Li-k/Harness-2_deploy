#!/usr/bin/env bash
# KPNet S4-S6 real test (left arm holds the charger -> align, insert, release). Only a person at the arms runs `run`.
#   bash robodojo/kp_test.sh up            KPNet server on lzk5090 (GPU $KP_GPU) + ssh tunnel 127.0.0.1:26530
#   bash robodojo/kp_test.sh lock          no motion: lock the strip pose from the left wrist view (arms at HOME)
#   bash robodojo/kp_test.sh run [opts]    MOVES: python robodojo/kp_insert.py [opts], e.g. --stop-after align
#   bash robodojo/kp_test.sh down          close the tunnel, stop the server
set -euo pipefail
CMD="${1:-}"; [[ -n "$CMD" ]] || { sed -n '2,6p' "$0"; exit 2; }; shift || true
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/env.sh"
cd "$ARX_REPO_DIR"; mkdir -p "$ROBODOJO_RUN_DIR" "$ROBODOJO_LOG_DIR"
HOST="${KP_HOST:-lzk5090}"; PORT="${KP_PORT:-26530}"; GPU="${KP_GPU:-6}"
REMOTE=/lizekai/RSIws/experiments/plug-real-kp-20261111
PIDF="$ROBODOJO_RUN_DIR/kp_tunnel.pid"; URL="http://127.0.0.1:$PORT/"
ready() { curl -s -m 3 "$URL" 2>/dev/null | grep -q '"ready": true'; }
case "$CMD" in
  up)
    ssh -o BatchMode=yes "$HOST" "curl -s -m 3 http://127.0.0.1:$PORT/ | grep -q '\"ready\": true' || { tmux kill-session -t real-kp-$PORT 2>/dev/null; tmux new -d -s real-kp-$PORT 'bash $REMOTE/code/run_kp_server.sh $GPU $PORT > $REMOTE/logs/kp-$PORT.log 2>&1'; for i in \$(seq 30); do sleep 2; curl -s -m 3 http://127.0.0.1:$PORT/ | grep -q ready && break; done; }"
    if ! ready; then
      [[ -f "$PIDF" ]] && kill "$(cat "$PIDF")" 2>/dev/null || true
      setsid ssh -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -N -L "$PORT:127.0.0.1:$PORT" "$HOST" \
        >>"$ROBODOJO_LOG_DIR/kp_tunnel.log" 2>&1 </dev/null & echo $! >"$PIDF"
      for _ in $(seq 20); do sleep 0.5; ready && break; done
    fi
    ready && echo "[kp_test] KPNet 服务就绪 $URL" || { echo "[kp_test] 服务不可达: ssh $HOST tail $REMOTE/logs/kp-$PORT.log"; exit 1; } ;;
  lock) exec python "$ROBODOJO_DIR/kp_insert.py" --lock-strip "$@" ;;
  run)  exec python "$ROBODOJO_DIR/kp_insert.py" "$@" ;;
  down)
    [[ -f "$PIDF" ]] && kill "$(cat "$PIDF")" 2>/dev/null || true; rm -f "$PIDF"
    ssh -o BatchMode=yes "$HOST" "tmux kill-session -t real-kp-$PORT 2>/dev/null || true"; echo "[kp_test] 已关闭" ;;
  *) sed -n '2,6p' "$0"; exit 2 ;;
esac
