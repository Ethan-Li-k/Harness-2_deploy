#!/usr/bin/env bash
# T044 RoboDojo SOTA 零样本：一条命令拉起策略服务（不动臂，Agent 也可以运行）。
#   bash robodojo/zs/sota_up.sh <method|all>          拉起 / 核对：lzk5090 tmux real-zs-sota-<method>-<port> + franka 隧道 + 握手自检
#   bash robodojo/zs/sota_up.sh <method|all> status   只读：隧道 + websocket 握手
#   bash robodojo/zs/sota_up.sh <method|all> down     关服务（实例 + 隧道）；有一局在跑时拒绝
#   method: prsi_key（PhysicalRSI · insert_key）/ go3_plug（GO-3 Nano · plug_in_charger）/ pyrua_egg（PyRUA-Lean · fill_egg_holder）
# 服务端（lzk5090 /lizekai/RSIws/experiments/zs-sota-20261116/）= 官方代码原样，只改桌面高度 0.765 → 0.755；见 serve.sh。
set -uo pipefail
M="${1:-}"; CMD="${2:-up}"
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"          # robodojo/zs
source "$HERE/../env.sh" >/dev/null 2>&1 || true
PY="${EVA_ENV_PREFIX:-$HOME/anaconda3/envs/eva-teleop}/bin/python"
HOST="${ZS_HOST:-lzk5090}"
D=/lizekai/RSIws/experiments/zs-sota-20261116
RUN="$HERE/run"; mkdir -p "$RUN"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=10"
declare -A PORT=([go3_plug]=26580 [pyrua_egg]=26581 [prsi_key]=26582)

case "$M" in
  all) LIST="go3_plug pyrua_egg prsi_key" ;;
  go3_plug|pyrua_egg|prsi_key) LIST="$M" ;;
  *) sed -n '2,7p' "$0"; exit 2 ;;
esac

hello() {   # websocket handshake with the policy server through the tunnel (no model call)
  ( cd "$HERE/.." && timeout 40 "$PY" - "$1" <<'PY' 2>/dev/null )
import sys
sys.path.insert(0, "zs/sota/xpl")
from client_server.ws.model_client import WsModelClient
c = WsModelClient(url=f"ws://127.0.0.1:{sys.argv[1]}", evaluation_id="sota_up-check", trial_id="check",
                  connect_timeout_s=10, max_connect_attempts=1)
c.close()
print("ok")
PY
}
tunnel() {
  local port=$1 pidf="$RUN/tunnel_$1.pid"
  if pgrep -f -- "-L $port:127.0.0.1:$port $HOST" >/dev/null; then return 0; fi
  [[ -f "$pidf" ]] && kill "$(cat "$pidf")" 2>/dev/null
  setsid $SSH -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -N -L "$port:127.0.0.1:$port" "$HOST" \
    >>"$RUN/tunnel_$port.log" 2>&1 </dev/null & echo $! >"$pidf"
  sleep 1
}
status1() {
  local m=$1 p=${PORT[$1]}
  if hello $p | grep -qx ok; then echo "✓ $m：ws://127.0.0.1:$p 握手通过"; return 0; fi
  echo "✗ $m：ws://127.0.0.1:$p 握手不通"; return 1
}
running() { pgrep -f "robodojo/zs/go.py" >/dev/null; }

rc=0
for m in $LIST; do
  p=${PORT[$m]}; S="real-zs-sota-$m-$p"
  case "$CMD" in
    status) tunnel $p; status1 $m || rc=1 ;;
    down)
      if running && [[ "${ZS_SOTA_FORCE:-0}" != 1 ]]; then
        echo "✗ 有一局正在运行（$(pgrep -af 'robodojo/zs/go.py' | head -1)），不关 $m。等它结束；确实要关：ZS_SOTA_FORCE=1"; rc=3; continue
      fi
      [[ -f "$RUN/tunnel_$p.pid" ]] && kill "$(cat "$RUN/tunnel_$p.pid")" 2>/dev/null; rm -f "$RUN/tunnel_$p.pid"
      $SSH "$HOST" "tmux kill-session -t $S 2>/dev/null; true"; echo "[sota_up] $m 已关闭" ;;
    up)
      echo "[sota_up] $m：lzk5090 tmux $S"
      if running && ! status1 $m >/dev/null 2>&1; then echo "  ✗ 有一局正在运行，不（重新）拉起服务"; rc=3; continue; fi
      $SSH "$HOST" "bash $D/serve.sh $m $p" || { echo "  ✗ 服务没起来（lzk5090 $D/logs/$m.log）"; rc=1; continue; }
      tunnel $p
      for _ in $(seq 20); do status1 $m >/dev/null 2>&1 && break; sleep 1; done
      status1 $m || rc=1 ;;
    *) sed -n '2,7p' "$0"; exit 2 ;;
  esac
done
[[ "$CMD" == up && $rc -eq 0 ]] && echo "[sota_up] 就绪。启动一局（人在急停旁）：bash robodojo/zs/sota_run.sh <method> [布局]"
exit $rc
