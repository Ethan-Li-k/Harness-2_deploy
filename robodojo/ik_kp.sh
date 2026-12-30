#!/usr/bin/env bash
# T024 InsertKey 真机 KPNet（右手接收 = 右腕，T022 训的 kpnet3 格式权重）：lzk5090 服务 + franka 隧道。不动臂。
#   bash robodojo/ik_kp.sh up [r2|r3|/abs/x.pt]   起服务（默认 r2）+ 隧道 127.0.0.1:$PORT；在跑的版本不同会先停再起
#   bash robodojo/ik_kp.sh status                  只读：是否就绪、加载的权重、和 configs/insertkey.yaml 的 expect 是否一致
#   bash robodojo/ik_kp.sh down                    关隧道、停这个实例
# r2 = kpft_r2_fs_newlab（评测最好：对照人工点 60 帧中位 1.5 px）；r3 = kpft_r3_all（r2 配置 + 30 条评测条目并入训练，无留出集）。
# 换版本后 configs/insertkey.yaml 的 components.kpnet.expect 要跟着改，或运行时加 --set components.kpnet.expect=kpft_r3_all.pt。
# 不碰 26530 / 26531 / 26532（插头 KPNet）等其他实例。GPU：IK_KP_GPU（默认 3，和 InsertKey 学生同卡）。
set -euo pipefail
CMD="${1:-}"; [[ -n "$CMD" ]] || { sed -n '2,9p' "$0"; exit 2; }
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
mkdir -p "$ROBODOJO_RUN_DIR" "$ROBODOJO_LOG_DIR"
HOST="${IK_HOST:-lzk5090}"; PORT="${IK_KP_PORT:-26542}"; GPU="${IK_KP_GPU:-3}"
REMOTE=/lizekai/RSIws/experiments/insertkey-real-20261112
SESSION="real-ik-kp-$PORT"
PIDF="$ROBODOJO_RUN_DIR/ik_kp_tunnel.pid"; URL="http://127.0.0.1:$PORT/"
ckpt_of() {
  case "$1" in
    r2) echo "$REMOTE/models/kpft_r2_fs_newlab.pt" ;;
    r3) echo "$REMOTE/models/kpft_r3_all.pt" ;;
    /*.pt) echo "$1" ;;
    *) echo "未知版本 $1（r2 | r3 | lzk5090 上的绝对路径 .pt）" >&2; exit 2 ;;
  esac
}
info() { curl -s -m 3 "$URL" 2>/dev/null || true; }
ready() { info | grep -q '"ready": true'; }
cfg_expect() { grep -A6 '^  kpnet:' "$HERE/configs/insertkey.yaml" | sed -n 's/^ *expect: *\([^ #]*\).*/\1/p' | head -1; }
check_expect() {
  local e m; e="$(cfg_expect)"; m="$(info | sed -n 's/.*"model": "\([^"]*\)".*/\1/p')"
  if [[ -n "$e" && "$m" != *"$e" ]]; then
    echo "[ik_kp] 注意：服务加载 $m，configs/insertkey.yaml 要求 …$e；框架会判 KPNet 未就绪。改 expect 或运行时 --set components.kpnet.expect=$(basename "$m")"
  fi
}
tunnel() {
  [[ -f "$PIDF" ]] && kill "$(cat "$PIDF")" 2>/dev/null || true
  setsid ssh -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -N -L "$PORT:127.0.0.1:$PORT" "$HOST" \
    >>"$ROBODOJO_LOG_DIR/ik_kp_tunnel.log" 2>&1 </dev/null & echo $! >"$PIDF"
  for _ in $(seq 60); do sleep 0.5; ready && break; done
}
case "$CMD" in
  up)
    CKPT="$(ckpt_of "${2:-r2}")"
    # 服务端：已在跑同一个权重就不动；别的权重 → 停掉重起（等 ready 文件，最多 120 s）
    ssh -o BatchMode=yes "$HOST" "set -e; test -f $REMOTE/code/run_kp_ik.sh || { echo '缺少 $REMOTE/code/run_kp_ik.sh'; exit 3; }
      test -f $CKPT || { echo '缺少权重 $CKPT'; exit 3; }
      if curl -s -m 3 http://127.0.0.1:$PORT/ | grep -q '\"model\": \"$CKPT\"'; then echo '[ik_kp] 服务已在跑 $CKPT'; exit 0; fi
      tmux kill-session -t $SESSION 2>/dev/null || true; sleep 1
      mkdir -p $REMOTE/logs; rm -f $REMOTE/logs/kp-$PORT.ready
      tmux new -d -s $SESSION 'bash $REMOTE/code/run_kp_ik.sh $GPU $PORT right $CKPT > $REMOTE/logs/kp-$PORT.log 2>&1'
      for i in \$(seq 60); do sleep 2; test -s $REMOTE/logs/kp-$PORT.ready && break; done
      test -s $REMOTE/logs/kp-$PORT.ready || { echo '服务没起来:'; tail -20 $REMOTE/logs/kp-$PORT.log; exit 4; }
      echo '[ik_kp] 服务已起 GPU$GPU $CKPT'"
    ready || tunnel
    if ready; then echo "[ik_kp] 就绪 $URL"; info; echo; check_expect
    else echo "[ik_kp] 服务不可达: ssh $HOST tail $REMOTE/logs/kp-$PORT.log；隧道日志 $ROBODOJO_LOG_DIR/ik_kp_tunnel.log"; exit 1; fi ;;
  status)
    if ready; then info; echo; check_expect; else echo "没有运行（或隧道没开）：bash robodojo/ik_kp.sh up"; fi ;;
  down)
    [[ -f "$PIDF" ]] && kill "$(cat "$PIDF")" 2>/dev/null || true; rm -f "$PIDF"
    ssh -o BatchMode=yes "$HOST" "tmux kill-session -t $SESSION 2>/dev/null || true"; echo "[ik_kp] 已关闭" ;;
  *) sed -n '2,9p' "$0"; exit 2 ;;
esac
