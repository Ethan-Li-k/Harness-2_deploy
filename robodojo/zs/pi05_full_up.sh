#!/usr/bin/env bash
# T047 全程 pi05：拉起 / 查看 / 关闭模型服务（不动臂，Agent 也可以运行）。
#   bash robodojo/zs/pi05_full_up.sh <plug|insertkey|fillegg|all>            拉起：178 tmux real-pi05full-<task>-<port> + franka 隧道 + 就绪检查
#   bash robodojo/zs/pi05_full_up.sh <task|all> status                       只读：隧道 + 服务加载的 ckpt / 指令
#   bash robodojo/zs/pi05_full_up.sh <task|all> down                         关服务（实例 + 隧道）；有一局在跑时拒绝
#   bash robodojo/zs/pi05_full_up.sh <task> restart [ckpt]                   换 ckpt（默认 = 该任务的 final.npz）
# 服务在 5090-178（10.5.9.178）/root/t047/serve/，ckpt 在 /root/t047/runs/<run>/。
set -uo pipefail
T="${1:-}"; CMD="${2:-up}"; CK="${3:-}"
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUN="$HERE/run"; mkdir -p "$RUN"
HOST=root@10.5.9.178
SSH="ssh -o BatchMode=yes -o ConnectTimeout=10 -i $HOME/.ssh/robodojo"
declare -A PORT=([plug]=26590 [insertkey]=26591 [fillegg]=26592)
declare -A GPU=([plug]=${PI05_GPU_PLUG:-0} [insertkey]=${PI05_GPU_IK:-2} [fillegg]=${PI05_GPU_EGG:-4})
declare -A CKPT=([plug]=/root/t047/runs/full-plug-lr5e-5/final.npz [insertkey]=/root/t047/runs/full-ik-lr2.5e-5/final.npz
                 [fillegg]=/root/t047/runs/full-egg-lr5e-5/final.npz)
case "$T" in
  all) LIST="plug insertkey fillegg" ;;
  plug|insertkey|fillegg) LIST="$T" ;;
  *) sed -n '2,7p' "$0"; exit 2 ;;
esac
tunnel() {
  local p=$1 pidf="$RUN/tunnel_$1.pid"
  pgrep -f -- "-L $p:127.0.0.1:$p $HOST" >/dev/null && return 0
  [[ -f "$pidf" ]] && kill "$(cat "$pidf")" 2>/dev/null
  setsid $SSH -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -N -L "$p:127.0.0.1:$p" "$HOST" \
    >>"$RUN/tunnel_$p.log" 2>&1 </dev/null & echo $! >"$pidf"
  sleep 1
}
status1() {
  local t=$1 p=${PORT[$1]} r
  r=$(curl -s -m 5 "http://127.0.0.1:$p/" 2>/dev/null)
  if echo "$r" | grep -q '"ready": true'; then echo "✓ $t：127.0.0.1:$p $r"; return 0; fi
  echo "✗ $t：127.0.0.1:$p 不通"; return 1
}
running() { pgrep -f "robodojo/zs/go.py" >/dev/null; }
start1() {   # task ckpt
  local t=$1 c=$2 p=${PORT[$1]} S="real-pi05full-$1-${PORT[$1]}"
  $SSH $HOST "test -f $c || { echo '  ✗ 没有 $c'; exit 3; }
    tmux has-session -t xinze_gpu_holder 2>/dev/null && { tmux kill-session -t xinze_gpu_holder; echo '  （停了占卡 tmux xinze_gpu_holder）'; }
    tmux kill-session -t $S 2>/dev/null; rm -f /root/t047/serve/logs/pi05-$p.ready
    tmux new -d -s $S 'bash /root/t047/serve/run_server.sh $t ${GPU[$t]} $p $c > /root/t047/serve/logs/pi05-$p.log 2>&1'
    echo '  加载中（约 1–3 分钟）...'
    for i in \$(seq 150); do sleep 2; test -s /root/t047/serve/logs/pi05-$p.ready && exit 0
      tmux has-session -t $S 2>/dev/null || { tail -20 /root/t047/serve/logs/pi05-$p.log; exit 4; }; done; exit 5" || return 1
}
rc=0
for t in $LIST; do
  p=${PORT[$t]}; S="real-pi05full-$t-$p"
  case "$CMD" in
    status) tunnel $p; status1 $t || rc=1 ;;
    down|restart)
      if running && [[ "${PI05_FORCE:-0}" != 1 ]]; then
        echo "✗ 有一局正在运行（$(pgrep -af 'robodojo/zs/go.py' | head -1)），不动 $t 的服务。确实要动：PI05_FORCE=1"; rc=3; continue
      fi
      [[ -f "$RUN/tunnel_$p.pid" ]] && kill "$(cat "$RUN/tunnel_$p.pid")" 2>/dev/null; rm -f "$RUN/tunnel_$p.pid"
      $SSH $HOST "tmux kill-session -t $S 2>/dev/null; true"; echo "[pi05_full] $t 已关闭"
      if [[ "$CMD" == restart ]]; then
        start1 $t "${CK:-${CKPT[$t]}}" || { echo "  ✗ 服务没起来（178 /root/t047/serve/logs/pi05-$p.log）"; rc=1; continue; }
        tunnel $p; for _ in $(seq 20); do status1 $t >/dev/null 2>&1 && break; sleep 1; done; status1 $t || rc=1
      fi ;;
    up)
      echo "[pi05_full] $t：178 tmux $S（GPU ${GPU[$t]}）"
      tunnel $p
      if status1 $t >/dev/null 2>&1; then status1 $t; continue; fi
      if running; then echo "  ✗ 有一局正在运行，不（重新）拉起服务"; rc=3; continue; fi
      start1 $t "${CKPT[$t]}" || { echo "  ✗ 服务没起来（178 /root/t047/serve/logs/pi05-$p.log）"; rc=1; continue; }
      tunnel $p; for _ in $(seq 20); do status1 $t >/dev/null 2>&1 && break; sleep 1; done
      status1 $t || rc=1 ;;
    *) sed -n '2,7p' "$0"; exit 2 ;;
  esac
done
[[ "$CMD" == up && $rc -eq 0 ]] && echo "[pi05_full] 就绪。启动一局（人在急停旁）：bash robodojo/zs/pi05_full_run.sh <plug|insertkey|fillegg> [摆放说明]"
exit $rc
