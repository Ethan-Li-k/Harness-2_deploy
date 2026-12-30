#!/usr/bin/env bash
# T041 zs T3 PlugCharger：一条命令拉起服务（不动臂）。T3 = 仿真学生 s13s-1600（同 T1）+ T3 插头 KPNet（仿真帧 + 真机遥操帧）。
#   bash robodojo/zs/plug_t3_up.sh           先跑 T039 的 plug_up.sh（硬件节点 / 学生 26520 / T1 KPNet / 相机页 / 预检），
#                                            再拉起 T3 KPNet：lzk5090 tmux real-zs-kp-26567（左腕，右抓左插）+ 隧道 127.0.0.1:26567
#   bash robodojo/zs/plug_t3_up.sh status    只读
#   bash robodojo/zs/plug_t3_up.sh down      只关 T3 KPNet 26567
# 权重：lzk5090 /lizekai/RSIws/experiments/zs-t3-20261115/models/kp_t3_plug.pt（T041 训练；没有时报错，T1 服务不受影响）。
# 服务代码复用 T039 的 zs-kp-20261115/code/run_server.sh（不改），只换端口和权重。
set -uo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
HOST=lzk5090; P=26567; S=real-zs-kp-$P
KPDIR=/lizekai/RSIws/experiments/zs-kp-20261115
CK="${ZS_T3_PLUG_CKPT:-/lizekai/RSIws/experiments/zs-t3-20261115/models/kp_t3_plug.pt}"
RUN="$HERE/run"; mkdir -p "$RUN"
ready() { curl -s -m 4 "http://127.0.0.1:$1/" 2>/dev/null | grep -q '"ready": *true'; }
status() {
  if ready $P; then echo "✓ T3 插头 KPNet $P：$(curl -s -m 3 http://127.0.0.1:$P/ | cut -c1-200)"; return 0; fi
  echo "✗ T3 插头 KPNet $P 不通"; return 1
}
case "${1:-up}" in
  status) bash "$HERE/plug_up.sh" status; status; exit $? ;;
  down)
    [[ -f "$RUN/tunnel_$P.pid" ]] && kill "$(cat "$RUN/tunnel_$P.pid")" 2>/dev/null; rm -f "$RUN/tunnel_$P.pid"
    ssh -o BatchMode=yes $HOST "tmux kill-session -t $S 2>/dev/null; true"; echo "[plug_t3_up] T3 KPNet $P 已关闭"; exit 0 ;;
  up) ;;
  *) sed -n '2,8p' "$0"; exit 2 ;;
esac
bash "$HERE/plug_up.sh" up || echo "[plug_t3_up] plug_up.sh 有项目没就绪（见上），继续拉 T3 KPNet"
echo "[plug_t3_up] T3 KPNet $P"
ssh -o BatchMode=yes $HOST bash -s -- "$P" "$KPDIR" "$CK" "$S" <<'REMOTE'
set -u
P=$1; D=$2; CK=$3; S=$4
curl -s -m 3 "http://127.0.0.1:$P/" | grep -q '"ready": *true' && { echo "  已在运行"; exit 0; }
test -f "$CK" || { echo "  缺 T3 插头权重 $CK（还没训练：等插头遥操数据，见总线 T041）"; exit 3; }
GPU=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' '$1!=1 && $1!=6 {print $2, $1}' | sort -nr | head -1 | awk '{print $2}')
tmux kill-session -t "$S" 2>/dev/null || true
mkdir -p /lizekai/RSIws/experiments/zs-t3-20261115/logs
tmux new -d -s "$S" "bash $D/code/run_server.sh $GPU $P left $CK > /lizekai/RSIws/experiments/zs-t3-20261115/logs/plug-$P.log 2>&1"
for _ in $(seq 60); do sleep 2; curl -s -m 3 "http://127.0.0.1:$P/" | grep -q '"ready": *true' && { echo "  已启动（GPU$GPU，tmux $S）"; exit 0; }; done
echo "  2 分钟内没就绪：ssh lzk5090 tail -30 /lizekai/RSIws/experiments/zs-t3-20261115/logs/plug-$P.log"; exit 4
REMOTE
if ! ready $P; then
  [[ -f "$RUN/tunnel_$P.pid" ]] && kill "$(cat "$RUN/tunnel_$P.pid")" 2>/dev/null
  setsid ssh -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -N -L "$P:127.0.0.1:$P" $HOST >>"$RUN/tunnel_$P.log" 2>&1 </dev/null &
  echo $! >"$RUN/tunnel_$P.pid"
  for _ in $(seq 20); do sleep 0.5; ready $P && break; done
fi
status && echo "[plug_t3_up] 就绪。启动：bash robodojo/zs/plug_t3.sh（下一张 T3 插头卡）"
