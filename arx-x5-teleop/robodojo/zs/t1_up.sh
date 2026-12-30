#!/usr/bin/env bash
# T040 T1 InsertKey：一条命令拉起全部服务（不动臂，Agent 也可以运行）。
#   bash robodojo/zs/t1_up.sh            拉起 / 核对：仿真学生 26540（A2 dagr1-w05-3k-s41 + A3 edge0-6k）+ T1 KPNet 26565 + franka 隧道，最后自检
#   bash robodojo/zs/t1_up.sh status     只读：两个服务是否就绪、加载的权重
#   bash robodojo/zs/t1_up.sh down       只关 T1 KPNet（实例 + 隧道）；仿真学生 26540 是共用实例，不关
# 换 KPNet 权重：ZS_KP_CKPT=<lzk5090 上的 .pt> bash robodojo/zs/t1_up.sh（先 down）。不碰其它端口 / 实例。
set -uo pipefail
CMD="${1:-up}"
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"          # robodojo/zs
HOST="${ZS_HOST:-lzk5090}"
E=/lizekai/RSIws/experiments
KPD=$E/zs-ik-kp-20261115                                                 # T1 InsertKey KPNet 部署目录（lzk5090；zs-kp-20261115 是插头 T039 的）
KP_PORT="${ZS_KP_PORT:-26565}"; KP_SESSION="real-zs-ik-kp-$KP_PORT"
KP_CKPT="${ZS_KP_CKPT:-$KPD/models/kp_t1.pt}"
ST_PORT=26540; ST_SESSION="real-ik-student-$ST_PORT"
ST_A2=$E/insertkey-dagger-20261110/ckpt/dagr1-w05-3k-s41/final.npz
ST_A3=$E/insertkey-a2teacher-20261108/run/h200new-a23full-edge0-6k/final.npz
RUN="$HERE/run"; mkdir -p "$RUN"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=10"

ready() { curl -s -m 3 "http://127.0.0.1:$1/" 2>/dev/null | grep -q '"ready": true'; }
tunnel() {   # port pidfile
  local port=$1 pidf="$RUN/tunnel_$1.pid"
  if ready "$port"; then return 0; fi
  [[ -f "$pidf" ]] && kill "$(cat "$pidf")" 2>/dev/null
  if pgrep -f -- "-L $port:127.0.0.1:$port $HOST" >/dev/null; then sleep 1; ready "$port" && return 0; fi
  setsid $SSH -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -N -L "$port:127.0.0.1:$port" "$HOST" \
    >>"$RUN/tunnel_$port.log" 2>&1 </dev/null & echo $! >"$pidf"
  for _ in $(seq 40); do sleep 0.5; ready "$port" && return 0; done
  return 1
}
status() {
  local ok=0
  if ready $ST_PORT; then echo "✓ 学生 $ST_PORT: $(curl -s -m 3 http://127.0.0.1:$ST_PORT/ | python3 -c 'import sys,json; d=json.load(sys.stdin); print(d.get("trained"))')"
  else echo "✗ 学生 $ST_PORT 不可达"; ok=1; fi
  if ready $KP_PORT; then echo "✓ KPNet $KP_PORT: $(curl -s -m 3 http://127.0.0.1:$KP_PORT/ | python3 -c 'import sys,json; d=json.load(sys.stdin); print(d.get("model"), "sha256", d.get("sha256"), "calib", d.get("calib_md5"), "coverage", d.get("coverage"))')"
  else echo "✗ KPNet $KP_PORT 不可达"; ok=1; fi
  return $ok
}

case "$CMD" in
  status) status; exit $? ;;
  down)
    [[ -f "$RUN/tunnel_$KP_PORT.pid" ]] && kill "$(cat "$RUN/tunnel_$KP_PORT.pid")" 2>/dev/null; rm -f "$RUN/tunnel_$KP_PORT.pid"
    $SSH "$HOST" "tmux kill-session -t $KP_SESSION 2>/dev/null; true"; echo "[t1_up] KPNet $KP_PORT 已关闭"; exit 0 ;;
  up) ;;
  *) sed -n '2,6p' "$0"; exit 2 ;;
esac

echo "[t1_up] 1/3 仿真学生 $ST_PORT（共用实例 $ST_SESSION）"
$SSH "$HOST" "curl -s -m 3 http://127.0.0.1:$ST_PORT/ | grep -q '\"ready\": true' || { tmux kill-session -t $ST_SESSION 2>/dev/null; R=$E/insertkey-real-20261112; mkdir -p \$R/logs; rm -f \$R/logs/student-$ST_PORT.ready; tmux new -d -s $ST_SESSION \"bash \$R/code/run_student.sh 3 $ST_PORT $ST_A2 $ST_A3 > \$R/logs/student-$ST_PORT.log 2>&1\"; for i in \$(seq 150); do sleep 2; test -s \$R/logs/student-$ST_PORT.ready && break; done; }" \
  || echo "  学生实例启动命令出错"
tunnel $ST_PORT || echo "  ✗ 学生隧道不通"
curl -s -m 3 http://127.0.0.1:$ST_PORT/ | grep -q "dagr1-w05-3k-s41" && curl -s -m 3 http://127.0.0.1:$ST_PORT/ | grep -q "edge0-6k" \
  || echo "  ✗ 26540 加载的不是仿真 A2 dagr1-w05-3k-s41 / A3 edge0-6k"

echo "[t1_up] 2/3 T1 KPNet $KP_PORT（lzk5090 tmux $KP_SESSION）"
$SSH "$HOST" "test -f $KP_CKPT || { echo '  缺少权重 $KP_CKPT'; exit 3; }
  curl -s -m 3 http://127.0.0.1:$KP_PORT/ | grep -q '\"ready\": true' && exit 0
  G=\$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1)
  tmux kill-session -t $KP_SESSION 2>/dev/null; mkdir -p $KPD/logs; rm -f $KPD/logs/kp-$KP_PORT.ready
  tmux new -d -s $KP_SESSION \"CUDA_VISIBLE_DEVICES=\$G OMP_NUM_THREADS=4 /opt/PhysRSI/ENV/robodojo/bin/python -u $KPD/code/kp_server_t1.py --ckpt $KP_CKPT --port $KP_PORT --calib $KPD/calib/calibration_v3.1.json --sim $KPD/calib/sim_cameras.json --gpu 0 --ready $KPD/logs/kp-$KP_PORT.ready > $KPD/logs/kp-$KP_PORT.log 2>&1\"
  for i in \$(seq 60); do sleep 1; test -s $KPD/logs/kp-$KP_PORT.ready && break; done
  test -s $KPD/logs/kp-$KP_PORT.ready || { echo '  KPNet 没起来：'; tail -5 $KPD/logs/kp-$KP_PORT.log; exit 4; }
  echo \"  GPU \$G\"" || echo "  ✗ KPNet 实例没起来"
tunnel $KP_PORT || echo "  ✗ KPNet 隧道不通"

echo "[t1_up] 3/3 自检"
status; rc=$?
# 服务端的标定必须和 franka 现用的一致
CAL_MD5=$(md5sum "$HERE/../calib/calibration_v3.1.json" | cut -d' ' -f1)
if curl -s -m 3 http://127.0.0.1:$KP_PORT/ | grep -q "$CAL_MD5"; then echo "✓ KPNet 用的标定与 franka 一致（$CAL_MD5）"
else echo "✗ KPNet 服务的标定和 franka robodojo/calib/calibration_v3.1.json 不一致"; rc=1; fi
# 用一张样例图走一遍 /r/detect、/l/detect（不需要硬件节点）
for s in r l; do
  if [[ -f "$HERE/t1/sample_wrist.jpg" ]]; then
    out=$(curl -s -m 5 -X POST --data-binary @"$HERE/t1/sample_wrist.jpg" -H 'Content-Type: image/jpeg' http://127.0.0.1:$KP_PORT/$s/detect)
    echo "$out" | grep -q '"points"' && echo "✓ /$s/detect $(echo "$out" | python3 -c 'import sys,json; print(json.load(sys.stdin)["ms"], "ms")')" || { echo "✗ /$s/detect: ${out:0:200}"; rc=1; }
  fi
done
[[ $rc -eq 0 ]] && echo "[t1_up] 全部就绪。启动：bash robodojo/zs/t1_run.sh <布局编号> [停在哪个阶段]" || echo "[t1_up] 有服务没就绪（见上）"
exit $rc
