#!/usr/bin/env bash
# T042 FillEggHolder：一条命令拉起感知服务（不动臂，Agent 也可以运行）。
#   bash robodojo/zs/egg_up.sh            拉起 / 核对：蛋感知服务 26570（lzk5090 tmux real-zs-egg-26570：头部 kp-hb-v0 + 腕部 kp-egg-wrist-v1 + eggfit）+ franka 隧道 + 自检
#   bash robodojo/zs/egg_up.sh status     只读：服务是否就绪、加载的权重
#   bash robodojo/zs/egg_up.sh down       关服务（实例 + 隧道）
# 不碰其它端口 / 实例。权重 = of3 用的那两个（只用仿真数据训练）。
set -uo pipefail
CMD="${1:-up}"
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"          # robodojo/zs
HOST="${ZS_HOST:-lzk5090}"
E=/lizekai/RSIws/experiments
D=$E/zs-egg-20261116                                                     # 部署目录（lzk5090）
PORT="${ZS_EGG_PORT:-26570}"; SESSION="real-zs-egg-$PORT"
HB=$E/egg-kp-20261111/models/kp-hb-v0.pt
WR="${ZS_EGG_WRIST:-$D/models/kp-egg-wrist-real-v1.pt}"   # T042 11-16：真机遥操作帧自动标签后训练（老方法）；仿真原版 = $E/egg-kp-20261111/models/kp-egg-wrist-v1.pt
HE="${ZS_EGG_HEADEGG:-$E/egg-kp-20261111/models/kp-headegg-v0.pt}"   # T042 11-16：头部找蛋（仿真版，只给腕部搜索排顺序）
RUN="$HERE/run"; mkdir -p "$RUN"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=10"

ready() { curl -s -m 3 "http://127.0.0.1:$1/" 2>/dev/null | grep -q '"ready": true'; }
tunnel() {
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
  if ready $PORT; then echo "✓ 蛋感知 $PORT: $(curl -s -m 3 http://127.0.0.1:$PORT/ | python3 -c 'import sys,json; d=json.load(sys.stdin); print(d.get("sha256"), "calib", d.get("calib_md5"), "coverage", d.get("coverage"))')"; return 0
  else echo "✗ 蛋感知 $PORT 不可达"; return 1; fi
}

case "$CMD" in
  status) status; exit $? ;;
  down)
    # T042 11-16 16:25: restarting the service while a run was measuring an egg ended that run with an error (arms held
    # over the basket). Never take the service down while a zs run (go.py) is active; ZS_EGG_FORCE=1 overrides.
    if pgrep -f "robodojo/zs/go.py" >/dev/null && [[ "${ZS_EGG_FORCE:-0}" != 1 ]]; then
      echo "[egg_up] ✗ 有一局正在运行（$(pgrep -af 'robodojo/zs/go.py' | grep -v pgrep | head -1)），不关服务。等它结束再关；确实要关：ZS_EGG_FORCE=1"; exit 3
    fi
    [[ -f "$RUN/tunnel_$PORT.pid" ]] && kill "$(cat "$RUN/tunnel_$PORT.pid")" 2>/dev/null; rm -f "$RUN/tunnel_$PORT.pid"
    $SSH "$HOST" "tmux kill-session -t $SESSION 2>/dev/null; true"; echo "[egg_up] $PORT 已关闭"; exit 0 ;;
  up) ;;
  *) sed -n '2,6p' "$0"; exit 2 ;;
esac

echo "[egg_up] 1/2 蛋感知服务 $PORT（lzk5090 tmux $SESSION）"
$SSH "$HOST" "test -f $HB -a -f $WR || { echo '  缺少权重'; exit 3; }
  curl -s -m 3 http://127.0.0.1:$PORT/ | grep -q '\"ready\": true' && exit 0
  G=\$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1)
  tmux kill-session -t $SESSION 2>/dev/null; mkdir -p $D/logs; rm -f $D/logs/egg-$PORT.ready
  tmux new -d -s $SESSION \"CUDA_VISIBLE_DEVICES=\$G OMP_NUM_THREADS=4 /opt/PhysRSI/ENV/robodojo/bin/python -u $D/code/egg_server.py --hb $HB --wrist $WR --headegg $HE --port $PORT --calib $D/calib/calibration_v3.1.json --sim $D/calib/sim_cameras.json --gpu 0 --ready $D/logs/egg-$PORT.ready > $D/logs/egg-$PORT.log 2>&1\"
  for i in \$(seq 60); do sleep 1; test -s $D/logs/egg-$PORT.ready && break; done
  test -s $D/logs/egg-$PORT.ready || { echo '  服务没起来：'; tail -5 $D/logs/egg-$PORT.log; exit 4; }
  echo \"  GPU \$G\"" || echo "  ✗ 服务没起来"
tunnel $PORT || echo "  ✗ 隧道不通"

echo "[egg_up] 2/2 自检"
status; rc=$?
CAL_MD5=$(md5sum "$HERE/../calib/calibration_v3.1.json" | cut -d' ' -f1)
if curl -s -m 3 http://127.0.0.1:$PORT/ | grep -q "$CAL_MD5"; then echo "✓ 服务用的标定与 franka 一致（$CAL_MD5）"
else echo "✗ 服务的标定和 franka robodojo/calib/calibration_v3.1.json 不一致"; rc=1; fi
[[ $rc -eq 0 ]] && echo "[egg_up] 就绪。启动一局：bash robodojo/zs/egg_run.sh <布局编号> [scene|grasp|place]" || echo "[egg_up] 没就绪（见上）"
exit $rc
