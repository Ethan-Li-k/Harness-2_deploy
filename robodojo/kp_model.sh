#!/usr/bin/env bash
# T025 KPNet 权重切换（2026-11-12，win/claude/750c0992）：lzk5090 上左腕 26530（tmux real-kp-26530）和右腕 26532
# （tmux real-kp-right-26532）两个实例一起换。端口不变，franka 上的隧道和各脚本不用改。镜像实例 26531 不动（只在 mirror_world 兜底时用）。
#   bash robodojo/kp_model.sh status    只读：两个实例各自用的权重、关键点布局、seat bias
#   bash robodojo/kp_model.sh v5 [both|left|right]    换成 KPNet v5（T007，19 个关键点，标定 v3.1 + v5 的 seat bias），默认两个都换
#   bash robodojo/kp_model.sh v3A [both|left|right]   回退到 v3A（11-11 起用的那一版，原来的启动方式）
# 切换会重启服务：插排锁定（服务端内存里的）会丢，切完要重新 lock。不动臂。
set -euo pipefail
CMD="${1:-}"; [[ -n "$CMD" ]] || { sed -n "2,7p" "$0"; exit 2; }
WHICH="${2:-both}"; case "$WHICH" in both|left|right) ;; *) sed -n "2,7p" "$0"; exit 2 ;; esac
HOST="${KP_HOST:-lzk5090}"; GPU="${KP_GPU:-6}"
case "$CMD" in status|v5|v3A) ;; *) sed -n '2,7p' "$0"; exit 2 ;; esac
ssh -o BatchMode=yes "$HOST" bash -s -- "$CMD" "$GPU" "$WHICH" <<'REMOTE'
set -euo pipefail
CMD=$1; GPU=$2; WHICH=$3
L=0; R=0; [[ $WHICH != right ]] && L=1; [[ $WHICH != left ]] && R=1
BASE=/lizekai/RSIws/experiments/plug-real-kp-20261111
ARMD=/lizekai/RSIws/experiments/plug-real-kp-arm-20261112
PY=/opt/PhysRSI/ENV/robodojo/bin/python
show() {  # port
  curl -s -m 3 "http://127.0.0.1:$1/" | $PY -c '
import json, sys
d = json.load(sys.stdin); m = d.get("model", {})
ck = str(m.get("ckpt", "?")).split("/")[-1]
print("  %s: %s | layout %s | arm %s | seat bias %s | strip locked %s" % (sys.argv[1], ck, d.get("layout", "v3A-15 (kp_server.py)"),
      d.get("arm", "left"), d.get("seat_bias_strip_mm", "(calib)"), d.get("strip_locked")))' "$1" 2>/dev/null || echo "  $1: 没有运行"
}
start() {  # session port cmd
  tmux kill-session -t "$1" 2>/dev/null || true
  for _ in $(seq 20); do curl -s -m 1 "http://127.0.0.1:$2/" >/dev/null 2>&1 || break; sleep 0.5; done
  tmux new -d -s "$1" "$3"
}
wait_ready() {  # port
  for _ in $(seq 60); do curl -s -m 2 "http://127.0.0.1:$1/" 2>/dev/null | grep -q '"ready": true' && return 0; sleep 2; done
  echo "  $1 没有起来，看日志"; return 1
}
if [[ $CMD == status ]]; then show 26530; show 26532; exit 0; fi
test -f "$ARMD/models/kpnet_real_v5.pt" -a -f "$ARMD/calib/real_calib_v3.1_kpv5.json" || { echo "缺少 v5 权重或标定"; exit 3; }
if [[ $CMD == v5 ]]; then
  [[ $L == 1 ]] && start real-kp-26530 26530 "bash $ARMD/code/run_kp_arm.sh $GPU 26530 left > $ARMD/logs/kp-26530.log 2>&1"
  [[ $R == 1 ]] && start real-kp-right-26532 26532 "bash $ARMD/code/run_kp_arm.sh $GPU 26532 right > $ARMD/logs/kp-26532.log 2>&1"
else
  [[ $L == 1 ]] && start real-kp-26530 26530 "bash $BASE/code/run_kp_server.sh $GPU 26530 > $BASE/logs/kp-26530.log 2>&1"
  [[ $R == 1 ]] && start real-kp-right-26532 26532 "bash $ARMD/code/run_kp_arm.sh $GPU 26532 right $BASE/models/kpnet_real_v3A.pt $BASE/calib/real_calib_v3.1.json > $ARMD/logs/kp-26532.log 2>&1"
fi
[[ $L == 1 ]] && wait_ready 26530; [[ $R == 1 ]] && wait_ready 26532
echo "已切到 $CMD（$WHICH）："; show 26530; show 26532
REMOTE
