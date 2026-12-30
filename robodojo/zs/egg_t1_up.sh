#!/usr/bin/env bash
# T048 FillEggHolder T1（纯仿真零样本）感知服务（不动臂，Agent 也可以运行）。
#   = egg_up.sh 原样，只换端口和腕部权重：26571（lzk5090 tmux real-zs-egg-26571），腕部 kp-egg-wrist-v1（仿真原版，of3 用的那个）；
#     头部 kp-hb-v0 / 头部找蛋 kp-headegg-v0 本来就是仿真版，不变。T3 服务 26570（kp-egg-wrist-real-v1）不受影响。
#   bash robodojo/zs/egg_t1_up.sh [status|down]
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export ZS_EGG_PORT=26571
export ZS_EGG_WRIST=/lizekai/RSIws/experiments/egg-kp-20261111/models/kp-egg-wrist-v1.pt
bash "$HERE/egg_up.sh" "$@"; rc=$?
if [[ "${1:-up}" != down ]]; then
  W=$(curl -s -m 3 http://127.0.0.1:26571/ | python3 -c 'import sys,json; print(json.load(sys.stdin)["models"]["wrist"])' 2>/dev/null)
  if [[ "$W" == "$ZS_EGG_WRIST" ]]; then echo "✓ 26571 腕部 = 仿真 kp-egg-wrist-v1"; else echo "✗ 26571 腕部权重不是仿真版：$W"; rc=1; fi
  [[ $rc -eq 0 ]] && echo "[egg_t1_up] 启动一局：bash robodojo/zs/egg_t1_run.sh real_1538"
fi
exit $rc
