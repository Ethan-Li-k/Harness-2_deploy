#!/usr/bin/env bash
# 安全回 HOME + 旁路三路 H.264 MP4 录制（只读订阅 5555，不干扰 ik_real.sh home / 5556 安全链路）
set -uo pipefail
cd "$(dirname "$0")/../.."
source robodojo/env.sh
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/agent:$PWD/robodojo:$PWD/src:$PWD"

TS="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="$PWD/agent/galbot_rua_arx/runs/${TS}_home_reset"
VID_DIR="$RUN_DIR/videos"
mkdir -p "$VID_DIR"

python -B -m galbot_rua_arx.record_sidecar --out-dir "$VID_DIR" --fps 20 --label "home_reset" &
REC_PID=$!

cleanup() {
  if kill -0 "$REC_PID" 2>/dev/null; then
    kill -INT "$REC_PID" 2>/dev/null || true
    wait "$REC_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

sleep 1.2
bash robodojo/zs/ik_real.sh home
RC=$?

# 多录 1 秒确保回位完成画面完整收尾
sleep 1.0
cleanup
trap - EXIT
echo "✓ Reset 三路视频目录: $VID_DIR"
ls -lh "$VID_DIR"/*.mp4 2>/dev/null || true
exit $RC
