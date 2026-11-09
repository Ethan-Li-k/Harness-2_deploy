#!/usr/bin/env bash
# 预设 x5_vr_steady.py,不记录诊断日志(日常采集用)。
#   bash robodojo/start_steady.sh
# 预设内容:手臂层关节平滑 + PICO 层俯仰/偏航限幅 + 左手指缘到右臂 link6 的最小间距 2 cm(其余点对仍 8 cm)。
# 只有站在机械臂旁的人运行:两臂先停在 HOME(折叠,左臂 J1≈+90°、右臂 J1≈-90°),1.5 m 内清空,急停在手边。
set -euo pipefail
unset VR_POSE_LOG_DIR   # 不写诊断日志
export EVA_CONFIG="robodojo/configs/x5_vr_steady.py"
exec bash "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/start_real.sh"
