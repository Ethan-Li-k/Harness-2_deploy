#!/usr/bin/env bash
# 预设 x5_vr_vlock.py(steady + 末端垂直锁定,试验),不记录诊断日志。
#   bash robodojo/start_vlock.sh
# 预设内容:steady 全部设置 + 末端工具轴在竖直 +-20° 内锁为垂直(航向/滚转照常),超出后 10° 内平滑过渡到手柄值。
# 只有站在机械臂旁的人运行:两臂先停在 HOME(折叠,左臂 J1≈+90°、右臂 J1≈-90°),1.5 m 内清空,急停在手边。
set -euo pipefail
unset VR_POSE_LOG_DIR   # 不写诊断日志
export EVA_CONFIG="robodojo/configs/x5_vr_vlock.py"
exec bash "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/start_real.sh"
