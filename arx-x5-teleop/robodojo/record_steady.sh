#!/usr/bin/env bash
# 预设 x5_vr_steady.py(手臂层关节平滑 + PICO 层俯仰/偏航限幅)+ 全链路诊断日志。
#   bash robodojo/record_steady.sh
# 只有站在机械臂旁的人运行,前提与 record_default.sh 相同。
# 日志:robodojo/logs/chain/<时间>_steady/
set -euo pipefail
export EVA_CONFIG="robodojo/configs/x5_vr_steady.py"
exec bash "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/record_chain.sh" steady
