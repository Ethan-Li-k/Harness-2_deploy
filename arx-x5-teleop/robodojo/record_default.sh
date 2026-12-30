#!/usr/bin/env bash
# 默认配置(rec-home-v2 的 x5_vr.py)+ 全链路诊断日志。
#   bash robodojo/record_default.sh
# 只有站在机械臂旁的人运行:两臂先停在 HOME(折叠,左臂 J1≈+90°、右臂 J1≈-90°),1.5 m 内清空。
# 日志:robodojo/logs/chain/<时间>_default/
set -euo pipefail
unset EVA_CONFIG   # 确保用默认 x5_vr.py,不被环境里残留的预设覆盖
exec bash "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/record_chain.sh" default
