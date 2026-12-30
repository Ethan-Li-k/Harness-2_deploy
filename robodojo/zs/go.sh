#!/usr/bin/env bash
# zs 试验卡入口（T037）：只能由人运行。会动臂的卡要先 approve_safety.sh 批准安全范围，人站在急停旁。
#   bash robodojo/zs/go.sh               运行下一张待运行的卡（显示 → 你按 y → 执行 → 你判结果）
#   bash robodojo/zs/go.sh --list        看队列
#   bash robodojo/zs/go.sh --card 003    运行指定的卡
#   bash robodojo/zs/go.sh --preflight   只读预检（不动臂）
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../env.sh"; cd "$ARX_REPO_DIR"
# 除了 --list / --fake，都要硬件节点的观测：没在跑就先检查 / 问人启动（egg_run / ik_real / t1_run / t3_run 都经过这里）
if [[ " $* " != *" --list "* && " $* " != *" --fake "* ]]; then
  bash "$HERE/hw_node.sh" || exit 1
fi
exec "$EVA_ENV_PREFIX/bin/python" "$HERE/go.py" "$@"
