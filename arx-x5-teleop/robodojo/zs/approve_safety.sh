#!/usr/bin/env bash
# 批准 zs 安全范围（T037）：只能由人在终端运行。显示 safety.yaml 和上次批准的差别，输入 y 或 yes 确认（T040）。
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../env.sh"
exec "$EVA_ENV_PREFIX/bin/python" "$HERE/approve.py"
