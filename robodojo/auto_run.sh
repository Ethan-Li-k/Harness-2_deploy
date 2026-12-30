#!/usr/bin/env bash
# 全程自动真机测试（T017）：bash robodojo/auto_run.sh   说明见 robodojo/auto_run.py 开头；逐步手动调试用 real_run.sh。
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"; cd "$ARX_REPO_DIR"
exec "$EVA_ENV_PREFIX/bin/python" "$HERE/auto_run.py" "$@"
