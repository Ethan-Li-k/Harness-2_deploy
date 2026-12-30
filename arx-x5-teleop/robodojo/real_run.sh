#!/usr/bin/env bash
# 全程真机测试（T017，菜单式，决定权在人）：bash robodojo/real_run.sh   说明见 robodojo/real_run.py 开头。
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"; cd "$ARX_REPO_DIR"
exec "$EVA_ENV_PREFIX/bin/python" "$HERE/real_run.py" "$@"
