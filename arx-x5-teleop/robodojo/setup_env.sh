#!/usr/bin/env bash
# One-time setup on Ubuntu 20.04 / glibc 2.31: conda env "eva-teleop" (Python 3.11).
# Installs the exact r4 environment from requirements-main.lock with --no-deps (pip cannot
# resolve pyroki's unpinned jaxls git URL against the pinned one; the lock already lists
# every transitive dependency), then this repo as an editable package.
# Does not touch CAN, the ARX SDK, the base/arx5 conda envs, ~/.local or system packages.
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/env.sh"
INDEX="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"

if [[ ! -x "$EVA_ENV_PREFIX/bin/python" ]]; then
  conda create -y -p "$EVA_ENV_PREFIX" python=3.11
  conda env config vars set -p "$EVA_ENV_PREFIX" PYTHONNOUSERSITE=1
fi
PY="$EVA_ENV_PREFIX/bin/python"
"$PY" -c 'import sys; assert sys.version_info[:2] == (3, 11), sys.version'
"$PY" -m pip install --no-deps -i "$INDEX" -r "$ROBODOJO_DIR/requirements-main.lock"
"$PY" -m pip install --no-deps -e "$ARX_REPO_DIR"
"$PY" -m pip check

if ! command -v adb >/dev/null 2>&1; then
  cat <<'EOF'

adb not found. Install it once (either way works):
  sudo apt install -y adb                      # Ubuntu 20.04 package, includes udev rules
  bash robodojo/setup_adb.sh                   # Google platform-tools into robodojo/tools/
EOF
fi
printf '\nEVA env ready: %s (no hardware SDK, CAN or services touched)\n' "$EVA_ENV_PREFIX"
