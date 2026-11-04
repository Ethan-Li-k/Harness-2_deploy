#!/usr/bin/env bash
# Rebuild the software-only environment after moving to another machine.
set -euo pipefail
TASK_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export UV_CACHE_DIR="$TASK_DIR/cache/uv"
export UV_PYTHON_INSTALL_DIR="$TASK_DIR/runtime/python"
export XDG_CACHE_HOME="$TASK_DIR/cache"
UV="$TASK_DIR/tools/uv"
if [[ ! -x "$UV" ]]; then UV="$(command -v uv)"; fi
cd "$TASK_DIR/EVA-CLIENT"
"$UV" python install 3.11 3.12 --no-bin
if [[ -e .venv ]]; then mv .venv ".venv.before-rebuild.$(date +%Y%m%d-%H%M%S)"; fi
"$UV" venv --python 3.11 .venv
"$UV" pip install --python .venv/bin/python -e . pytest==8.3.5 --default-index https://pypi.org/simple
printf 'MAIN_ENV_READY; no hardware SDK or services started.\n'
