#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source robodojo/env.sh
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/agent/.rsi/PyRUA-Lean-src/src:$PWD/agent:$PWD/robodojo:$PWD/src:$PWD"
if [[ "$#" -ne 1 ]]; then echo 'Usage: bash agent/pyrua_arx/run.sh --check | --official | --verify'; exit 2; fi
case "$1" in
  --verify) exec python -B -m pyrua_arx.verify ;;
  --official) [[ -t 0 && -t 1 ]] || { echo '只能由现场人员从终端启动'; exit 1; } ;;
  --check) ;;
  *) exit 2 ;;
esac
# Never starts a node. Never assumes an existing node is healthy.
bash robodojo/zs/hw_node.sh check
exec python -B -m pyrua_arx.station "$1"
