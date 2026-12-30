#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source robodojo/env.sh
export PYTHONDONTWRITEBYTECODE=1
export NO_PROXY="${NO_PROXY:-127.0.0.1,localhost,10.1.98.157,llm-gateway.galbot.com}"
export PYTHONPATH="$PWD/agent/galbot_rua_arx/vendor:$PWD/agent:$PWD/robodojo:$PWD/src:$PWD"

for arg in "$@"; do
  if [[ "$arg" == "--live" ]]; then
    [[ -t 0 && -t 1 ]] || { echo "真机模式 (--live) 只能由现场人员从交互终端启动"; exit 1; }
  fi
done

bash robodojo/zs/hw_node.sh check
exec python -B -m galbot_rua_arx.runner "$@"
