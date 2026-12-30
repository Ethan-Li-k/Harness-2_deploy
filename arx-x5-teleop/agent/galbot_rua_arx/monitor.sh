#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source robodojo/env.sh
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/agent/galbot_rua_arx/vendor:$PWD/agent:$PWD/robodojo:$PWD/src:$PWD"
exec python -B -m galbot_rua_arx.monitor_web "$@"
