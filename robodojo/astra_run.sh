#!/usr/bin/env bash
# T018: gpt-6-astra runs plug_in_charger with the simulator's tools through the hardware node. See robodojo/astra_run.py.
#   bash robodojo/astra_run.sh --check       Codex handshake only (no arm)
#   bash robodojo/astra_run.sh --preflight   read-only checks (no Astra, no motion)
#   bash robodojo/astra_run.sh               MOVES: one Astra episode (operator at the E-stop)
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"; cd "$ARX_REPO_DIR"
exec "$EVA_ENV_PREFIX/bin/python" "$HERE/astra_run.py" "$@"
