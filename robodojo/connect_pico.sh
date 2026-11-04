#!/usr/bin/env bash
# Connect a USB-attached PICO to the running WebXR node (adb reverse + open the page).
# Usage: bash robodojo/connect_pico.sh [PICO_SERIAL]
# The token comes from the current start (robodojo/run/vr_token) unless VR_TOKEN is set.
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/env.sh"
command -v adb >/dev/null 2>&1 || {
  echo "adb not found: sudo apt install -y adb   (or bash robodojo/setup_adb.sh)" >&2
  exit 1
}
if [[ -z "${VR_TOKEN:-}" ]]; then
  [[ -s "$ROBODOJO_RUN_DIR/vr_token" ]] || { echo "No token: start robodojo/start_stack.sh first." >&2; exit 1; }
  VR_TOKEN="$(cat "$ROBODOJO_RUN_DIR/vr_token")"
fi
export VR_TOKEN
cd "$ARX_REPO_DIR"
exec bash examples/input_sources/vr_webxr/open_pico.sh "$@"
