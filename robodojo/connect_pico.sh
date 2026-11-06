#!/usr/bin/env bash
# Connect a USB-attached PICO to the running WebXR node (adb reverse + open the page).
# Usage: bash robodojo/connect_pico.sh [PICO_SERIAL]
# The token comes from the current start (robodojo/run/vr_token) unless VR_TOKEN is set.
# robodojo/preflight.py checks the headset (adb state, awake) and the WebXR node first, then
# waits for the page to connect and both controllers to be tracked.
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/env.sh"
command -v adb >/dev/null 2>&1 || {
  echo "adb not found: sudo apt install -y adb   (or cd ~/arx-x5-teleop && bash robodojo/setup_adb.sh)" >&2
  exit 1
}
if [[ -z "${VR_TOKEN:-}" ]]; then
  [[ -s "$ROBODOJO_RUN_DIR/vr_token" ]] || { echo "No token: start robodojo/start_stack.sh first." >&2; exit 1; }
  VR_TOKEN="$(cat "$ROBODOJO_RUN_DIR/vr_token")"
fi
export VR_TOKEN
cd "$ARX_REPO_DIR"
python "$ROBODOJO_DIR/preflight.py" pico "$@" || exit 1
# The log size before the page opens: the page may connect before open_pico.sh returns.
since="$(stat -c %s "$ROBODOJO_LOG_DIR/webxr.log" 2>/dev/null || echo 0)"
bash examples/input_sources/vr_webxr/open_pico.sh "$@"
python "$ROBODOJO_DIR/preflight.py" pico-connected --since "$since"
