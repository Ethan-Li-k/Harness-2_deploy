#!/usr/bin/env bash
# Auto-reopen the WebXR page on the headset when the connection drops.
# Usage: bash robodojo/pico_watch.sh [PICO_SERIAL]      (run next to the stack; Ctrl+C to stop)
# Watches robodojo/logs/webxr.log. If the last event is "disconnected" for >GRACE s (default 8)
# it re-applies adb reverse and reloads the page (open_pico.sh). The page's own WebSocket retry
# covers short drops; this covers a page that was killed or suspended.
# NOTE: WebXR only starts streaming poses after the operator presses ENTER MR on the headset
# (browser rule: needs a user gesture). The watcher restores the page to READY and logs it.
set -uo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/env.sh"
GRACE="${GRACE:-8}"; COOLDOWN="${COOLDOWN:-20}"
LOG="$ROBODOJO_LOG_DIR/webxr.log"
[[ -s "$ROBODOJO_RUN_DIR/vr_token" ]] || { echo "No token: start the stack first." >&2; exit 1; }
export VR_TOKEN="${VR_TOKEN:-$(cat "$ROBODOJO_RUN_DIR/vr_token")}"
SERIAL="${1:-${PICO_SERIAL:-}}"
last_open=0; down_since=0
echo "pico_watch: grace=${GRACE}s cooldown=${COOLDOWN}s"
while true; do
  ev="$(tail -c 200000 "$LOG" 2>/dev/null | grep -aE 'WebXR (connected|disconnected)' | tail -1)"
  now=$(date +%s)
  if [[ "$ev" == *"WebXR connected"* ]]; then
    down_since=0
  elif [[ "$ev" == *"WebXR disconnected"* ]]; then
    (( down_since == 0 )) && { down_since=$now; echo "$(date '+%T') headset disconnected: ${ev:0:160}"; }
    if (( now - down_since >= GRACE && now - last_open >= COOLDOWN )); then
      echo "$(date '+%T') reopening page (down $((now-down_since))s)"
      adb ${SERIAL:+-s "$SERIAL"} shell input keyevent KEYCODE_WAKEUP >/dev/null 2>&1
      bash "$ARX_REPO_DIR/examples/input_sources/vr_webxr/open_pico.sh" ${SERIAL:+"$SERIAL"} 2>&1 | tail -3
      last_open=$now
    fi
  fi
  sleep 2
done
