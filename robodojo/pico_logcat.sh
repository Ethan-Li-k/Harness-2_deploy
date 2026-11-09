#!/usr/bin/env bash
# Record the PICO headset's own logs so the next WebXR disconnect has evidence.
# Usage: bash robodojo/pico_logcat.sh [PICO_SERIAL]      (Ctrl+C to stop; safe to leave running)
# Writes robodojo/logs/pico/logcat_<time>.log (1 h chunks, kept 3 days) and pico_status.log
# (wakefulness, battery, thermal, foreground app, every 10 s). It survives adb/USB drops.
set -uo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/env.sh"
command -v adb >/dev/null 2>&1 || { echo "adb not found" >&2; exit 1; }
SERIAL="${1:-${PICO_SERIAL:-}}"
# Headset not attached / restarting yet: wait (it is normal to power-cycle the PICO around a start).
while [[ -z "$SERIAL" ]]; do
  SERIAL="$(adb devices | awk 'NR>1 && $2=="device"{print $1; exit}')"
  [[ -n "$SERIAL" ]] || { echo "$(date '+%T') waiting for a headset on adb..."; sleep 5; }
done
DIR="$ROBODOJO_LOG_DIR/pico"; mkdir -p "$DIR"
A=(adb -s "$SERIAL")

status_loop() {
  while true; do
    {
      echo "== $(date '+%F %T') state=$("${A[@]}" get-state 2>&1 | head -1)"
      "${A[@]}" shell "dumpsys power | grep -E 'mWakefulness=|mHoldingWakeLock|Display Power: state'; \
        dumpsys battery | grep -E 'level|temperature|status'; \
        dumpsys window | grep -E 'mCurrentFocus'; \
        dumpsys thermalservice 2>/dev/null | grep -E 'Thermal Status|mStatus'" 2>&1 | head -12
      "${A[@]}" reverse --list 2>&1 | head -3
    } >> "$DIR/pico_status.log"
    sleep 10
  done
}
status_loop & STATUS_PID=$!
trap 'kill $STATUS_PID $LC_PID 2>/dev/null; pkill -TERM -P $STATUS_PID 2>/dev/null; exit 0' INT TERM
echo "Recording logs of $SERIAL to $DIR (Ctrl+C to stop)"
while true; do
  "${A[@]}" wait-for-device
  f="$DIR/logcat_$(date +%Y%m%d_%H%M%S).log"
  echo "$(date '+%F %T') logcat -> $f"
  timeout 3600 "${A[@]}" logcat -b main,system,crash,events -v threadtime > "$f" 2>&1 &
  LC_PID=$!
  wait "$LC_PID"
  echo "$(date '+%F %T') logcat ended (rc=$?), restarting" | tee -a "$DIR/pico_status.log"
  find "$DIR" -name 'logcat_*.log' -mtime +3 -delete
  sleep 2
done
