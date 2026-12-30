#!/usr/bin/env bash
# Stop the headset log recorder that start_real.sh started (robodojo/run/pico_logcat.pid).
# Only touches that recorder's own session; never the hardware node or the services.
set -uo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/env.sh"
f="$ROBODOJO_RUN_DIR/pico_logcat.pid"
[[ -f "$f" ]] || exit 0
pid="$(cat "$f")"
if [[ "$pid" =~ ^[0-9]+$ ]] && tr '\0' ' ' <"/proc/$pid/cmdline" 2>/dev/null | grep -q 'pico_logcat.sh'; then
  kill -TERM -- "-$pid" 2>/dev/null || true
  sleep 2
  kill -KILL -- "-$pid" 2>/dev/null || true   # the recorder must not outlive a stop
fi
rm -f "$f"
