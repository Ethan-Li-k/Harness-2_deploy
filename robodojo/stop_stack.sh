#!/usr/bin/env bash
# Stops only the sessions started by robodojo/start_stack.sh (SIGINT, then SIGTERM).
# It never signals the hardware node: stop that with Ctrl+C in its own terminal
# (after EVA RESET/HOME), or cut power if anything is abnormal.
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/env.sh"

# A pid file is trusted only if that pid still leads its own session (setsid) and runs
# one of our services, so a stale file can never signal an unrelated process group.
ours() {
  local pid="$1" sid
  sid="$(ps -o sid= -p "$pid" 2>/dev/null | tr -d ' ')" || return 1
  [[ "$sid" == "$pid" ]] || return 1
  tr '\0' ' ' <"/proc/$pid/cmdline" 2>/dev/null | grep -q -e 'run_fake.sh' -e 'fake_node.py' -e 'vr_webxr/node.py' -e 'bin/eva'
}

pids=()
for name in eva webxr fake; do
  pidf="$ROBODOJO_RUN_DIR/$name.pid"
  [[ -f "$pidf" ]] || continue
  pid="$(cat "$pidf")"
  if ours "$pid"; then
    kill -INT -- "-$pid" 2>/dev/null || true
    pids+=("$pid")
    echo "stopping $name (session $pid)"
  fi
  rm -f "$pidf"
done

alive() {
  local p
  for p in "${pids[@]}"; do kill -0 -- "-$p" 2>/dev/null && return 0; done
  return 1
}
if (( ${#pids[@]} )); then
  for _ in $(seq 1 100); do alive || break; sleep 0.1; done
  if alive; then
    for p in "${pids[@]}"; do kill -TERM -- "-$p" 2>/dev/null || true; done
    for _ in $(seq 1 50); do alive || break; sleep 0.1; done
  fi
  if alive; then echo "some processes did not stop: ${pids[*]}" >&2; exit 1; fi
fi
rm -f "$ROBODOJO_RUN_DIR/vr_token" "$ROBODOJO_RUN_DIR/mode"
echo "stack stopped"
