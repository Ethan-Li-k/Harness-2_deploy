#!/usr/bin/env bash
# Start the PICO teleop software services on 127.0.0.1 (Ubuntu 20.04 rewrite of r4
# start_fake_stack.sh: no tmux; each service runs in its own session via setsid, with a
# pid file in robodojo/run/ and an appended log in robodojo/logs/).
#
#   bash robodojo/start_stack.sh fake   Fake X5 node + WebXR node + EVA (fake_x5_vr.py)
#   bash robodojo/start_stack.sh real   WebXR node + EVA (x5_vr.py) for a hardware node that a
#                                       person already started with robodojo/run_hardware.sh
#                                       (robodojo/start_real.sh does all of it in one command)
#   bash robodojo/start_stack.sh real slow   same, slower: 0.05 rad/tick, lead 0.12 / 0.24 (x5_vr_slow.py)
#                                       (real alone is the fastest following; "fast" is accepted as real)
#
# Both modes first run robodojo/preflight.py (offline tests, cached per code version); real
# mode also requires a hardware node that verified both arms at HOME and reports them and
# the cameras online, and checks that EVA receives its observations. Any failure stops
# the start with the reason.
#
# This script never starts the hardware node, never loads the ARX SDK, never touches CAN.
set -euo pipefail
MODE="${1:-fake}"
SPEED="${2:-}"
[[ -z "$SPEED" || ( "$MODE" == real && ( "$SPEED" == slow || "$SPEED" == fast ) ) ]] || { echo "Usage: $0 fake|real [slow]" >&2; exit 2; }
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/env.sh"
GRIP_MODE="${GRIP_MODE:-hold}"  # WebXR grip authorization, see start_service webxr below
[[ "$GRIP_MODE" == hold || "$GRIP_MODE" == toggle ]] || { echo "GRIP_MODE must be hold or toggle, got '$GRIP_MODE'" >&2; exit 2; }
cd "$ARX_REPO_DIR"
umask 077
mkdir -p "$ROBODOJO_RUN_DIR" "$ROBODOJO_LOG_DIR"

listening() { [[ -n "$(ss -H -ltn "sport = :$1")" ]]; }

case "$MODE" in
  fake)
    SERVICES=(fake webxr eva)
    CONFIG="$ROBODOJO_DIR/configs/fake_x5_vr.py"
    FREE_PORTS=(5555 5556 8765 8766 43876 8080)
    ;;
  real)
    SERVICES=(webxr eva)
    CONFIG="$ROBODOJO_DIR/configs/x5_vr.py"
    [[ "$SPEED" == slow ]] && CONFIG="$ROBODOJO_DIR/configs/x5_vr_slow.py"
    # EVA_CONFIG=<file>: another teleop preset (e.g. robodojo/configs/x5_vr_tip_v1.py).
    if [[ -n "${EVA_CONFIG:-}" ]]; then
      CONFIG="$(cd "$ARX_REPO_DIR" && realpath -e -- "$EVA_CONFIG")" \
        || { echo "EVA_CONFIG not found: $EVA_CONFIG" >&2; exit 2; }
      case "$CONFIG" in "$ROBODOJO_DIR"/configs/*.py) ;; *) echo "EVA_CONFIG must be a file in robodojo/configs/" >&2; exit 2 ;; esac
    fi
    FREE_PORTS=(8765 8766 43876 8080)
    if [[ -f "$ROBODOJO_RUN_DIR/fake.pid" ]] && kill -0 "$(cat "$ROBODOJO_RUN_DIR/fake.pid")" 2>/dev/null; then
      echo "Fake node is running; stop it first: cd ~/arx-x5-teleop && bash robodojo/stop_stack.sh" >&2
      exit 1
    fi
    ;;
  *)
    echo "Usage: $0 fake|real [slow]" >&2
    exit 2
    ;;
esac

[[ -x "$EVA_ENV_PREFIX/bin/eva" ]] || { echo "EVA env missing: cd ~/arx-x5-teleop && bash robodojo/setup_env.sh" >&2; exit 1; }
for name in fake webxr eva; do
  pidf="$ROBODOJO_RUN_DIR/$name.pid"
  if [[ -f "$pidf" ]] && kill -0 "$(cat "$pidf")" 2>/dev/null; then
    echo "$name already running (pid $(cat "$pidf")); run robodojo/stop_stack.sh first." >&2
    exit 1
  fi
done
for port in "${FREE_PORTS[@]}"; do
  if listening "$port"; then
    echo "Port $port is occupied; nothing started. Check: ss -ltnp 'sport = :$port'" >&2
    exit 1
  fi
done

if [[ "$MODE" == real ]]; then
  python "$ROBODOJO_DIR/preflight.py" stack || exit 1
  for port in 5555 5556; do
    listening "$port" || { echo "No hardware node on port $port: start it first: cd ~/arx-x5-teleop && bash robodojo/start_real.sh" >&2; exit 1; }
  done
else
  python "$ROBODOJO_DIR/preflight.py" tests || exit 1
fi

# Fresh WebXR token per start; read by connect_pico.sh. Mode 600 via umask. Do not keep
# it across restarts: a PICO tab restored from the last start would then connect too and
# fight the new tab for the node's single headset slot (2026-11-04: 200+ rejects per
# start). With a fresh token an old tab only gets a harmless 401.
python -c 'import secrets; print(secrets.token_urlsafe(24))' >"$ROBODOJO_RUN_DIR/vr_token"
echo "$MODE" >"$ROBODOJO_RUN_DIR/mode"

start_service() {  # name command...
  local name="$1"
  shift
  local log="$ROBODOJO_LOG_DIR/$name.log"
  printf '\n===== %s start %s (%s)\n' "$name" "$(date '+%F %T')" "$MODE" >>"$log"
  # A non-interactive shell starts background jobs with SIGINT/SIGQUIT ignored, and
  # Python then installs no KeyboardInterrupt handler, so stop_stack.sh's INT would be
  # a no-op and only the TERM fallback (no cleanup) would stop it. Restore the default
  # dispositions before exec; the pid stays the setsid session leader.
  setsid python -c 'import os, signal, sys
for s in (signal.SIGINT, signal.SIGQUIT):
    signal.signal(s, signal.SIG_DFL)
os.execvp(sys.argv[1], sys.argv[1:])' "$@" >>"$log" 2>&1 </dev/null &
  echo "$!" >"$ROBODOJO_RUN_DIR/$name.pid"
}

if [[ "$MODE" == fake ]]; then
  start_service fake bash examples/hardware/arx_x5/run_fake.sh
fi
# Grip authorization: GRIP_MODE=hold (default: the arm follows while the grip is held) or
# toggle (long-press ~1 s to authorize / revoke). Passed only to a WebXR node that has the
# option (examples/input_sources/vr_webxr/node.py --grip-mode).
WEBXR_EXTRA=()
if grep -q -- '--grip-mode' examples/input_sources/vr_webxr/node.py 2>/dev/null; then
  WEBXR_EXTRA=(--grip-mode "$GRIP_MODE")
fi
start_service webxr python examples/input_sources/vr_webxr/node.py \
  --host 127.0.0.1 --port 43876 \
  --endpoint tcp://127.0.0.1:8765 --ack-endpoint tcp://127.0.0.1:8766 \
  --token="$(cat "$ROBODOJO_RUN_DIR/vr_token")" "${WEBXR_EXTRA[@]}"  # '=': token_urlsafe may start with '-'
start_service eva eva --config "$CONFIG"

# Wait for the user-facing ports (EVA imports JAX, so allow a while).
deadline=$((SECONDS + ${START_TIMEOUT_S:-120}))
for port in 43876 8080; do
  until listening "$port"; do
    for name in "${SERVICES[@]}"; do
      if ! kill -0 "$(cat "$ROBODOJO_RUN_DIR/$name.pid")" 2>/dev/null; then
        echo "$name exited during startup; see $ROBODOJO_LOG_DIR/$name.log" >&2
        bash "$ROBODOJO_DIR/stop_stack.sh" >/dev/null 2>&1 || true
        exit 1
      fi
    done
    if (( SECONDS >= deadline )); then
      echo "Timed out waiting for port $port; stopping the services again, see $ROBODOJO_LOG_DIR/" >&2
      bash "$ROBODOJO_DIR/stop_stack.sh" >/dev/null 2>&1 || true
      exit 1
    fi
    sleep 1
  done
done
if [[ "$MODE" == real ]] && ! python "$ROBODOJO_DIR/preflight.py" eva; then
  echo "Stopping the services again." >&2
  bash "$ROBODOJO_DIR/stop_stack.sh" >/dev/null 2>&1 || true
  exit 1
fi
printf 'Stack started (%s). EVA: http://127.0.0.1:8080/  Logs: %s\n' "$MODE" "$ROBODOJO_LOG_DIR"
[[ "$MODE" == real ]] && echo "Next: cd ~/arx-x5-teleop && bash robodojo/connect_pico.sh"
[[ "$MODE" == fake ]] && echo "Fake mode: no real hardware is used."
exit 0
