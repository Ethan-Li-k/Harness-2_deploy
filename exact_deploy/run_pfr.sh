#!/usr/bin/env bash
# EXACT P-REAL PFR real-robot eval launcher (= run_b0.sh 38cc33d7e648 with port 26563, exact_pfr_rollout.py, runs/pfr_rollout; 11-16)
# EXACT P-REAL B0 real-robot eval launcher (our files only: ~/exact_deploy). Modelled on arx-x5-teleop robodojo/student_test.sh.
# Only the operator standing at the arms runs the commands marked MOVES, on the user's go. Never while an EVA client runs.
#
#   (11-13: `run` also records the three cameras: runs/videos/<arm>_<ts>/, NO_VIDEO=1 to skip, TRIAL=<id> labels it)
#   bash ~/exact_deploy/run_b0.sh tunnel-up     ssh -L 26560 -> public DSW 127.0.0.1:26560 (dedicated restricted key), background
#   bash ~/exact_deploy/run_b0.sh tunnel-down   close the tunnel
#   bash ~/exact_deploy/run_b0.sh server        read-only: is the PFR server reachable through the tunnel (GET /)
#   bash ~/exact_deploy/run_b0.sh probe         read-only: hardware node healthy, at HOME, cameras fresh, EVA off (their --probe)
#   bash ~/exact_deploy/run_b0.sh dry [opts]    read-only: live view -> B0 -> printed plan, nothing is sent (--dry-run, 5 inferences)
#   bash ~/exact_deploy/run_b0.sh run [opts]    MOVES: one B0 rollout (defaults: --exec 16 --slow 1 --max-vel 0.4 --stop-after end)
#   bash ~/exact_deploy/run_b0.sh back [DIR]    MOVES: retrace the last (or DIR) B0 run back to its start pose (after 's' = stay)
#
# env: B0_PORT (26560) B0_HOST (root@10.4.0.28) B0_KEY (~/exact_deploy/keys/b0_tunnel_ed25519)
set -euo pipefail
CMD="${1:-}"
[[ -n "$CMD" ]] || { sed -n '2,13p' "$0"; exit 2; }
shift || true
DEP="$HOME/exact_deploy"
ROBODOJO="${ARX_ROBODOJO:-$HOME/arx-x5-teleop/robodojo}"
source "$ROBODOJO/env.sh"            # their environment (EVA_ENV_PREFIX, paths), read-only
PY="$EVA_ENV_PREFIX/bin/python"
PORT="${PFR_PORT:-26563}"
HOST="${B0_HOST:-root@10.4.0.28}"
KEY="${B0_KEY:-$DEP/keys/b0_tunnel_ed25519}"
URL="http://127.0.0.1:$PORT/"
ROLL="$DEP/exact_pfr_rollout.py"
PIDF="$DEP/run/tunnel_$PORT.pid"
mkdir -p "$DEP/run" "$DEP/runs/pfr_rollout"
export ARX_ROBODOJO="$ROBODOJO"
say() { printf '[run_pfr] %s\n' "$*"; }
die() { printf '[run_pfr] ERROR: %s\n' "$*" >&2; exit 1; }
ready() { curl -s -m 5 "$URL" 2>/dev/null | grep -q '"ready": true'; }
tunnel_alive() { [[ -f "$PIDF" ]] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }

case "$CMD" in
  tunnel-up)
    tunnel_alive && { say "tunnel already up (pid $(cat "$PIDF"))"; exit 0; }
    [[ -n "$(ss -H -ltn "sport = :$PORT")" ]] && die "port $PORT already in use on this machine"
    [[ -f "$KEY" ]] || die "no tunnel key $KEY"
    setsid ssh -N -i "$KEY" -o IdentitiesOnly=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
      -o UserKnownHostsFile="$DEP/keys/known_hosts" -o StrictHostKeyChecking=yes \
      -L "127.0.0.1:$PORT:127.0.0.1:$PORT" "$HOST" </dev/null >"$DEP/run/tunnel_$PORT.log" 2>&1 &
    echo $! > "$PIDF"; sleep 2
    tunnel_alive || die "tunnel exited: $(tail -2 "$DEP/run/tunnel_$PORT.log")"
    say "tunnel up (pid $(cat "$PIDF")); server: $(curl -s -m 5 "$URL" || echo 'not answering yet')" ;;
  tunnel-down)
    tunnel_alive && kill "$(cat "$PIDF")" && say "tunnel closed" || say "no tunnel"
    rm -f "$PIDF" ;;
  server)
    ready && { say "PFR server ready: $(curl -s -m 5 "$URL")"; exit 0; }
    die "PFR server not reachable at $URL (tunnel-up first; is the server running on the public DSW?)" ;;
  probe)
    exec "$PY" "$ROLL" --probe "$@" ;;
  dry)
    ready || die "PFR server not reachable at $URL"
    exec "$PY" "$ROLL" --dry-run --url "$URL" "$@" ;;
  run)
    ready || die "PFR server not reachable at $URL"
    ARMTAG=$(basename "$ROLL" .py); ARMTAG=${ARMTAG#exact_}; ARMTAG=${ARMTAG%_rollout}   # b0 / b1
    RECPID=""
    if [[ "${NO_VIDEO:-0}" != 1 ]]; then   # EXACT 11-13: passive trial video (cam_record.py = copy of their robodojo recorder: SUB on the node's obs stream only, x264)
      VID="$DEP/runs/videos/${ARMTAG}_$(date +%Y%m%d_%H%M%S)"; mkdir -p "$DEP/runs/videos"
      mkdir -p "$VID"; printf '%s\n' "arm=${ARMTAG} trial=${TRIAL:-} args=$* start=$(date '+%F %T')" > "$VID/label.txt"
      nice -n 10 "$PY" "$DEP/cam_record.py" --out "$VID" </dev/null >"$VID.log" 2>&1 &
      RECPID=$!
      trap '[[ -n "$RECPID" ]] && kill -INT $RECPID 2>/dev/null' EXIT
      for i in $(seq 1 75); do [[ -e "$VID/3cams.mp4" ]] && break; kill -0 $RECPID 2>/dev/null || break; sleep 0.2; done
      [[ -e "$VID/3cams.mp4" ]] || { kill $RECPID 2>/dev/null; RECPID=""; die "recorder did not start ($(tail -1 "$VID.log")); NO_VIDEO=1 runs without video"; }
      say "recording -> $VID"
    fi
    say "MOVES THE ARMS. Space = pause, q = quit. EVA client must be off."
    T0=$(date +%s); set +e
    "$PY" "$ROLL" --url "$URL" "$@"; rc=$?
    set -e
    if [[ -n "$RECPID" ]]; then
      kill -INT $RECPID 2>/dev/null; for i in $(seq 1 150); do kill -0 $RECPID 2>/dev/null || break; sleep 0.2; done; RECPID=""
      RUND=$(ls -dt "$DEP/runs/${ARMTAG}_rollout"/*/ 2>/dev/null | head -1); RUND=${RUND%/}
      if [[ -n "$RUND" && $(stat -c %Y "$RUND") -ge $((T0 - 2)) ]]; then echo "$VID" > "$RUND/video.txt"; echo "$RUND" > "$VID/run.txt"; fi
      say "video: $VID/3cams.mp4 ($(grep -m1 '录像结束' "$VID.log"))"
    fi
    exit $rc ;;
  back)
    exec "$PY" "$ROLL" --return-from "${1:-last}" ;;
  *) die "unknown command $CMD" ;;
esac
