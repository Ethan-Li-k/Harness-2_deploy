#!/usr/bin/env bash
# Robodojo real-hardware ARX X5 node. Only a person standing at the arms runs this.
#
# Before running (Robodojo/CLAUDE.md):
#   * both arms resting at the Robodojo HOME (J1 = +90 left / -90 right, facing the front);
#     connecting enables PROTECT/damping, so an arm away from HOME sinks
#   * nobody within 1.5 m, nothing fragile; E-stop / power switch at hand
#   * CAN up: bash ~/Robodojo/scripts/boot.sh   (this script never runs sudo or slcand)
#   * no other process on can1/can3 or the cameras (physrsi_real, keyboard teleop, ...)
#
# What it does: checks CAN, SDK and ports, then starts node.py with type 0, gripper 4.0/0.0,
# the station cameras and robodojo/configs/x5_vr.py. The node connects, verifies both arms
# are within 3 deg of HOME (otherwise it refuses before any position command), holds the
# live joints, and then moves only on EVA commands (0.01 rad/tick, HOME at 0.15 rad/s).
# Unlike the upstream launcher: no CAN reset, no J2 probe move, no gripper clear frame,
# no startup move to all-zero joints, 30 Hz (matches EVA) instead of 100 Hz.
# Stop: Ctrl+C (arms go to PROTECT/damping; HOME them in EVA first). Anything abnormal:
# cut power first.
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/env.sh"
HW_ENV_PREFIX="${HW_ENV_PREFIX:-$CONDA_ROOT/envs/eva-x5}"
ARX_SDK_DIR="${ARX_SDK_DIR:-$HOME/Robodojo/ref/repo/ARX5_beta}"
PY="$HW_ENV_PREFIX/bin/python"
die() { printf '[robodojo-hw] ERROR: %s\n' "$*" >&2; exit 1; }

[[ -x "$PY" ]] || die "hardware env missing: bash robodojo/setup_hw_env.sh"
[[ -d "$ARX_SDK_DIR/bimanual" ]] || die "ARX SDK not found at $ARX_SDK_DIR"
for pair in can1:/dev/arxcan1 can3:/dev/arxcan3; do
  iface="${pair%%:*}" dev="${pair#*:}"
  [[ -e "$dev" ]] || die "$dev missing (adapter unplugged?)"
  ip link show "$iface" 2>/dev/null | grep -q '<[^>]*UP' || die "$iface is not UP: bash ~/Robodojo/scripts/boot.sh"
done
for port in 5555 5556; do
  [[ -z "$(ss -H -ltn "sport = :$port")" ]] || die "port $port busy (fake stack running? bash robodojo/stop_stack.sh)"
done

export PYTHONPATH="$ARX_SDK_DIR:$ARX_REPO_DIR:$ARX_REPO_DIR/src"
"$PY" -c 'import bimanual; assert bimanual.__version__ == "1.0.0"' || die "SDK import failed"

if [[ "${ROBODOJO_HW_CONFIRMED:-}" != "yes" ]]; then
  cat <<'EOF'
About to enable BOTH ARX X5 arms (can1 left, can3 right).
  - both arms resting at HOME, J1 facing the front
  - 1.5 m clear, E-stop / power switch at hand
EOF
  read -r -p 'Type "yes" to continue: ' answer
  [[ "$answer" == "yes" ]] || die "not confirmed"
fi

cd "$ARX_REPO_DIR"
mkdir -p "$ROBODOJO_LOG_DIR"
# Log through a tee that ignores Ctrl+C, so the node's shutdown (PROTECT + close) can
# still write its output instead of hitting a broken pipe.
exec > >(trap '' INT TERM; exec tee -a "$ROBODOJO_LOG_DIR/hardware.log") 2>&1
exec "$PY" -X faulthandler examples/hardware/arx_x5/node.py \
  --obs-endpoint tcp://127.0.0.1:5555 \
  --action-endpoint tcp://127.0.0.1:5556 \
  --left-can-port can1 \
  --right-can-port can3 \
  --arm-type 0 \
  --gripper-open-pos 4.0 \
  --gripper-close-pos 0.0 \
  --eva-config robodojo/configs/x5_vr.py \
  --rate 30 \
  --realsense-resolution 640x480 \
  --realsense-native-resolution 848x480 \
  --realsense-fps 30 \
  --realsense-profile auto \
  --status-log-interval 1 \
  "$@"
