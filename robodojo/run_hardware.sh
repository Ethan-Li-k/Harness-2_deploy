#!/usr/bin/env bash
# Robodojo real-hardware ARX X5 node. Only a person standing at the arms runs this.
#
# Before running (Robodojo/CLAUDE.md):
#   * both arms folded near the Robodojo HOME (J1 = +90 left / -90 right, facing the front)
#     or supported by hand; connecting enables PROTECT/damping until the node holds them
#   * nobody within 1.5 m, nothing fragile; E-stop / power switch at hand
#   * CAN up: bash ~/Robodojo/scripts/boot.sh   (this script never runs sudo or slcand)
#   * no other process on can1/can3 or the cameras (physrsi_real, keyboard teleop, ...)
#
# What it does: checks the ports, then runs robodojo/preflight.py hardware (offline tests,
# CAN adapters and slcand, an idle bus, no other arm controller, cameras on USB 3; it never
# loads the SDK, sends on CAN or talks to the motors) and stops on any failure with the reason. Then it checks the
# SDK import, asks for confirmation, and starts node.py with type 0, gripper GRIPPER_OPEN_POS/GRIPPER_CLOSE_POS (default 4.0/0.0),
# the station cameras and robodojo/configs/x5_vr.py. The node connects, refuses (before any
# position command) an unhealthy arm or one beyond its joint limits, holds the live joints,
# and brings an arm more than 3 deg off HOME back to HOME automatically (peak 0.15 rad/s,
# >= 3 s; path checked for table height and arm distance only, not objects). A refused
# path, a blocked joint or a missed HOME logs "MANUAL INTERVENTION" and keeps the arms held
# in place until Ctrl+C (Ctrl+C puts them in damping, which lets them sink: support them
# first). An arm refused before any hold (fault, beyond its limits) is already in damping.
# After that it moves only on EVA commands.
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
for port in 5555 5556; do
  [[ -z "$(ss -H -ltn "sport = :$port")" ]] || die "port $port busy (fake stack running? bash robodojo/stop_stack.sh)"
done
"$EVA_ENV_PREFIX/bin/python" "$ROBODOJO_DIR/preflight.py" hardware \
  || die "self-check failed (see above); the arms were not enabled"

export PYTHONPATH="$ARX_SDK_DIR:$ARX_REPO_DIR:$ARX_REPO_DIR/src"
"$PY" -c 'import bimanual; assert bimanual.__version__ == "1.0.0"' || die "SDK import failed"

if [[ "${ROBODOJO_HW_CONFIRMED:-}" != "yes" ]]; then
  cat <<'EOF'
About to enable BOTH ARX X5 arms (can1 left, can3 right).
  - arms off HOME return to HOME by themselves (slow, all joints together; table height and
    arm distance are checked, objects are NOT): clear the path back to HOME
  - arms beyond their joint limits or with a fault are refused (no motion): handle by hand
  - "MANUAL INTERVENTION": the arms stay held; support them, then Ctrl+C (they go to damping)
  - 1.5 m clear, E-stop / power switch at hand
  回零:不在零位的臂会自动慢速回零(各关节一起动;只查桌面高度和两臂间距,不查物体),
  先清空回零路径。出现 MANUAL INTERVENTION:臂会保持不动,先托住再按 Ctrl+C(随后进入阻尼会下沉)。
EOF
  read -r -p 'Type "yes" to continue: ' answer
  [[ "$answer" == "yes" ]] || die "not confirmed"
fi

cd "$ARX_REPO_DIR"
mkdir -p "$ROBODOJO_LOG_DIR"
# Gripper calibration: EVA 1.0 must be the real gripper fully open (= 0.044 m in the
# simulation), 0.0 fully closed. Values are SDK gripper positions (0 .. 5 on the 2023
# X5). Calibrate: GRIPPER_OPEN_POS=<sdk value> bash robodojo/run_hardware.sh; the status
# log shows the measured value as gripper_sdk=... (see README "夹爪标定").
GRIPPER_OPEN_POS="${GRIPPER_OPEN_POS:-4.0}"
GRIPPER_CLOSE_POS="${GRIPPER_CLOSE_POS:-0.0}"
awk -v o="$GRIPPER_OPEN_POS" -v c="$GRIPPER_CLOSE_POS" 'BEGIN { exit !(o+0 > c+0 && c+0 >= 0 && o+0 <= 5) }' \
  || { echo "GRIPPER_OPEN_POS=$GRIPPER_OPEN_POS / GRIPPER_CLOSE_POS=$GRIPPER_CLOSE_POS: need 0 <= close < open <= 5 (X5 2023)" >&2; exit 2; }
echo "gripper calibration: SDK open=$GRIPPER_OPEN_POS (EVA 1.0) close=$GRIPPER_CLOSE_POS (EVA 0.0)"
# Log through a tee that ignores Ctrl+C, so the node's shutdown (PROTECT + close) can
# still write its output instead of hitting a broken pipe.
exec > >(trap '' INT TERM; exec tee -a "$ROBODOJO_LOG_DIR/hardware.log") 2>&1
exec "$PY" -X faulthandler examples/hardware/arx_x5/node.py \
  --obs-endpoint tcp://127.0.0.1:5555 \
  --action-endpoint tcp://127.0.0.1:5556 \
  --left-can-port can1 \
  --right-can-port can3 \
  --arm-type 0 \
  --gripper-open-pos "$GRIPPER_OPEN_POS" \
  --gripper-close-pos "$GRIPPER_CLOSE_POS" \
  --eva-config robodojo/configs/x5_vr.py \
  --rate 30 \
  --realsense-resolution 640x480 \
  --realsense-native-resolution 848x480 \
  --realsense-fps 30 \
  --realsense-profile auto \
  --status-log-interval 1 \
  "$@"
