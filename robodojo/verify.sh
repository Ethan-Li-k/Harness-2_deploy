#!/usr/bin/env bash
# Offline software tests: the r4 suite (tests/teleop_client) plus the Robodojo hardware-adapter
# and launcher contracts (fake SDK objects only). No hardware, no services, no CAN.
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/env.sh"
cd "$ARX_REPO_DIR"
python -m pytest -q tests/teleop_client \
  tests/hardware/test_arx_x5_robot.py \
  tests/hardware/test_arx_x5_camera.py \
  tests/hardware/test_arx_x5_sdk.py \
  tests/hardware/test_arx_x5_node.py \
  tests/hardware/test_arx_x5_startup.py \
  tests/comms/test_wire.py \
  tests/hardware/test_robodojo_collection_extras.py \
  tests/hardware/test_arx_x5_stall_yield.py \
  tests/hardware/test_arx_x5_overload_guard.py \
  tests/core_app/test_client_collection_capture.py \
  tests/recorder/test_client_collection_tail.py \
  tests/config/test_control_state.py \
  tests/config/test_config.py \
  tests/integration/web/test_console_camera_api.py \
  tests/hardware/test_robodojo_launcher.py \
  tests/hardware/test_robodojo_preflight.py \
  "$@"
