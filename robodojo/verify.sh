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
  tests/hardware/test_robodojo_launcher.py \
  "$@"
