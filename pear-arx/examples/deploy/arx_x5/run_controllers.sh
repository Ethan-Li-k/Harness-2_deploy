#!/usr/bin/env bash
# Starts the ARX SDK controller, which enables both arms' motors (physical hardware) and holds them at their live
# joints. It reads the CAN interfaces, SDK type and socket from station.yaml (robot.arms.*.can_port, robot.controller).
# Keep it running; the first Ctrl+C only warns, a second one within 10 s damps the arms (they sink: support them).
set -euo pipefail
: "${STATION_CONFIG:?path to station.yaml}"
: "${STATION_PYTHON:?Python 3.12 of the station environment, which imports the ARX SDK}"
exec "$STATION_PYTHON" -m pear.deploy.station.control.robots.arx_x5.sdk_controller --config "$STATION_CONFIG" "$@"
