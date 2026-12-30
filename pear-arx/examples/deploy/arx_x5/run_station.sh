#!/usr/bin/env bash
set -euo pipefail
: "${STATION_CONFIG:?path to calibrated station.yaml}"
: "${STATION_PYTHON:?Python 3.12 of the station environment}"
exec "$STATION_PYTHON" -m pear.deploy.station.cli gui --config "$STATION_CONFIG" "$@"
