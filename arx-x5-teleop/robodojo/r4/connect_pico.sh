#!/usr/bin/env bash
# Run on the eventual control PC with PICO attached. Token is from its current WebXR node.
set -euo pipefail
TASK_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PATH="$TASK_DIR/tools:$PATH"
cd "$TASK_DIR/EVA-CLIENT"
exec bash examples/input_sources/vr_webxr/open_pico.sh "$@"
