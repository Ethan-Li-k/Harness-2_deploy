#!/usr/bin/env bash
# Run on the robot computer. All inference HTTP/SSE traffic stays inside this tunnel.
set -euo pipefail
: "${CLOUD_SSH:?SSH destination or host alias, e.g. user@cloud-host}"
LOCAL_PORT=${LOCAL_PORT:-18000}
REMOTE_PORT=${REMOTE_PORT:-8000}
exec ssh -N -T \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
  -L "127.0.0.1:$LOCAL_PORT:127.0.0.1:$REMOTE_PORT" \
  "$@" "$CLOUD_SSH"
