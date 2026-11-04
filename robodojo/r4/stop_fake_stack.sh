#!/usr/bin/env bash
# Stops only the three named test sessions created by start_fake_stack.sh.
set -euo pipefail
for name in arx-eva-20261103 arx-webxr-20261103 arx-fake-20261103; do
  if tmux has-session -t "$name" 2>/dev/null; then tmux send-keys -t "$name" C-c; fi
done
