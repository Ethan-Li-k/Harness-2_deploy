#!/usr/bin/env bash
# Software-only stack. Does not load the motor SDK, create CAN, or run real hardware.
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/runtime_env.sh"
umask 077
for port in 5555 5556 8765 8766 43876 8080; do
  if ss -H -ltn "sport = :$port" | read -r _; then
    echo "Port $port is occupied; no processes started." >&2
    exit 1
  fi
done
for name in arx-fake-20261103 arx-webxr-20261103 arx-eva-20261103; do
  if tmux has-session -t "$name" 2>/dev/null; then
    echo "Session $name already exists; inspect it before restart." >&2
    exit 1
  fi
done
start_service() {
  local session="$1" log="$2" command="$3" inner wrapped
  printf -v inner 'source %q; %s 2>&1 | tee -a %q' "$ARX_TASK_DIR/runtime_env.sh" "$command" "$ARX_TASK_DIR/logs/$log"
  printf -v wrapped 'bash -o pipefail -c %q' "$inner"
  tmux new-session -d -s "$session" "$wrapped"
}
mkdir -p "$ARX_TASK_DIR/logs"
start_service arx-fake-20261103 fake.log 'bash examples/hardware/arx_x5/run_fake.sh'
start_service arx-webxr-20261103 webxr.log 'python examples/input_sources/vr_webxr/node.py --host 127.0.0.1 --port 43876 --endpoint tcp://127.0.0.1:8765 --ack-endpoint tcp://127.0.0.1:8766'
printf -v EVA_COMMAND 'eva --config %q' "$ARX_TASK_DIR/fake_x5_vr.py"
start_service arx-eva-20261103 eva.log "$EVA_COMMAND"
printf 'Fake stack started. Logs: %s/logs. No real hardware started.\n' "$ARX_TASK_DIR"
