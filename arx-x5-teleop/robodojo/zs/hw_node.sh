#!/usr/bin/env bash
# 硬件节点（examples/hardware/arx_x5/node.py）检查 / 启动。go.sh 每次运行卡或预检前自动调用。
#   bash robodojo/zs/hw_node.sh          在跑 → ✓；没在跑 → 终端里问人要不要启动（没有终端就直接失败，Agent 不能启动它）
#   bash robodojo/zs/hw_node.sh check    只读：在跑返回 0，否则 1
# 为什么需要：停 EVA / stop_real.sh 会把节点一起停掉；只拉起 CAN（setup_arx_can.sh）也不会启动它。
# 节点没在跑时 zs 只会报“硬件节点没有观测（关节 False，相机 []）”。
# 启动方式同 insertkey_prep.sh 第 2 步。会动臂的只有：节点启动时不在零位的臂会自动慢速回零。
set -eo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RD="$HERE/.."
source "$RD/env.sh"; cd "$ARX_REPO_DIR"
mkdir -p "$ROBODOJO_RUN_DIR" "$ROBODOJO_LOG_DIR"

node_up() { pgrep -f 'examples/hardware/arx_x5/node.py' >/dev/null 2>&1; }

if node_up; then echo "✓ 硬件节点在运行"; exit 0; fi
[[ "${1:-}" == "check" ]] && { echo "✗ 硬件节点没在运行"; exit 1; }

echo "✗ 硬件节点没在运行（停 EVA / stop_real.sh 会把它一起停掉；只拉起 CAN 不会启动它）。"
if [[ ! -t 0 ]]; then
  echo "  标准输入不是终端：不自动启动。请人在终端里运行 bash robodojo/zs/hw_node.sh"
  exit 1
fi
echo "  启动时会自检、连接两臂；不在零位的臂会自动慢速回零。"
read -r -p "  人在急停旁、两臂周围无人无障碍物？启动 [y/N] " a || a=n
[[ "$a" =~ ^[Yy]$ ]] || { echo "✗ 没有启动硬件节点"; exit 1; }

pidf="$ROBODOJO_RUN_DIR/hardware.pid"; console="$ROBODOJO_RUN_DIR/hardware.console"
rm -f "$pidf"; : >"$console"
# 独立会话、默认 SIGINT（stop_real.sh 能正常关）
setsid python -c 'import os, signal, sys
for s in (signal.SIGINT, signal.SIGQUIT):
    signal.signal(s, signal.SIG_DFL)
os.execvp(sys.argv[1], sys.argv[1:])' bash "$RD/run_hardware.sh" >>"$console" 2>&1 </dev/null &
pid=$!; echo "$pid" >"$pidf"
tail -n +1 -F "$console" 2>/dev/null & tail_pid=$!
if ! python "$RD/preflight.py" wait-node "$pid"; then
  kill "$tail_pid" 2>/dev/null || true
  if kill -0 "$pid" 2>/dev/null; then
    echo "✗ 硬件节点仍在运行并保持两臂。先托住两臂再: bash robodojo/stop_real.sh --force"
  else
    rm -f "$pidf"
    echo "✗ 硬件节点没有启动成功（见上方输出、robodojo/logs/hardware.log；只读诊断 bash robodojo/check_hw.sh）"
  fi
  exit 1
fi
kill "$tail_pid" 2>/dev/null || true; wait "$tail_pid" 2>/dev/null || true
echo "✓ 硬件节点就绪：两臂在零位保持（pid $pid）"
