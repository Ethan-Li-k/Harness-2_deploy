#!/usr/bin/env bash
# Read-only connection diagnosis for the Robodojo dual ARX X5 station. Never loads the
# ARX SDK, never sends on CAN, never enables an arm; safe to run at any time, also while
# the arms are on and the stack runs.
#
#   cd ~/arx-x5-teleop && bash robodojo/check_hw.sh
#
# Checks, each with what to do when it fails:
#   - other arm controllers (physrsi_real, jog, read-only check, a second node)
#   - can1 / can3: the USB-CAN adapter present and the right one, slcand alive and
#     attached to the CURRENT device (a power cut or unplug re-enumerates the adapter and
#     leaves slcand on a dead device), the interface UP, the bus idle when no node runs
#   - the three cameras on USB 3
#   - the hardware node: running and healthy, or how the last run ended (a power loss
#     shows up as motor fault 0x4 "电压过低"; lost cameras)
#   - WebXR / EVA running, the PICO headset over adb
# (2026-11-06: after a power cut the start failed on a stale slcand and the earlier run
#  sat in damping with 0x4 faults; this puts all of it in one place.)
set -uo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/env.sh"
cd "$ARX_REPO_DIR"
"$EVA_ENV_PREFIX/bin/python" "$ROBODOJO_DIR/preflight.py" diagnose
code=$?
echo
if (( code == 0 )); then
  # A python process running the node (not a shell whose command line mentions it).
  if ps -eo args= | grep -qE '^[^ ]*python[^ ]* (-X [^ ]+ )?examples/hardware/arx_x5/node\.py'; then
    echo "连接正常,硬件节点在运行。服务没起来就运行: cd ~/arx-x5-teleop && bash robodojo/start_real.sh(会复用节点)"
  else
    echo "连接正常。启动: cd ~/arx-x5-teleop && bash robodojo/start_real.sh"
  fi
else
  echo "按上面 [失败] 项的处理办法逐条处理(sudo 命令要你自己输入密码),处理完再运行一次:"
  echo "  cd ~/arx-x5-teleop && bash robodojo/check_hw.sh"
  echo "机械臂掉电后的完整恢复顺序:"
  echo "  1. 托住两臂;如果硬件节点还在跑: cd ~/arx-x5-teleop && bash robodojo/stop_real.sh --force"
  echo "  2. 检查电源适配器、电源线、急停,恢复供电"
  echo "  3. sudo bash ~/Robodojo/scripts/setup_arx_can.sh --up-only   (自检提示 slcand 失效 / 没有 slcand 时;先按提示 sudo kill 旧的)"
  echo "  4. cd ~/arx-x5-teleop && bash robodojo/check_hw.sh   (全部通过)"
  echo "  5. cd ~/arx-x5-teleop && bash robodojo/start_real.sh"
fi
exit "$code"
