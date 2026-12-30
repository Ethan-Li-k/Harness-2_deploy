#!/bin/bash
# ARX USB2CAN 手动配置,替代本机(glibc 2.31)跑不起来的 ARX_CAN_doctor。
# 原理:udev 按适配器序列号建固定软链 /dev/arxcanN,避免 ttyACM 编号随插拔顺序变化导致臂和 CAN 口错位;
#       再用 slcand 把串口 CAN 适配器挂成 SocketCAN 网卡 canN。
#
#   sudo bash setup_arx_can.sh            装 can-utils + 写 udev 规则 + 拉起 CAN
#   sudo bash setup_arx_can.sh --up-only  只拉起 CAN(重启/重插后用)
set -euo pipefail

# 序列号 -> CAN 口(README 约定左臂 can1、右臂 can3)。
# 对应关系已于 2026-10-29 拔插确认(拔左臂时 001D... 消失)。换适配器后需重新确认。
declare -A MAP=(
  [001D00224C48570920373330]=can1   # 左臂, 配置时为 ttyACM0, USB 路径 0:11.2
  [002400354C48570E20353734]=can3   # 右臂, 配置时为 ttyACM1, USB 路径 0:11.1
)
SPEED=-s8   # slcan 速率档 8 = 1 Mbit/s
RULES=/etc/udev/rules.d/99-arxcan.rules

[ "$(id -u)" = 0 ] || { echo "需要 sudo 运行"; exit 1; }

if [ "${1:-}" != "--up-only" ]; then
  command -v slcand >/dev/null || apt-get install -y can-utils
  : > "$RULES"
  for sn in "${!MAP[@]}"; do
    echo "SUBSYSTEM==\"tty\", ATTRS{idVendor}==\"16d0\", ATTRS{idProduct}==\"117e\", ATTRS{serial}==\"$sn\", SYMLINK+=\"arx${MAP[$sn]}\"" >> "$RULES"
  done
  udevadm control --reload
  udevadm trigger --subsystem-match=tty
  udevadm settle
fi

modprobe slcan
for sn in "${!MAP[@]}"; do
  can=${MAP[$sn]}; dev=/dev/arx$can
  [ -e "$dev" ] || { echo "✗ $dev 不存在 (适配器 $sn 未插?)"; continue; }
  if ip link show "$can" >/dev/null 2>&1; then echo "· $can 已存在, 跳过"; continue; fi
  slcand -o -f $SPEED "$dev" "$can"
  sleep 0.5   # slcand 异步创建网卡, 等它出现再 up
  ip link set "$can" up
  echo "✓ $can <- $dev ($(readlink -f "$dev"))"
done
ip -br link | grep '^can' || echo "✗ 没有 can 接口"
