#!/bin/bash
# 开机自检: 拉起 CAN (缺才拉) + SDK / 相机 / 点动离线测试。对应 README 的第 2、3 步。
# 只做不会让机械臂动的事; 上机 (只读检查 / 点动 / PhysRSI) 仍须人在现场手动执行。
#
#   bash scripts/boot.sh            全部
#   bash scripts/boot.sh --no-cam   跳过相机 (相机被别的进程占用时)
#
# 拉起 CAN 需要 sudo, 脚本只在 can1/can3 缺失时才调用, 会提示输入密码。
# 不用 set -e: 某一项失败时其余项仍要跑完, 最后统一汇总。
cd "$(dirname "$0")/.." || exit 1
ROOT=$PWD
CONDA=$(command -v conda || echo "$HOME/anaconda3/bin/conda")
[ -x "$CONDA" ] || { echo "找不到 conda"; exit 1; }
# PYTHONNOUSERSITE: 避免 ~/.local 里的 numpy<2 等用户包污染 arx5 环境
RUN() { PYTHONNOUSERSITE=1 "$CONDA" run --no-capture-output -n arx5 "$@"; }

declare -a RESULT
check() {  # check <名称> <命令...>
  local name=$1; shift
  echo; echo "=== $name ==="
  if "$@"; then RESULT+=("✓ $name"); else RESULT+=("✗ $name"); fi
}

echo "提醒: 两台臂应在折叠零位, J1 左臂(can1)≈+90°、右臂(can3)≈-90° (见 physrsi_real/config.json home_q_deg; 折叠时 J1 可自由转动); 本脚本不会让臂动。"

# --- 1. USB2CAN 软链 + CAN 网卡 ---
can_ready() { ip -br link 2>/dev/null | grep -q '^can1 ' && ip -br link 2>/dev/null | grep -q '^can3 '; }
setup_can() {
  ls -l /dev/arxcan1 /dev/arxcan3 || { echo "/dev/arxcan* 缺失: 检查 USB 线; 仍不行则 sudo bash scripts/setup_arx_can.sh (不带 --up-only) 重写 udev 规则"; return 1; }
  if can_ready; then echo "can1 / can3 已存在, 跳过拉起"; else sudo bash scripts/setup_arx_can.sh --up-only; fi
  can_ready && ip -br link | grep '^can'
}
check "CAN 拉起 (can1 左臂 / can3 右臂)" setup_can

# --- 2. SDK 自检 ---
check "SDK 自检 (setup.sh --check)" bash -c "cd '$ROOT/ref/repo/ARX5_beta' && PYTHONNOUSERSITE=1 '$CONDA' run --no-capture-output -n arx5 bash setup.sh --check"

# --- 3. 相机 ---
if [ "${1:-}" != "--no-cam" ]; then
  check "相机连接 + 取图" RUN python scripts/capture_cameras.py
fi

# --- 4. 点动安全逻辑离线测试 ---
check "点动离线测试" bash -c "PYTHONNOUSERSITE=1 '$CONDA' run --no-capture-output -n arx5 python scripts/test_arx_teleop_offline.py >/dev/null"

echo; echo "=============== 汇总 ==============="
printf '%s\n' "${RESULT[@]}"
if printf '%s\n' "${RESULT[@]}" | grep -q '^✗'; then echo "有失败项, 先排查再上机 (见 README 常见问题)"; exit 1; fi
echo "全部通过。上机命令见 README 第 4 步。"
