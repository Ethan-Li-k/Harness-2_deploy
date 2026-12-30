#!/usr/bin/env bash
# T047 全程 pi05：一条命令跑一局（会动臂，只能由人在终端运行，人站在急停旁）。
#   bash robodojo/zs/pi05_full_run.sh <plug|insertkey|fillegg> [摆放说明] [exec_rows]
#   例：bash robodojo/zs/pi05_full_run.sh plug "插排 (0.33,0.29) 充电器右侧"
# 全程只有微调后的 pi05 在动臂（KPNet / Astra / 脚本阶段都不参与）；每条 30 Hz 指令过 zs 安全闸门。
# 开局按 r = 录三路相机并开始 / y = 不录像开始；运行中 空格 = 暂停，q = 结束（两臂保持）；结束时你判 g 成功 / f 失败，然后自动回 HOME。
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
T="${1:-}"; LAYOUT="${2:-}"; ROWS="${3:-}"
case "$T" in plug|insertkey|fillegg) ;; *) sed -n '2,6p' "$0"; exit 2 ;; esac
echo "== 模型服务"
bash "$HERE/pi05_full_up.sh" "$T" status || { echo "服务没就绪：先运行 bash robodojo/zs/pi05_full_up.sh $T"; exit 1; }
ID="pi05full_${T}_$(date +%m%d_%H%M%S)"
CARD="$HERE/queue/${ID}.yaml"
mkdir -p "$HERE/queue"
{
  echo "id: $ID"
  echo "kind: pi05_full"
  echo "task: $T"
  echo "tier: none"
  echo "layout: \"${LAYOUT}\""
  echo "purpose: \"T047 全程 pi05（真机遥操微调）上真机：$T，KPNet 和顶层 VLM 都不参与\""
  echo "watch: \"抓取位置、交接是否掉落、最后一步（插入 / 转钥匙 / 放蛋）是否完成；闸门是否拒绝\""
  echo "safety_notes: \"动作完全由 pi05 决定（每 120 ms 一个关节目标，每段指尖 ≤ 6 cm）；每条 30 Hz 指令过 zs 闸门\""
  echo "components: {model: \"5090-178 pi05 $T\"}"
  if [[ -n "$ROWS" ]]; then echo "params: {task: $T, set: {client.exec_rows: $ROWS}}"; else echo "params: {task: $T}"; fi
  echo "budget: {real_images: 0, teleop_episodes: 0, human_3d_points: 0}"
} > "$CARD"
echo "== 试验卡 $CARD"
exec bash "$HERE/go.sh" --card "$ID"
