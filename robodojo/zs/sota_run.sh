#!/usr/bin/env bash
# T044 RoboDojo SOTA 零样本：一条命令跑一局（会动臂，只能由人在终端运行，人站在急停旁）。
#   bash robodojo/zs/sota_run.sh <method> [布局] [judge]
#     method：prsi_key（PhysicalRSI · 钥匙）/ go3_plug（GO-3 Nano · 插头）/ pyrua_egg（PyRUA-Lean · 蛋）
#     布局：按哪个官方布局摆的（只记录、并按 RoboDojo 的方式把布局号告诉策略；策略拿不到坐标）。不给 = 默认推荐布局：
#           prsi_key s2_L15（T1 推荐 test 第 1 个，摆放页 :8095/t1_insertkey/）、go3_plug seed1_L0（T039 卡 103）、
#           pyrua_egg real_1538（T042 真机基准，摆放页 :8095/placement/fillegg.html）
#     judge：astra（默认，检查点和最终判定交给 Astra）/ human
#   例：bash robodojo/zs/sota_run.sh go3_plug
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
M="${1:-}"; LAYOUT="${2:-}"; JUDGE="${3:-astra}"
declare -A DEF=([prsi_key]=s2_L15 [go3_plug]=seed1_L0 [pyrua_egg]=real_1538)
declare -A TASK=([prsi_key]=insertkey [go3_plug]=plug [pyrua_egg]=fillegg)
declare -A NAME=([prsi_key]="PhysicalRSI · insert_key" [go3_plug]="GO-3 Nano Preview · plug_in_charger" [pyrua_egg]="PyRUA-Lean · fill_egg_holder")
[[ -n "${TASK[$M]:-}" ]] || { sed -n '2,10p' "$0"; exit 2; }
[[ "$JUDGE" == astra || "$JUDGE" == human ]] || { echo "judge 只能是 astra / human"; exit 2; }
LAYOUT="${LAYOUT:-${DEF[$M]}}"
echo "== ${NAME[$M]}，布局 $LAYOUT（请按这个布局摆好；默认推荐 ${DEF[$M]}）"
echo "== 服务"
bash "$HERE/sota_up.sh" "$M" status || { echo "服务没就绪：先运行 bash robodojo/zs/sota_up.sh $M"; exit 1; }
ID="sota_${M}_$(date +%m%d_%H%M%S)"
CARD="$HERE/queue/${ID}.yaml"
mkdir -p "$HERE/queue"
{
  echo "id: $ID"
  echo "kind: sota_episode"
  echo "task: ${TASK[$M]}"
  echo "tier: T1"
  echo "layout: $LAYOUT"
  echo "purpose: \"T044 RoboDojo 仿真榜 SOTA 零样本：${NAME[$M]}（只改桌面 −10 mm），布局 $LAYOUT\""
  echo "watch: \"它选哪只手、第一次接近物体时的高度和水平偏差（相机位置差 3–5 cm、视场裁切都没补偿）、是否被闸门拒绝\""
  echo "safety_notes: \"动作完全由外部方法决定（关节目标，每 1/25 s 一个）；每条 30 Hz 指令过 zs 闸门；到仿真步数上限 / 长时间不动时由 Astra 决定继续还是结束\""
  echo "components: {method: $M, server: \"lzk5090 zs-sota-20261116\"}"
  echo "params: {method: $M, judge: $JUDGE}          # 录不录像：开始时按 r / y"
  echo "budget: {real_images: 0, teleop_episodes: 0, human_3d_points: 0}"
} > "$CARD"
echo "== 试验卡 $CARD"
exec bash "$HERE/go.sh" --card "$ID"
