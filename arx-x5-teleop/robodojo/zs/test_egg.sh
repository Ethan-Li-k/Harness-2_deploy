#!/usr/bin/env bash
# T050 FillEggHolder 真机测试脚本（会动臂：只能由人在终端运行，人站在急停旁）。
#   默认 T1 = 头部 kp-hb-v0 + 腕部纯仿真 kp-egg-wrist-v1（感知服务 26571）；--t3 = 腕部换后训练 kp-egg-wrist-real-v1（26570）做对照。
#   执行层两档完全相同（EggFlow + fillegg.yaml：右手全程、抓取 / 放蛋配方、桌面补偿、瞄准悬停）。
#   bash robodojo/zs/test_egg.sh                    自动选下一个布局：按推荐顺序（摆放页 layouts3/#egg），本档跑过次数最少的优先
#   bash robodojo/zs/test_egg.sh real_1538          指定布局（全流程 4 个蛋）
#   bash robodojo/zs/test_egg.sh real_1538 scene    只做头部感知 + Astra 核对摆放（不动臂）；grasp = 抓起第 1 个；place = 放好第 1 个
#   bash robodojo/zs/test_egg.sh real_1538 "" 2     只做 2 个蛋
#   bash robodojo/zs/test_egg.sh --list             只看推荐顺序和 11-21 起每个布局的已跑 / 成功次数（不动臂）
#   bash robodojo/zs/test_egg.sh --t3 [布局]        T3 对照
# 流程：查有没有别的局在跑 → 感知服务没就绪就拉起（egg_t1_up.sh / egg_up.sh，不动臂）→ 打印布局和摆放页 → 交给 egg_t1_run.sh / egg_run.sh。
# 运行中：空格 = 暂停，q = 结束（两臂保持）；物理急停随时可用。篮子在右、蛋托在中线附近，蛋按摆放页的 4 个框摆（±1.5 cm，横躺）。
set -uo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SINCE=20261121
# 推荐顺序 = 摆放页 layouts3/#egg：real_1538（真机跑过的摆放）→ 仿真推荐（都在 egg_placements.yaml 里 rec: true）
ORDER=(real_1538 s1_L21 s0_L59 s1_L7 s2_L30 s1_L19)
TIER=t1; LIST=0; ARGS=()
for a in "$@"; do
  case "$a" in
    --t3) TIER=t3 ;; --t1) TIER=t1 ;; --list) LIST=1 ;;
    -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
    *) ARGS+=("$a") ;;
  esac
done
LAYOUT="${ARGS[0]:-}"; STOP="${ARGS[1]:-}"; NEGG="${ARGS[2]:-}"
IP=$(hostname -I | awk '{print $1}')
if [[ $TIER == t1 ]]; then PFX=egg1_; P=26571; UP=egg_t1_up.sh; RUN=egg_t1_run.sh; else PFX=egg_; P=26570; UP=egg_up.sh; RUN=egg_run.sh; fi

# 已跑 / 成功次数：trials/<日期>_<时间>_fillegg_<egg1_|egg_>*，日期 >= SINCE，全流程（没有 stop_after）；
# 成功 = human.json verdict success（4 个都放进），部分 = partial
count() {   # layout -> "n ok part"
  local L=$1 n=0 ok=0 pt=0 d
  for d in "$HERE"/trials/*_fillegg_"$PFX"[0-9]*; do
    [[ -d "$d" ]] || continue
    [[ "$(basename "$d" | cut -c1-8)" < "$SINCE" ]] && continue
    grep -q "^layout: *$L *$" "$d/card.yaml" 2>/dev/null || continue
    grep -q "^stop_after:" "$d/card.yaml" 2>/dev/null && continue
    n=$((n + 1))
    grep -q '"verdict": *"success"' "$d/human.json" 2>/dev/null && ok=$((ok + 1))
    grep -q '"verdict": *"partial"' "$d/human.json" 2>/dev/null && pt=$((pt + 1))
  done
  echo "$n $ok $pt"
}
if (( LIST )); then
  printf "%-4s %-10s %s\n" "#" "布局" "$TIER 全流程 已跑 / 4 个全进 / 部分（$SINCE 起）"
  i=0; for L in "${ORDER[@]}"; do i=$((i + 1)); read -r n ok pt <<<"$(count "$L")"; printf "%-4s %-10s %s / %s / %s\n" $i "$L" "$n" "$ok" "$pt"; done
  exit 0
fi

if pgrep -af "[z]s/go.py|[r]eal_run" >/dev/null; then
  echo "✗ 已有真机任务在跑：$(pgrep -af '[z]s/go.py|[r]eal_run' | head -1)"; exit 3
fi

if [[ -z "$LAYOUT" ]]; then
  bestn=999999
  for L in "${ORDER[@]}"; do read -r n ok pt <<<"$(count "$L")"; if (( n < bestn )); then LAYOUT=$L; bestn=$n; fi; done
  echo "自动选布局：$LAYOUT（本档全流程已跑 $bestn 次，推荐顺序里跑得最少的第一个）"
fi

if ! bash "$HERE/$UP" status >/dev/null 2>&1; then echo "== 拉起 $(echo $TIER | tr a-z A-Z) 感知服务 $P（不动臂）"; bash "$HERE/$UP" || { echo "✗ $UP 没就绪（见上）"; exit 1; }; fi

read -r n ok pt <<<"$(count "$LAYOUT")"
echo "================================================================"
echo " FillEggHolder $(echo $TIER | tr a-z A-Z)  布局 $LAYOUT${STOP:+（停在 $STOP）}${NEGG:+，$NEGG 个蛋}   （本档 $SINCE 起全流程 $n 局：4 个全进 $ok、部分 $pt）"
echo " 感知 $P：头部 kp-hb-v0 + 腕部 $([[ $TIER == t1 ]] && echo 'kp-egg-wrist-v1（纯仿真）' || echo 'kp-egg-wrist-real-v1（后训练）')"
echo " 摆放页：http://$IP:8095/layouts3/#egg （表格里点 $LAYOUT；篮子 ±2 cm、蛋托 ±1.5 cm、每个蛋 ±1.5 cm 按框摆）"
echo "================================================================"
if [[ -n "$NEGG" ]]; then exec bash "$HERE/$RUN" "$LAYOUT" "$STOP" "$NEGG"; fi
exec bash "$HERE/$RUN" "$LAYOUT" ${STOP:+"$STOP"}
