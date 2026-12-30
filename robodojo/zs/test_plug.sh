#!/usr/bin/env bash
# T050 PlugCharger 真机测试脚本（会动臂：只能由人在终端运行，人站在急停旁）。
#   默认 T1 = 仿真 pi05 学生 s13s-1600 + 纯仿真 KPNet（26560 kp_zs_t1.pt）；--t3 = 同一套执行层换 T3 后训练 KPNet（26567）做对照。
#   bash robodojo/zs/test_plug.sh            自动选下一张卡：按推荐顺序（摆放页 layouts3/#plug），本档跑过次数最少的优先
#   bash robodojo/zs/test_plug.sh 145        指定卡（T1 卡号 110–156；--t3 时也写 T1 卡号，脚本自动换成 +200 的 T3 卡）
#   bash robodojo/zs/test_plug.sh --list     只看推荐顺序和 11-21 起每张卡的已跑 / 成功次数（不动臂）
#   bash robodojo/zs/test_plug.sh --t3 [卡]  T3 对照
# 流程：查有没有别的局在跑 → 服务没就绪就拉起（plug_up.sh / plug_t3_up.sh，不动臂；硬件节点没起会问你）→ 打印布局和摆放页
#       → 交给 plug_t1_run.sh / plug_t1.sh / plug_t3.sh（卡片内容显示后，按 r 录像开始 / y 不录像开始 / n 取消）。
# 运行中：空格 = 暂停，q = 结束（两臂保持），停下会问 h 归零 / o 张爪归零 / s 保持；物理急停随时可用。
set -uo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SINCE=20261121   # 只统计 T048 开始之后的局
# 推荐顺序 = 摆放页 layouts3/#plug "只看推荐"：真机成功过的 9 个 → 仿真 A 档没试过的 7 个（卡号:布局）
ORDER=(145:off18_L13 125:s1_L17 129:s1_L19 127:s1_L2 144:off18_L8 141:off18_L2 111:s1_L18 112:s1_L4 114:s1_L27
       150:s0_L16 151:s0_L49 152:s0_L30 153:s0_L20 154:s0_L35 155:s0_L28 156:s0_L52)
TIER=t1; CARD=""; LIST=0
for a in "$@"; do
  case "$a" in
    --t3) TIER=t3 ;; --t1) TIER=t1 ;; --list) LIST=1 ;;
    -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
    *) CARD="$a" ;;
  esac
done
IP=$(hostname -I | awk '{print $1}')
ready() { curl -s -m 4 "http://127.0.0.1:$1/" 2>/dev/null | grep -q '"ready": *true'; }
t3card() { local c=$1; if (( c >= 110 && c <= 146 )); then echo $((c + 200)); fi; }

# 已跑 / 成功次数：trials/<日期>_<时间>_plug_<卡>，日期 >= SINCE；成功 = summary.json outcome ok
count() {   # card -> "n ok"
  local c=$1 n=0 ok=0 d
  for d in "$HERE"/trials/*_plug_"$c"; do
    [[ -d "$d" ]] || continue
    [[ "$(basename "$d" | cut -c1-8)" < "$SINCE" ]] && continue
    n=$((n + 1)); grep -q '"outcome": *"ok"' "$d/summary.json" 2>/dev/null && ok=$((ok + 1))
  done
  echo "$n $ok"
}
list() {
  printf "%-4s %-10s %-6s %s\n" "#" "布局" "卡" "$TIER 已跑/成功（$SINCE 起）"
  local i=0 e c L rc
  for e in "${ORDER[@]}"; do
    i=$((i + 1)); c=${e%%:*}; L=${e#*:}
    if [[ $TIER == t3 ]]; then rc=$(t3card "$c"); [[ -z "$rc" ]] && { printf "%-4s %-10s %-6s %s\n" $i "$L" "-" "（没有 T3 卡）"; continue; }; else rc=$c; fi
    read -r n ok <<<"$(count "$rc")"; printf "%-4s %-10s %-6s %s/%s\n" $i "$L" "$rc" "$ok" "$n"
  done
}
if (( LIST )); then list; exit 0; fi

# 1) 别的局在跑就停
if pgrep -af "[z]s/go.py|[r]eal_run|[s]tudent_rollout" >/dev/null; then
  echo "✗ 已有真机任务在跑：$(pgrep -af '[z]s/go.py|[r]eal_run|[s]tudent_rollout' | head -1)"; exit 3
fi

# 2) 选卡
if [[ -z "$CARD" ]]; then
  best=""; bestn=999999
  for e in "${ORDER[@]}"; do
    c=${e%%:*}; rc=$c
    if [[ $TIER == t3 ]]; then rc=$(t3card "$c"); [[ -z "$rc" ]] && continue; fi
    read -r n ok <<<"$(count "$rc")"
    if (( n < bestn )); then best=$c; bestn=$n; fi
  done
  CARD=$best
  echo "自动选卡：T1 卡 $CARD（本档已跑 $bestn 次，推荐顺序里跑得最少的第一张）"
fi
[[ "$CARD" =~ ^[0-9]+$ ]] || { echo "卡号要写数字（T1 卡号 110–156），例：bash robodojo/zs/test_plug.sh 145"; exit 2; }
(( CARD >= 300 )) && CARD=$((CARD - 200))   # 写了 T3 卡号也接受
LAYOUT=""; for e in "${ORDER[@]}"; do [[ ${e%%:*} == "$CARD" ]] && LAYOUT=${e#*:}; done
[[ -n "$LAYOUT" ]] || echo "注意：卡 $CARD 不在推荐顺序里（照样运行）"

# 3) 服务
if [[ $TIER == t1 ]]; then
  if ! ready 26520 || ! curl -s -m 4 http://127.0.0.1:26560/ | grep -q d2f093eddf3fdc96fa609f8e00a2eee0; then
    echo "== 拉起 T1 服务（不动臂）"; bash "$HERE/plug_up.sh" || { echo "✗ plug_up.sh 没就绪（见上）"; exit 1; }
  fi
  curl -s -m 4 http://127.0.0.1:26560/ | grep -q d2f093eddf3fdc96fa609f8e00a2eee0 || { echo "✗ 26560 上不是 T1 仿真 KPNet（md5 应为 d2f093ed…；EXACT 项目的隧道也会占本地 26560）"; exit 1; }
else
  [[ -n "$(t3card "$CARD")" ]] || { echo "✗ 卡 $CARD 没有对应的 T3 卡（只有 110–146 有）"; exit 2; }
  if ! ready 26520 || ! ready 26567; then echo "== 拉起 T3 服务（不动臂）"; bash "$HERE/plug_t3_up.sh" || { echo "✗ plug_t3_up.sh 没就绪"; exit 1; }; fi
fi

# 4) 运行
RUNCARD=$CARD; [[ $TIER == t3 ]] && RUNCARD=$(t3card "$CARD")
read -r n ok <<<"$(count "$RUNCARD")"
echo "================================================================"
echo " PlugCharger $(echo $TIER | tr a-z A-Z)  布局 ${LAYOUT:-?}  卡 $RUNCARD   （本档 $SINCE 起已跑 $n 次、成功 $ok 次）"
echo " KPNet：$([[ $TIER == t1 ]] && echo '26560 纯仿真 kp_zs_t1' || echo '26567 T3 后训练 kp_t3_plug')；学生：仿真 s13s-1600（26520）"
echo " 摆放页：http://$IP:8095/layouts3/#plug （表格里点 ${LAYOUT:-该布局}，按头部画面线框摆好充电器和插排）"
echo "================================================================"
if [[ $TIER == t3 ]]; then exec bash "$HERE/plug_t3.sh" "$RUNCARD"; fi
if (( CARD >= 110 && CARD <= 146 )); then exec bash "$HERE/plug_t1_run.sh" "$CARD"; fi
exec bash "$HERE/plug_t1.sh" "$CARD"
