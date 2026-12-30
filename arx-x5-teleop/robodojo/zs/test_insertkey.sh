#!/usr/bin/env bash
# T050 InsertKey 真机测试脚本（会动臂：只能由人在终端运行，人站在急停旁）。
#   默认 T1 = 仿真 pi05 学生（26540：A2 dagr1 + A3 edge0）+ 纯仿真 KPNet（26565 kp_t1.pt）；--t3 = 同一配置换 T3 后训练 KPNet（26566）做对照。
#   bash robodojo/zs/test_insertkey.sh                 自动选下一个布局：按推荐顺序（摆放页 layouts3/#ik），本档跑过次数最少的优先
#   bash robodojo/zs/test_insertkey.sh s1_L28          指定布局（全流程）
#   bash robodojo/zs/test_insertkey.sh s1_L28 a2       只到 A2（抓起）；a3 = 交接，carry = 搬运
#   bash robodojo/zs/test_insertkey.sh --list          只看推荐顺序和 11-21 起每个布局的已跑 / 成功次数（不动臂）
#   bash robodojo/zs/test_insertkey.sh --t3 [布局]     T3 对照
# 流程：查有没有别的局在跑 → 服务没就绪就拉起（t1_up.sh / t3_up.sh，不动臂）→ 打印布局和摆放页
#       → 交给 t1_run.sh / t3_run.sh（Astra 先看头部画面核对摆放；开局按 r 录像 / y 不录像；各阶段由 Astra 判定，结束自动张爪回 HOME）。
# 运行中：空格 = 暂停，q = 结束（两臂保持）；物理急停随时可用。全部右手递出：钥匙在右、锁在左。
set -uo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SINCE=20261121
# 推荐顺序 = 摆放页 layouts3/#ik "只看推荐"：s1_L28（真机 6/27）→ A 档按离 s1_L28 的距离由近到远（都在 t1_recommended.yaml 里）
ORDER=(s1_L28 s1_L10 s0_L53 s2_L51 s0_L6 s2_L17 s1_L17 s1_L3 s2_L19 s2_L16 s0_L41 s2_L54 s1_L35 s1_L18 s2_L36 s0_L5 s2_L47 s2_L0 s0_L40)
TIER=t1; LIST=0; ARGS=()
for a in "$@"; do
  case "$a" in
    --t3) TIER=t3 ;; --t1) TIER=t1 ;; --list) LIST=1 ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) ARGS+=("$a") ;;
  esac
done
LAYOUT="${ARGS[0]:-}"; STOP="${ARGS[1]:-}"; EXTRA=("${ARGS[@]:2}")
IP=$(hostname -I | awk '{print $1}')
ready() { curl -s -m 4 "http://127.0.0.1:$1/" 2>/dev/null | grep -q '"ready": *true'; }

# 已跑 / 成功次数：trials/<日期>_<时间>_insertkey_<t1ik|t3ik>_*，日期 >= SINCE，全流程卡（没有 stop_after）；成功 = human.json verdict true
count() {   # layout -> "n ok"
  local L=$1 n=0 ok=0 d
  for d in "$HERE"/trials/*_insertkey_"$TIER"ik_*; do
    [[ -d "$d" ]] || continue
    [[ "$(basename "$d" | cut -c1-8)" < "$SINCE" ]] && continue
    grep -q "^layout: *$L *$" "$d/card.yaml" 2>/dev/null || continue
    grep -q "^stop_after:" "$d/card.yaml" 2>/dev/null && continue
    n=$((n + 1)); grep -q '"verdict": *true' "$d/human.json" 2>/dev/null && ok=$((ok + 1))
  done
  echo "$n $ok"
}
if (( LIST )); then
  printf "%-4s %-8s %s\n" "#" "布局" "$TIER 全流程 已跑/成功（$SINCE 起）"
  i=0; for L in "${ORDER[@]}"; do i=$((i + 1)); read -r n ok <<<"$(count "$L")"; printf "%-4s %-8s %s/%s\n" $i "$L" "$ok" "$n"; done
  exit 0
fi

if pgrep -af "[z]s/go.py|[i]nsertkey_run|[r]eal_run" >/dev/null; then
  echo "✗ 已有真机任务在跑：$(pgrep -af '[z]s/go.py|[i]nsertkey_run|[r]eal_run' | head -1)"; exit 3
fi

if [[ -z "$LAYOUT" ]]; then
  bestn=999999
  for L in "${ORDER[@]}"; do read -r n ok <<<"$(count "$L")"; if (( n < bestn )); then LAYOUT=$L; bestn=$n; fi; done
  echo "自动选布局：$LAYOUT（本档全流程已跑 $bestn 次，推荐顺序里跑得最少的第一个）"
fi
case "$STOP" in ""|perceive|plan|settle|a2|a3|carry|a4|--force) ;; *) echo "停在哪个阶段只能写 perceive / plan / settle / a2 / a3 / carry / a4（或不写 = 全流程）"; exit 2 ;; esac

if [[ $TIER == t1 ]]; then P=26565; UP=t1_up.sh; RUN=t1_run.sh; else P=26566; UP=t3_up.sh; RUN=t3_run.sh; fi
if ! ready 26540 || ! ready $P; then echo "== 拉起 $(echo $TIER | tr a-z A-Z) 服务（不动臂）"; bash "$HERE/$UP" || { echo "✗ $UP 没就绪（见上）"; exit 1; }; fi

read -r n ok <<<"$(count "$LAYOUT")"
echo "================================================================"
echo " InsertKey $(echo $TIER | tr a-z A-Z)  布局 $LAYOUT${STOP:+（只到 $STOP）}   （本档 $SINCE 起全流程已跑 $n 次、成功 $ok 次）"
echo " KPNet：$([[ $TIER == t1 ]] && echo '26565 纯仿真 kp_t1' || echo '26566 T3 后训练 kp_t3_ik')；学生：仿真 26540"
echo " 摆放页：http://$IP:8095/layouts3/#ik （表格里点 $LAYOUT；钥匙在右、锁在左，按头部画面线框摆）"
echo "================================================================"
exec bash "$HERE/$RUN" "$LAYOUT" ${STOP:+"$STOP"} "${EXTRA[@]}"
