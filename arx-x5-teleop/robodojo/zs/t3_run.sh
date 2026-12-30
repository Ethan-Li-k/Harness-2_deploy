#!/usr/bin/env bash
# T041 / T043 T3 InsertKey：一条命令启动一局（会动臂，只能由人在终端运行，人站在急停旁）。
#   bash robodojo/zs/t3_run.sh <布局编号> [stop_after]       例：bash robodojo/zs/t3_run.sh s2_L15 a2   只到 A2（抓起）
#                                                                 bash robodojo/zs/t3_run.sh s2_L15      全流程
#   T3 = 仿真 pi05 学生（同 T1）+ T3 KPNet（kp_t3_ik：T1 仿真帧 + 51 局真机遥操帧，CAD 刚体自动标签）；执行层、闸门、配置和 T1 完全相同，
#   只差 KPNet（configs/t3_insertkey.yaml = 当前 t1_insertkey.yaml + KPNet 26566）。
#   布局必须在推荐清单里（和 T1 同一批：configs/t1_recommended.yaml，全部右手递出：钥匙在右侧、锁在左侧，右手抓、左手插），否则拒绝；
#   T3 摆放页 http://<franka>:8095/t3_insertkey/ 。确实要跑清单外的布局：第 3 个参数写 --force。
#   stop_after：perceive / plan / settle / a2 / a3 / carry / a4
# 开跑前 Astra 先看头部相机，核对桌上钥匙 / 锁和这个布局一致（不动臂）；不一致就不开始。开局按一次 r / y 同意全部流程，
# 每个阶段的结果由 Astra 判定；结束自动张爪、回 HOME。运行中：空格 = 暂停，q = 结束（两臂保持），物理急停随时可用。
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
LAYOUT="${1:-}"; STOP="${2:-}"; FORCE="${3:-}"
[[ "$STOP" == "--force" ]] && { FORCE="--force"; STOP=""; }
REC="$HERE/configs/t1_recommended.yaml"
CFG="$HERE/configs/t3_insertkey.yaml"
if [[ -z "$LAYOUT" ]]; then
  sed -n '2,11p' "$0"; echo; echo "推荐布局（T3 摆放页里按离真机遥操锁位的远近排了序；这里是 T1 顺序前 10 个，测试集标 test）："
  grep -o "id: [^,]*, giver: [^,]*, split: [^,]*, turn_deg: [0-9]*" "$REC" | head -10 | sed 's/^/  /'
  exit 2
fi
[[ -f "$CFG" ]] || { echo "缺 configs/t3_insertkey.yaml"; exit 1; }
grep -q "url_right: http://127.0.0.1:26566/r/" "$CFG" && grep -q "expect: kp_t3_ik.pt" "$CFG" \
  || { echo "✗ configs/t3_insertkey.yaml 里的 KPNet 不是 T3（26566 / kp_t3_ik.pt）"; exit 1; }
LINE=$(grep -E "^  $LAYOUT: " "$HERE/configs/insertkey_placements.yaml" || true)
[[ -n "$LINE" ]] || { echo "摆放表里没有 $LAYOUT"; exit 2; }
GIVER=$(echo "$LINE" | grep -o "giver: [a-z]*" | cut -d' ' -f2)
if ! grep -q "id: $LAYOUT," "$REC"; then
  echo "✗ $LAYOUT 不在推荐清单里（$( [[ $GIVER == left ]] && echo '左手递出：钥匙在左侧、右手插锁，真机右腕 j4 限位下插不了 / 转不了' || echo '右手递出但不是 A 档')）。"
  echo "  推荐布局见 http://<franka>:8095/t3_insertkey/ ，例如："
  grep -o "id: [^,]*, giver: [^,]*, split: test" "$REC" | head -5 | sed 's/^/    /'
  [[ "$FORCE" == "--force" ]] || { echo "  确实要跑这个布局：bash robodojo/zs/t3_run.sh $LAYOUT ${STOP:-''} --force"; exit 2; }
  echo "  --force：照样运行"
fi
case "$STOP" in ""|perceive|plan|settle|a2|a3|carry|a4) ;; *) echo "stop_after 只能是 perceive/plan/settle/a2/a3/carry/a4"; exit 2 ;; esac
if [[ "$GIVER" == right ]]; then HANDS="右手抓钥匙（钥匙在桌子右侧）→ 交给左手 → 左手插锁（锁在左侧）"
else HANDS="左手抓钥匙（钥匙在桌子左侧）→ 交给右手 → 右手插锁（锁在右侧）"; fi
echo "== 布局 $LAYOUT：$HANDS"
echo "   $LINE"
echo "== 服务（仿真学生 26540 + T3 KPNet 26566）"
bash "$HERE/t3_up.sh" status || { echo "服务没就绪：先运行 bash robodojo/zs/t3_up.sh"; exit 1; }
# 信息预算（训练 T3 KPNet 用了多少真机数据），由训练侧写进 t3/BUDGET_insertkey.txt：一行 "real_images=N teleop_episodes=M"
RI=0; TE=0
if [[ -f "$HERE/t3/BUDGET_insertkey.txt" ]]; then
  RI=$(grep -o 'real_images=[0-9]*' "$HERE/t3/BUDGET_insertkey.txt" | cut -d= -f2); TE=$(grep -o 'teleop_episodes=[0-9]*' "$HERE/t3/BUDGET_insertkey.txt" | cut -d= -f2)
fi
ID="t3ik_$(date +%m%d_%H%M%S)"
CARD="$HERE/queue/${ID}.yaml"
mkdir -p "$HERE/queue"
{
  echo "id: $ID"
  echo "kind: insertkey_stages"
  echo "task: insertkey"
  echo "tier: T3"
  echo "layout: $LAYOUT"
  [[ -n "$STOP" ]] && echo "stop_after: $STOP"
  echo "purpose: \"T3：仿真 pi05 学生（同 T1）+ T3 KPNet（仿真帧 + 51 局真机遥操帧，CAD 刚体自动标签），布局 $LAYOUT（$GIVER 手递出）${STOP:+，停在 $STOP}\""
  echo "watch: \"A2 钥匙是否离桌、A3 交接、搬运时钥匙离桌高度、A4 对孔（和 T1 比，钥匙尖–锁孔读数是否更稳）\""
  echo "safety_notes: \"和 T1 完全相同的执行层、配置与闸门（zs/ik + safety.yaml），只换 KPNet 服务 26566；无新动作类型；Astra 判定各阶段\""
  echo "components: {student: sim_a2_dagr1_a3_edge0, kpnet: kp_t3_ik}"
  echo "params: {config: t3_insertkey.yaml}   # 录不录像：开始时按 r（录三路相机 mp4）/ y（不录）"
  echo "budget: {real_images: ${RI:-0}, teleop_episodes: ${TE:-0}, human_3d_points: 0}"
} > "$CARD"
echo "== 试验卡 $CARD"
exec bash "$HERE/go.sh" --card "$ID"
