#!/usr/bin/env bash
# T040 T1 InsertKey：一条命令启动一局（会动臂，只能由人运行，人站在急停旁）。
#   bash robodojo/zs/t1_run.sh <布局编号> [stop_after]       例：bash robodojo/zs/t1_run.sh s2_L15 a2   只到 A2（抓起）
#                                                                 bash robodojo/zs/t1_run.sh s2_L15      全流程
#   布局必须在 T1 推荐清单里（robodojo/zs/configs/t1_recommended.yaml，47 个，全部右手递出：钥匙在右侧、锁在左侧，
#   右手抓、左手插），否则拒绝；摆放页 http://<franka>:8095/t1_insertkey/ 。确实要跑清单外的布局：第 3 个参数写 --force。
#   stop_after：perceive / plan / settle / a2 / a3 / carry / a4
# 开跑前 Astra 先看头部相机，核对桌上钥匙 / 锁和这个布局一致（不动臂）；不一致就不开始。
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
LAYOUT="${1:-}"; STOP="${2:-}"; FORCE="${3:-}"
[[ "$STOP" == "--force" ]] && { FORCE="--force"; STOP=""; }
REC="$HERE/configs/t1_recommended.yaml"
if [[ -z "$LAYOUT" ]]; then
  sed -n '2,8p' "$0"; echo; echo "推荐布局（前 10 个，测试集标 test）："
  grep -o "id: [^,]*, giver: [^,]*, split: [^,]*, turn_deg: [0-9]*" "$REC" | head -10 | sed 's/^/  /'
  exit 2
fi
LINE=$(grep -E "^  $LAYOUT: " "$HERE/configs/insertkey_placements.yaml" || true)
[[ -n "$LINE" ]] || { echo "摆放表里没有 $LAYOUT"; exit 2; }
GIVER=$(echo "$LINE" | grep -o "giver: [a-z]*" | cut -d' ' -f2)
if ! grep -q "id: $LAYOUT," "$REC"; then
  echo "✗ $LAYOUT 不在 T1 推荐清单里（$( [[ $GIVER == left ]] && echo '左手递出：钥匙在左侧、右手插锁，真机右腕 j4 限位下插不了 / 转不了' || echo '右手递出但不是 A 档')）。"
  echo "  推荐布局见 http://<franka>:8095/t1_insertkey/ ，例如："
  grep -o "id: [^,]*, giver: [^,]*, split: test" "$REC" | head -5 | sed 's/^/    /'
  [[ "$FORCE" == "--force" ]] || { echo "  确实要跑这个布局：bash robodojo/zs/t1_run.sh $LAYOUT ${STOP:-''} --force"; exit 2; }
  echo "  --force：照样运行"
fi
case "$STOP" in ""|perceive|plan|settle|a2|a3|carry|a4) ;; *) echo "stop_after 只能是 perceive/plan/settle/a2/a3/carry/a4"; exit 2 ;; esac
if [[ "$GIVER" == right ]]; then HANDS="右手抓钥匙（钥匙在桌子右侧）→ 交给左手 → 左手插锁（锁在左侧）"
else HANDS="左手抓钥匙（钥匙在桌子左侧）→ 交给右手 → 右手插锁（锁在右侧）"; fi
echo "== 布局 $LAYOUT：$HANDS"
echo "   $LINE"
echo "== 服务"
bash "$HERE/t1_up.sh" status || { echo "服务没就绪：先运行 bash robodojo/zs/ik_real.sh up"; exit 1; }
ID="t1ik_$(date +%m%d_%H%M%S)"
CARD="$HERE/queue/${ID}.yaml"
{
  echo "id: $ID"
  echo "kind: insertkey_stages"
  echo "task: insertkey"
  echo "tier: T1"
  echo "layout: $LAYOUT"
  [[ -n "$STOP" ]] && echo "stop_after: $STOP"
  echo "purpose: \"T1 零样本：仿真 pi05 学生 + 仿真数据 KPNet（kp_t1），布局 $LAYOUT（$GIVER 手递出）${STOP:+，停在 $STOP}\""
  echo "watch: \"A2 钥匙是否离桌、A3 交接、搬运时钥匙离桌高度、A4 对孔\""
  echo "safety_notes: \"仿真 gstkc 路由（A2/A3 学生、A2.5 关节直线、几何搬运、漏斗插入 + 顺时针转）；每条 30 Hz 指令过 zs 闸门；Astra 判定各阶段\""
  echo "components: {student: sim_a2_dagr1_a3_edge0, kpnet: kp_t1}"
  echo "params: {}                   # 录不录像：开始时按 r（录三路相机 mp4）/ y（不录）"
  echo "budget: {real_images: 0, teleop_episodes: 0, human_3d_points: 0}"
} > "$CARD"
echo "== 试验卡 $CARD"
exec bash "$HERE/go.sh" --card "$ID"
