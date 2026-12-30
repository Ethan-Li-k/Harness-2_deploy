#!/usr/bin/env bash
# T042 FillEggHolder：一条命令启动一局（会动臂，只能由人在终端运行，人站在急停旁）。
#   bash robodojo/zs/egg_run.sh <布局编号> [stop_after] [n_eggs]
#     例：bash robodojo/zs/egg_run.sh real_1538 scene     只做头部感知 + Astra 核对摆放（不动臂）
#         bash robodojo/zs/egg_run.sh real_1538 grasp     抓起第 1 个蛋就结束（归零时蛋会掉回）
#         bash robodojo/zs/egg_run.sh real_1538 place     放好第 1 个蛋就结束
#         bash robodojo/zs/egg_run.sh real_1538           全流程：4 个蛋（真机蛋托没盖，不关盖）
#         bash robodojo/zs/egg_run.sh real_1538 "" 2      只做 2 个蛋
#   布局必须是推荐布局（configs/egg_placements.yaml 里 rec: true：real_1538 = 11-16 15:38 真机 4/4 的摆放，新基准；
#   仿真推荐 s1_L21 / s0_L59 / s1_L7 / s2_L30 / s1_L19），
#   否则拒绝；确实要跑别的布局，最后加 --force。摆放页：http://<franka>:8095/placement/fillegg.html
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ARGS=(); FORCE=""
for a in "$@"; do [[ "$a" == "--force" ]] && FORCE=1 || ARGS+=("$a"); done
LAYOUT="${ARGS[0]:-}"; STOP="${ARGS[1]:-}"; NEGG="${ARGS[2]:-4}"
if [[ -z "$LAYOUT" ]]; then sed -n '2,12p' "$0"; exit 2; fi
LINE=$(grep -E "^  $LAYOUT: " "$HERE/configs/egg_placements.yaml" || true)
[[ -n "$LINE" ]] || { echo "布局表里没有 $LAYOUT"; exit 2; }
if ! echo "$LINE" | grep -q "rec: true"; then
  echo "✗ $LAYOUT 不是推荐布局：$LINE"
  echo "  推荐：$(grep -E '^  (s[0-9]_L[0-9]+|real_[0-9]+): .*rec: true' "$HERE/configs/egg_placements.yaml" | cut -d: -f1 | tr -d ' ' | tr '\n' ' ')"
  [[ -n "$FORCE" ]] || { echo "  确实要跑：最后加 --force"; exit 2; }
  echo "  --force：照样运行"
fi
case "$STOP" in ""|scene|grasp|place) ;; *) echo "stop_after 只能是 scene / grasp / place（或留空 = 全流程）"; exit 2 ;; esac
[[ "$NEGG" =~ ^[1-4]$ ]] || { echo "n_eggs 只能是 1–4"; exit 2; }
ARM=$(echo "$LINE" | grep -o "arm: [a-z]*" | cut -d' ' -f2)
echo "== 布局 $LAYOUT（$([[ $ARM == right ]] && echo '右手做全程：篮子在右侧' || echo '左手做全程：篮子在左侧')）"
echo "   $LINE"
echo "== 服务"
bash "$HERE/egg_up.sh" status || { echo "服务没就绪：先运行 bash robodojo/zs/egg_up.sh"; exit 1; }
ID="egg_$(date +%m%d_%H%M%S)"
CARD="$HERE/queue/${ID}.yaml"
mkdir -p "$HERE/queue"
{
  echo "id: $ID"
  echo "kind: fillegg_stages"
  echo "task: fillegg"
  echo "tier: T1"
  echo "layout: $LAYOUT"
  [[ -n "$STOP" ]] && echo "stop_after: $STOP"
  echo "purpose: \"FillEggHolder of3 路线零样本：头部 kp-hb-v0 + 腕部 kp-egg-wrist-v1（仿真数据），布局 $LAYOUT${STOP:+，停在 $STOP}，$NEGG 个蛋\""
  echo "watch: \"悬停测蛋是否对准、下降时手指是否碰篮壁 / 别的蛋、抬起后蛋是否夹稳、放蛋前倾时手腕、关盖轨迹\""
  echo "safety_notes: \"新动作类型：单臂进篮子抓蛋（TCP 降到蛋心上方 3 mm）、前倾放蛋、按演示点关盖；每条 30 Hz 指令过 zs 闸门；Astra 判定每次抓 / 放\""
  echo "components: {kpnet_head: kp-hb-v0, kpnet_wrist: kp-egg-wrist-v1, place: scripted_reference}"
  echo "params: {n_eggs: $NEGG}          # 录不录像：开始时按 r（录三路相机 mp4）/ y（不录）"
  echo "budget: {real_images: 0, teleop_episodes: 0, human_3d_points: 0}"
} > "$CARD"
echo "== 试验卡 $CARD"
exec bash "$HERE/go.sh" --card "$ID"
