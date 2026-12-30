#!/usr/bin/env bash
# plug_in_charger 真机一键脚本（T026，2026-11-12，win/claude/750c0992）：先把动臂前的准备一次做完，再进入正式全程。
#   bash robodojo/plug_run.sh opposite [astra|kp]   右插头左插排：右手抓 -> 交给左手 -> 左手插
#   bash robodojo/plug_run.sh mirror   [astra|kp]   左插头右插排：左手抓 -> 交给右手 -> 右手插
#   （T030，11-14：opposite 的 S1-S3 学生换成真机微调 T027 B-4000，服务 26522；其他布局仍是仿真 s13s-1600）
#   （same_left / same_right 同侧布局也可以）
#   S1-S3 固定由 pi05 学生完成；S4-S6 二选一：astra = Astra 接管，kp = 脚本 + KPNet（不给就在开始时问；
#   全程中每次开始前还可以按 i 切换）。
#   选项：--prep-only 只做准备不动臂；--kp v3A 期望的 KPNet 版本（默认 v5）；--judge human 原来问人的决定仍问人
#         （默认按 configs/astra_judge.yaml：Astra 裁判回答，人可抢答、在倒数内取消，T029）
# 准备（7 步，除第 2 步硬件节点启动时的自动回零外都不动臂）：内存 -> 服务 -> KPNet 版本 -> EVA -> 预检 -> 锁插排 -> S4-S6 检查。
# 正式全程（会动臂，人站在急停旁）：pipeline_run.sh 的运行循环，提示里 r 录制并开始 / s 不录制 / i 切换 S4-S6 / q 退出。
set -uo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"; cd "$ARX_REPO_DIR"
usage() { sed -n '2,11p' "$0"; exit 2; }
LAYOUT=""; INS=""; PREP_ONLY=0; KP=v5; JUDGE=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    opposite|右插头左插排) LAYOUT=opposite ;;
    mirror|左插头右插排) LAYOUT=mirror ;;
    same_left|same_right) LAYOUT=$1 ;;
    astra) INS=astra ;;
    kp|kp_insert) INS=kp_insert ;;
    --prep-only) PREP_ONLY=1 ;;
    --kp) KP="${2:-}"; shift ;;
    --judge) JUDGE=(--judge "${2:-}"); shift ;;
    -h|--help) usage ;;
    *) echo "不认识的参数 $1"; usage ;;
  esac
  shift
done
[[ -n "$LAYOUT" ]] || usage
case "$KP" in v5|v3A) ;; *) echo "--kp 只能是 v5 / v3A"; exit 2 ;; esac
case "$LAYOUT" in opposite|same_left) ARM=left ;; *) ARM=right ;; esac   # 插入手
C0='\033[0m'; CB='\033[1;36m'; CY='\033[1;33m'; CR='\033[1;31m'; CG='\033[1;32m'
step() { echo -e "\n${CB}== [$1/7] $2${C0}"; }
die()  { echo -e "${CR}$*${C0}"; echo -e "${CR}准备没完成，没有动臂。处理好后重新运行本脚本。${C0}"; exit 1; }
declare -A INS_TXT=([astra]="Astra 接管" [kp_insert]="脚本 + KPNet")
declare -A LAY_TXT=([opposite]="右插头左插排（右手抓 → 左手插）" [mirror]="左插头右插排（左手抓 → 右手插）"
                    [same_left]="同侧都在左（左手抓 → 搬到右侧 → 右手抓 → 左手插）" [same_right]="同侧都在右（右手抓 → 搬到左侧 → 左手抓 → 右手插）")
echo -e "${CB}布局：${LAY_TXT[$LAYOUT]}；S1-S3 = pi05 学生${C0}"
if [[ -z "$INS" ]]; then
  echo -e "${CY}S4-S6 用哪个？${C0}\n   a = Astra 接管\n   k = 脚本 + KPNet"
  while true; do read -r -p "> " k </dev/tty || exit 1; case "$k" in a) INS=astra; break ;; k) INS=kp_insert; break ;; esac; echo "   请输入 a / k"; done
fi
echo -e "${CB}S4-S6 = ${INS_TXT[$INS]}${C0}"
preflight() { bash "$HERE/pipeline_run.sh" --preflight --layout "$LAYOUT" --insert "$INS" 2>&1; }
kp_ok() { local p=26530; [[ $1 == right ]] && p=26532; bash "$HERE/kp_model.sh" status 2>/dev/null | grep -q "$p: kpnet_real_${KP}.pt"; }

step 1 "内存"
free -h | sed -n '1,2p'
AV=$(free -g | awk '/^Mem:/{print $7}')
[[ "${AV:-0}" -ge 4 ]] || die "franka 可用内存只有 ${AV} GiB（< 4 GiB），先关掉占内存的程序"

step 2 "服务（硬件节点、学生 pi05、KPNet、隧道）"
PF=$(preflight)
if echo "$PF" | grep -q "读不到硬件节点"; then
  echo -e "${CY}硬件节点没在运行：启动时不在零位的臂会自动慢速回零。人站在急停旁，回车继续 / q 退出${C0}"
  read -r -p "> " k </dev/tty || exit 1; [[ "$k" == q ]] && exit 0
fi
if echo "$PF" | grep -q -E "读不到硬件节点|26520）|KPNet left 实例"; then
  bash "$HERE/sim2real_run.sh" up || die "sim2real_run.sh up 失败（看上面的输出）"
else
  echo "  硬件节点、仿真学生 26520、左腕 KPNet 隧道都在"
fi
# T030：opposite 用真机微调学生（26522，configs/pipeline.yaml components.student.by_layout），其他布局仍用仿真学生 26520
if [[ $LAYOUT == opposite ]]; then
  bash "$HERE/plug_student_ft.sh" up | tail -1 | cut -c1-220 || die "真机微调学生服务（26522）没起来：bash robodojo/plug_student_ft.sh up"
  bash "$HERE/plug_student_ft.sh" status | grep -q '"ready": true' || die "真机微调学生服务（26522）没起来：bash robodojo/plug_student_ft.sh up"
  echo -e "  ${CG}S1-S3 学生 = T027 真机微调 B-4000（26522，v3.1 零位，anchor measured）${C0}"
else
  echo -e "  ${CY}S1-S3 学生 = 仿真 s13s-1600（26520）：真机微调学生只有右手抓的示教，只用于 opposite${C0}"
fi
if [[ $ARM == right ]]; then bash "$HERE/kp_right.sh" up || die "KPNet 右腕实例没起来"; fi

step 3 "KPNet 权重（期望 $KP）"
if ! kp_ok "$ARM"; then
  echo "  ${ARM} 腕实例不是 $KP（服务重启时 sim2real_run.sh 会用 v3A 拉起），切换（重启服务，不动臂）..."
  bash "$HERE/kp_model.sh" "$KP" "$ARM" || die "KPNet 切换失败"
  [[ $ARM == right ]] && bash "$HERE/kp_right.sh" up >/dev/null
fi
kp_ok "$ARM" || die "KPNet ${ARM} 腕实例仍不是 $KP"
bash "$HERE/kp_model.sh" status

step 4 "EVA"
if preflight | grep -q "EVA 客户端在运行"; then
  echo "  EVA 在运行（会和框架抢着发指令），停掉..."; bash "$HERE/stop_stack.sh"
else
  echo "  EVA 没在运行"
fi

step 5 "预检（不动臂）"
PF=$(preflight); echo "$PF" | sed -n '/^两臂离/p;/^预检/,$p'
echo "$PF" | grep -q "预检: 通过" || die "预检没通过（见上，每一项后面写了怎么处理）"

step 6 "锁定插排（不动臂：${ARM} 腕相机，两臂在 HOME）"
LK=$(bash "$HERE/pipeline_run.sh" --lock-check --layout "$LAYOUT" 2>&1); echo "$LK" | tail -3
echo "$LK" | grep -q "右数第二片中心" || die "插排没锁上：挪一下插排，让 ${ARM} 腕相机看到至少 2 片插座"

step 7 "S4-S6 检查（${INS_TXT[$INS]}）"
if [[ $INS == astra ]]; then
  bash "$HERE/pipeline_run.sh" --check-agent || die "Astra 握手失败（Codex 登录 / app-server）；也可以改用：bash robodojo/plug_run.sh $LAYOUT kp"
else
  test -f "$HERE/kp_insert_arm.py" || die "缺 robodojo/kp_insert_arm.py"
  echo "  脚本 + KPNet：$([[ $ARM == left ]] && echo "kp_insert.py（左手）" || echo "kp_insert_arm.py --arm right（右手）")，KPNet $KP"
fi

echo -e "\n${CG}准备完成：${LAY_TXT[$LAYOUT]}；S1-S3 pi05 学生；S4-S6 ${INS_TXT[$INS]}；KPNet $KP。${C0}"
[[ $PREP_ONLY == 1 ]] && { echo "--prep-only：不进入正式全程。"; exit 0; }
echo -e "${CY}接下来进入正式全程（会动臂，人站在急停旁）。每次开始前：r 录制并开始 / s 不录制 / i 切换 S4-S6 / q 退出；"
echo -e "运动中：空格或 q 急停，h 停下并回零，g 判成功；阶段没完成时 r 重试 / c 继续 / e 结束；退出时问停服务答 n。"
echo -e "Astra 裁判（T029）：阶段没完成、判分、归零等由 Astra 回答；它思考时按选项键 = 你来答，空格 = 不等它；"
echo -e "会动臂的回答先倒数 3 秒，按任意键取消。--judge human 关掉。${C0}"
exec bash "$HERE/pipeline_run.sh" --layout "$LAYOUT" --insert "$INS" "${JUDGE[@]}"
