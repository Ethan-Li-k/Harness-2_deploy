#!/usr/bin/env bash
# T047 全程 pi05 真机测试脚本（会动臂：只能由人在终端运行，人站在急停旁）。三个任务各一个真机遥操微调的 pi05，全程只有它在动臂。
#   bash robodojo/zs/test_pi05.sh plug                  默认 = 训练数据里最常见的布局（train_common；11-23 起，参考页只显示这一种）
#                                                         摆放参考页 http://<franka>:8095/pi05full/ （实时头部画面 + 训练位置圈）
#   （11-23 之前的标签：plug = train，insertkey = train_keyR / train_keyL；统计按标签分开）
#   bash robodojo/zs/test_pi05.sh plug --rotate         泛化测试：按 T050 布局（仿真布局，摆放页 layouts3）轮流，跑得最少的优先
#   bash robodojo/zs/test_pi05.sh insertkey s1_L28      指定布局（T050 布局号；也可以写任意文字，如 "钥匙偏右 3 cm"）
#   bash robodojo/zs/test_pi05.sh fillegg "" 10         第 3 个参数 = 每段执行几步（默认 8，约 1 s）
#   bash robodojo/zs/test_pi05.sh plug --list           只看推荐顺序和当前 ckpt 下每个布局的已跑 / 成功次数（不动臂）
#   bash robodojo/zs/test_pi05.sh report [--save]       三个任务的统计（任务 × ckpt × 布局，成功率 + 95% 区间 + 做到哪一步；不动臂）
# 流程：查有没有别的局在跑 → 模型服务没就绪就拉起（pi05_full_up.sh，不动臂）→ 打印布局和摆放页 → 交给 pi05_full_run.sh
#       （显示本局全部内容后按 r 录像开始 / y 不录像开始；结束时你判 g 成功 / f 失败，判失败再按数字选做到哪一步）。
# 运行中：空格 = 暂停（c 继续 / q 结束），q = 结束（两臂保持）；物理急停随时可用。
# 步数上限：每局最多 200 步（一步 = 一次推理），跑满自动判失败；中途不再问继续 / 结束（两臂不动也不问），做完或没希望了按 q。
# 换 ckpt 对比：bash robodojo/zs/pi05_full_up.sh <任务> restart /root/t047/runs/<run>/step6000.npz（统计自动按 ckpt 分开）。
set -uo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SINCE=20261121
T="${1:-}"; shift || true
PY=/usr/bin/python3
if [[ "$T" == report ]]; then exec $PY "$HERE/pi05_full_report.py" --since $SINCE "$@"; fi
LIST=0; ROTATE=0; ARGS=()
for a in "$@"; do
  case "$a" in --list) LIST=1 ;; --rotate) ROTATE=1 ;; -h|--help) sed -n '2,15p' "$0"; exit 0 ;; *) ARGS+=("$a") ;; esac
done
LAYOUT="${ARGS[0]:-}"; ROWS="${ARGS[1]:-}"
# 默认 = 训练数据的摆放（DEF，参考页 pi05full/#<tab>）；--rotate = T050 同任务测试脚本的顺序（摆放页 layouts3，仿真布局）
case "$T" in
  plug)      DEF=(train_common); TAB=(plug)
             ORDER=(off18_L13 s1_L17 s1_L19 s1_L2 off18_L8 off18_L2 s1_L18 s1_L4 s1_L27 s0_L16 s0_L49 s0_L30 s0_L20 s0_L35 s0_L28 s0_L52)
             PAGE=plug; NOTE="最常见布局（99 条中 21 条）：充电器平放右前方 x 24.8 / y −20.5 cm，插排斜放左前方、插孔 x 36.6 / y 21.1 cm；照页面「最典型」画面对齐位置和朝向" ;;
  insertkey) DEF=(train_common); TAB=(insertkey_key_R)
             ORDER=(s1_L28 s1_L10 s0_L53 s2_L51 s0_L6 s2_L17 s1_L17 s1_L3 s2_L19 s2_L16 s0_L41 s2_L54 s1_L35 s1_L18 s2_L36 s0_L5 s2_L47 s2_L0 s0_L40)
             PAGE=ik; NOTE="最常见布局（100 条中 38 条）：钥匙竖立 x 29.7 / y −11.6 cm（右手抓），圆柱锁在左、锁孔 x 27.9 / y 15.6 cm；锁孔缝方向照页面「最典型」画面对齐" ;;
  fillegg)   DEF=(train); TAB=(fillegg)
             ORDER=(real_1538 s1_L21 s0_L59 s1_L7 s2_L30 s1_L19)
             PAGE=egg; NOTE="篮子在右、蛋托在中线偏左约 5 cm（训练数据位置，比 T050 的正中摆放偏左）；成功 = 4 个都放进" ;;
  *) sed -n '2,12p' "$0"; exit 2 ;;
esac
IP=$(hostname -I | awk '{print $1}')
declare -A PORT=([plug]=26590 [insertkey]=26591 [fillegg]=26592)
P=${PORT[$T]}
trained() { curl -s -m 5 "http://127.0.0.1:$P/" 2>/dev/null | $PY -c 'import json,sys; print(json.load(sys.stdin).get("trained",""))' 2>/dev/null; }

declare -A N OK
load_counts() {   # 当前 ckpt 下每个布局的 已跑 / 成功
  local ck=$1 L n ok
  N=(); OK=()
  while read -r n ok L; do [[ -n "$L" ]] && { N[$L]=$n; OK[$L]=$ok; }; done \
    < <($PY "$HERE/pi05_full_report.py" --since $SINCE --counts "$T" "$ck")
}

if (( LIST )); then
  CK=$(trained); [[ -n "$CK" ]] || { bash "$HERE/pi05_full_up.sh" "$T" status >/dev/null 2>&1; CK=$(trained); }
  [[ -n "$CK" ]] || { echo "（模型服务 $P 不通，按 ckpt 统计不了；先 bash robodojo/zs/pi05_full_up.sh $T）"; CK="?"; }
  load_counts "$CK"
  echo "$T  ckpt：$CK  （$SINCE 起，已跑 / 成功）"
  printf "%-4s %-10s %s\n" "#" "布局" "已跑/成功"
  for L in "${DEF[@]}"; do printf "%-4s %-10s %s/%s\n" "默认" "$L" "${N[$L]:-0}" "${OK[$L]:-0}"; done
  i=0; for L in "${ORDER[@]}"; do i=$((i + 1)); printf "%-4s %-10s %s/%s\n" $i "$L" "${N[$L]:-0}" "${OK[$L]:-0}"; done
  for L in "${!N[@]}"; do [[ " ${ORDER[*]} ${DEF[*]} " == *" $L "* ]] || printf "%-4s %-10s %s/%s\n" "-" "$L" "${N[$L]}" "${OK[$L]}"; done
  exit 0
fi

# 1) 别的局在跑就停
if pgrep -af "[z]s/go.py|[r]eal_run|[s]tudent_rollout" >/dev/null; then
  echo "✗ 已有真机任务在跑：$(pgrep -af '[z]s/go.py|[r]eal_run|[s]tudent_rollout' | head -1)"; exit 3
fi

# 2) 模型服务（不动臂）
if ! bash "$HERE/pi05_full_up.sh" "$T" status >/dev/null 2>&1; then
  echo "== 拉起 $T 模型服务（不动臂）"; bash "$HERE/pi05_full_up.sh" "$T" || { echo "✗ pi05_full_up.sh $T 没就绪（见上）"; exit 1; }
fi
CK=$(trained); [[ -n "$CK" ]] || { echo "✗ 读不到服务 $P 加载的 ckpt"; exit 1; }
load_counts "$CK"

# 3) 选布局：默认训练摆放；--rotate = T050 布局里当前 ckpt 下跑得最少的
if [[ -z "$LAYOUT" && $ROTATE == 1 ]]; then
  bestn=999999
  for L in "${ORDER[@]}"; do n=${N[$L]:-0}; if (( n < bestn )); then LAYOUT=$L; bestn=$n; fi; done
  echo "自动选布局（泛化测试）：$LAYOUT（当前 ckpt 已跑 $bestn 次，T050 推荐顺序里跑得最少的第一个）"
fi
[[ -n "$LAYOUT" ]] || LAYOUT=${DEF[0]}
PAGEURL=""
for i in "${!DEF[@]}"; do [[ "$LAYOUT" == "${DEF[$i]}" ]] && PAGEURL="http://$IP:8095/pi05full/#${TAB[$i]} （实时头部画面 + 训练数据位置圈，把物体摆进圈里）"; done
if [[ -z "$PAGEURL" ]]; then
  if [[ " ${ORDER[*]} " == *" $LAYOUT "* ]]; then PAGEURL="http://$IP:8095/layouts3/#$PAGE （T050 仿真布局，表格里点 $LAYOUT）"
  else PAGEURL="（自定义摆放「$LAYOUT」；训练位置参考 http://$IP:8095/pi05full/）"; fi
fi

echo "================================================================"
echo " 全程 pi05 · $T   布局 $LAYOUT   （当前 ckpt 已跑 ${N[$LAYOUT]:-0} 次、成功 ${OK[$LAYOUT]:-0} 次）"
echo " 模型：$CK（127.0.0.1:$P）；KPNet / Astra / 脚本阶段都不参与"
echo " 摆放页：$PAGEURL"
echo " $NOTE"
echo " 结束时：g 成功 / f 失败 → 失败再按数字选做到哪一步 → 自动张爪回 HOME"
echo "================================================================"
exec bash "$HERE/pi05_full_run.sh" "$T" "$LAYOUT" ${ROWS:+"$ROWS"}
