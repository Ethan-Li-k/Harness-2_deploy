#!/usr/bin/env bash
# T024 InsertKey 真机运行（会动臂：人站在急停旁）。先跑一次 bash robodojo/insertkey_prep.sh。
#   bash robodojo/insertkey_real.sh <摆放>                          全程（T032 student_first）：Astra 放行 → 学生抓取 + 交接 → KPNet 解算 → 搬运 → A4
#                                                                   开局问 r 录制并开始 / 回车 不录制 / q 退出（或直接给 --record yes|no）
#   bash robodojo/insertkey_real.sh <摆放> --stop-after a2|a3|carry 分段：跑完这个阶段就停（首次上机建议 a2 → a3 → 全程）
#   bash robodojo/insertkey_real.sh <摆放> --start-at carry         从搬运开始：人把钥匙放进接收手两指之间（giver 按摆放表自动填）
#   bash robodojo/insertkey_real.sh <摆放> --dry-run                不动臂：可达检查、学生各推理一次、KPNet
#   bash robodojo/insertkey_real.sh --list [right|left|all]         列摆放（默认 right = 右手接收，只有右腕有 KPNet）
#   bash robodojo/insertkey_real.sh --last [n]                      最近 n 局（默认 10）
# 其余参数原样传给 insertkey_run.py，例如 --set run.slow=4、--set run.confirm_each_stage=false。
# 夹爪保护（v5，默认开）：A2 抬起后夹爪读数按刻度像空夹时停下问你「手里有没有钥匙」；任何回撤要张开闭着的夹爪前也先问。
#   关掉（完全照仿真规则自动松手回撤）：--set run.confirm_release=false
# A4（v5）：先做触碰标定——钥匙尖轻触锁顶（离锁孔 15 mm），定出这次抓取钥匙尖的位置，再对准锁孔下插、顺时针转。
# 自动带上 insertkey_prep.sh 写的 KPNet 版本核对和夹爪刻度（robodojo/run/insertkey_{kp,grip}.args）。
# 运行中：空格暂停 / q 结束本局（两臂保持）；结束后脚本会问收尾（松手、抬起、回开始位姿）。
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"; cd "$ARX_REPO_DIR"
PLC="$HERE/configs/insertkey_placements.yaml"; RUNS="$HERE/logs/insertkey_runs.jsonl"
REACH="$HERE/configs/insertkey_reach.yaml"   # v5：每个摆放正确齿向能否够到 + 转动余量（名义抓法 g0 / 反着拿 roll）
reach_of() { grep -E "^  $1:" "$REACH" 2>/dev/null | sed "s/^  [^:]*: *//; s/[{}]//g; s/receiver: [a-z]*, //" || true; }
KP_ARGS="$ROBODOJO_RUN_DIR/insertkey_kp.args"; GRIP_ARGS="$ROBODOJO_RUN_DIR/insertkey_grip.args"
say() { printf '\033[1;36m[ik_real]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[ik_real]\033[0m %s\n' "$*"; }
die() { printf '\033[1;31m[ik_real] 停止：\033[0m%s\n' "$*" >&2; exit 1; }
ask() { local a; read -r -p "$(printf '\033[1;33m[ik_real]\033[0m %s ' "$1")" a; echo "${a:-$2}"; }
[[ $# -gt 0 ]] || { sed -n '2,12p' "$0"; exit 2; }

case "$1" in
  -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
  --list)
    want="${2:-right}"
    say "摆放（工位系 m：x 向前、y 向左、原点在两基座中点；钥匙 / 锁 = [x, y, 朝向°]）  筛选：接收手 = $want"
    grep -E '^  s[0-9]+_L[0-9]+:' "$PLC" | while read -r line; do
      g=$(sed -n 's/.*giver: *\([a-z]*\).*/\1/p' <<<"$line"); r=$([[ $g == left ]] && echo right || echo left)
      [[ $want == all || $want == "$r" ]] || continue
      pid="${line#  }"; pid="${pid%%:*}"
      echo "$(sed 's/^  //; s/[{}]//g' <<<"$line")   | 可达 $(reach_of "$pid")"
    done | awk '{n++; print} END {print "共", n, "个（可达：ok/顺时针余量°，g0 = 名义抓法、roll = 反着拿；余量 < 35 要棘轮换握）"}'
    exit 0 ;;
  --last)
    [[ -f "$RUNS" ]] || { echo "还没有记录"; exit 0; }
    tail -n "${2:-10}" "$RUNS"; exit 0 ;;
  -*) die "第一个参数应是摆放编号（例如 s0_L4），或 --list / --last" ;;
esac
P="$1"; shift
line="$(grep -E "^  $P:" "$PLC" || true)"
[[ -n "$line" ]] || die "摆放表里没有 $P（bash robodojo/insertkey_real.sh --list）"
giver=$(sed -n 's/.*giver: *\([a-z]*\).*/\1/p' <<<"$line"); recv=$([[ $giver == left ]] && echo right || echo left)
DRY=0; START_CARRY=0; HAS_GIVER=0
for x in "$@"; do
  [[ $x == --dry-run ]] && DRY=1; [[ $x == carry && ${prev:-} == --start-at ]] && START_CARRY=1; [[ $x == --giver ]] && HAS_GIVER=1; prev=$x
done
EXTRA=(); for f in "$KP_ARGS" "$GRIP_ARGS"; do [[ -s "$f" ]] && read -r -a a <"$f" && EXTRA+=("${a[@]}"); done
(( START_CARRY && ! HAS_GIVER )) && EXTRA+=(--giver "$giver")

# ---- 快速检查（只读，几秒）：完整预检在 insertkey_prep.sh
bad=0
pgrep -f 'examples/hardware/arx_x5/node.py' >/dev/null || { warn "硬件节点没在运行"; bad=1; }
pgrep -f '^([^ ]*python[^ ]* )?([^ ]*/bin/)?eva --config' >/dev/null && { warn "EVA 在运行"; bad=1; }
curl -s -m 3 http://127.0.0.1:${IK_STUDENT_PORT:-26540}/ | grep -q '"ready": true' || { warn "学生服务不可达"; bad=1; }
kpj="$(curl -s -m 3 http://127.0.0.1:${IK_KP_PORT:-26542}/ || true)"
grep -q '"ready": true' <<<"$kpj" || { warn "KPNet 服务不可达（A4 会拒绝开始）"; bad=1; }
[[ -s "$KP_ARGS" ]] || warn "没有 $KP_ARGS（没跑过 insertkey_prep.sh）"
[[ -s "$GRIP_ARGS" ]] || warn "没量过夹爪刻度（$GRIP_ARGS），用配置里按遥操作数据定的默认值（空夹下限是估的）"
(( bad )) && die "先跑: bash robodojo/insertkey_prep.sh"

while true; do
  say "摆放 $P：$(sed 's/^  [^:]*: *//; s/[{}]//g' <<<"$line")"
  say "  钥匙在 $([[ $giver == left ]] && echo 左 || echo 右)侧 → ${giver} 手抓起、交接 → ${recv} 手插锁、顺时针转"
  say "  KPNet：$(sed -n 's/.*"model": "\([^"]*\)".*/\1/p' <<<"$kpj" | xargs basename)；夹爪：$(cat "$GRIP_ARGS" 2>/dev/null || echo 占位值)"
  say "  正确齿向可达性：$(reach_of "$P")   （ok/顺时针余量°；< 35 要棘轮换握；g0 = 名义抓法，roll = 反着拿）"
  [[ "$(reach_of "$P")" == *"g0: no"* ]] && warn "  按名义抓法，这个摆放的正确齿向够不到（j6 / j4 限位）：除非接收手反着拿钥匙，否则会在搬运阶段停下"
  [[ $recv == left ]] && warn "  左手接收：左腕没有真机 KPNet，A3 交接后的可见检查直接放行、搬运用名义抓取，A4 会拒绝开始（只能跑到 carry）"
  (( START_CARRY )) && say "  从搬运开始：开始后按提示把钥匙放进 ${recv} 手两指之间"
  [[ " $* " == *"run.confirm_release=false"* ]] \
    || say "  夹爪保护开：A2 抬起后读数像空夹 → 会问「手里有钥匙吗」（y 有 / n 没有 / q 结束）；回撤要张开闭着的夹爪前也会先问（c / q）"
  say "  A4 先触碰标定：${recv} 手把钥匙尖轻放到锁顶（离锁孔 15 mm）停一下再抬起，属正常动作"
  if (( DRY )); then
    bash "$HERE/insertkey_run.sh" --placement "$P" "${EXTRA[@]}" "$@"; exit $?
  fi
  warn "按摆放表摆好钥匙和锁（坐标单位 m，工位系）；人在急停旁，两臂周围无人。"
  REC=()
  if [[ " $* " == *" --record "* ]]; then
    k="$(ask '回车开始 / q 退出' go)"; [[ $k == q ]] && exit 0
  else   # T032：和插头一样，开局按 r 录三路相机（robodojo/data/videos/<时间>_ik_<摆放>/3cams.mp4，含收尾归零）
    k="$(ask 'r 录制并开始 / 回车 开始（不录制）/ q 退出' go)"; [[ $k == q ]] && exit 0
    if [[ $k == r ]]; then REC=(--record yes); else REC=(--record no); fi
  fi
  set +e
  bash "$HERE/insertkey_run.sh" --placement "$P" "${EXTRA[@]}" "${REC[@]}" "$@"; rc=$?
  set -e
  [[ -f "$RUNS" ]] && { say "本局记录："; tail -n 1 "$RUNS"; }
  (( rc == 0 )) || warn "insertkey_run 退出码 $rc"
  k="$(ask 'r 同一摆放再跑 / q 退出（换摆放：重新运行本脚本）' q)"
  [[ $k == r ]] || break
done
