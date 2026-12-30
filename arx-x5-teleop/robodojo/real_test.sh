#!/usr/bin/env bash
# plug_in_charger 完整真机测试（T025，2026-11-12，win/claude/750c0992）：官方 18 个 layout 逐个跑统一框架（T022/T023），
# KPNet v5（T025），记录每个 layout 的结果并汇总成功率。会动臂：只能由站在机械臂旁、手放在急停上的人运行。
#   bash robodojo/real_test.sh                  按建议顺序跑全部 18 个（opposite → mirror → 同侧）
#   bash robodojo/real_test.sh --only 1,17,0    只跑这几个 layout（按给的顺序）
#   bash robodojo/real_test.sh --session NAME   续跑：NAME 里已有结果的 layout 跳过（默认每次新建 test_<时间>）
#   bash robodojo/real_test.sh --repeat 3       每个 layout 跑 3 次
#   bash robodojo/real_test.sh --insert kp_insert   S4-S6 用脚本插入（只会左手插；右手插的 layout 自动跳过）
#   bash robodojo/real_test.sh --kp v3A         期望的 KPNet 版本（默认 v5；不一致时用 kp_model.sh 切换）
#   bash robodojo/real_test.sh --check          只做第 0、1 步（不动臂的检查 + 拉起服务），然后退出
#   bash robodojo/real_test.sh --report [NAME]  只汇总（默认最近一次）
# 每个 layout：提示摆放 → 预检 → 锁定插排（不动臂，和表里的目标插孔比对）→ 人确认后跑一次全程（pipeline_run.sh，会动臂）
#   → 记录框架给的结果 + 人的判定和备注。阶段没完成时框架会让人选 r 重试 / c 继续 / e 结束；全程结束时它问"退出前要停服务吗"，答 n。
# 记录：robodojo/logs/real_test/<session>.jsonl（一行一次全程），汇总 <session>_report.txt；每次全程的细节在 data/pipeline/ 下。
set -uo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"; cd "$ARX_REPO_DIR"
MAP="$HERE/configs/official_layouts.json"
LOGD="$HERE/logs/real_test"; mkdir -p "$LOGD"
RUNS="$HERE/logs/pipeline_runs.jsonl"
ORDER="1,17,2,13,8,3,4,0,9,12,6,14,10,7,15,16,11,5"     # 官方18个layout真机映射表.md「建议的上机顺序」
ONLY=""; SESSION=""; REPEAT=1; INSERT=""; KP=v5; MODE=run; LOCK_TOL_CM=2.0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --only) ONLY="$2"; shift 2 ;;
    --session) SESSION="$2"; shift 2 ;;
    --repeat) REPEAT="$2"; shift 2 ;;
    --insert) INSERT="$2"; shift 2 ;;
    --kp) KP="$2"; shift 2 ;;
    --check) MODE=check; shift ;;
    --report) MODE=report; [[ $# -gt 1 && "$2" != --* ]] && { SESSION="$2"; shift; }; shift ;;
    -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
    *) echo "不认识的参数 $1"; sed -n '2,15p' "$0"; exit 2 ;;
  esac
done
[[ -f "$MAP" ]] || { echo "缺少 $MAP"; exit 3; }
case "$KP" in v5|v3A) ;; *) echo "--kp 只能是 v5 或 v3A"; exit 2 ;; esac
case "$INSERT" in ""|astra|kp_insert) ;; *) echo "--insert 只能是 astra 或 kp_insert"; exit 2 ;; esac

C0='\033[0m'; CB='\033[1;36m'; CY='\033[1;33m'; CR='\033[1;31m'; CG='\033[1;32m'
say()  { echo -e "${CB}$*${C0}"; }
warn() { echo -e "${CY}$*${C0}"; }
bad()  { echo -e "${CR}$*${C0}"; }
# ask "问题" "键:说明" ... -> 回答的键（单字母，回车 = 第一个选项）
ask() {
  local q="$1"; shift; local opts=("$@") keys="" o k
  echo -e "${CY}$q${C0}"; for o in "${opts[@]}"; do echo "    ${o%%:*}  ${o#*:}"; keys+="${o%%:*}"; done
  while true; do
    read -r -p "  > " k </dev/tty || exit 1
    [[ -z "$k" ]] && k="${opts[0]%%:*}"
    [[ ${#k} -eq 1 && "$keys" == *"$k"* ]] && { REPLY="$k"; return 0; }
    echo "  请输入 ${keys//?/& }之一"
  done
}

# ---------------------------------------------------------------- 汇总
report() {
  local f="$LOGD/$1.jsonl"
  [[ -f "$f" ]] || { echo "没有记录 $f"; return 1; }
  python3 - "$f" "$MAP" <<'PY' | tee "${f%.jsonl}_report.txt"
import json, sys
from collections import defaultdict
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
m = {r["layout"]: r for r in json.load(open(sys.argv[2]))}
print(f"会话 {sys.argv[1].rsplit('/', 1)[-1][:-6]}：{len(rows)} 次全程（KPNet {sorted({r.get('kp') for r in rows})}，S4-S6 {sorted({r.get('insert') for r in rows})}）")
print(f"{'layout':>6} {'框架布局':<10} {'次数':>4} {'成功':>4}  停在 / 备注")
by = defaultdict(list)
for r in rows: by[r["layout"]].append(r)
for lid in sorted(by):
    rs = by[lid]; ok = sum(1 for r in rs if r["success"])
    notes = "；".join(filter(None, [(r.get("stopped_at") or ("成功" if r["success"] else r.get("outcome") or "")) + (f"（{r['note']}）" if r.get("note") else "") for r in rs]))
    print(f"{lid:>6} {m[lid]['pipeline']:<10} {len(rs):>4} {ok:>4}  {notes}")
grp = defaultdict(lambda: [0, 0])
for r in rows:
    g = grp[m[r["layout"]]["pipeline"]]; g[0] += 1; g[1] += int(r["success"])
print("按框架布局：" + "，".join(f"{k} {v[1]}/{v[0]}" for k, v in sorted(grp.items())))
n = len(rows); s = sum(int(r["success"]) for r in rows)
lay = {r["layout"] for r in rows}; lay_ok = {lid for lid in lay if any(r["success"] for r in by[lid])}
print(f"总计：全程成功 {s}/{n}（{100 * s / max(1, n):.0f} %）；layout 至少成功一次 {len(lay_ok)}/{len(lay)}；18 个里还没跑 {sorted(set(m) - lay)}")
PY
}
if [[ $MODE == report ]]; then
  [[ -n "$SESSION" ]] || SESSION=$(ls -t "$LOGD"/*.jsonl 2>/dev/null | head -1 | xargs -r basename | sed 's/\.jsonl$//')
  [[ -n "$SESSION" ]] || { echo "还没有测试记录"; exit 1; }
  report "$SESSION"; exit $?
fi
[[ -n "$SESSION" ]] || SESSION="test_$(date +%Y%m%d_%H%M%S)"
REC="$LOGD/$SESSION.jsonl"
# 实际生效的 S4-S6 执行器：命令行 --insert 优先，否则 configs/pipeline.yaml components.insert.impl
EFF_INS="$INSERT"
[[ -n "$EFF_INS" ]] || EFF_INS=$(grep -E "^[[:space:]]+impl:[[:space:]]*(astra|kp_insert)\b" "$HERE/configs/pipeline.yaml" | head -1 | awk '{print $2}')
[[ -n "$EFF_INS" ]] || EFF_INS=astra

# ---------------------------------------------------------------- 工具
kp_ok() {  # arm(left|right) -> 0 if that instance runs the expected weights
  local port=26530; [[ $1 == right ]] && port=26532
  bash "$HERE/kp_model.sh" status 2>/dev/null | grep -q "$port: kpnet_real_${KP}.pt"
}
ensure_kp() {  # arm
  kp_ok "$1" && return 0
  warn "KPNet $1 实例不是 $KP（服务重启过时 sim2real_run.sh / kp_test.sh 会用 v3A 拉起）。切换（重启服务，不动臂）..."
  bash "$HERE/kp_model.sh" "$KP" "$1" || return 1
  [[ $1 == right ]] && bash "$HERE/kp_right.sh" up >/dev/null
  kp_ok "$1"
}
info() {  # layout id -> "pipeline|inserter_arm(left/right)|text..."
  python3 - "$MAP" "$1" <<'PY'
import json, sys
r = {x["layout"]: x for x in json.load(open(sys.argv[1]))}[int(sys.argv[2])]
arm = {"opposite": "left", "same_left": "left", "mirror": "right", "same_right": "right"}[r["pipeline"]]
print(f"{r['pipeline']}|{arm}|{r['seat_cm'][0]}|{r['seat_cm'][1]}")
PY
}
show() {  # layout id
  python3 - "$MAP" "$1" <<'PY'
import json, sys
r = {x["layout"]: x for x in json.load(open(sys.argv[1]))}[int(sys.argv[2])]
flow = {"opposite": "右手抓 → 交给左手 → 左手插", "mirror": "左手抓 → 交给右手 → 右手插",
        "same_left": "左手抓 → 搬到右侧放下 → 右手抓 → 交给左手 → 左手插",
        "same_right": "右手抓 → 搬到左侧放下 → 左手抓 → 交给右手 → 右手插"}[r["pipeline"]]
print(f"  框架布局 {r['pipeline']}（仿真 {r['mode']}）：{flow}")
print(f"  充电器：中心 x {r['charger_cm'][0]:.1f} / y {r['charger_cm'][1]:+.1f} cm，转角 {r['charger_yaw']:+.1f}°（0° = 平放、插脚水平朝向机器人）")
print(f"  插排：  右数第二片中心 x {r['seat_cm'][0]:.1f} / y {r['seat_cm'][1]:+.1f} cm，长边转角 {r['strip_yaw']:+.1f}°（0° = 左右横放），开关那头朝向照旧")
print("  坐标：工位系，原点在两基座中点，x 向前、y 向左；转角俯视逆时针为正（详见 官方18个layout真机映射表.md）")
PY
}
done_count() {  # layout id -> runs already in this session
  [[ -f "$REC" ]] || { echo 0; return; }
  python3 -c "import json,sys; print(sum(1 for l in open(sys.argv[1]) if l.strip() and json.loads(l)['layout']==int(sys.argv[2])))" "$REC" "$1"
}
record() {  # layout pipeline success(true/false) outcome stopped_at dir note judge
  python3 - "$REC" "$@" "$KP" "$EFF_INS" <<'PY'
import json, sys, time
f, lid, pipe, ok, outcome, stopped, d, note, judge, kp, ins = sys.argv[1:]
r = dict(t=time.strftime("%F %H:%M:%S"), layout=int(lid), pipeline=pipe, success=ok == "true", outcome=outcome or None,
         stopped_at=stopped or None, dir=d or None, note=note or None, judged_by=judge, kp=kp, insert=ins)
open(f, "a").write(json.dumps(r, ensure_ascii=False) + "\n")
PY
}

# ---------------------------------------------------------------- 0. 不动臂的检查
say "== 0. 不动臂的检查（会话 $SESSION，记录 $REC）"
free -h | sed -n '1,2p'
bash "$HERE/kp_model.sh" status
if ! kp_ok left || ! kp_ok right; then
  ask "KPNet 实例不全是 $KP。" "y:切换到 $KP（重启 26530 / 26532，不动臂）" "c:不切，照现在的继续" "q:退出"
  case $REPLY in y) bash "$HERE/kp_model.sh" "$KP" both || exit 1 ;; q) exit 0 ;; esac
fi
if [[ "$EFF_INS" == astra ]]; then
  say "-- S4-S6 用 Astra：Codex 握手（不发 turn、不连臂）"
  bash "$HERE/pipeline_run.sh" --check-agent || { ask "Astra 握手失败。" "q:退出" "c:仍然继续"; [[ $REPLY == q ]] && exit 1; }
fi

# ---------------------------------------------------------------- 1. 拉起服务
say "== 1. 服务（硬件节点、学生、KPNet 左腕 / 右腕和隧道）"
ask "要拉起服务吗？硬件节点没在运行时会被启动，启动时不在零位的臂会自动慢速回零。人站在急停旁。" \
    "y:拉起（已经起好的不会重启）" "s:跳过（服务已经都在）" "q:退出"
case $REPLY in
  y) bash "$HERE/sim2real_run.sh" up || warn "sim2real_run.sh up 有报错，下面的预检会再查" ;;
  q) exit 0 ;;
esac
ensure_kp left || bad "KPNet 左腕实例不是 $KP"
bash "$HERE/kp_right.sh" up; ensure_kp right || bad "KPNet 右腕实例不是 $KP"
if bash "$HERE/pipeline_run.sh" --preflight --layout opposite 2>/dev/null | grep -q "EVA 客户端在运行"; then
  ask "EVA 在运行，会和框架抢着给机械臂发指令。" "s:停掉 EVA（bash robodojo/stop_stack.sh）" "c:先不停（每次全程开始前框架还会问）"
  [[ $REPLY == s ]] && bash "$HERE/stop_stack.sh"
fi
[[ $MODE == check ]] && { say "--check：到此为止。"; exit 0; }

# ---------------------------------------------------------------- 2. 逐个 layout
IFS=',' read -r -a LIST <<<"${ONLY:-$ORDER}"
say "== 2. 测试 ${#LIST[@]} 个 layout，每个 $REPEAT 次：${LIST[*]}"
for LID in "${LIST[@]}"; do
  [[ "$LID" =~ ^([0-9]|1[0-7])$ ]] || { bad "layout $LID 不在 0-17"; continue; }
  IFS='|' read -r PIPE ARM SX SY <<<"$(info "$LID")"
  if [[ "$EFF_INS" == kp_insert && $ARM == right ]] && ! grep -q "l2r_mode: mirror_world" "$HERE/configs/pipeline.yaml"; then warn "layout $LID（$PIPE）右手插，kp_insert 不支持，跳过"; continue; fi
  while (( $(done_count "$LID") < REPEAT )); do
    k=$(( $(done_count "$LID") + 1 ))
    echo; say "======== layout $LID（第 $k/$REPEAT 次）"
    show "$LID"
    ask "按上面摆好充电器和插排，两臂在 HOME。" "g:摆好了" "s:跳过这个 layout" "q:结束测试（之后出汇总）"
    [[ $REPLY == s ]] && break
    [[ $REPLY == q ]] && break 2
    # 服务可能被上一局退出时停掉：再核对一次
    ensure_kp "$ARM" || { bad "KPNet $ARM 实例不对，这个 layout 不能测"; ask "" "s:跳过" "q:结束"; [[ $REPLY == q ]] && break 2; break; }
    [[ $ARM == right ]] && bash "$HERE/kp_right.sh" up >/dev/null
    say "-- 预检（不动臂）"
    PF=$(bash "$HERE/pipeline_run.sh" --preflight --layout "$PIPE" ${INSERT:+--insert $INSERT} 2>&1); echo "$PF" | tail -6
    if ! echo "$PF" | grep -q "预检: 通过"; then
      if echo "$PF" | sed -n '/预检: 没通过/,$p' | tail -n +2 | grep -v "EVA 客户端在运行" | grep -q .; then
        ask "预检没通过（见上）。" "r:处理好了，重来这个 layout" "s:跳过" "q:结束"
        [[ $REPLY == r ]] && continue; [[ $REPLY == s ]] && break; break 2
      fi
    fi
    say "-- 锁定插排（不动臂：插入手的腕部相机，两臂在 HOME）"
    LK=$(bash "$HERE/pipeline_run.sh" --lock-check --layout "$PIPE" 2>&1); echo "$LK" | tail -4
    SEAT=$(echo "$LK" | grep -o "右数第二片中心 x [-0-9.]* / y [-+0-9.]*" | tail -1)
    if [[ -z "$SEAT" ]]; then
      ask "插排没锁上（插入手的腕部相机要看到至少 2 片）。" "r:挪一下插排，重来" "s:跳过" "q:结束"
      [[ $REPLY == r ]] && continue; [[ $REPLY == s ]] && break; break 2
    fi
    read -r LX LY <<<"$(echo "$SEAT" | sed -E 's/.*x ([-0-9.]+) \/ y ([-+0-9.]+)/\1 \2/')"
    D=$(python3 -c "import math,sys; a=[float(x) for x in sys.argv[1:]]; print(f'{math.hypot(a[0]*100-a[2], a[1]*100-a[3]):.1f}')" "$LX" "$LY" "$SX" "$SY")
    echo "  锁定的右数第二片 x $(python3 -c "print(f'{$LX*100:.1f}')") / y $(python3 -c "print(f'{$LY*100:+.1f}')") cm；表里 x $SX / y $SY cm；差 $D cm"
    if python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) > float(sys.argv[2]) else 1)" "$D" "$LOCK_TOL_CM"; then
      ask "插排和表里差 $D cm（> $LOCK_TOL_CM cm）。" "r:挪插排，重新锁" "c:就这样测（备注会写上偏差）" "s:跳过" "q:结束"
      case $REPLY in r) continue ;; s) break ;; q) break 2 ;; esac
    fi
    ask "开始全程（会动臂）：人站在急停旁。空格 / q 急停，h 停下并回零。" "r:录制并开始" "n:开始（不录制）" "s:跳过" "q:结束"
    case $REPLY in s) break ;; q) break 2 ;; esac
    REC_OPT=yes; [[ $REPLY == n ]] && REC_OPT=no
    BEFORE=$(wc -l <"$RUNS" 2>/dev/null || echo 0)
    bash "$HERE/pipeline_run.sh" --layout "$PIPE" --record "$REC_OPT" ${INSERT:+--insert $INSERT}
    AFTER=$(wc -l <"$RUNS" 2>/dev/null || echo 0)
    if (( AFTER > BEFORE )); then
      IFS='|' read -r OK OUT STOP DIR <<<"$(tail -1 "$RUNS" | python3 -c "import json,sys; r=json.load(sys.stdin); print('|'.join(['true' if r.get('success') else 'false', str(r.get('outcome') or ''), str(r.get('stopped_at') or ''), str(r.get('dir') or '')]))")"
    else
      OK=false; OUT="没开始"; STOP="预检/HOME"; DIR=""
    fi
    echo "  框架记录：success $OK，结果 ${OUT:-?}${STOP:+，停在 $STOP}"
    ask "人的判定（插进去了算成功）。" "a:同意框架记录" "y:改判成功" "x:改判失败" "d:这次不算（不记录，重跑）"
    JUDGE=framework
    case $REPLY in y) OK=true; JUDGE=human ;; x) OK=false; JUDGE=human ;; d) continue ;; esac
    read -r -p "  备注（可空，回车跳过）> " NOTE </dev/tty || NOTE=""
    python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) > float(sys.argv[2]) else 1)" "$D" "$LOCK_TOL_CM" && NOTE="插排偏 ${D} cm${NOTE:+；$NOTE}"
    record "$LID" "$PIPE" "$OK" "$OUT" "$STOP" "$DIR" "$NOTE" "$JUDGE"
    [[ $OK == true ]] && echo -e "  ${CG}layout $LID 成功${C0}" || echo -e "  ${CR}layout $LID 失败${C0}"
  done
done

# ---------------------------------------------------------------- 3. 汇总
echo; say "== 3. 汇总"
report "$SESSION" || true
echo "续跑：bash robodojo/real_test.sh --session $SESSION；只看汇总：bash robodojo/real_test.sh --report $SESSION"
