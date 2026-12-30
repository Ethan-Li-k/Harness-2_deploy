#!/usr/bin/env bash
# 全程真机测试（T016，omen/claude/fbbff244，2026-11-11）：S1-S3 学生（S1 中线约束 T016 + 交接防重叠 T001，可选夹正 T002）
#   -> S4-S6 KPNet（kp_insert.py，默认分 approach / align / 插入松手三段）-> 两臂回 HOME。每段之间人工确认，每段结束打印摘要。
# 会让机械臂运动的命令只能由站在机械臂旁、手放在急停上的人执行。
#
#   bash robodojo/full_test.sh check          只读：节点在 HOME、学生服务、KPNet、插排锁定是否够新，
#                                             学生 dry-run 一次（不发指令）确认各约束已开启
#   bash robodojo/full_test.sh lock           不动臂：两臂在 HOME 时锁定插排（= sim2real_run.sh lock；挪过插排必须重做）
#   bash robodojo/full_test.sh run [学生选项]  动臂：check -> S1-S3 -> KP 分段 -> 回 HOME
#   bash robodojo/full_test.sh report [--strip] [--rollout DIR] [--kp DIR ...]   只读：摘要（不带参数 = 最近一次）
#
# 环境变量
#   UPRIGHT=1       S1-S3 加 --upright-grasp（T002：交接时转右手把充电器夹正；还没上机验证过，默认关）
#   KP_STAGES       默认 "approach align release"（三段，每段之间确认）；"release" = 一次跑完 S4-S6
#   STUDENT_OPTS / S13_OPTS / KP_OPTS   含义同 sim2real_run.sh
#   ALLOW_NO_S1=1   预检时 S1 中线约束没开也继续（默认停下）
set -euo pipefail
CMD="${1:-}"; [[ -n "$CMD" ]] || { sed -n '2,17p' "$0"; exit 2; }; shift || true
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"; cd "$ARX_REPO_DIR"
mkdir -p "$ROBODOJO_RUN_DIR" "$ROBODOJO_LOG_DIR"
PY="$EVA_ENV_PREFIX/bin/python"
ROLLOUT="$HERE/student_rollout.py"; KPI="$HERE/kp_insert.py"; REPORT="$HERE/full_test_report.py"
# 与 sim2real_run.sh / student_test.sh 相同的学生默认参数（2026-11-10 21:36 验证过，11-11 T001 收紧 hold band）
STUDENT_OPTS="${STUDENT_OPTS:---anchor command --anchor-tol-deg 3 --grip-min-closed 15 --grip-open-confirm 3 --handover-zone-m 0.15 --hold-band 0.3 0.5}"
S13_OPTS="${S13_OPTS:-}"; KP_OPTS="${KP_OPTS:-}"
[[ "${UPRIGHT:-0}" == 1 ]] && S13_OPTS="$S13_OPTS --upright-grasp"
KP_STAGES="${KP_STAGES:-approach align release}"
STRIP_MAX_MIN=90          # kp_insert 拒绝 120 分钟以前的锁定；留出 S1-S3 的时间
STRIP_X_WARN=0.36         # T003：插孔 x 应在 0.32-0.34 m（示教插入时 link6 x 0.27-0.38）
LOG=""
say() { printf '\033[1;36m[full_test]\033[0m %s\n' "$*"; [[ -z "$LOG" ]] || printf '%s %s\n' "$(date +%T)" "$*" >>"$LOG"; }
die() { printf '\033[1;31m[full_test] 停止: %s\033[0m\n' "$*" >&2; [[ -z "$LOG" ]] || printf '%s 停止: %s\n' "$(date +%T)" "$*" >>"$LOG"; exit 1; }
pause() { read -r -p "$(printf '\033[1;33m[full_test]\033[0m %s 回车继续 / Ctrl-C 退出 ' "$*")" _; }
latest() { ls -1d "$HERE/data/$1"/[0-9]*_[0-9]* 2>/dev/null | tail -1; }
report() { if [[ -n "$LOG" ]]; then "$PY" "$REPORT" "$@" | tee -a "$LOG"; else "$PY" "$REPORT" "$@"; fi; }

strip_check() {   # 返回 0 = 可用；打印位置；太旧/缺失则停
  local out; out="$("$PY" - "$ROBODOJO_RUN_DIR/kp_strip.json" "$STRIP_MAX_MIN" "$STRIP_X_WARN" <<'EOF'
import json, sys, time
from pathlib import Path
f, max_min, x_warn = Path(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
if not f.is_file():
    print("MISSING"); sys.exit()
s = json.loads(f.read_text()); age = (time.time() - s["t"]) / 60; x = s["T"][0][3]
print(("OLD" if age > max_min else ("FAR" if x > x_warn else "OK")) + f" {age:.0f} {x:.3f} {s['T'][1][3]:.3f}")
EOF
)"
  set -- $out
  case "$1" in
    MISSING) die "插排还没锁定：两臂在 HOME 时运行 bash robodojo/full_test.sh lock" ;;
    OLD) die "插排锁定是 $2 分钟前的（kp_insert 只认 120 分钟内，这里要求 ≤ $STRIP_MAX_MIN）：bash robodojo/full_test.sh lock" ;;
    FAR) say "插排锁定 $2 分钟前，插孔 x = $3 m、y = $4 m"
         say "注意: x > $STRIP_X_WARN m，插排还没往前挪（T003，建议 0.32-0.34 m）。KP 阶段可能够不到；挪完要重新 lock。"
         return 2 ;;
    OK) say "插排锁定 $2 分钟前，插孔 x = $3 m、y = $4 m" ;;
  esac
}

preflight() {   # 只读
  say "== 预检（只读，不动臂）"
  bash "$HERE/student_test.sh" check || die "学生侧检查没通过（见上）"
  if [[ "$CMD" == run ]]; then bash "$HERE/kp_test.sh" up >/dev/null || die "KPNet 服务起不来: bash robodojo/kp_test.sh up"
  else curl -s -m 3 http://127.0.0.1:26530/ | grep -q '"ready": true' || die "KPNet 服务不可达: bash robodojo/sim2real_run.sh up"; fi
  say "KPNet 服务就绪"
  local rc=0; strip_check || rc=$?
  [[ -f "$HERE/s1_midline.py" ]] || die "缺 robodojo/s1_midline.py（T016）"
  say "学生 dry-run 一次，确认约束开启（不发指令）: $STUDENT_OPTS $S13_OPTS $*"
  local tmp; tmp="$(mktemp)"
  # shellcheck disable=SC2086
  "$PY" "$ROLLOUT" --dry-run --dry-inferences 1 --stop-after S3 $STUDENT_OPTS $S13_OPTS "$@" 2>&1 | tee "$tmp" \
    || { rm -f "$tmp"; die "dry-run 失败（见上）"; }
  local ok=1
  if grep -q "^S1 midline guard on" "$tmp"; then say "S1 中线约束: 开"
  elif [[ "${ALLOW_NO_S1:-0}" == 1 ]]; then say "S1 中线约束: 没开（ALLOW_NO_S1=1，继续）"
  else ok=0; say "S1 中线约束没开: $(grep -m1 'S1 midline guard' "$tmp" || echo '没有相关输出')"; fi
  grep -q "^handover guard on" "$tmp" && say "交接防重叠 T001: 开" || say "交接防重叠 T001: 没开（$(grep -m1 'handover guard' "$tmp" || echo 无输出)）"
  if [[ "${UPRIGHT:-0}" == 1 ]]; then
    grep -q "^upright grasp on" "$tmp" && say "交接夹正 T002: 开" || { ok=0; say "交接夹正 T002 没开: $(grep -m1 'upright grasp' "$tmp" || echo 无输出)"; }
  else say "交接夹正 T002: 关（UPRIGHT=1 打开）"; fi
  rm -f "$tmp"
  (( ok == 1 )) || die "约束没有按要求开启（见上）"
  return $rc
}

case "$CMD" in
  check) rc=0; preflight "$@" || rc=$?; (( rc == 0 )) && say "预检通过" || say "预检通过，但有提醒（见上）" ;;
  lock)
    bash "$HERE/kp_test.sh" up >/dev/null
    bash "$HERE/sim2real_run.sh" lock "$@"
    strip_check || true ;;
  report)
    if [[ $# -eq 0 ]]; then
      r=""; for d in $(ls -1d "$HERE"/data/student_rollout/[0-9]*_[0-9]* | tail -20 | sort -r); do
        grep -q '"kind": "result"' "$d/events.jsonl" 2>/dev/null && { r="$d"; break; }; done
      k="$(latest kp_insert)"
      "$PY" "$REPORT" --strip ${r:+--rollout "$r"} ${k:+--kp "$k"}
    else "$PY" "$REPORT" "$@"; fi ;;
  run)
    LOG="$ROBODOJO_LOG_DIR/full_test_$(date +%Y%m%d_%H%M%S).txt"
    say "全程测试开始，摘要记录在 $LOG"
    say "学生参数: $STUDENT_OPTS $S13_OPTS $*；KP 分段: $KP_STAGES；KP_OPTS: ${KP_OPTS:-无}"
    rc=0; preflight "$@" || rc=$?
    (( rc == 2 )) && pause "插排位置有提醒（见上），仍然继续"
    say "确认: 1.5 m 内无人；急停在手边、手放在急停上；充电器平放、插脚朝机器人、在右手抓取位置；插排锁定后没挪过。"
    pause "开始 S1-S3（右手抓起 -> 搬运 -> 交给左手；结束后两臂停在原地）"
    t0="$(date +%Y%m%d_%H%M%S)"
    set +e
    # shellcheck disable=SC2086
    "$PY" "$ROLLOUT" --stop-after S3 --hold-at-end $STUDENT_OPTS $S13_OPTS "$@"; rc=$?
    set -e
    R="$(latest student_rollout)"
    if [[ -n "$R" && ! "$(basename "$R")" < "$t0" ]]; then report --rollout "$R"; else R=""; fi
    if (( rc != 0 )); then
      say "S1-S3 没有到达 S3（退出码 $rc），两臂停在原地。"
      say "处理办法: 交接后用 bash robodojo/student_test.sh direct-home；S1/S2 中途用 bash robodojo/student_test.sh back（原路退回）"
      exit "$rc"
    fi
    say "S1-S3 完成，左手已接住充电器。"
    first=1; kp_ok=1; KPS=()
    for st in $KP_STAGES; do
      case "$st" in approach) what="右臂回 HOME，左手移到插孔上方 35 mm" ;; align) what="精对准（10 mm 高，< 1 mm / 1.5 度）" ;;
                    insert) what="插入（到接触或插到位）" ;; release) what="插入 -> 松手 -> 抬起 6 cm（S4-S6 剩余全部）" ;;
                    *) die "KP_STAGES 只能是 approach / align / insert / release: $st" ;; esac
      pause "KP 段 $st: $what"
      t0="$(date +%Y%m%d_%H%M%S)"
      opts="--stop-after $st"; (( first == 1 )) && opts="--right-away $opts"; first=0
      set +e
      # shellcheck disable=SC2086
      "$PY" "$KPI" $opts $KP_OPTS; rc=$?
      set -e
      K="$(latest kp_insert)"
      if [[ -n "$K" && ! "$(basename "$K")" < "$t0" ]]; then KPS+=("$K"); report --kp "$K"; fi
      if (( rc != 0 )); then kp_ok=0; say "KP 段 $st 没有完成（退出码 $rc），左臂停在原地。"; break; fi
      say "KP 段 $st 完成。"
    done
    (( kp_ok == 1 )) && say "S4-S6 完成。" || say "S4-S6 未完成。可以先看摘要，再决定回 HOME。"
    pause "两臂回 HOME（direct-home 会再确认一次；如果充电器还在夹爪里，先用手取下）"
    bash "$HERE/student_test.sh" direct-home || say "回 HOME 没有完成，见上"
    say "== 全程结束。S1-S3: ${R:-?}；KP: ${KPS[*]:-无}；摘要: $LOG"
    say "请把这一行发到总线 T016/T004（或直接告诉 OMEN 的 agent），我从合拢后的图像核对抓取位置。" ;;
  *) sed -n '2,17p' "$0"; exit 2 ;;
esac
