#!/usr/bin/env bash
# 全流程 sim2real：右手抓充电器 -> 交接 -> 左手对准、插入、松手 -> 两臂回 HOME
#   S1-S3: 仿真 pi05 学生 s13s-1600（student_rollout.py，服务 lzk5090:26520）
#          参数 = 2026-11-10 21:36 验证过的一组：重力下垂修正（--anchor command）+ 夹爪锁定 + 交接松手互锁
#   S4-S6: KPNet v3A + 标定 v3.1（kp_insert.py，服务 lzk5090:26530）
# 会让机械臂运动的步骤只能由站在机械臂旁、手放在急停上的人执行（Robodojo/CLAUDE.md）。
#
#   bash robodojo/sim2real_run.sh up       启动硬件节点（需要时自动回零）+ 学生服务 + KPNet 服务 + 两条隧道，并做检查
#   bash robodojo/sim2real_run.sh lock     不动臂：两臂在 HOME 时锁定插排位姿（左腕要能看到插排）
#   bash robodojo/sim2real_run.sh all      动臂：S1-S3（结束后保持不动）-> 右臂回 HOME -> 左手对准/插入/松手 -> 两臂回 HOME
#   bash robodojo/sim2real_run.sh s13 [student_rollout 选项]   动臂：只跑 S1-S3，结束后两臂停在原地
#   bash robodojo/sim2real_run.sh kp  [kp_insert 选项]         动臂：右臂回 HOME，然后左手对准/插入/松手（例如 --stop-after align）
#   bash robodojo/sim2real_run.sh home     动臂：两臂直线回 HOME（会先确认）
#   bash robodojo/sim2real_run.sh down     关闭隧道和两个服务，停硬件节点（两臂要在 HOME）
# 环境变量：STUDENT_OPTS（覆盖学生默认参数，见下）、S13_OPTS（在默认参数之后追加，例如 "--slow 4"）、KP_OPTS（传给 kp_insert）
set -euo pipefail
CMD="${1:-}"; [[ -n "$CMD" ]] || { sed -n '2,17p' "$0"; exit 2; }; shift || true
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"; cd "$ARX_REPO_DIR"
PY="$EVA_ENV_PREFIX/bin/python"
# 2026-11-10 21:36 验证过的学生参数（与 student_test.sh 相同）：
#   --anchor command：动作增量加在上一条指令上（该臂离指令 3 度以内时），重力下沉不会逐块累积
#   夹爪锁定（默认开）：指令二值化，< 0.5 立即闭合，> 0.8 连续 3 步才张开，闭合后至少保持 15 步
#   交接互锁：夹爪距离 15 cm 以内、另一只手没夹住（开口 0.3-0.5 之外）时，持物手不许张开
#   （11-11 T001：上限由 0.6 改为 0.5，接收手夹到给出手手指时开口 0.52-0.67）
#   交接防重叠（handover_guard.py，默认开，--no-handover-guard 关闭）：接收手指尖离给出手夹爪平面 < 2 cm 的指令
#   沿给出手 z 轴推开；实测 < 1.7 cm 时不合拢；夹到对方手指（开口 0.5-0.8）时张开重抓，最多 3 次
STUDENT_OPTS="${STUDENT_OPTS:---anchor command --anchor-tol-deg 3 --grip-min-closed 15 --grip-open-confirm 3 --handover-zone-m 0.15 --hold-band 0.3 0.5}"
S13_OPTS="${S13_OPTS:-}"; KP_OPTS="${KP_OPTS:-}"
say() { printf '\033[1;36m[sim2real]\033[0m %s\n' "$*"; }
pause() { read -r -p "$(printf '\033[1;33m[sim2real]\033[0m %s 回车继续 / Ctrl-C 退出 ' "$*")" _; }

s13() {
  say "S1-S3（学生策略）：右手抓起 -> 搬运 -> 交接给左手。结束后两臂停在原地，不退回。"
  say "学生参数: $STUDENT_OPTS $S13_OPTS $*"
  bash "$HERE/student_test.sh" check
  # shellcheck disable=SC2086
  "$PY" "$HERE/student_rollout.py" --stop-after S3 --hold-at-end $STUDENT_OPTS $S13_OPTS "$@"
}
kp() {
  say "S4-S6（KPNet）：右臂张开回 HOME -> 左手对准目标插孔 -> 插入 -> 松手 -> 抬起"
  # shellcheck disable=SC2086
  "$PY" "$HERE/kp_insert.py" --right-away $KP_OPTS "$@"
}

case "$CMD" in
  up)
    bash "$HERE/student_test.sh" up
    bash "$HERE/kp_test.sh" up
    say "全部就绪。下一步: bash robodojo/sim2real_run.sh lock" ;;
  lock) bash "$HERE/kp_test.sh" lock "$@" ;;
  s13) s13 "$@" ;;
  kp) kp "$@" ;;
  home) bash "$HERE/student_test.sh" direct-home "$@" ;;
  all)
    bash "$HERE/kp_test.sh" up >/dev/null
    [[ -f "$ROBODOJO_RUN_DIR/kp_strip.json" ]] || { say "还没有锁定插排，先运行: bash robodojo/sim2real_run.sh lock"; exit 2; }
    say "确认: 1.5 m 内无人；急停在手边；充电器在右手抓取位置；插排没有挪动（挪过就重新 lock）。"
    pause "开始 S1-S3"
    if s13 "$@"; then
      say "S1-S3 完成，左手已接住充电器。"
    else
      rc=$?; say "S1-S3 没有到达 S3（退出码 $rc）。两臂停在原地。处理后可以单独运行: bash robodojo/sim2real_run.sh kp 或 home"; exit $rc
    fi
    pause "开始 S4-S6（右臂先回 HOME）"
    if kp; then say "S4-S6 完成。"; else say "S4-S6 未完成（左臂停在原地）。"; fi
    pause "两臂回 HOME（会再确认一次；如果充电器还在夹爪里，先用手取下）"
    bash "$HERE/student_test.sh" direct-home ;;
  down)
    bash "$HERE/kp_test.sh" down || true
    bash "$HERE/student_test.sh" down ;;
  *) sed -n '2,17p' "$0"; exit 2 ;;
esac
