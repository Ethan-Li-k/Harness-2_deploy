#!/usr/bin/env bash
# T024 InsertKey 真机：上机前的全部准备，一条命令跑完（人站在急停旁运行）。
#   bash robodojo/insertkey_prep.sh [--kp r2|r3] [--placement s0_L4] [--regrip]
# 依次：
#   0 franka 内存          1 EVA（在跑就问要不要停）     2 硬件节点（没在跑就启动；不在零位的臂会自动慢速回零）
#   3 学生服务 + 隧道（T030：真机微调 ft 26543 + 仿真 26540）  4 KPNet 服务 + 隧道（默认 r2） 5 夹爪刻度（2026-11-14 起默认不量：学生模型已能理解钥匙厚度；要量加 --regrip，只动夹爪）
#   6 预检（只读，必须全过） 7 给了 --placement 时：dry-run（不动臂：可达检查、学生各推理一次、KPNet）
# 结果写到 robodojo/run/insertkey_kp.args 和 insertkey_grip.args，insertkey_real.sh 每次运行自动带上。
# 会动的只有：第 2 步硬件节点启动时的自动回零、--regrip 时第 5 步夹爪开合。其余步骤只读。
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"; cd "$ARX_REPO_DIR"
umask 077
mkdir -p "$ROBODOJO_RUN_DIR" "$ROBODOJO_LOG_DIR"
PY="$EVA_ENV_PREFIX/bin/python"
KP=r2; PLACEMENT=""; REGRIP=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --kp) KP="$2"; shift 2 ;;
    --placement) PLACEMENT="$2"; shift 2 ;;
    --regrip) REGRIP=1; shift ;;
    --skip-grip) shift ;;   # 旧参数，现在默认就跳过
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "不认识的参数 $1"; sed -n '2,10p' "$0"; exit 2 ;;
  esac
done
KP_ARGS="$ROBODOJO_RUN_DIR/insertkey_kp.args"; GRIP_ARGS="$ROBODOJO_RUN_DIR/insertkey_grip.args"
HW_PID_FILE="$ROBODOJO_RUN_DIR/hardware.pid"
say() { printf '\033[1;36m[ik_prep]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[ik_prep]\033[0m %s\n' "$*"; }
die() { printf '\033[1;31m[ik_prep] 停止：\033[0m%s\n' "$*" >&2; exit 1; }
ask() { local a; read -r -p "$(printf '\033[1;33m[ik_prep]\033[0m %s ' "$1")" a; echo "${a:-$2}"; }
eva_up() { pgrep -f '^([^ ]*python[^ ]* )?([^ ]*/bin/)?eva --config' >/dev/null 2>&1; }
node_up() { pgrep -f 'examples/hardware/arx_x5/node.py' >/dev/null 2>&1; }
running() { [[ -f "$ROBODOJO_RUN_DIR/$1.pid" ]] && kill -0 "$(cat "$ROBODOJO_RUN_DIR/$1.pid")" 2>/dev/null; }

say "== 0 franka 内存"
free -h | sed -n '1,2p'
avail_gb=$(free -g | awk '/^Mem:/{print $7}')
(( avail_gb >= 8 )) || die "可用内存只有 ${avail_gb} GB（< 8 GB），先查是谁占的"

say "== 1 EVA"
if eva_up || running eva || running webxr; then
  [[ "$(ask 'EVA / WebXR 在运行，会和框架抢着给臂发指令。现在停掉？[Y/n]' y)" =~ ^[Yy]$ ]] || die "EVA 没停，框架不能跑"
  bash "$HERE/stop_stack.sh"
  sleep 1; eva_up && die "EVA 还在运行，手动停掉再来"
fi
say "EVA 没在运行"

say "== 2 硬件节点"
if node_up; then
  say "硬件节点已在运行"
else
  warn "硬件节点没在运行。启动时会自检、连接两臂；不在零位的臂会自动慢速回零。"
  [[ "$(ask '人在急停旁、两臂周围无人无障碍物？启动 [y/N]' n)" =~ ^[Yy]$ ]] || die "没有启动硬件节点"
  console="$ROBODOJO_RUN_DIR/hardware.console"; rm -f "$HW_PID_FILE"; : >"$console"
  # 与 start_real.sh / student_test.sh 相同的启动方式：独立会话、默认 SIGINT（stop_real.sh 能正常关）
  setsid python -c 'import os, signal, sys
for s in (signal.SIGINT, signal.SIGQUIT):
    signal.signal(s, signal.SIG_DFL)
os.execvp(sys.argv[1], sys.argv[1:])' bash "$HERE/run_hardware.sh" >>"$console" 2>&1 </dev/null &
  pid=$!; echo "$pid" >"$HW_PID_FILE"
  tail -n +1 -F "$console" 2>/dev/null & tail_pid=$!
  if ! python "$HERE/preflight.py" wait-node "$pid"; then
    kill "$tail_pid" 2>/dev/null || true
    kill -0 "$pid" 2>/dev/null && die "硬件节点仍在运行并保持两臂。先托住两臂再: bash robodojo/stop_real.sh --force"
    rm -f "$HW_PID_FILE"
    die "硬件节点没有启动成功（见上方输出、robodojo/logs/hardware.log；只读诊断 bash robodojo/check_hw.sh）"
  fi
  kill "$tail_pid" 2>/dev/null || true; wait "$tail_pid" 2>/dev/null || true
  say "硬件节点就绪：两臂在零位保持（pid $pid）"
fi

say "== 3 学生服务（A2 / A3）：左手给出 = 真机微调 ft（26543，T030），右手给出 = 仿真 a2 / a3（26540）"
bash "$HERE/ik_student.sh" up | tail -1 | cut -c1-200
bash "$HERE/ik_student_ft.sh" up | tail -1 | cut -c1-200

say "== 4 KPNet 服务（$KP）"
bash "$HERE/ik_kp.sh" up "$KP" | grep -v '^\[ik_kp\] 注意' | tail -1
model="$(curl -s -m 3 http://127.0.0.1:${IK_KP_PORT:-26542}/ | sed -n 's/.*"model": "\([^"]*\)".*/\1/p')"
[[ -n "$model" ]] || die "KPNet 服务不可达"
echo "--set components.kpnet.expect=$(basename "$model")" >"$KP_ARGS"
say "KPNet = $(basename "$model")（已写入 $KP_ARGS）"

say "== 5 夹爪刻度"
grip_from_json() {  # 最近一次 --grip-calib 的结果 -> --set 行（两只手：hold_band 取并集、key_reading 取平均）
  local j; j="$(ls -td robodojo/data/insertkey/*_gripcalib 2>/dev/null | head -1)/grip_calib.json"
  [[ -f "$j" ]] || return 1
  "$PY" - "$j" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
out = []
for name, v in d.items():   # 每只手单独一套（两只手夹同一把钥匙的读数差近 3 倍）
    r = v.get("readings", {})
    print(f"# {name}: readings {r} {v.get('error', '')}", file=sys.stderr)
    if "suggest" in v:
        lo, hi = v["suggest"]["hold_band"]; kr = v["suggest"]["key_reading"]
    elif "empty" in r and "key" in r and r["empty"] < r["key"]:   # 横夹跳过：上限用默认 0.30
        lo, hi, kr = round((r["empty"] + r["key"]) / 2, 4), 0.30, round(r["key"], 4)
    else:
        continue
    out.append(f"--set components.gripper.{name}.hold_band=[{lo},{hi}] --set components.gripper.{name}.key_reading={kr}")
if not out:
    sys.exit(1)
print(" ".join(out))
PY
}
# 2026-11-14：学生模型已能理解钥匙厚度，任务开始前不再量夹爪刻度（不再提示）；要量显式加 --regrip。
if (( REGRIP )); then
  warn "量夹爪刻度（只动夹爪，两臂保持不动）：每只手依次 空闭 / 平夹钥匙 / 横夹钥匙，按屏幕提示放钥匙、按 c（横夹可按 s 跳过）。"
  bash "$HERE/insertkey_run.sh" --grip-calib --arm both
  if line="$(grip_from_json)"; then
    echo "$line" >"$GRIP_ARGS"; say "夹爪刻度：$line（已写入 $GRIP_ARGS）"
  else
    die "夹爪刻度没量成（读数顺序不对或中途退出），重跑: bash robodojo/insertkey_prep.sh --regrip"
  fi
elif [[ -s "$GRIP_ARGS" ]]; then
  say "不量夹爪刻度，沿用上次量的：$(cat "$GRIP_ARGS")（重量加 --regrip）"
else
  say "不量夹爪刻度，用配置默认值（左 key 0.021 下限 0.010，右 key 0.058 下限 0.035；要量加 --regrip）"
fi

EXTRA=(); for f in "$KP_ARGS" "$GRIP_ARGS"; do [[ -s "$f" ]] && read -r -a a <"$f" && EXTRA+=("${a[@]}"); done

say "== 6 预检（只读）"
bash "$HERE/insertkey_run.sh" --preflight "${EXTRA[@]}" || die "预检没过，按上面打 ✘ 的项处理后重跑本脚本（已完成的步骤会跳过）"

if [[ -n "$PLACEMENT" ]]; then
  say "== 7 dry-run $PLACEMENT（不动臂）"
  bash "$HERE/insertkey_run.sh" --dry-run --placement "$PLACEMENT" "${EXTRA[@]}"
fi

say "准备完成。下一步（会动臂，人在急停旁）："
echo "    bash robodojo/insertkey_real.sh --list                 # 看摆放（默认只列右手接收 = 有 KPNet 的）"
echo "    bash robodojo/insertkey_real.sh s0_L4 --stop-after a2  # 第一次建议分段：a2 → a3 → 全程"
echo "    bash robodojo/insertkey_real.sh s0_L4                  # 全程"
