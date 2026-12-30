#!/usr/bin/env bash
# 把已采数据对齐到当前标定（2026-11-11 kin_v3.1）。franka 上运行；数值计算在 shanghai_2 上做。
#   bash robodojo/align_datasets.sh          只打印计划（EVA 运行时也可以）
#   bash robodojo/align_datasets.sh --apply  执行（必须先停 EVA: bash robodojo/stop_stack.sh；硬件节点可以不停）
# 1. 标定条目移出任务数据集，存到相邻的 ArxX5_Calibration_v1/raw（重新编号 0..6，episodes.jsonl 里有 migrated_from）
#      PlugCharger 208 209 228 229（11-10 的笔记本屏幕棋盘格）、InsertKey 118 119 120（11-11 的打印棋盘格）
# 2. 三个数据集的 observations.state.eef / action.eef 按修正零位的 FK 从 qpos 重算（qpos、图像不变），
#    统计量重算，episodes.jsonl 增加 kinematics / cam_high_setup 字段，meta/calibration.json 写入全部标定。
# 原文件全部归档到 robodojo/data/archive/<时间>_zero_correction_v3.1/，不删除任何东西。
set -euo pipefail
APPLY="${1:-}"
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
B="$HERE/data/collection/x5_vr"
CAL="$B/ArxX5_Calibration_v1/raw"
TASK="Static chessboard calibration: wrist cameras, joint zeros, head camera (not a manipulation task)."
S2=/mnt/home/lizekai/physrsi_real
say() { printf '\033[1;36m[align]\033[0m %s\n' "$*"; }
eva_up() { pgrep -f 'bin/eva --config' >/dev/null 2>&1; }

if [[ "$APPLY" == "--apply" ]] && eva_up; then
  say "EVA 在运行（录制器在内存里缓存了条目编号）。先停: bash robodojo/stop_stack.sh"; exit 2
fi

# ---- 1. 移出标定条目
if [[ -f "$CAL/meta/episodes.jsonl" ]]; then
  say "标定数据集已存在 ($(wc -l <"$CAL/meta/episodes.jsonl") 条)，跳过移动"
else
  python "$HERE/move_episodes.py" "$B/ArxX5_PlugCharger_PowerStrip_v1/raw" "$CAL" --episodes 208,209,228,229 --task "$TASK" ${APPLY:+--apply}
  if [[ -n "$APPLY" ]]; then
    python "$HERE/move_episodes.py" "$B/ArxX5_InsertKey_v1/raw" "$CAL" --episodes 118,119,120 --task "$TASK" --apply
  else
    say "(预演) 之后 InsertKey 118,119,120 -> $CAL"
  fi
fi
[[ "$APPLY" == "--apply" ]] || { say "预演结束。执行: bash robodojo/align_datasets.sh --apply"; exit 0; }

# ---- 2. eef 按修正零位重算
K=$(mktemp /tmp/.kh_XXXXXX); trap 'rm -f "$K"' EXIT
echo "10.1.0.15 ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIB6gvDLHutzFf3sLvNxlWx3vcD4WBSl0bF1OFpDXcjAk" >"$K"
SSH=(ssh -i "$HOME/.ssh/robodojo" -o BatchMode=yes -o UserKnownHostsFile="$K" -o StrictHostKeyChecking=yes root@10.1.0.15)
ARCH="$HERE/data/archive/$(date +%Y%m%d_%H%M%S)_zero_correction_v3.1"
for name in ArxX5_PlugCharger_PowerStrip_v1 ArxX5_InsertKey_v1 ArxX5_Calibration_v1; do
  R="$B/$name/raw"; [[ -d "$R/data" ]] || continue
  say "$name: 上传 parquet + meta -> shanghai_2，重算 eef"
  STG="$B/.align_staging_$name"; rm -rf "$STG"; mkdir -p "$STG"
  (cd "$R" && nice -n 19 ionice -c3 tar c data meta) | "${SSH[@]}" "set -e; W=$S2/data/align_run/$name; rm -rf \$W; mkdir -p \$W/src/raw; tar x -C \$W/src/raw;
      cd $S2 && python3 code/align_eef.py \$W/src/raw \$W/out/raw calib/kin_v3.1.json calib/calibration_v3.1.json 1>&2; tar c -C \$W/out/raw data meta" \
    | tar x -C "$STG"
  n_old=$(find "$R/data" -name 'episode_*.parquet' | wc -l); n_new=$(find "$STG/data" -name 'episode_*.parquet' | wc -l)
  [[ "$n_old" == "$n_new" ]] || { say "条目数不一致 ($n_old vs $n_new)，不替换。临时目录: $STG"; exit 1; }
  mkdir -p "$ARCH/$name"
  mv "$R/data" "$ARCH/$name/data"; cp -a "$R/meta" "$ARCH/$name/meta"
  mv "$STG/data" "$R/data"
  for f in episodes.jsonl episodes_stats.jsonl stats.json calibration.json zero_correction_report.json; do cp "$STG/meta/$f" "$R/meta/$f"; done
  rm -rf "$STG"
  say "$name: 完成（$n_new 条；原文件在 $ARCH/$name）"
done
say "全部完成。原文件归档: $ARCH"
