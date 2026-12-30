#!/usr/bin/env bash
# Export the plug_in_charger raw collection (never modified) as three named copies:
#
#   <dest>/plug_<DATE>_p1_simzero_v30/     project 1 (plug spec v1): official sim joint zero, LeRobot v3.0
#   <dest>/plug_<DATE>_p2_rawzero_v21/     project 2 (EXACT spec v1): real controller zero (what EVA reads / sends), v2.1
#   <dest>/plug_<DATE>_p2_simzero_v21/     project 2, sim zero - only if their deployment turns out to need it
#
# The name says what it is: project, joint zero, format. Every copy carries export_manifest.json with the
# sha256 fingerprint of the raw it came from. Re-running with new raw data or fixed export code just
# makes new dated copies; raw is only ever read (the exporter refuses an output inside it).
#
#   bash robodojo/export_all.sh <raw dir> <dest dir> [DATE] [-- extra export_plug.py args, e.g. --operator NAME --layouts 3=A]
set -euo pipefail
RAW="${1:?usage: $0 <raw dir> <dest dir> [DATE] [-- export args]}"; DEST="${2:?usage: $0 <raw dir> <dest dir> [DATE] [-- export args]}"
shift 2
DATE="$(date +%Y%m%d)"
if [[ $# -gt 0 && "$1" != "--" ]]; then DATE="$1"; shift; fi
[[ "${1:-}" == "--" ]] && shift
ROBODOJO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PY="${EXPORT_PYTHON:-$HOME/anaconda3/envs/lerobot044/bin/python}"
# 导出会读写数 GB 的视频和 parquet,并重新编码视频,和机械臂控制/录制抢磁盘与 CPU(2026-11-08 我在栈运行时
# 做导出,最大控制 tick 曾从 15~27 ms 升到 104 ms)。因此栈在运行时默认拒绝;先停栈(两臂回 HOME 后
# bash robodojo/stop_real.sh),或明确承担风险: FORCE_LIVE=1。
live="$(pgrep -af 'examples/hardware/arx_x5/node.py|/bin/eva --config' || true)"
if [[ -n "$live" && "${FORCE_LIVE:-0}" != 1 ]]; then
  printf '[export_all] 拒绝: 硬件节点/EVA 还在运行,导出可能拖慢机械臂控制。先停栈,或 FORCE_LIVE=1 强制。\n%s\n' "$live" >&2
  exit 1
fi
mkdir -p "$DEST"
run() { # <name> <profile> [zero]
  local name="plug_${DATE}_$1" profile="$2" zero="${3:-}"
  shift 3
  printf '[export_all] %s\n' "$name"
  PYTHONNOUSERSITE=1 "$PY" -I "$ROBODOJO_DIR/export_plug.py" "$RAW" "$DEST/$name" --profile "$profile" ${zero:+--zero "$zero"} "$@"
}
run p1_simzero_v30 p1 "" "$@"
run p2_rawzero_v21 p2 raw "$@"
run p2_simzero_v21 p2 sim "$@"
printf '[export_all] done: %s\n' "$DEST"
