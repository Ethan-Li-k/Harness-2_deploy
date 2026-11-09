#!/usr/bin/env bash
# The real PICO teleop with the full-chain diagnosis logs (PICO frames -> retarget -> IK stages
# -> measured joints). It starts nothing by itself: it prepares the log directory, writes
# meta.json (git version, dirty-tree hash, the resolved teleop config, clocks), then execs
# robodojo/start_real.sh. Only a person standing at the arms runs it, with the same
# preconditions as start_real.sh (both arms at HOME, 1.5 m around them clear).
#
#   bash robodojo/record_chain.sh [TAG] [slow]                 default config (rec-home-v2: x5_vr.py)
#   EVA_CONFIG=robodojo/configs/x5_vr_steady.py bash robodojo/record_chain.sh steady
#
# Logs: robodojo/logs/chain/<YYYYmmdd_HHMMSS>_<TAG>/  (vr_raw_*, vr_pose_*, arm_*, meta.json).
# Afterwards:  python tools/vr_chain_report.py <that dir> [--raw-episodes <collection raw dir>]
# Record the alignment (approach + hole alignment) in one run, grip and release as you normally do.
set -euo pipefail
TAG="${1:-rec-home-v2}"
[[ "$TAG" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "TAG may only contain letters, digits, . _ -" >&2; exit 2; }
shift || true
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/env.sh"
cd "$ARX_REPO_DIR"
export VR_POSE_LOG_DIR="$ROBODOJO_LOG_DIR/chain/$(date +%Y%m%d_%H%M%S)_${TAG}"
mkdir -p "$VR_POSE_LOG_DIR"
python "$ARX_REPO_DIR/tools/vr_chain_meta.py" "$VR_POSE_LOG_DIR" --tag "$TAG" \
  || echo "[record_chain] meta.json could not be written (logging continues)" >&2
printf '[record_chain] logging to %s\n' "$VR_POSE_LOG_DIR"
exec bash "$ROBODOJO_DIR/start_real.sh" "$@"
