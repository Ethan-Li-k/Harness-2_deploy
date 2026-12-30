#!/usr/bin/env bash
# T022 统一框架：固定阶段状态机（S1-S3 学生 -> S4-S6 Astra），四种布局。说明见 robodojo/pipeline/run.py 开头。
#   bash robodojo/pipeline_run.sh --plan [--layout L]      不连机器人：打印阶段序列和组件
#   bash robodojo/pipeline_run.sh --preflight [--layout L] 只读预检（不动臂）
#   bash robodojo/pipeline_run.sh --check-agent            Codex 握手（S4-S6 的工具表；不发 turn、不连臂）
#   bash robodojo/pipeline_run.sh --lock-check --layout L  不动臂：用插入手的腕部相机锁定插排，打印目标插座坐标（两臂在 HOME）
#   bash robodojo/pipeline_run.sh [--layout L] [--insert astra|kp_insert]   会动臂（人在急停旁）
#   L = opposite / mirror / same_left / same_right（默认读 configs/pipeline.yaml）
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"; cd "$ARX_REPO_DIR"
exec "$EVA_ENV_PREFIX/bin/python" "$HERE/pipeline_run.py" "$@"
