#!/usr/bin/env bash
# 同侧全程自动真机测试（T021）：先把充电器搬到另一侧，再跑异侧整条链。说明见 robodojo/sameside_run.py 开头。
#   bash robodojo/sameside_run.sh left           充电器和插排都在左
#   bash robodojo/sameside_run.sh right          充电器和插排都在右
#   bash robodojo/sameside_run.sh left|right --check   不动臂：锁定插排、打印目标插座坐标
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"; cd "$ARX_REPO_DIR"
exec "$EVA_ENV_PREFIX/bin/python" "$HERE/sameside_run.py" "$@"
