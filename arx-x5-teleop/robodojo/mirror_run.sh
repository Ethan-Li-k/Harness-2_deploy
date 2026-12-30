#!/usr/bin/env bash
# 镜像全程自动真机测试（T020）：充电器在左、插排在右（平移、方向不变）；左手抓 -> 交给右手 -> 右手插"右数第二片"（和原来同一个插座）。
#   bash robodojo/mirror_run.sh           说明见 robodojo/mirror_run.py 开头；正常方向仍用 auto_run.sh
#   bash robodojo/mirror_run.sh --check   不动臂：摆插排时确认右腕看到 4 片、打印目标插座的真实坐标
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"; cd "$ARX_REPO_DIR"
exec "$EVA_ENV_PREFIX/bin/python" "$HERE/mirror_run.py" "$@"
