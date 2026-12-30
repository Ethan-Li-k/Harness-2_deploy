#!/usr/bin/env bash
# T024 InsertKey 真机框架：照仿真 gstkc 路由的固定阶段状态机，组件可替换。说明见 robodojo/insertkey/run.py 开头。
#   先起服务（不动臂）：bash robodojo/ik_student.sh up；bash robodojo/ik_kp.sh up [r2|r3]（真机 KPNet，默认 r2）
#   bash robodojo/insertkey_run.sh --plan                       不连机器人：阶段、组件、gstkc 开关
#   bash robodojo/insertkey_run.sh --preflight                    只读预检（不动臂）
#   bash robodojo/insertkey_run.sh --dry-run --placement s0_L0    不动臂：感知、可达、学生各推理一次、KPNet
#   bash robodojo/insertkey_run.sh --grip-calib [--arm right]        只动夹爪：量空闭 / 平夹 / 横夹读数，给出夹爪刻度参数（人在旁）
#   bash robodojo/insertkey_run.sh --placement s0_L0 [--stop-after a2] [--start-at carry --giver right]   会动臂（人在急停旁）
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"; cd "$ARX_REPO_DIR"
exec "$EVA_ENV_PREFIX/bin/python" "$HERE/insertkey_run.py" "$@"
