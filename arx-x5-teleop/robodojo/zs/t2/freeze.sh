#!/usr/bin/env bash
# T2 训练期结束后由人运行（T039）：冻结 skill 包（检查 + 大小上限 + md5 清单 + 只读），之后 t2_explore 卡一律拒绝。不动臂。
#   bash robodojo/zs/t2/freeze.sh          冻结
#   bash robodojo/zs/t2/freeze.sh show     看冻结的包
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PY="${ZS_PY:-$HOME/anaconda3/envs/eva-teleop/bin/python}"
cd "$HERE/../.."      # robodojo
if [[ "${1:-freeze}" == freeze ]]; then
  echo "训练期 skill 包检查："
  "$PY" -m zs.t2.skillpack check zs/t2/packs/work || { echo "有 skill 没通过检查：删掉，或由人确认后 python -m zs.t2.skillpack allow zs/t2/packs/work <skill> <条目>"; exit 1; }
  read -r -p "冻结后训练期结束、不能再跑 t2_explore。确认冻结？y / n > " k </dev/tty
  [[ "$k" == y ]] || { echo "没有冻结"; exit 0; }
  "$PY" -m zs.t2.testtime freeze
else
  "$PY" -m zs.t2.testtime show
fi
