#!/usr/bin/env bash
# T2 探索 Agent（Opus 5.5）入口（T040）。Agent 不动臂：它写卡，人用 bash robodojo/zs/go.sh 跑。
#   bash robodojo/zs/t2ik_agent.sh            默认用 clidex（转接平台，第一次选 Claude，并在会话里选 Opus 5.5）
#   T2_CLI=claude bash robodojo/zs/t2ik_agent.sh [claude 参数]   用本机 claude CLI（需要先 /login）
# 工作区 = robodojo/zs/t2ik：Claude 自动读其中 CLAUDE.md（导入 agent/SKILL.md 手册）和 .claude/settings.json（禁止 go.sh /
# 批准安全范围 / 改 safety.yaml 等）。另外 go.py 拒绝非终端启动会动臂的卡，Agent 的命令拿不到终端。
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
free -h | sed -n 1,2p
cd "$HERE/t2ik"
case "${T2_CLI:-clidex}" in
  clidex)
    B="$HOME/.local/bin/clidex"; [[ -x "$B" ]] || { echo "找不到 $B"; exit 2; }
    echo "clidex 工作区：$PWD（进入后用 /model 确认是 Opus 5.5；第一句可以说：读 CLAUDE.md，运行 t2_status.py，开始第 1 轮）"
    exec "$B" --claude -w "$PWD" ;;
  claude)
    B="${CLAUDE_BIN:-$HOME/.local/bin/claude}"; [[ -x "$B" ]] || { echo "找不到 $B"; exit 2; }
    exec nice -n 10 "$B" --model claude-opus-5-5 "$@" ;;
  *) echo "T2_CLI 只能是 clidex / claude"; exit 2 ;;
esac
