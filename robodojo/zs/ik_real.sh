#!/usr/bin/env bash
# InsertKey 真机部署总入口（T040，zs 框架）。在 franka 上由人运行：
#   bash robodojo/zs/ik_real.sh up                      部署 / 检查（不动臂）：安全范围批准状态（没批准就带你批准）→ 拉起服务（仿真学生 26540 +
#                                                        T1 KPNet 26565）→ 只读预检（没有别的机器人程序、站点常数 / FK 与 EVA 一致、节点新鲜）
#   bash robodojo/zs/ik_real.sh run <布局> [stop_after]  T1 跑一局（会动臂，人在急停旁）。例：run s2_L15 a2 / run s2_L15
#                                                        布局只能用 T1 推荐清单（zs/configs/t1_recommended.yaml，全部右手递出：
#                                                        钥匙在右、锁在左，右手抓、左手插）；不带布局运行会列出推荐
#   bash robodojo/zs/ik_real.sh t2                      打开 T2 探索 Agent（Opus 5.5，经 clidex；Agent 只写卡，不动臂）
#   bash robodojo/zs/ik_real.sh card <编号>              运行队列里指定的卡（T2 Agent 写的卡用这个，会动臂）
#   bash robodojo/zs/ik_real.sh home                    两臂从任意位置回 HOME（会动臂；一局中途被停、两臂留在半路时用）
#   bash robodojo/zs/ik_real.sh list                    看队列
#   bash robodojo/zs/ik_real.sh down                    关 T1 KPNet 服务（不动臂）
# T1 推荐布局和摆放引导：http://<franka>:8095/t1_insertkey/ （布局表 robodojo/zs/configs/t1_recommended.yaml）
# T2 训练期只能用训练集布局：bash robodojo/zs/ik_real.sh t2 后 Agent 会给出；测试集清单在 zs/protocol/insertkey_split.yaml。
# 运行中：空格 = 暂停，q = 结束（两臂保持），物理急停随时可用。
set -uo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CMD="${1:-}"; shift || true
case "$CMD" in
  up)
    free -h | sed -n 1,2p
    echo "== 1/3 安全范围"
    if ! grep -q "^md5: $(md5sum "$HERE/safety.yaml" | cut -d' ' -f1)" "$HERE/safety.approved" 2>/dev/null; then
      echo "safety.yaml 还没批准（或批准后改过）。下面显示内容，确认后批准："
      bash "$HERE/approve_safety.sh" || { echo "没有批准，会动臂的卡都不能跑"; }
    else
      echo "✓ 已批准"
    fi
    echo "== 2/3 服务"
    bash "$HERE/t1_up.sh" || exit 1
    echo "== 3/3 只读预检"
    bash "$HERE/go.sh" --preflight
    rc=$?
    echo
    if [[ $rc -eq 0 ]]; then
      echo "就绪。下一步（人在急停旁）：bash robodojo/zs/ik_real.sh run <布局> a2   （先只跑到抓起）"
    else
      echo "预检没通过（见上）。常见原因：EVA 遥操作还在跑（先停 EVA）、硬件节点没起来。"
    fi
    exit $rc ;;
  run)  exec bash "$HERE/t1_run.sh" "$@" ;;
  card) [[ -n "${1:-}" ]] || { echo "用法：ik_real.sh card <编号>"; exit 2; }; exec bash "$HERE/go.sh" --card "$1" ;;
  home)                                   # T040：两臂从任意位置回 HOME（会动臂，人在急停旁）
    ID="ikhome_$(date +%m%d_%H%M%S)"
    printf 'id: %s\nkind: ik_home\ntask: insertkey\ntier: none\npurpose: "两臂回 HOME"\nsafety_notes: "张爪、抬起 / 后退 6 cm、关节直线回 HOME"\n' "$ID" > "$HERE/queue/$ID.yaml"
    exec bash "$HERE/go.sh" --card "$ID" ;;
  list) exec bash "$HERE/go.sh" --list ;;
  t2)   exec bash "$HERE/t2ik_agent.sh" "$@" ;;
  down) exec bash "$HERE/t1_up.sh" down ;;
  *)    sed -n '2,16p' "$0"; exit 2 ;;
esac
