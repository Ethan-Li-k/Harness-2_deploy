#!/usr/bin/env bash
# T041 zs T3 InsertKey：一条命令拉起服务（不动臂，Agent 也可以运行）。T3 = 仿真学生（同 T1）+ T3 KPNet（仿真帧 + 真机遥操帧）。
#   bash robodojo/zs/t3_up.sh            拉起 / 核对：仿真学生 26540（共用）+ T3 KPNet 26566（lzk5090 tmux real-zs-ik-kp-26566）+ 隧道 + 自检
#   bash robodojo/zs/t3_up.sh status     只读
#   bash robodojo/zs/t3_up.sh down       只关 T3 KPNet 26566（不碰 T1 的 26565、学生 26540）
# 实现：复用 T040 的 t1_up.sh（不改它），只换端口和权重。换权重：ZS_T3_CKPT=<lzk5090 上的 .pt> bash robodojo/zs/t3_up.sh（先 down）。
set -uo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export ZS_KP_PORT=26566
export ZS_KP_CKPT="${ZS_T3_CKPT:-/lizekai/RSIws/experiments/zs-t3-20261115/models/kp_t3_ik.pt}"
bash "$HERE/t1_up.sh" "${1:-up}" | sed -e 's/\[t1_up\]/[t3_up]/' -e 's/T1 KPNet/T3 KPNet/' -e 's#t1_run.sh#t3_run.sh#'
exit "${PIPESTATUS[0]}"
