#!/bin/bash
# RTC student server (2026-11-10): same student, plain + real-time-chunking requests, 127.0.0.1 only.
# usage: bash run_student_rtc.sh <gpu> <port> [ckpt] [--self-test <blocks dir>]
set -euo pipefail
GPU=${1:?gpu}; PORT=${2:?port}; CKPT=${3:-/lizekai/RSIws/experiments/plug-sameside-teacher-20261108/student-ckpts/s13s-1600.npz}; shift 3 || shift $#
D=$(cd "$(dirname "$0")" && pwd)
export PLUG_PI05_OFFICIAL=/lizekai/RSIws/experiments/plug-pi05-distill-20261103/official/59999
cd $D/student
CUDA_VISIBLE_DEVICES=$GPU XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=.4 \
PYTHONPATH=/lizekai/RSIws/experiments/plug-pi05-distill-20261103/openpi/src:$D/student \
exec /lizekai/RSIws/experiments/plug-dsrl-20261101/XPolicyLab/policy/Pi_0/openpi/.venv/bin/python -u rtc_server.py --trained "$CKPT" --port "$PORT" --ready "$D/logs/student-rtc-$PORT.ready" "$@"
