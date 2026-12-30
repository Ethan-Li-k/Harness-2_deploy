#!/usr/bin/env bash
# zs 试验记录 franka -> sh2（只拷贝，不解码；nice / ionice / 限速）。Agent 可以运行（不动臂）。
#   bash robodojo/zs/sync.sh            同步全部 trials/
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DEST=/mnt/home/lizekai/physrsi_real/zs/trials
ssh -o BatchMode=yes shanghai_2 "mkdir -p $DEST"
nice -n 19 ionice -c3 rsync -a --bwlimit=20000 "$HERE/trials/" "shanghai_2:$DEST/"
echo "synced -> shanghai_2:$DEST"
