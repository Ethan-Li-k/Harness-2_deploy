#!/bin/bash
# T1 KPNet data-efficiency + deploy-candidate runs. usage: bash launch.sh <host-tag> ; runs on the 4 local GPUs
K=/mnt/home/lizekai/physrsi_real/zs/kp_t1; cd $K/code/kp
PY=/usr/local/bin/python3; R=$K/src/runs/kpft/v6r/ds/records.jsonl; KP8=$K/src/models/kp8-rw.pt; V6R=$K/src/runs/kpft/v6r/kpft_v6r.pt
run() { # name gpu init extra...
  n=$1; g=$2; i=$3; shift 3; mkdir -p $K/runs/$n
  nohup $PY -u kpt1.py train --recs $R --root $K/data --masks $K/code/masks.npz --init $i --out $K/runs/$n/kp.pt --gpu $g --nw 6 "$@" > $K/runs/$n/train.log 2>&1 &
}
case $1 in
  sh2) run e16 0 $KP8 --eps 16; run e32 1 $KP8 --eps 32; run e64 2 $KP8 --eps 64; run e128 3 $KP8 --eps 128 ;;
  sh1) run eall 0 $KP8; run v6r_all 1 $V6R; run eall_cj 2 $KP8 --aug cj; run v6r_e32 3 $V6R --eps 32 ;;
esac
sleep 5; ps aux | grep kpt1.py | grep -v grep | wc -l
