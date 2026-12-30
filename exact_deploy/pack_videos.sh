#!/bin/bash
# re-encode selected real-robot videos (3cams composite) into ~/exact_deploy/runs/video_pack_1117; low priority, few threads
set -u
R=~/exact_deploy/runs; O=$R/video_pack_1117; mkdir -p $O
while read -r out run; do
  [ -z "$out" ] && continue
  v=$(grep -lx "$R/$run" $R/videos/*/run.txt 2>/dev/null | head -1)
  [ -z "$v" ] && v=$(grep -l "$R/$run" $R/videos/*/run.txt | head -1)
  [ -z "$v" ] && { echo "NO VIDEO $out $run"; continue; }
  d=$(dirname $v); mkdir -p $O/$(dirname $out)
  nice -n 19 ffmpeg -nostdin -loglevel error -y -i $d/3cams.mp4 -vf "scale=-2:360" -c:v libx264 -crf 27 -preset veryfast -threads 4 -pix_fmt yuv420p -movflags +faststart -an $O/$out.mp4 \
    && echo "OK $out $(du -m $O/$out.mp4 | cut -f1)MB $(basename $d)" || echo "FAIL $out"
done <<'LIST'
1_by_category/B0_ID_success_p15 b0_rollout/20261114_003212
1_by_category/B0_ID_fail_p12 b0_rollout/20261114_000752
1_by_category/B0_OOD_success_p34 b0_rollout/20261117_004244
1_by_category/B0_OOD_fail_p35 b0_rollout/20261117_005341
1_by_category/B1_ID_success_p13 b1_rollout/20261114_001439
1_by_category/B1_ID_fail_p14 b1_rollout/20261114_002501
1_by_category/B1_OOD_success_p24 b1_rollout/20261114_015335
1_by_category/B1_OOD_fail_p25 b1_rollout/20261114_015644
1_by_category/PFR_ID_success_p23 pfr_rollout/20261116_235816
1_by_category/PFR_ID_fail_p28 pfr_rollout/20261117_001509
1_by_category/PFR_OOD_success_p34 pfr_rollout/20261117_004609
1_by_category/PFR_OOD_fail_p35 pfr_rollout/20261117_004926
2_only_B1_succeeds_p13/p13_B0_fail b0_rollout/20261114_001801
2_only_B1_succeeds_p13/p13_PFR_fail pfr_rollout/20261116_232408
LIST
echo ALLDONE
