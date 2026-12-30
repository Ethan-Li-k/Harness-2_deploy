#!/usr/bin/env bash
# zs PlugCharger T1：一条脚本启动（T039，2026-11-15，win/claude/bcd30546）。会动臂：人站在急停旁。
#   bash robodojo/zs/plug_t1.sh              运行下一张待跑的插头试验卡（queue/ 里 task=plug，按编号）
#   bash robodojo/zs/plug_t1.sh 103          运行指定的卡（可以重跑）
#   bash robodojo/zs/plug_t1.sh --list       看插头试验卡队列
#   录像（T045，用户 11-16：不再默认录像）：开局按 r = 录三路相机并开始 / y = 不录像开始 / n 取消；
#   mp4 在 robodojo/data/videos/<时间>_zsik_plug<卡号>/（= http://<franka>:8095/videos/）。
# 先决：bash robodojo/zs/plug_up.sh 已拉起服务；safety.yaml 已批准（bash robodojo/zs/approve_safety.sh）。
# 每张卡开始前显示卡片内容（布局、停在哪一段、要观察什么），按摆放页摆好、按 y 才动。
# 运行中：空格 = 暂停（两臂保持），q = 结束（两臂保持）；每次停下都会问 h 归零 / o 张爪归零 / s 保持；物理急停随时可用。
set -uo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RD="$(cd -- "$HERE/.." && pwd)"
source "$RD/env.sh"; cd "$ARX_REPO_DIR"
PY="$EVA_ENV_PREFIX/bin/python"
REC=0; CARD=""          # T045: the old external recorder only with --record (the r key at the start replaces it)
for a in "$@"; do
  case "$a" in
    --no-record) REC=0 ;;
    --record) REC=1 ;;
    --list) "$PY" "$HERE/go.py" --list | awk 'NR==1 || /plug/'; exit 0 ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) CARD="$a" ;;
  esac
done
ready() { curl -s -m 4 "http://127.0.0.1:$1/" 2>/dev/null | grep -q '"ready": *true'; }
ready 26520 || { echo "仿真学生 26520 不通：先运行 bash robodojo/zs/plug_up.sh"; exit 1; }
if [[ -z "$CARD" ]]; then
  CARD=$(cd "$RD" && "$PY" - <<'EOF'
from zs import cards as K
st = K.load_state()
for p in K.card_files():
    c = K.load(p)
    if c.get("task") == "plug" and st.get(str(c.get("id")), {}).get("status", "pending") == "pending":
        print(c["id"]); break
EOF
)
  [[ -n "$CARD" ]] || { echo "没有待跑的插头试验卡（bash robodojo/zs/plug_t1.sh --list；Agent 会往 zs/queue/ 加新卡）"; exit 0; }
fi
KIND=$(cd "$RD" && "$PY" -c "from zs import cards as K; p=K.find('$CARD'); print(K.load(p).get('kind') if p else '')")
[[ -n "$KIND" ]] || { echo "找不到试验卡 $CARD"; exit 1; }
if [[ "$KIND" == plug_stages ]]; then ready 26560 || { echo "T1 KPNet 26560 不通：先运行 bash robodojo/zs/plug_up.sh"; exit 1; }; fi
echo "摆放页（按卡上的布局摆好再按 y）：http://$(hostname -I | awk '{print $1}'):8095/placement/plugcharger.html"

RPID=""; VDIR=""
if [[ $REC == 1 && "$KIND" == plug_stages ]]; then
  VDIR="$HERE/videos/$(date +%Y%m%d_%H%M%S)_plug_$CARD"; mkdir -p "$VDIR"
  setsid nice -n 10 "$PY" "$RD/cam_record.py" --out "$VDIR" --max-min 15 >"$VDIR/record.log" 2>&1 </dev/null &
  RPID=$!
  echo "录像中 → $VDIR"
fi
"$PY" "$HERE/go.py" --card "$CARD"; RC=$?
if [[ -n "$RPID" ]]; then
  kill -TERM "$RPID" 2>/dev/null; for _ in $(seq 30); do kill -0 "$RPID" 2>/dev/null || break; sleep 0.5; done
  T=$(ls -1dt "$HERE"/trials/*_plug_"$CARD" 2>/dev/null | head -1)
  if [[ -n "$T" && -d "$VDIR" ]]; then
    mv "$VDIR" "$T/videos" && VDIR="$T/videos"
    if [[ -f "$VDIR/3cams.mp4" && -d ~/robodojo_pages/videos ]]; then
      cp "$VDIR/3cams.mp4" ~/robodojo_pages/videos/"zs_$(basename "$T").mp4" && \
        echo "录像：http://$(hostname -I | awk '{print $1}'):8095/videos/zs_$(basename "$T").mp4"
    fi
  fi
  echo "录像目录：$VDIR"
fi
exit $RC
