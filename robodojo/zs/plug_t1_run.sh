#!/usr/bin/env bash
# T048 zs PlugCharger T1（纯仿真零样本）：一条脚本启动（会动臂：人站在急停旁）。
#   = plug_t3.sh 的 T1 版：执行层 / 卡片参数和 T3 真机成功时完全相同（plug_t1.sh + zs/plug/*），只换 KPNet：
#     26560 kp_zs_t1.pt（v1b-ft，md5 d2f093ed…，只用仿真数据训练），学生仍是仿真 s13s-1600（26520）。
#   bash robodojo/zs/plug_t1_run.sh              先跑待跑的 T1 协议卡（110–129 / 140–146，按编号）；全部跑完后轮换重跑（跑过次数最少的优先）
#   bash robodojo/zs/plug_t1_run.sh 111          运行指定的卡（可以重跑）
#   bash robodojo/zs/plug_t1_run.sh --list       看 T1 协议卡
# 先决：bash robodojo/zs/plug_up.sh 已拉起服务（学生 26520 + T1 KPNet 26560）；safety.yaml 已批准。
# 卡 110–129 / 140–146 与 T3 卡 310–329 / 340–346 同布局、同参数（只差 tier / kp_url / 说明）。T3 成功过的 311 312 314 325 327 329 341 344 345 → T1 卡 111 112 114 125 127 129 141 144 145。
set -uo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RD="$(cd -- "$HERE/.." && pwd)"
source "$RD/env.sh"; cd "$ARX_REPO_DIR"
PY="$EVA_ENV_PREFIX/bin/python"
ARGS=(); CARD=""
for a in "$@"; do
  case "$a" in
    --no-record) ARGS+=("$a") ;;
    --list) "$PY" "$HERE/go.py" --list | awk 'NR==1 || /plug/' | grep -E '^ *(id|1[1-4][0-9])|T1' ; exit 0 ;;
    -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
    *) CARD="$a" ;;
  esac
done
ready() { curl -s -m 4 "http://127.0.0.1:$1/" 2>/dev/null | grep -q '"ready": *true'; }
ready 26560 || { echo "T1 插头 KPNet 26560 不通：先运行 bash robodojo/zs/plug_up.sh"; exit 1; }
curl -s -m 4 http://127.0.0.1:26560/ | grep -q d2f093eddf3fdc96fa609f8e00a2eee0 \
  || { echo "✗ 26560 上不是 T1 仿真 KPNet（md5 应为 d2f093ed…；注意 EXACT 项目的隧道也用本地 26560）"; exit 1; }
if [[ -z "$CARD" ]]; then
  CARD=$(cd "$RD" && "$PY" - <<'EOF'
from zs import cards as K
st = K.load_state()
ids = [str(c["id"]) for c in map(K.load, K.card_files()) if c.get("task") == "plug" and c.get("tier") == "T1" and (110 <= int(c["id"]) <= 129 or 140 <= int(c["id"]) <= 146)]
pend = [i for i in ids if st.get(i, {}).get("status", "pending") == "pending"]
# 有待跑的卡就按编号跑；全部跑完后自动轮换重跑：跑过次数最少的卡优先（同次数按编号）
pick = pend[0] if pend else min(ids, key=lambda i: (len(st.get(i, {}).get("trials", [])), int(i)), default="")
print(pick, "" if pend else "rerun")
EOF
)
  read -r CARD RERUN <<<"$CARD"
  [[ -n "$CARD" ]] || { echo "queue/ 里没有 T1 协议卡 110–146"; exit 1; }
  [[ -n "${RERUN:-}" ]] && echo "T1 协议卡都已跑过，自动重跑卡 $CARD（跑过次数最少的一张）"
fi
TIER=$(cd "$RD" && "$PY" -c "from zs import cards as K; p=K.find('$CARD'); print(K.load(p).get('tier') if p else '')")
[[ "$TIER" == T1 ]] || { echo "卡 $CARD 不是 T1 卡（tier=$TIER）；T3 卡请用 plug_t3.sh"; exit 1; }
KPU=$(cd "$RD" && "$PY" -c "from zs import cards as K; print((K.load(K.find('$CARD')).get('components') or {}).get('kp_url',''))")
[[ "$KPU" == "http://127.0.0.1:26560" ]] || { echo "卡 $CARD 的 kp_url 不是 26560（$KPU）"; exit 1; }
exec bash "$HERE/plug_t1.sh" "${ARGS[@]}" "$CARD"
