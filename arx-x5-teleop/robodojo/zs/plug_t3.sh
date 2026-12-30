#!/usr/bin/env bash
# T041 zs T3 PlugCharger：一条脚本启动（会动臂：人站在急停旁）。和 plug_t1.sh 相同的执行层，只是卡 = tier T3、KPNet = 26567。
#   bash robodojo/zs/plug_t3.sh              直接运行：先跑待跑的 T3 插头卡（按编号）；全部跑完后自动轮换重跑（跑过次数最少的优先）
#   bash robodojo/zs/plug_t3.sh 310          运行指定的卡（可以重跑）
#   bash robodojo/zs/plug_t3.sh --list       看 T3 插头卡
#   选项：--no-record 不录像
# 先决：bash robodojo/zs/plug_t3_up.sh 已拉起服务；safety.yaml 已批准。
# 卡 310–329 / 340–346 = T1 协议卡 110–129 / 140–146 的同布局、同顺序副本（只换 tier、kp_url、budget），两档可直接对比。
set -uo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RD="$(cd -- "$HERE/.." && pwd)"
source "$RD/env.sh"; cd "$ARX_REPO_DIR"
PY="$EVA_ENV_PREFIX/bin/python"
ARGS=(); CARD=""
for a in "$@"; do
  case "$a" in
    --no-record) ARGS+=("$a") ;;
    --list) "$PY" "$HERE/go.py" --list | awk 'NR==1 || /plug/' | grep -E '^ *(id|3[0-9][0-9])|T3' ; exit 0 ;;
    -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
    *) CARD="$a" ;;
  esac
done
ready() { curl -s -m 4 "http://127.0.0.1:$1/" 2>/dev/null | grep -q '"ready": *true'; }
ready 26567 || { echo "T3 插头 KPNet 26567 不通：先运行 bash robodojo/zs/plug_t3_up.sh"; exit 1; }
if [[ -z "$CARD" ]]; then
  CARD=$(cd "$RD" && "$PY" - <<'EOF'
from zs import cards as K
st = K.load_state()
ids = [str(c["id"]) for c in map(K.load, K.card_files()) if c.get("task") == "plug" and c.get("tier") == "T3"]
pend = [i for i in ids if st.get(i, {}).get("status", "pending") == "pending"]
# 有待跑的卡就按编号跑；全部跑完后自动轮换重跑：跑过次数最少的卡优先（同次数按编号）
pick = pend[0] if pend else min(ids, key=lambda i: (len(st.get(i, {}).get("trials", [])), int(i)), default="")
print(pick, "" if pend else "rerun")
EOF
)
  read -r CARD RERUN <<<"$CARD"
  [[ -n "$CARD" ]] || { echo "queue/ 里没有 T3 插头卡（先生成：python zs/t3/make_t3_cards.py）"; exit 1; }
  [[ -n "${RERUN:-}" ]] && echo "T3 插头卡都已跑过，自动重跑卡 $CARD（跑过次数最少的一张）"
fi
TIER=$(cd "$RD" && "$PY" -c "from zs import cards as K; p=K.find('$CARD'); print(K.load(p).get('tier') if p else '')")
[[ "$TIER" == T3 ]] || { echo "卡 $CARD 不是 T3 卡（tier=$TIER）；T1 卡请用 plug_t1.sh"; exit 1; }
exec bash "$HERE/plug_t1.sh" "${ARGS[@]}" "$CARD"
