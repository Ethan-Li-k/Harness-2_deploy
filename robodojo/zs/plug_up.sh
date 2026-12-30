#!/usr/bin/env bash
# zs PlugCharger T1：一条脚本拉起全部服务（T039，2026-11-15，win/claude/bcd30546）
#   bash robodojo/zs/plug_up.sh            拉起 + 检查（只有"硬件节点没在运行"时会问你要不要启动它：启动时不在零位的臂会自动慢速回零）
#   bash robodojo/zs/plug_up.sh status     只读：各服务状态
#   bash robodojo/zs/plug_up.sh down       关掉本脚本开的隧道（服务和硬件节点不动）
# 拉起的东西：
#   1. 硬件节点（没在运行才问；沿用 robodojo/student_test.sh up 的启动方式，它同时拉起仿真学生 26520 的隧道）
#   2. lzk5090 仿真学生 s13s-1600：tmux real-student-26520（已有就不动） + franka 隧道 127.0.0.1:26520
#   3. lzk5090 T1 KPNet（仿真数据训练）：tmux real-zs-kp-26560（左腕，右手抓 → 左手插）[+ real-zs-kp-26561 右腕，ZS_KP_RIGHT=1]
#      + franka 隧道 127.0.0.1:26560 / 26561
#   4. 相机网页 cam_view（:8090）和摆放页服务（:8095，/placement/ 和 /cam 转发）
#   5. 只读预检：safety.yaml 是否已批准、EVA 是否在跑、站点常数 / FK 与 EVA 一致、节点观测新鲜
# 下一步（会动臂）：bash robodojo/zs/plug_t1.sh
set -uo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"          # robodojo/zs
RD="$(cd -- "$HERE/.." && pwd)"                                       # robodojo
source "$RD/env.sh"; cd "$ARX_REPO_DIR"
PY="$EVA_ENV_PREFIX/bin/python"
KPHOST="${KP_HOST:-lzk5090}"
KPDIR=/lizekai/RSIws/experiments/zs-kp-20261115
KPGPU="${ZS_KP_GPU:-auto}"
RUN="$HERE/run"; mkdir -p "$RUN"
C0='\033[0m'; CB='\033[1;36m'; CY='\033[1;33m'; CR='\033[1;31m'; CG='\033[1;32m'
say() { echo -e "${CB}[plug_up]${C0} $*"; }
ok()  { echo -e "  ${CG}✓${C0} $*"; }
bad() { echo -e "  ${CR}✗${C0} $*"; }
die() { echo -e "${CR}[plug_up] $*${C0}"; exit 1; }
listening() { [[ -n "$(ss -H -ltn "sport = :$1")" ]]; }
ready() { curl -s -m 4 "http://127.0.0.1:$1/" 2>/dev/null | grep -q '"ready": *true'; }
node_up() { pgrep -f 'examples/hardware/arx_x5/node.py' >/dev/null 2>&1; }
eva_up() { pgrep -f '^([^ ]*python[^ ]* )?([^ ]*/bin/)?eva --config' >/dev/null 2>&1; }
KP_PORTS=(26560); [[ "${ZS_KP_RIGHT:-0}" == 1 ]] && KP_PORTS=(26560 26561)

tunnel() {  # port
  local p=$1 pidf="$RUN/tunnel_$1.pid"
  if listening "$p"; then ready "$p" && { ok "隧道 127.0.0.1:$p 已通"; return 0; }
    bad "本机端口 $p 被占用但服务没响应（ss -ltnp | grep $p）"; return 1; fi
  setsid ssh -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -N -L "$p:127.0.0.1:$p" "$KPHOST" \
    >>"$RUN/tunnel_$p.log" 2>&1 </dev/null &
  echo $! >"$pidf"
  for _ in $(seq 20); do sleep 0.5; ready "$p" && { ok "隧道 127.0.0.1:$p 已开（pid $(cat "$pidf")）"; return 0; }; done
  bad "隧道 $p 开了但服务没响应"; return 1
}

kp_remote() {  # port arm  -> start the KPNet server on lzk5090 if it is not ready (only tmux real-zs-* sessions)
  ssh -o BatchMode=yes "$KPHOST" bash -s -- "$1" "$2" "$KPDIR" "$KPGPU" <<'REMOTE'
set -u
P=$1; ARM=$2; D=$3; GPU=$4; S=real-zs-kp-$P
curl -s -m 3 "http://127.0.0.1:$P/" | grep -q '"ready": *true' && { echo "  KPNet $P 已在运行"; exit 0; }
test -x "$D/code/run_server.sh" -o -f "$D/code/run_server.sh" || { echo "  缺 $D/code/run_server.sh（KPNet 还没部署）"; exit 3; }
if [[ $GPU == auto ]]; then   # most free memory, skipping GPU1 / GPU6 (other real services)
  GPU=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' '$1!=1 && $1!=6 {print $2, $1}' | sort -nr | head -1 | awk '{print $2}')
fi
tmux kill-session -t "$S" 2>/dev/null || true
mkdir -p "$D/logs"
tmux new -d -s "$S" "bash $D/code/run_server.sh $GPU $P $ARM > $D/logs/server-$P.log 2>&1"
for _ in $(seq 60); do sleep 2; curl -s -m 3 "http://127.0.0.1:$P/" | grep -q '"ready": *true' && { echo "  KPNet $P 已启动（GPU$GPU，tmux $S）"; exit 0; }; done
echo "  KPNet $P 2 分钟内没就绪：ssh $HOSTNAME tail -30 $D/logs/server-$P.log"; exit 4
REMOTE
}

status() {
  say "状态（只读）"
  free -h | sed -n '1,2p'
  node_up && ok "硬件节点在运行" || bad "硬件节点没在运行"
  eva_up && bad "EVA 在运行（会和 zs 抢着发指令：bash robodojo/stop_stack.sh）" || ok "EVA 没在运行"
  ready 26520 && ok "仿真学生 26520：$(curl -s -m 3 http://127.0.0.1:26520/ | cut -c1-160)" || bad "仿真学生 26520 不通"
  for p in "${KP_PORTS[@]}"; do
    ready "$p" && ok "KPNet $p：$(curl -s -m 3 http://127.0.0.1:$p/ | cut -c1-200)" || bad "KPNet $p 不通"
  done
  curl -s -m 2 http://127.0.0.1:8090/state >/dev/null && ok "相机网页 http://$(hostname -I | awk '{print $1}'):8090" || bad "相机网页 8090 没开"
  curl -s -m 2 -o /dev/null http://127.0.0.1:8095/placement/ && ok "摆放页 http://$(hostname -I | awk '{print $1}'):8095/placement/plugcharger.html" || bad "摆放页 8095 没开"
}

case "${1:-up}" in
  status) status; exit 0 ;;
  down)
    for p in 26560 26561; do f="$RUN/tunnel_$p.pid"; [[ -f $f ]] && kill "$(cat "$f")" 2>/dev/null && rm -f "$f" && echo "  关了隧道 $p"; done
    exit 0 ;;
  up) ;;
  *) sed -n '2,13p' "$0"; exit 2 ;;
esac

say "1/5 内存"
free -h | sed -n '1,2p'
AV=$(free -g | awk '/^Mem:/{print $7}'); [[ "${AV:-0}" -ge 4 ]] || die "可用内存只有 ${AV} GiB（< 4 GiB）"

say "2/5 硬件节点 + 仿真学生 26520"
if eva_up; then die "EVA 在运行（会和 zs 抢着发指令）。先停：bash robodojo/stop_stack.sh"; fi
if ! node_up || ! ready 26520; then
  if ! node_up; then
    echo -e "${CY}硬件节点没在运行。启动时不在零位的臂会自动慢速回零：人站在急停旁。y 现在启动 / 其他键 退出${C0}"
    read -r -p "> " k </dev/tty || exit 1; [[ "$k" == y ]] || exit 0
  fi
  bash "$RD/student_test.sh" up || die "硬件节点 / 学生服务没起来（见上）"
fi
node_up && ok "硬件节点在运行" || die "硬件节点没在运行"
ready 26520 || tunnel 26520 || die "仿真学生 26520 不通"
ok "仿真学生 26520：$(curl -s -m 3 http://127.0.0.1:26520/ | cut -c1-120)"

say "3/5 T1 KPNet（仿真数据训练）"
for p in "${KP_PORTS[@]}"; do
  arm=left; [[ $p == 26561 ]] && arm=right
  if ! ready "$p"; then
    kp_remote "$p" "$arm" || die "KPNet $p 没起来（lzk5090 $KPDIR）"
    tunnel "$p" || die "KPNet $p 隧道不通"
  else ok "KPNet $p 已通"; fi
done

say "4/5 相机网页 + 摆放页"
if ! curl -s -m 2 http://127.0.0.1:8090/state >/dev/null; then
  setsid nohup nice -n 19 ionice -c3 "$PY" "$RD/cam_view.py" --host 0.0.0.0 >"$RD/logs/cam_view.txt" 2>&1 </dev/null &
  sleep 3
fi
if ! curl -s -m 2 -o /dev/null http://127.0.0.1:8095/; then
  (cd ~/robodojo_pages && setsid nohup nice -n 19 ionice -c3 python3 ~/robodojo_pages_srv/server.py --port 8095 \
     >~/robodojo_pages_server.log 2>&1 </dev/null &)
  sleep 1
fi
status

say "5/5 只读预检"
"$PY" "$HERE/go.py" --preflight || echo -e "${CY}预检没过：按上面 ✗ 的提示处理（safety.yaml 没批准就运行 bash robodojo/zs/approve_safety.sh）${C0}"
"$PY" "$HERE/go.py" --list | grep -E "plug|home|check" || true
echo -e "\n${CG}服务就绪。下一步（会动臂，人站在急停旁）：bash robodojo/zs/plug_t1.sh${C0}"
echo -e "摆放页：http://$(hostname -I | awk '{print $1}'):8095/placement/plugcharger.html"
