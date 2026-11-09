#!/usr/bin/env bash
# 清空采集数据,从零开始采集(episode 重新从 0 编号)。原始数据不直接删除:
#   1. 栈必须已停止(否则拒绝): EVA、WebXR、硬件节点任何一个在运行都不行。停栈用
#        bash robodojo/stop_real.sh        (两臂不在 HOME 时它会拒绝; --force 会让机械臂进入阻尼,先托住)
#   2. 把 data/collection/x5_vr/<数据集> 和 logs/chain 整体复制到
#        data/archive/<日期>_<标签>/collection 与 .../logs_chain
#   3. 逐文件校验归档与原件一致,通过后才移走原件;校验失败则什么都不删。
# 保留不动:data/delivery(已交付的)、data/archive 里已有的导出、logs/eva|hardware|webxr.log(运行日志)。
#
#   bash robodojo/reset_collection.sh [标签]        默认标签 before_restart
#   DRY_RUN=1 bash robodojo/reset_collection.sh     只列出会做什么
# 之后重新启动: bash robodojo/start_steady.sh (或 record_steady.sh)。录制器会按需重建目录。
set -euo pipefail
ROBODOJO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TAG="${1:-before_restart}"
[[ "$TAG" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "标签只能含字母数字 . _ -" >&2; exit 2; }
say() { printf '[reset_collection] %s\n' "$*"; }
die() { printf '[reset_collection] 拒绝/错误: %s\n' "$*" >&2; exit 1; }

running="$(pgrep -af 'examples/hardware/arx_x5/node.py|examples/input_sources/vr_webxr/node.py|/bin/eva --config' || true)"
[[ -z "$running" ]] || die $'栈还在运行,先停止(停之前确认两臂在 HOME 或已托住):\n'"$running"

COLL="$ROBODOJO_DIR/data/collection/x5_vr"
CHAIN="$ROBODOJO_DIR/logs/chain"
ARCH="$ROBODOJO_DIR/data/archive/$(date +%Y%m%d)_$TAG"
[[ -d "$COLL" ]] || die "没有 $COLL"
mapfile -t DATASETS < <(find "$COLL" -mindepth 1 -maxdepth 1 -type d -not -name meta | sort)
say "归档到 $ARCH"
for d in "${DATASETS[@]}"; do say "  数据集: $(basename "$d")  $(du -sh "$d" | cut -f1)"; done
[[ -d "$CHAIN" ]] && say "  诊断日志: logs/chain  $(du -sh "$CHAIN" | cut -f1)"
[[ "${DRY_RUN:-0}" == 1 ]] && { say "DRY_RUN: 到此为止"; exit 0; }
[[ ! -e "$ARCH/collection" && ! -e "$ARCH/logs_chain" ]] || die "$ARCH 里已有 collection / logs_chain,换个标签"

mkdir -p "$ARCH/collection" "$ARCH/logs_chain"
for d in "${DATASETS[@]}"; do cp -a "$d" "$ARCH/collection/"; done
[[ -d "$CHAIN" ]] && cp -a "$CHAIN/." "$ARCH/logs_chain/"
# 校验: 内容逐字节一致才继续
for d in "${DATASETS[@]}"; do
  diff -rq "$d" "$ARCH/collection/$(basename "$d")" || die "归档校验失败: $d (原件未动)"
done
[[ -d "$CHAIN" ]] && { diff -rq "$CHAIN" "$ARCH/logs_chain" || die "诊断日志归档校验失败 (原件未动)"; }
( cd "$ARCH" && find collection logs_chain -type f -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS )
chmod -R a-w "$ARCH/collection" "$ARCH/logs_chain" "$ARCH/SHA256SUMS" 2>/dev/null || true
say "归档校验通过($(wc -l < "$ARCH/SHA256SUMS") 个文件, 清单 $ARCH/SHA256SUMS, 已设只读)"
for d in "${DATASETS[@]}"; do rm -rf -- "$d"; done
[[ -d "$CHAIN" ]] && find "$CHAIN" -mindepth 1 -delete
say "已清空。重新启动: bash robodojo/start_steady.sh"
