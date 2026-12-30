#!/usr/bin/env bash
# InsertKey 版本切换（T033，2026-11-15，win/claude/bcd30546）。只换文件，不动臂；有局在跑时拒绝。
#   bash robodojo/ik_version.sh            列出版本，标出当前是哪一版
#   bash robodojo/ik_version.sh <版本>      切换到该版本（核对 md5；切换前把当前文件另存到 ik_versions/_prev_<时间>/）
# 每个版本 = robodojo/ik_versions/<版本>/ 下 InsertKey 框架的完整一套文件（相对 robodojo/）+ MD5SUMS + NOTE
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
V=ik_versions
cur() { for d in "$V"/*/; do n=$(basename "$d"); [[ $n == _* ]] && continue; md5sum -c --quiet "$d/MD5SUMS" >/dev/null 2>&1 && echo "$n"; done; true; }
if [[ $# -eq 0 ]]; then
  c="$(cur | tr '\n' ' ')"
  for d in "$V"/*/; do n=$(basename "$d"); [[ $n == _* ]] && continue
    printf '%s %-10s %s\n' "$([[ " $c " == *" $n "* ]] && echo '*' || echo ' ')" "$n" "$(head -1 "$d/NOTE" 2>/dev/null)"; done
  [[ -n "${c// /}" ]] || echo "（当前文件和哪个版本都不完全一致）"
  exit 0
fi
N="$1"; D="$V/$N"
[[ -f "$D/MD5SUMS" ]] || { echo "没有版本 $N（bash robodojo/ik_version.sh 看列表）"; exit 2; }
if pgrep -af '[i]nsertkey_run|[p]lug_run|[p]ipeline_run|[k]p_insert' >/dev/null; then echo "有一局在跑，先结束再切换"; exit 3; fi
(cd "$D" && md5sum -c --quiet MD5SUMS) || { echo "版本目录 $D 里的文件和它的 MD5SUMS 不符，不切换"; exit 4; }
P="$V/_prev_$(date +%Y%m%d_%H%M%S)"
while read -r _ f; do mkdir -p "$P/$(dirname "$f")"; [[ -f "$f" ]] && cp -p "$f" "$P/$f"; done < "$D/MD5SUMS"
while read -r _ f; do mkdir -p "$(dirname "$f")"; cp "$D/$f" "$f"; done < "$D/MD5SUMS"
md5sum -c --quiet "$D/MD5SUMS" && echo "已切换到 $N：$(head -1 "$D/NOTE")（原文件存到 $P）"
nice -n 19 python3 -m py_compile insertkey/*.py && echo "编译通过"
