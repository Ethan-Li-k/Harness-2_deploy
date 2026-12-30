#!/usr/bin/env python3
"""T047 全程 pi05 真机测试统计（只读 trials/*/pi05_full_result.json，不动臂，只用标准库）。

  python3 robodojo/zs/pi05_full_report.py [--since 20261121] [--task plug|insertkey|fillegg] [--save]
      按 任务 × ckpt 汇总：局数、成功率（Wilson 95% 区间）、做到哪一步的分布、动臂时间、闸门拒绝、结束原因；再按布局列出。
      --save：同时写 zs/logs/pi05_full_report_<时间>.md 和 .csv（每局一行）。
  python3 robodojo/zs/pi05_full_report.py --counts <task> <ckpt>
      给 test_pi05.sh 用：该 ckpt 下每个布局一行「已跑 成功 布局」。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

ZS = Path(__file__).resolve().parent
TASKS = ("plug", "insertkey", "fillegg")


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def short_ckpt(c: str) -> str:
    p = Path(str(c))
    return f"{p.parent.name}/{p.name}" if p.parent.name else p.name


def load(since: str, task: str | None):
    out = []
    for f in sorted((ZS / "trials").glob("*/pi05_full_result.json")):
        d = f.parent
        if d.name[:8] < since:
            continue
        try:
            r = json.loads(f.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if task and r.get("task") != task:
            continue
        r["trial"] = d.name
        r["ckpt"] = short_ckpt(r.get("ckpt") or "?")
        out.append(r)
    return out


def counts(rows, task, ckpt):
    ck = short_ckpt(ckpt)
    c = defaultdict(lambda: [0, 0])
    for r in rows:
        if r.get("task") != task or r["ckpt"] != ck or r.get("verdict") is None:
            continue
        c[str(r.get("layout") or "")][0] += 1
        c[str(r.get("layout") or "")][1] += r.get("verdict") == "success"
    for L, (n, ok) in c.items():
        print(f"{n} {ok} {L}")      # 布局放最后：可以带空格


def end_kind(e) -> str:
    e = str(e or "?")
    for k in ("operator_end", "operator_stop", "safety_stop", "client_error", "refused", "max_blocks", "back_home"):
        if e.startswith(k):
            return k
    return e[:30]


def report(rows) -> str:
    L = [f"# 全程 pi05 真机测试统计（{time.strftime('%Y-%m-%d %H:%M')}，{len(rows)} 局）", ""]
    groups = defaultdict(list)
    for r in rows:
        groups[(r.get("task"), r["ckpt"])].append(r)
    if not groups:
        return "\n".join(L + ["还没有局（trials/*/pi05_full_result.json）。"])
    L += ["| 任务 | ckpt | 判了的局 | 成功 | 成功率（95% 区间） | 平均做到第几步 | 动臂 s 中位数 | 每局闸门拒绝 | 未判 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for (t, ck), rs in sorted(groups.items(), key=lambda kv: (TASKS.index(kv[0][0]) if kv[0][0] in TASKS else 9, kv[0][1])):
        g = [r for r in rs if r.get("verdict") in ("success", "failure")]
        n, ok = len(g), sum(r["verdict"] == "success" for r in g)
        lo, hi = wilson(ok, n)
        nst = max((len(r.get("stages") or []) for r in g), default=0)
        prog = [r.get("progress") for r in g if r.get("progress") is not None]
        mv = [r["moving_s"] for r in g if r.get("moving_s") is not None]
        rf = [r.get("refusals", 0) for r in g]
        L.append(f"| {t} | {ck} | {n} | {ok} | {ok / n:.0%}（{lo:.0%}–{hi:.0%}） | "
                 f"{(f'{statistics.mean(prog):.1f} / {nst}' if prog else '-')} | "
                 f"{(f'{statistics.median(mv):.0f}' if mv else '-')} | {(f'{statistics.mean(rf):.1f}' if rf else '-')} | "
                 f"{len(rs) - n} |" if n else f"| {t} | {ck} | 0 | - | - | - | - | - | {len(rs)} |")
    for (t, ck), rs in sorted(groups.items(), key=lambda kv: (TASKS.index(kv[0][0]) if kv[0][0] in TASKS else 9, kv[0][1])):
        g = [r for r in rs if r.get("verdict") in ("success", "failure")]
        stages = next((r.get("stages") for r in g if r.get("stages")), [])
        L += ["", f"## {t} · {ck}"]
        if stages:
            hist = Counter(r.get("progress") for r in g)
            L.append("做到哪一步（局数）：" + "，".join(
                [f"0 什么都没完成 {hist.get(0, 0)}"] + [f"{i} {s} {hist.get(i, 0)}" for i, s in enumerate(stages, 1)]))
        L.append("结束原因：" + "，".join(f"{k} {v}" for k, v in Counter(end_kind(r.get("end_reason")) for r in rs).most_common()))
        by = defaultdict(list)
        for r in g:
            by[str(r.get("layout") or "（没写）")].append(r)
        L += ["", "| 布局 | 局数 | 成功 | 每局做到第几步 | 动臂 s |", "|---|---|---|---|---|"]
        for lay, xs in sorted(by.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            prog_s = " ".join(str(x.get("progress", "-")) for x in xs)
            mov_s = " ".join("%.0f" % (x.get("moving_s") or 0) for x in xs)
            n_ok = sum(x["verdict"] == "success" for x in xs)
            L.append(f"| {lay} | {len(xs)} | {n_ok} | {prog_s} | {mov_s} |")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="20261121")
    ap.add_argument("--task", choices=TASKS)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--counts", nargs=2, metavar=("TASK", "CKPT"))
    a = ap.parse_args()
    if a.counts:
        counts(load(a.since, a.counts[0]), *a.counts)
        return
    rows = load(a.since, a.task)
    md = report(rows)
    print(md)
    if a.save:
        (ZS / "logs").mkdir(exist_ok=True)
        stem = ZS / "logs" / f"pi05_full_report_{time.strftime('%Y%m%d_%H%M%S')}"
        stem.with_suffix(".md").write_text(md + "\n", encoding="utf-8")
        keys = ["trial", "task", "ckpt", "layout", "verdict", "progress", "end_reason", "blocks", "rows", "refusals",
                "moving_s", "think_s", "latency_ms_median", "exec_rows", "home", "video"]
        with stem.with_suffix(".csv").open("w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k) for k in keys})
        print(f"\n已存：{stem}.md / .csv")


if __name__ == "__main__":
    main()
