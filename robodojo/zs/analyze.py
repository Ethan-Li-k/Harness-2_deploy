"""zs trial report (T037, runs on sh2 after sync.sh; never on franka).

    python3 analyze.py <trial_dir> [<trial_dir> ...]      -> <trial_dir>/REPORT.md
    python3 analyze.py --board <trials_root>              -> <trials_root>/BOARD.md (all trials, per card / tier / outcome)

Report: card, outcome, human verdict, durations, gate statistics (clipped / refused / stop, reasons), joint tracking error
(published vs measured), events timeline, images list. Pure numpy.
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np


def load_ticks(d: Path):
    parts = sorted(d.glob("ticks_*.npz"))
    if not parts:
        return None
    z = [np.load(p) for p in parts]
    return {k: np.concatenate([x[k] for x in z]) for k in ("t", "meas", "target", "cmd", "verdict")}


def report(d: Path) -> str:
    d = Path(d)
    summ = json.loads((d / "summary.json").read_text()) if (d / "summary.json").is_file() else {}
    man = json.loads((d / "manifest.json").read_text()) if (d / "manifest.json").is_file() else {}
    card = man.get("card", {})
    ev = [json.loads(l) for l in (d / "events.jsonl").read_text().splitlines() if l.strip()] if (d / "events.jsonl").is_file() else []
    L = [f"# {d.name}", "",
         f"- 卡：{card.get('id')} · {card.get('kind')} · {card.get('task')} · {card.get('tier')} — {card.get('purpose')}",
         f"- 结果：**{summ.get('outcome')}**；人判：{summ.get('human', {})}；用时 {summ.get('seconds')} s",
         f"- 计数：{summ.get('counts')}", f"- fake：{man.get('fake')}；safety md5 {man.get('safety_md5', '')[:8]}；标定 md5 {str(man.get('calib_md5', ''))[:8]}", ""]
    tk = load_ticks(d)
    if tk is not None and len(tk["t"]):
        v = collections.Counter(tk["verdict"].tolist())
        arms = np.r_[0:6, 7:13]
        lag = np.degrees(np.abs(tk["cmd"][:, arms] - tk["meas"][:, arms]))
        L += ["## 30 Hz 指令", f"- {len(tk['t'])} 条：ok {v.get(0, 0)}，裁剪 {v.get(1, 0)}，拒绝 {v.get(2, 0)}，停止 {v.get(3, 0)}",
              f"- 指令与实测的关节差：中位 {np.median(lag.max(1)):.2f}°，p95 {np.percentile(lag.max(1), 95):.2f}°，最大 {lag.max():.2f}°", ""]
    gates = [e for e in ev if e.get("kind", "").startswith("gate_")]
    if gates:
        L.append("## 闸门拒绝 / 停止")
        for r, n in collections.Counter("; ".join(e.get("reasons", [])) for e in gates).most_common():
            L.append(f"- {n} 次：{r}")
        L.append("")
    if summ.get("details"):
        L += ["## 结果细节", "```json", json.dumps(summ["details"], ensure_ascii=False, indent=1)[:6000], "```", ""]
    L.append("## 事件")
    t0 = ev[0]["t"] if ev else 0
    for e in ev:
        if e.get("kind", "").startswith("gate_"):
            continue
        rest = {k: v for k, v in e.items() if k not in ("kind", "t", "wall")}
        L.append(f"- {e['t'] - t0:7.2f} s  {e['kind']}  {json.dumps(rest, ensure_ascii=False)[:300]}")
    imgs = sorted(p.name for p in (d / "img").glob("*.jpg")) if (d / "img").is_dir() else []
    if imgs:
        L += ["", "## 图像", ", ".join(imgs)]
    text = "\n".join(L) + "\n"
    (d / "REPORT.md").write_text(text, encoding="utf-8")
    return text


def board(root: Path) -> str:
    rows = []
    for d in sorted(Path(root).iterdir()):
        if not (d / "summary.json").is_file():
            continue
        s = json.loads((d / "summary.json").read_text())
        c = json.loads((d / "manifest.json").read_text()).get("card", {})
        rows.append((d.name, c.get("id"), c.get("kind"), c.get("task"), c.get("tier"), c.get("layout"), s.get("outcome"),
                     (s.get("human") or {}).get("verdict", ""), s.get("seconds")))
    L = ["# zs 试验汇总", "", "| 记录 | 卡 | kind | 任务 | 档 | 布局 | 结果 | 人判 | 秒 |", "|---|---|---|---|---|---|---|---|---|"]
    L += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    by = collections.defaultdict(collections.Counter)
    for r in rows:
        by[(r[3], r[4])][r[7] or r[6]] += 1
    L += ["", "## 按任务 × 档", ""] + [f"- {k[0]} {k[1]}：{dict(v)}" for k, v in sorted(by.items())]
    text = "\n".join(L) + "\n"
    (Path(root) / "BOARD.md").write_text(text, encoding="utf-8")
    return text


if __name__ == "__main__":
    if sys.argv[1] == "--board":
        print(board(Path(sys.argv[2])))
    else:
        for p in sys.argv[1:]:
            print(report(Path(p)))
