"""Summarise the T2 trials of one round (no arm motion): outcome, human verdict, robot time, stages, gate refusals,
operator keys, KPNet readings (probe cards), skill-pack stats. Markdown to stdout (and --out file).

  python t2_report.py --round 1 [--out t2/report_r1.md] [--events 20]
"""
import argparse
import collections
import json
import sys
from pathlib import Path

ZS = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ZS.parent))

from zs.t2ik import core as T2  # noqa: E402


def _j(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def trial_block(d: Path, card: dict, n_events: int) -> list[str]:
    s, h, t2 = _j(d / "summary.json"), _j(d / "human.json"), _j(d / "t2.json")
    ev = T2.trial_events(d)
    kinds = collections.Counter(e.get("kind") for e in ev)
    lines = [f"### {d.name}", f"- 卡 {card.get('id')} `{card.get('kind')}` 布局 {card.get('layout') or '-'}；目的：{card.get('purpose')}",
             f"- 结果 **{s.get('outcome', '?')}**，人判 {h.get('verdict', '-')}（不安全动作：{h.get('unsafe', '-')}）；"
             f"机械臂 {T2.trial_robot_s(d):.0f} s；闸门 裁剪 {s.get('counts', {}).get('clipped', 0)} / 拒绝 {s.get('counts', {}).get('refused', 0)}"
             f" / 停 {s.get('counts', {}).get('stop', 0)}"]
    if t2.get("skills_md5"):
        lines.append(f"- skill 包 {t2.get('skills_path')}（md5 {t2['skills_md5'][:8]}）")
    det = s.get("details") or {}
    if det:
        lines.append("- 细节：" + json.dumps(det, ensure_ascii=False, default=str)[:600])
    stages = [e for e in ev if str(e.get("kind", "")).startswith(("stage", "milestone"))]
    if stages:
        lines.append("- 阶段：" + " → ".join(f"{e.get('stage', e.get('kind'))}:{e.get('result', e.get('kind'))}" for e in stages[:30]))
    refusals = [e for e in ev if e.get("kind") in ("gate_refused", "gate_stop")]
    for e in refusals[:5]:
        lines.append(f"- 闸门 {e['kind']}：{'; '.join(e.get('reasons', []))}")
    ops = [e.get("key") for e in ev if e.get("kind") == "operator"]
    if ops:
        lines.append(f"- 人按键：{ops}")
    pr = d / "probe.json"
    if pr.is_file():
        rd = _j(pr) or []
        vis = collections.Counter(len(r.get("kpnet", {}).get("visible", [])) for r in rd if "kpnet" in r)
        errs = sum("kpnet_error" in r for r in rd)
        lines.append(f"- 探测帧 {len(rd)}，KPNet 可见点数分布 {dict(vis)}，KPNet 出错 {errs}")
    lines.append(f"- 事件计数：{dict(kinds)}")
    if n_events:
        lines.append("- 最后几条事件：")
        for e in ev[-n_events:]:
            lines.append("  - " + json.dumps({k: v for k, v in e.items() if k not in ("wall", "t")}, ensure_ascii=False, default=str)[:300])
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--out")
    ap.add_argument("--events", type=int, default=8)
    a = ap.parse_args(argv)
    u = T2.round_usage(a.round, ZS)
    lines = [f"# T2 第 {a.round} 轮试验汇总", "",
             f"试验 {u['trials']}，机械臂 {u['robot_s']:.0f}/{u['limit_s']:.0f} s，人工干预 {u['interventions']}，"
             f"闸门拒绝 {u['gate_refusals']}，结果 {u['outcomes']}，VLM {u['vlm']}", ""]
    for d, card in T2.round_trials(a.round, ZS):
        lines += trial_block(d, card, a.events) + [""]
    text = "\n".join(lines)
    print(text)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
