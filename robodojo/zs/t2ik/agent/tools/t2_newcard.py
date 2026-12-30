"""Write a T2 trial card into zs/queue/ (no arm motion; the human runs it with go.sh).

  python t2_newcard.py trial --round 1 --layout s1_L3 --purpose "..." --watch "..." [--stop-after a3]
        [--start-at carry] [--set components.insert.lat_m=0.001 ...] [--skills skills/t2_work] [--safety-notes "..."]
  python t2_newcard.py probe --round 1 --arm right --purpose "..." --look 0.28,-0.20,0.0 [--look ...]
        [--dist 0.25] [--elev 60] [--azim 180] [--frames 3] [--safety-notes "..."]
Validates with cards.validate and the T2 admission rules (round / budget / train layout) and prints the card.
--dry-run prints without writing.
"""
import argparse
import sys
from pathlib import Path

import yaml

ZS = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ZS.parent))

from zs import cards as K  # noqa: E402
from zs.t2ik import core as T2  # noqa: E402


def _val(s):
    try:
        return yaml.safe_load(s)
    except yaml.YAMLError:
        return s


def next_id() -> str:
    ids = []
    for p in K.card_files(ZS):
        try:
            ids.append(int(str(K.load(p).get("id"))))
        except ValueError:
            pass
    return f"{max([i for i in ids if i >= 200] + [200]) + 1:03d}"      # T2 cards use ids 201, 202, ...


def build(a) -> dict:
    card = {"id": a.id or next_id(), "kind": f"t2_{a.which}", "task": "insertkey", "tier": "T2", "purpose": a.purpose,
            "params": {"t2_round": a.round}, "components": {}, "budget": {}}
    if a.watch:
        card["watch"] = a.watch
    if a.which == "trial":
        card["layout"] = a.layout
        if a.stop_after:
            card["stop_after"] = a.stop_after
        if a.start_at:
            card["params"]["start_at"] = a.start_at
        if a.set:
            card["params"]["set"] = {k: _val(v) for k, v in (s.split("=", 1) for s in a.set)}
        if a.skills:
            card["components"]["skills"] = a.skills
        card["safety_notes"] = a.safety_notes or "无新动作类型：T1 InsertKey 流程 + skill 包（学生动作经 skill 限制后仍过安全闸门）"
    else:
        poses = [{"look_at": [float(x) for x in s.split(",")], "dist_m": a.dist, "elev_deg": a.elev, "azim_deg": a.azim}
                 for s in (a.look or [])]
        poses += [{"q_deg": [float(x) for x in s.split(",")]} for s in (a.q or [])]
        card["params"].update(arm=a.arm, poses=poses, frames=a.frames, settle_s=a.settle, kpnet=True)
        card["safety_notes"] = a.safety_notes or ("测量探索：单臂关节直线到观察位姿（每个位姿先离线过 IK + 闸门模拟），停稳拍照后回 HOME；"
                                                  "不碰物体，夹爪不动")
    return card


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", choices=("trial", "probe"))
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--purpose", required=True)
    ap.add_argument("--watch")
    ap.add_argument("--id")
    ap.add_argument("--layout")
    ap.add_argument("--stop-after")
    ap.add_argument("--start-at")
    ap.add_argument("--set", action="append")
    ap.add_argument("--skills")
    ap.add_argument("--safety-notes")
    ap.add_argument("--arm", default="right")
    ap.add_argument("--look", action="append", help="x,y,z (m)；以负号开头时写成 --look=-0.1,0.2,0")
    ap.add_argument("--q", action="append", help="j1..j6（度），逗号分隔；负号开头写成 --q=-90,10,20,-5,-1.5,-4")
    ap.add_argument("--dist", type=float, default=0.25)
    ap.add_argument("--elev", type=float, default=60.0)
    ap.add_argument("--azim", type=float, default=180.0)
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--settle", type=float, default=1.0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if a.which == "trial" and not a.layout:
        ap.error("trial 要 --layout（训练集布局，见 t2_status.py）")
    if a.which == "probe" and not (a.look or a.q):
        ap.error("probe 要至少一个 --look 或 --q")
    card = build(a)
    errs = K.validate(card)
    ok, why, _ = T2.admit(card, ZS)
    text = yaml.safe_dump(card, allow_unicode=True, sort_keys=False)
    print(text)
    if errs:
        print("✗ 卡不合格：" + "；".join(errs))
        return 1
    if not ok:
        print(f"⚠ 现在运行会被 T2 规则拒绝：{why}")
        if "测试集" in why or "训练集" in why:
            return 1
    if a.dry_run:
        return 0
    p = K.queue_dir(ZS) / f"{card['id']}_{card['kind']}.yaml"
    if p.exists():
        print(f"✗ {p} 已存在")
        return 1
    p.write_text(text, encoding="utf-8")
    print(f"已写入 {p}（人运行：bash robodojo/zs/go.sh --card {card['id']}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
