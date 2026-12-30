"""T2 training trial (T040): an InsertKey run (T1's insertkey_stages) under the T2 rules.

Before moving: tier T2, params.t2_round = the open round, budget left in that round, layout in the TRAIN split
(protocol/insertkey_split.yaml). components.skills defaults to the working pack (configs/t2.yaml working_pack); an
explicit pack must live under zs/skills/. The world given to T1 is capped at the round's remaining robot time.
Everything else (stop_after, params.start_at, params.set, components) is passed to T1 unchanged.
"""
from __future__ import annotations

import time
from pathlib import Path

from ..t2ik import core as T2

MOVES_ARM = True
DESCRIPTION = "T2 训练期试验：在训练布局上跑 InsertKey（T1 框架 + 当前 skill 包），计入本轮机械臂时间"


def _t1_module():
    try:
        from . import insertkey_stages  # T1 (main session) owns this module
    except ImportError as e:
        raise RuntimeError(f"T1 insertkey_stages 尚未部署（{e}）") from e
    return insertkey_stages


def run(ctx):
    card = ctx.card
    ok, why, use = T2.admit(card, ctx.zs_dir)
    if not ok:
        ctx.trial.event("t2_refused", why=why, usage=use)
        print(f"✗ T2 不允许运行这张卡：{why}")
        return "refused_t2", {"why": why, "usage": use}
    if not card.get("layout"):
        return "refused_t2", {"why": "t2_trial 必须写 layout（训练集里的布局）"}
    try:
        t1 = _t1_module()
    except RuntimeError as e:
        ctx.trial.event("t2_error", why=str(e))
        print(f"✗ {e}")
        return "error", {"why": str(e)}
    cfg = T2.load_cfg(ctx.zs_dir)
    comps = card.setdefault("components", {})
    skills_root = (Path(ctx.zs_dir) / "skills").resolve()
    pack = comps.get("skills") or cfg["working_pack"]
    pack_path = Path(pack) if Path(pack).is_absolute() else Path(ctx.zs_dir) / pack
    if skills_root not in pack_path.resolve().parents:
        return "refused_t2", {"why": f"skill 包必须在 zs/skills/ 下：{pack_path}"}
    from ..skills import SkillPack, SkillPackError
    try:
        sp = SkillPack.load(pack_path)
    except SkillPackError as e:
        return "refused_t2", {"why": str(e)}
    comps["skills"] = str(pack_path)
    cap = min(float(use["remaining_s"]), float(ctx.gate.cfg["max_trial_s"]))
    orig = ctx.make_world

    def capped_world(**kw):
        kw["max_trial_s"] = min(float(kw.get("max_trial_s") or cap), cap)
        return orig(**kw)

    ctx.make_world = capped_world
    ctx.trial.event("t2_trial_start", round=card["params"]["t2_round"], skills=sp.record(), cap_s=cap, usage=use)
    t0 = time.monotonic()
    try:
        outcome, det = t1.run(ctx)
    finally:
        T2.write_t2_json(ctx.trial, time.monotonic() - t0, kind="t2_trial", round=card["params"]["t2_round"],
                         layout=card.get("layout"), skills_path=str(pack_path), skills_md5=sp.md5)
    return outcome, det
