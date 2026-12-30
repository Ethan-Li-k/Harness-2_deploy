"""T2 test period (T039): freeze the training pack, and load the frozen pack read-only for test cards.

    python -m zs.t2.testtime freeze      (bash robodojo/zs/t2/freeze.sh)  human, after round 3:
        copies packs/work -> packs/frozen_<time>/, checks every skill, size cap, MANIFEST.json (md5), files read-only,
        writes run/frozen.json {path, pack_md5}; from then on t2_explore cards are refused (training period over).
    python -m zs.t2.testtime show        frozen pack: md5, skills, params, text

Test cards (A line, tier T2) put the pack in components: {skillpack: frozen, skillpack_md5: <pack_md5>} and call
load_for_card(card): md5 must equal the card's (and run/frozen.json), otherwise SkillPackError -> the card must not run.
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import yaml

from . import skillpack as SP

T2_DIR = Path(__file__).resolve().parent


def frozen_info(t2_dir: Path = T2_DIR) -> dict | None:
    p = t2_dir / "run" / "frozen.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def freeze_training(t2_dir: Path = T2_DIR) -> dict:
    cfg = yaml.safe_load((t2_dir / "t2.yaml").read_text(encoding="utf-8"))
    if frozen_info(t2_dir):
        raise SP.SkillPackError(f"已经冻结过：{frozen_info(t2_dir)}")
    src = t2_dir / cfg["pack_dir"]
    if not src.is_dir() or not any(p.is_dir() for p in src.iterdir()):
        raise SP.SkillPackError(f"训练期 skill 包是空的：{src}")
    dst = t2_dir / "packs" / f"frozen_{time.strftime('%Y%m%d_%H%M%S')}"
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", ".*.tmp"))
    try:
        man = SP.freeze(dst, max_bytes=int(cfg["max_pack_bytes"]))
    except Exception:
        shutil.rmtree(dst, ignore_errors=True)
        raise
    info = {"path": str(dst.relative_to(t2_dir)), "pack_md5": man["pack_md5"], "total_bytes": man["total_bytes"],
            "skills": man["skills"], "frozen_at": man["frozen_at"]}
    (t2_dir / "run").mkdir(exist_ok=True)
    (t2_dir / "run" / "frozen.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    return info


def load_for_card(card: dict, t2_dir: Path = T2_DIR, on_event=None) -> SP.SkillPack:
    comp = card.get("components", {}) or {}
    want = comp.get("skillpack_md5")
    info = frozen_info(t2_dir)
    if info is None:
        raise SP.SkillPackError("还没有冻结的 skill 包（先 bash robodojo/zs/t2/freeze.sh）")
    path = comp.get("skillpack", "frozen")
    path = t2_dir / (info["path"] if path in ("frozen", None, "") else path)
    pack = SP.load(path, frozen=True, on_event=on_event)
    if pack.md5 != info["pack_md5"]:
        raise SP.SkillPackError(f"skill 包 md5 {pack.md5} ≠ 冻结记录 {info['pack_md5']}")
    if want and want != pack.md5:
        raise SP.SkillPackError(f"skill 包 md5 {pack.md5} ≠ 试验卡上写的 {want}")
    return pack


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    cmd = argv[0] if argv else "show"
    if cmd == "freeze":
        info = freeze_training()
        print("已冻结：" + json.dumps(info, ensure_ascii=False, indent=1))
        print(f"\n测试期试验卡写：components: {{skillpack: frozen, skillpack_md5: {info['pack_md5']}}}")
        return 0
    if cmd == "show":
        info = frozen_info()
        if not info:
            print("还没有冻结的 skill 包")
            return 1
        pack = load_for_card({"components": {}})
        print(f"{info['path']}  md5 {pack.md5}  {info['total_bytes']} 字节  skills {pack.names()}\nparams "
              f"{json.dumps(pack.params, ensure_ascii=False)}\n\n{pack.text}")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
