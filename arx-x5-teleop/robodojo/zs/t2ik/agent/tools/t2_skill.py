"""Skill packs (no arm motion).

  python t2_skill.py new <dir> --name NAME [--hooks]     new pack from the template (dir under zs/skills/)
  python t2_skill.py validate <dir>                      rules: no placement facts, size, allowed files, hooks loadable
  python t2_skill.py show <dir>                          notes / overrides / md5 as T1 will see them
  python t2_skill.py diff <dirA> <dirB>                  unified diff of two packs
  python t2_skill.py freeze <dir>                        write FROZEN.json + read-only (irreversible for that dir)
  python t2_skill.py try-hooks <dir> --stage a2          run filter_student on a dummy block (shape / error check)
Relative dirs are taken relative to zs/.
"""
import argparse
import difflib
import json
import sys
from pathlib import Path

import numpy as np

ZS = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ZS.parent))

from zs import common as C  # noqa: E402
from zs import skills as S  # noqa: E402


def _p(s) -> Path:
    p = Path(s)
    return p if p.is_absolute() else ZS / p


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("new", "validate", "show", "diff", "freeze", "try-hooks"))
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--name")
    ap.add_argument("--hooks", action="store_true")
    ap.add_argument("--stage", default="a2")
    a = ap.parse_args(argv)
    d = _p(a.dirs[0])
    if a.cmd == "new":
        S.new_pack(d, a.name or d.name, hooks=a.hooks)
        print(f"已建 {d}")
        return 0
    if a.cmd == "validate":
        err = S.validate_dir(d)
        if not err:
            try:
                S.SkillPack.load(d)
            except S.SkillPackError as e:
                err = [str(e)]
        print("合格" if not err else "不合格：\n  " + "\n  ".join(err))
        return 0 if not err else 1
    if a.cmd == "show":
        pk = S.SkillPack.load(d)
        print(json.dumps({k: v for k, v in pk.record().items() if k != "stats"}, ensure_ascii=False, indent=1))
        print("\n--- notes ---\n" + pk.notes())
        return 0
    if a.cmd == "diff":
        b = _p(a.dirs[1])
        names = sorted({p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file()} |
                       {p.relative_to(b).as_posix() for p in b.rglob("*") if p.is_file()})
        for n in names:
            if "__pycache__" in n:
                continue
            x = (d / n).read_text(encoding="utf-8").splitlines() if (d / n).is_file() else []
            y = (b / n).read_text(encoding="utf-8").splitlines() if (b / n).is_file() else []
            for line in difflib.unified_diff(x, y, f"{d.name}/{n}", f"{b.name}/{n}", lineterm=""):
                print(line)
        return 0
    if a.cmd == "freeze":
        rec = S.freeze(d)
        print(json.dumps(rec, ensure_ascii=False, indent=1))
        return 0
    if a.cmd == "try-hooks":
        pk = S.SkillPack.load(d)
        rows = np.tile(C.to_sim(C.home_raw()), (5, 1))
        out = pk.filter_student(a.stage, 0, C.home_raw(), rows, {"giver": 0, "receiver": 1, "step_in_stage": 0})
        print(f"形状 {np.shape(out)}，最大改动 {float(np.abs(np.asarray(out) - rows).max()):.4f} rad；日志 {pk.drain_log()}；{pk.stats}")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
