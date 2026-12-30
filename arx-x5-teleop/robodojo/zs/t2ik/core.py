"""T2 training-phase bookkeeping (T040): config, rounds, budget, train / test layout split.

Robot time of a trial = t2.json "robot_s" (written by the T2 kinds around the run, excludes the human's card reading
and verdict) or, if missing, summary.json "seconds". A round's budget = configs/t2.yaml round_minutes.
"""
from __future__ import annotations

import json
import random
import re
import shutil
import time
from pathlib import Path

import yaml

from .. import common as C

LAYOUT_RE = re.compile(r"^s(\d+)_L(\d+)$")


# ---------------------------------------------------------------- config / state
def load_cfg(zs_dir: Path = C.ZS_DIR) -> dict:
    return yaml.safe_load((Path(zs_dir) / "configs" / "t2.yaml").read_text(encoding="utf-8"))


def state_path(zs_dir: Path = C.ZS_DIR) -> Path:
    return Path(zs_dir) / "t2ik" / "state.json"


def load_state(zs_dir: Path = C.ZS_DIR) -> dict:
    p = state_path(zs_dir)
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {"current": None, "rounds": {}, "finished": None}


def save_state(st: dict, zs_dir: Path = C.ZS_DIR):
    p = state_path(zs_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(p)


def pack_dir(zs_dir: Path, rel: str) -> Path:
    return Path(zs_dir) / rel


def open_round(n: int, zs_dir: Path = C.ZS_DIR) -> dict:
    """Start round n (1..rounds). Rounds go in order; only one open at a time; nothing after finish."""
    from ..skills import new_pack, pack_md5
    cfg, st = load_cfg(zs_dir), load_state(zs_dir)
    n = int(n)
    if st.get("finished"):
        raise RuntimeError("训练期已经结束（skill 包已冻结），不能再开轮次")
    if st.get("current") is not None:
        raise RuntimeError(f"第 {st['current']} 轮还没结束")
    if not 1 <= n <= int(cfg["rounds"]):
        raise RuntimeError(f"轮次必须在 1..{cfg['rounds']}")
    if str(n) in st["rounds"]:
        raise RuntimeError(f"第 {n} 轮已经开过")
    if n > 1 and str(n - 1) not in st["rounds"]:
        raise RuntimeError(f"先做第 {n - 1} 轮")
    wp = pack_dir(zs_dir, cfg["working_pack"])
    if not wp.is_dir():
        new_pack(wp, "t2_work", hooks=True)
    st["current"] = n
    st["rounds"][str(n)] = {"opened": time.strftime("%Y-%m-%d %H:%M:%S"), "opened_wall": time.time(), "closed": None,
                            "pack_md5_open": pack_md5(wp)}
    save_state(st, zs_dir)
    return st


def close_round(zs_dir: Path = C.ZS_DIR) -> dict:
    """End the current round: snapshot the working pack to round_pack (frozen) and record its md5."""
    from ..skills import freeze
    cfg, st = load_cfg(zs_dir), load_state(zs_dir)
    n = st.get("current")
    if n is None:
        raise RuntimeError("没有进行中的轮次")
    wp = pack_dir(zs_dir, cfg["working_pack"])
    snap = pack_dir(zs_dir, cfg["round_pack"].format(n=n))
    if snap.exists():
        shutil.rmtree(snap)
    shutil.copytree(wp, snap, ignore=shutil.ignore_patterns("__pycache__", "FROZEN.json"))
    rec = freeze(snap, by=f"t2 round {n} close")
    r = st["rounds"][str(n)]
    r.update(closed=time.strftime("%Y-%m-%d %H:%M:%S"), closed_wall=time.time(), pack_md5_close=rec["md5"],
             snapshot=str(snap.relative_to(zs_dir)), used=round_usage(n, zs_dir))
    st["current"] = None
    save_state(st, zs_dir)
    return st


def finish(zs_dir: Path = C.ZS_DIR) -> dict:
    """End of the training phase: copy the working pack to final_pack and freeze it (test phase reads only that)."""
    from ..skills import freeze
    cfg, st = load_cfg(zs_dir), load_state(zs_dir)
    if st.get("current") is not None:
        raise RuntimeError(f"先结束第 {st['current']} 轮")
    if st.get("finished"):
        raise RuntimeError("已经结束过")
    wp, fp = pack_dir(zs_dir, cfg["working_pack"]), pack_dir(zs_dir, cfg["final_pack"])
    if fp.exists():
        raise RuntimeError(f"{fp} 已存在")
    shutil.copytree(wp, fp, ignore=shutil.ignore_patterns("__pycache__", "FROZEN.json"))
    rec = freeze(fp, by="t2 finish")
    st["finished"] = {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "final_pack": cfg["final_pack"], "md5": rec["md5"],
                      "total_bytes": rec["total_bytes"]}
    save_state(st, zs_dir)
    return st


# ---------------------------------------------------------------- budget
def _trials(zs_dir: Path):
    root = Path(zs_dir) / "trials"
    if not root.is_dir():
        return
    for d in sorted(root.iterdir()):
        if not d.is_dir() or not (d / "card.yaml").is_file():
            continue
        try:
            card = yaml.safe_load((d / "card.yaml").read_text(encoding="utf-8")) or {}
        except yaml.YAMLError:
            continue
        yield d, card


def trial_robot_s(d: Path) -> float:
    t2 = d / "t2.json"
    if t2.is_file():
        try:
            return float(json.loads(t2.read_text(encoding="utf-8")).get("robot_s", 0.0))
        except Exception:  # noqa: BLE001
            pass
    s = d / "summary.json"
    if s.is_file():
        try:
            return float(json.loads(s.read_text(encoding="utf-8")).get("seconds", 0.0))
        except Exception:  # noqa: BLE001
            pass
    return 0.0


def trial_events(d: Path) -> list[dict]:
    p = d / "events.jsonl"
    out = []
    if p.is_file():
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def round_trials(n: int, zs_dir: Path = C.ZS_DIR) -> list[tuple[Path, dict]]:
    return [(d, c) for d, c in _trials(zs_dir)
            if c.get("tier") == "T2" and str((c.get("params") or {}).get("t2_round")) == str(n)]


def round_usage(n: int, zs_dir: Path = C.ZS_DIR) -> dict:
    cfg = load_cfg(zs_dir)
    used, trials, interventions, refusals, outcomes = 0.0, 0, 0, 0, {}
    for d, c in round_trials(n, zs_dir):
        trials += 1
        used += trial_robot_s(d)
        for e in trial_events(d):
            if e.get("kind") == "operator":
                interventions += 1
            elif e.get("kind") in ("gate_refused", "gate_stop"):
                refusals += 1
        s = d / "summary.json"
        if s.is_file():
            o = json.loads(s.read_text(encoding="utf-8")).get("outcome", "?")
            outcomes[o] = outcomes.get(o, 0) + 1
    limit = float(cfg["round_minutes"]) * 60.0
    return {"round": n, "trials": trials, "robot_s": round(used, 1), "limit_s": limit, "remaining_s": round(limit - used, 1),
            "interventions": interventions, "gate_refusals": refusals, "outcomes": outcomes, "vlm": vlm_usage(n, zs_dir)}


def vlm_usage(n: int, zs_dir: Path = C.ZS_DIR) -> dict:
    """VLM calls in round n: judge_opus log lines + assistant turns / tokens of Claude Code sessions run in zs/ while the
    round was open (best effort; the agent's own analysis between rounds is not robot time but is still reported)."""
    cfg, st = load_cfg(zs_dir), load_state(zs_dir)
    r = st.get("rounds", {}).get(str(n))
    out = {"judge_calls": 0, "agent_turns": 0, "agent_input_tokens": 0, "agent_output_tokens": 0}
    if not r:
        return out
    t0, t1 = r.get("opened_wall", 0), r.get("closed_wall") or time.time()
    lp = Path(zs_dir) / cfg["vlm_log"]
    if lp.is_file():
        for line in lp.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if t0 <= rec.get("wall", 0) <= t1:
                out["judge_calls"] += 1
    proj = Path(str(cfg.get("claude_projects", "~/.claude/projects"))).expanduser()
    slug = str(Path(zs_dir).resolve()).replace("/", "-")
    d = proj / slug
    if d.is_dir():
        for f in d.glob("*.jsonl"):
            if f.stat().st_mtime < t0:
                continue
            for line in f.read_text(encoding="utf-8", errors="ignore").splitlines():
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("type") != "assistant":
                    continue
                ts = rec.get("timestamp")
                try:
                    w = time.mktime(time.strptime(ts[:19], "%Y-%m-%dT%H:%M:%S")) - time.timezone if ts else 0
                except Exception:  # noqa: BLE001
                    w = 0
                if w and not t0 <= w <= t1:
                    continue
                u = (rec.get("message") or {}).get("usage") or {}
                out["agent_turns"] += 1
                out["agent_input_tokens"] += int(u.get("input_tokens", 0)) + int(u.get("cache_read_input_tokens", 0)) + \
                    int(u.get("cache_creation_input_tokens", 0))
                out["agent_output_tokens"] += int(u.get("output_tokens", 0))
    return out


# ---------------------------------------------------------------- protocol (train / test layouts)
def make_split(placements_yaml: Path, out: Path, seed: int = 20261115, test_layouts: int = 17) -> dict:
    """Split the official layouts by layout index L (all seeds of one L go to the same side, so train and test never share
    a layout): `test_layouts` L ids -> test, the rest -> train. Writes out (yaml) and returns it with its md5."""
    pl = yaml.safe_load(Path(placements_yaml).read_text(encoding="utf-8"))["placements"]
    ids = sorted(k for k in pl if LAYOUT_RE.match(k))
    ls = sorted({int(LAYOUT_RE.match(k).group(2)) for k in ids})
    rng = random.Random(seed)
    test_l = sorted(rng.sample(ls, test_layouts))
    test = [k for k in ids if int(LAYOUT_RE.match(k).group(2)) in test_l]
    train = [k for k in ids if k not in test]
    doc = {"note": "T040：InsertKey 官方 165 布局按布局号 L 划分（同一 L 的三个 seed 在同一侧），训练期（T2 探索）只能用 train，"
                   "四档测试统一用 test。生成后不再改；改了 md5 会变，报告里会显示。",
           "source": str(placements_yaml), "seed": seed, "split_by": "layout index L",
           "test_L": test_l, "train": train, "test": test,
           "counts": {"train": len(train), "test": len(test),
                      "test_giver_left": sum(pl[k]["giver"] == "left" for k in test),
                      "train_giver_left": sum(pl[k]["giver"] == "left" for k in train)}}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    doc["md5"] = C.md5_file(out)
    return doc


def load_split(zs_dir: Path = C.ZS_DIR) -> dict:
    p = Path(zs_dir) / load_cfg(zs_dir)["protocol"]
    if not p.is_file():
        raise RuntimeError(f"缺少训练 / 测试布局划分 {p}")
    d = yaml.safe_load(p.read_text(encoding="utf-8"))
    d["md5"] = C.md5_file(p)
    return d


# ---------------------------------------------------------------- admission (used by the T2 kinds before moving)
def admit(card: dict, zs_dir: Path = C.ZS_DIR) -> tuple[bool, str, dict]:
    """(ok, why, info) for a T2 card: tier T2, t2_round = the open round, budget left, layout in the train split."""
    if card.get("tier") != "T2":
        return False, "T2 卡的 tier 必须是 T2", {}
    params = card.get("params") or {}
    if params.get("t2_round") in (None, ""):
        return False, "params.t2_round 必填", {}
    st = load_state(zs_dir)
    if st.get("finished"):
        return False, "训练期已结束（skill 包已冻结），T2 训练卡不再运行", {}
    cur = st.get("current")
    if cur is None:
        return False, "没有进行中的轮次（Agent 先 t2_status.py --open N）", {}
    if str(params["t2_round"]) != str(cur):
        return False, f"卡写的是第 {params['t2_round']} 轮，当前是第 {cur} 轮", {}
    use = round_usage(cur, zs_dir)
    cfg = load_cfg(zs_dir)
    if use["remaining_s"] < float(cfg["min_start_s"]):
        return False, f"第 {cur} 轮机械臂时间已用完（已用 {use['robot_s']:.0f} s / {use['limit_s']:.0f} s）", use
    lay = card.get("layout")
    if lay:
        sp = load_split(zs_dir)
        if lay in sp["test"]:
            return False, f"布局 {lay} 属于测试集，训练期不能用", use
        if LAYOUT_RE.match(str(lay)) and lay not in sp["train"]:
            return False, f"布局 {lay} 不在训练集清单里", use
    return True, "ok", use


def write_t2_json(trial, robot_s: float, **kw):
    trial.save_json("t2.json", {"robot_s": round(float(robot_s), 2), **kw})
