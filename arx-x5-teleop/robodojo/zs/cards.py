"""Trial cards (T037): written by the agent into zs/queue/<id>_<kind>.yaml, run by the human with go.sh.

Fields: id, kind, task, tier, layout, purpose, watch, safety_notes, params, components, stop_after, budget.
queue/state.json keeps per card: status (pending / done / skipped), trials (record dirs), last outcome.
"""
from __future__ import annotations

import json
from pathlib import Path

import yaml

from . import common as C

# kind -> (moves the arm, implemented, description)
KINDS = {
    "check": (False, True, "只读检查：观测、三路相机、闸门对当前位姿的判定、相机适配预览、站点常数一致性"),
    "gate_selftest": (False, True, "只读：用当前位姿构造越界指令，确认闸门真的拒绝 / 裁剪（不发任何指令）"),
    "home": (True, True, "两臂回 HOME（先把低于 12 cm 的指尖竖直抬起，再走关节直线，回零速度）"),
    "plug_stages": (True, False, "插头：仿真 pi05 学生 S1–S3 + S4–S6（Astra + measure_plug_offset），可 stop_after"),
    "insertkey_stages": (True, False, "InsertKey：仿真 A2 / A3 学生 + 搬运 + A4（仿真 gstkc），可 stop_after"),
    "kp_sweep": (True, False, "KPNet 数据：插入手带腕部相机沿预计算路径扫视摆好的物体"),
    "t2_explore": (True, False, "T2 训练期：VLM 探索 / 测量，产出 skill 包"),
}


def plugin_path(kind: str, zs_dir: Path = C.ZS_DIR) -> Path:
    """T039: a kind is run by zs/kinds/<kind>.py (functions MOVES_ARM: bool, DESCRIPTION: str, run(ctx) -> (outcome, details)).
    Built-in kinds (check / gate_selftest / home) stay in runner.py."""
    return Path(zs_dir) / "kinds" / f"{kind}.py"


def _plugin_meta(kind: str):
    """(moves_arm, description) read from the plugin source without importing it (go --list must stay light)."""
    p = plugin_path(kind)
    if not p.is_file():
        return None
    mv, desc = True, ""
    for line in p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("MOVES_ARM"):
            mv = "False" not in s.split("=", 1)[1]
        elif s.startswith("DESCRIPTION"):
            desc = s.split("=", 1)[1].strip().strip("\"'")
    return mv, desc


def kind_info(kind: str):
    """(moves_arm, implemented, description) for built-in or plugin kinds; None = unknown kind."""
    meta = _plugin_meta(kind) if kind else None
    if meta is not None:
        return meta[0], True, meta[1] or KINDS.get(kind, (True, True, ""))[2]
    return KINDS.get(kind)
TIERS = ("T1", "T2", "T3", "T4", "none")
TASKS = ("plug", "insertkey", "fillegg", "none")   # T042: fillegg = FillEggHolder
BUDGET_KEYS = ("real_images", "teleop_episodes", "human_3d_points", "human_minutes", "robot_minutes", "vlm_calls")


def queue_dir(zs_dir: Path = C.ZS_DIR) -> Path:
    d = Path(zs_dir) / "queue"
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_state(zs_dir: Path = C.ZS_DIR) -> dict:
    p = queue_dir(zs_dir) / "state.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def save_state(state: dict, zs_dir: Path = C.ZS_DIR):
    p = queue_dir(zs_dir) / "state.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(p)


def card_files(zs_dir: Path = C.ZS_DIR) -> list[Path]:
    return sorted(p for p in queue_dir(zs_dir).glob("*.yaml"))


def load(path: Path) -> dict:
    card = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    card.setdefault("params", {})
    card.setdefault("components", {})
    card.setdefault("budget", {})
    return card


def validate(card: dict) -> list[str]:
    err = []
    for k in ("id", "kind", "task", "tier", "purpose"):
        if not card.get(k):
            err.append(f"缺少 {k}")
    info = kind_info(card.get("kind"))
    if info is None:
        err.append(f"未知 kind {card.get('kind')!r}（可选：{', '.join(KINDS)}，或 zs/kinds/<kind>.py）")
    elif not info[1]:
        err.append(f"kind {card['kind']} 还没有实现")
    if card.get("tier") not in TIERS:
        err.append(f"tier 必须是 {TIERS}")
    if card.get("task") not in TASKS:
        err.append(f"task 必须是 {TASKS}")
    for k in card.get("budget", {}):
        if k not in BUDGET_KEYS:
            err.append(f"budget 未知字段 {k}（可选：{', '.join(BUDGET_KEYS)}）")
    if moves_arm(card) and not str(card.get("safety_notes", "")).strip():
        err.append("会动臂的卡必须写 safety_notes（这张卡有没有新的动作类型、人要特别注意什么）")
    return err


def moves_arm(card: dict) -> bool:
    info = kind_info(card.get("kind"))
    return True if info is None else bool(info[0])


def next_pending(zs_dir: Path = C.ZS_DIR) -> Path | None:
    st = load_state(zs_dir)
    for p in card_files(zs_dir):
        cid = str(load(p).get("id"))
        if st.get(cid, {}).get("status", "pending") == "pending":
            return p
    return None


def find(card_id: str, zs_dir: Path = C.ZS_DIR) -> Path | None:
    for p in card_files(zs_dir):
        if str(load(p).get("id")) == str(card_id):
            return p
    return None


def mark(card_id: str, status: str, trial_dir: str | None = None, outcome: str | None = None, zs_dir: Path = C.ZS_DIR):
    st = load_state(zs_dir)
    rec = st.setdefault(str(card_id), {"status": "pending", "trials": []})
    rec["status"] = status
    if trial_dir:
        rec["trials"].append(trial_dir)
    if outcome:
        rec["last_outcome"] = outcome
    save_state(st, zs_dir)


def describe(card: dict) -> str:
    mv = "会动臂" if moves_arm(card) else "不动臂"
    lines = [f"试验卡 {card.get('id')}  [{card.get('kind')} · {card.get('task')} · {card.get('tier')} · {mv}]",
             f"  目的：{card.get('purpose')}"]
    if card.get("layout"):
        lines.append(f"  布局：{card['layout']}（摆放页 http://<franka>:8095/placement/ ）")
    if card.get("stop_after"):
        lines.append(f"  停在：{card['stop_after']}")
    for k in ("components", "params"):
        if card.get(k):
            lines.append(f"  {k}：{json.dumps(card[k], ensure_ascii=False)}")
    if card.get("watch"):
        lines.append(f"  要观察：{card['watch']}")
    if card.get("safety_notes"):
        lines.append(f"  安全说明：{card['safety_notes']}")
    if card.get("budget"):
        lines.append(f"  信息预算：{json.dumps(card['budget'], ensure_ascii=False)}")
    return "\n".join(lines)
