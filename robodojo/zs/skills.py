"""zs skill packs (T040, T2): what the VLM learns in the T2 training phase, frozen for the test phase.

A pack is a directory:
  SKILL.md        text experience; front matter (--- name / description / stage ---) + body (shown to the judge / human)
  constants.yaml  {constants: {...}, overrides: {"dotted.config.key": value}}; only placement-independent quantities:
                  object-frame feature points, system biases (in-hand grasp offset, insertion bias, camera / FK residual),
                  action experience. Absolute placement facts ("where the lock was in layout s0_L4") are rejected.
  hooks.py        optional pi05 constraint script: filter_student(stage, step, q_raw, rows_sim, ctx) -> rows_sim,
                  on_event(stage, kind, info). Exceptions / bad shapes are swallowed and logged; the original rows are
                  used. Whatever comes out still passes the zs safety gate.
  extra/*.md      optional summaries of other skills.
  FROZEN.json     written by freeze(): md5 of every file, total size. A frozen pack whose files changed (or that gained
                  files) refuses to load. Test phase = frozen packs only.

Interface used by T1 (see _work/t039_zs_t1/INTERFACE_T1_T2.md):
  SkillPack.load(path_or_None) / overrides() / notes() / filter_student(...) / on_event(...) / record()
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import time
import traceback
from pathlib import Path

import numpy as np
import yaml

MAX_TEXT_BYTES = 64 * 1024          # all files together
MAX_HOOK_LINES = 400
ALLOWED = re.compile(r"^(SKILL\.md|constants\.yaml|hooks\.py|extra/[A-Za-z0-9_\-]+\.md|FROZEN\.json)$")
# keys that would carry a placement ("where things were in one layout") - not allowed anywhere in constants.yaml
FORBIDDEN_KEY = re.compile(r"(layout|placement|lock_xy|key_xy|lock_pos|key_pos|lock_yaw|key_yaw|lock_pose|key_pose|"
                           r"lock_world|key_world|object_world|^s\d+_l\d+$)", re.I)
LAYOUT_ID = re.compile(r"\bs\d+_L\d+\b")
# config subtrees a pack may not override (placement source, I/O, endpoints, calibration)
FORBIDDEN_OVERRIDE = ("components.scene", "run.out", "robot.obs_endpoint", "robot.action_endpoint", "robot.calib",
                      "robot.eva_config", "frames.")


class SkillPackError(RuntimeError):
    pass


def _md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def _files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts)


def _walk_keys(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield f"{path}.{k}" if path else str(k), str(k)
            yield from _walk_keys(v, f"{path}.{k}" if path else str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _walk_keys(v, f"{path}[{i}]")


def validate_dir(root) -> list[str]:
    """Problems of a pack directory ([] = valid). Does not import hooks.py."""
    root = Path(root)
    err = []
    if not root.is_dir():
        return [f"不是目录：{root}"]
    total = 0
    for p in _files(root):
        rel = p.relative_to(root).as_posix()
        if not ALLOWED.match(rel):
            err.append(f"不允许的文件：{rel}（只允许 SKILL.md / constants.yaml / hooks.py / extra/*.md）")
            continue
        total += p.stat().st_size
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            err.append(f"{rel} 不是 UTF-8 文本")
            continue
        if rel != "FROZEN.json" and LAYOUT_ID.search(text):
            err.append(f"{rel} 里出现了布局编号 {LAYOUT_ID.search(text).group(0)}（skill 包不能含具体摆放）")
        if rel == "hooks.py" and text.count("\n") > MAX_HOOK_LINES:
            err.append(f"hooks.py {text.count(chr(10))} 行 > {MAX_HOOK_LINES}")
    if total > MAX_TEXT_BYTES:
        err.append(f"总大小 {total} B > {MAX_TEXT_BYTES} B")
    if not (root / "SKILL.md").is_file():
        err.append("缺少 SKILL.md")
    else:
        fm = _front_matter((root / "SKILL.md").read_text(encoding="utf-8"))[0]
        for k in ("name", "description"):
            if not fm.get(k):
                err.append(f"SKILL.md front matter 缺少 {k}")
    cy = root / "constants.yaml"
    if cy.is_file():
        try:
            data = yaml.safe_load(cy.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as e:
            return err + [f"constants.yaml 解析失败：{e}"]
        if not isinstance(data, dict):
            err.append("constants.yaml 顶层必须是映射")
            data = {}
        extra = set(data) - {"constants", "overrides", "notes"}
        if extra:
            err.append(f"constants.yaml 只允许 constants / overrides / notes，多了 {sorted(extra)}")
        for full, k in _walk_keys(data.get("constants") or {}):
            if FORBIDDEN_KEY.search(k):
                err.append(f"constants.{full}：键名像具体摆放（{k}），skill 包只能放物体坐标系特征点 / 系统偏差 / 动作经验")
        ov = data.get("overrides") or {}
        if not isinstance(ov, dict):
            err.append("overrides 必须是 {点号键: 值}")
            ov = {}
        for k, v in ov.items():
            if any(str(k).startswith(f) for f in FORBIDDEN_OVERRIDE):
                err.append(f"overrides.{k}：不允许覆盖（摆放来源 / 端口 / 标定 / 坐标系）")
            if FORBIDDEN_KEY.search(str(k).split(".")[-1]):
                err.append(f"overrides.{k}：键名像具体摆放")
            if isinstance(v, (dict, list)):
                for full, kk in _walk_keys(v):
                    if FORBIDDEN_KEY.search(kk):
                        err.append(f"overrides.{k}.{full}：键名像具体摆放")
    fz = root / "FROZEN.json"
    if fz.is_file():
        err += _frozen_problems(root)
    return err


def _front_matter(text: str):
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) == 3:
            try:
                fm = yaml.safe_load(parts[1]) or {}
            except yaml.YAMLError:
                fm = {}
            return (fm if isinstance(fm, dict) else {}), parts[2].strip()
    return {}, text.strip()


def _frozen_problems(root: Path) -> list[str]:
    try:
        fz = json.loads((root / "FROZEN.json").read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        return [f"FROZEN.json 读不了：{e}"]
    err = []
    listed = fz.get("files", {})
    now = {p.relative_to(root).as_posix(): _md5(p) for p in _files(root) if p.name != "FROZEN.json"}
    for rel, m in listed.items():
        if rel not in now:
            err.append(f"冻结后文件被删：{rel}")
        elif now[rel] != m:
            err.append(f"冻结后文件被改：{rel}")
    for rel in now:
        if rel not in listed:
            err.append(f"冻结后多了文件：{rel}")
    return err


def pack_md5(root: Path) -> str:
    h = hashlib.md5()
    for p in _files(root):
        if p.name == "FROZEN.json":
            continue
        h.update(p.relative_to(root).as_posix().encode())
        h.update(_md5(p).encode())
    return h.hexdigest()


def freeze(root, by: str = "agent") -> dict:
    """Validate, write FROZEN.json, make files read-only. Returns the FROZEN record."""
    root = Path(root)
    fz = root / "FROZEN.json"
    if fz.is_file():
        raise SkillPackError(f"{root} 已经冻结（{json.loads(fz.read_text()).get('frozen_at')}）")
    err = validate_dir(root)
    if err:
        raise SkillPackError("不能冻结：" + "；".join(err))
    files = {p.relative_to(root).as_posix(): _md5(p) for p in _files(root)}
    rec = {"name": _front_matter((root / "SKILL.md").read_text(encoding="utf-8"))[0].get("name"),
           "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "by": by, "files": files,
           "total_bytes": sum(p.stat().st_size for p in _files(root)), "md5": pack_md5(root)}
    fz.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    for p in _files(root):
        try:
            p.chmod(0o444)
        except OSError:
            pass
    return rec


class SkillPack:
    """Loaded pack. An empty pack (path None / "") is a no-op with md5 None."""

    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else None
        self.name, self.description, self.body = "empty", "", ""
        self.constants, self._overrides, self.md5, self.frozen = {}, {}, None, False
        self._hooks = None
        self.log: list[dict] = []
        self.stats = {"filter_calls": 0, "filter_changed": 0, "filter_errors": 0, "event_calls": 0, "event_errors": 0}

    @classmethod
    def load(cls, path=None, require_frozen: bool = False) -> "SkillPack":
        pack = cls(path or None)
        if not path:
            if require_frozen:
                raise SkillPackError("测试期必须指定冻结的 skill 包")
            return pack
        root = Path(path)
        err = validate_dir(root)
        if err:
            raise SkillPackError(f"skill 包 {root} 不合格：" + "；".join(err))
        pack.frozen = (root / "FROZEN.json").is_file()
        if require_frozen and not pack.frozen:
            raise SkillPackError(f"skill 包 {root} 没有冻结（测试期只能用冻结的包）")
        fm, body = _front_matter((root / "SKILL.md").read_text(encoding="utf-8"))
        pack.name, pack.description, pack.body = str(fm.get("name")), str(fm.get("description", "")), body
        pack.stage = fm.get("stage")
        cy = root / "constants.yaml"
        if cy.is_file():
            data = yaml.safe_load(cy.read_text(encoding="utf-8")) or {}
            pack.constants = data.get("constants") or {}
            pack._overrides = data.get("overrides") or {}
            pack.const_notes = data.get("notes")
        pack.md5 = pack_md5(root)
        hp = root / "hooks.py"
        if hp.is_file():
            spec = importlib.util.spec_from_file_location(f"zs_skill_hooks_{pack.md5[:8]}", hp)
            mod = importlib.util.module_from_spec(spec)
            mod.CONSTANTS = pack.constants
            try:
                spec.loader.exec_module(mod)
            except Exception as e:  # noqa: BLE001
                raise SkillPackError(f"hooks.py 加载失败：{e!r}") from e
            pack._hooks = mod
        return pack

    # ---------------------------------------------------------------- interface
    def overrides(self) -> dict:
        return dict(self._overrides)

    def notes(self) -> str:
        if self.path is None:
            return ""
        parts = [f"# skill 包 {self.name}：{self.description}", self.body]
        extra = self.path / "extra"
        if extra.is_dir():
            for p in sorted(extra.glob("*.md")):
                parts.append(p.read_text(encoding="utf-8").strip())
        if self.constants:
            parts.append("常数：" + json.dumps(self.constants, ensure_ascii=False))
        return "\n\n".join(x for x in parts if x)

    def _log(self, **rec):
        rec["wall"] = time.time()
        self.log.append(rec)
        if len(self.log) > 2000:
            del self.log[:1000]

    def drain_log(self) -> list[dict]:
        out, self.log = self.log, []
        return out

    def filter_student(self, stage: str, step: int, q_raw, rows_sim, ctx: dict | None = None):
        fn = getattr(self._hooks, "filter_student", None) if self._hooks else None
        if fn is None:
            return rows_sim
        self.stats["filter_calls"] += 1
        rows = np.asarray(rows_sim, np.float64)
        try:
            c = dict(ctx or {})
            c.setdefault("constants", self.constants)
            out = fn(stage, int(step), np.asarray(q_raw, np.float64).copy(), rows.copy(), c)
            if out is None:
                return rows_sim
            out = np.asarray(out, np.float64)
            if out.shape != rows.shape:
                raise ValueError(f"hooks 返回形状 {out.shape}，应为 {rows.shape}")
            if not np.all(np.isfinite(out)):
                raise ValueError("hooks 返回了 NaN / inf")
        except Exception as e:  # noqa: BLE001
            self.stats["filter_errors"] += 1
            self._log(kind="filter_error", stage=stage, step=step, error=repr(e)[:300], trace=traceback.format_exc()[-800:])
            return rows_sim
        if not np.allclose(out, rows):
            self.stats["filter_changed"] += 1
            self._log(kind="filter_changed", stage=stage, step=step, max_delta=float(np.abs(out - rows).max()))
        return out

    def on_event(self, stage: str, kind: str, info: dict | None = None) -> None:
        fn = getattr(self._hooks, "on_event", None) if self._hooks else None
        if fn is None:
            return
        self.stats["event_calls"] += 1
        try:
            fn(stage, kind, dict(info or {}))
        except Exception as e:  # noqa: BLE001
            self.stats["event_errors"] += 1
            self._log(kind="event_error", stage=stage, event=kind, error=repr(e)[:300])

    def record(self) -> dict:
        files = {}
        if self.path is not None:
            files = {p.relative_to(self.path).as_posix(): _md5(p) for p in _files(self.path)}
        return {"name": self.name, "path": str(self.path) if self.path else None, "md5": self.md5, "frozen": self.frozen,
                "files": files, "overrides": self._overrides, "stats": dict(self.stats)}


TEMPLATE_SKILL = """---
name: {name}
description: T2 训练期 skill 包（{name}）——一句话说明它解决什么问题
stage: [a2, a3, carry, a4]
---

## 经验（文字）
- 写观察到的系统偏差、为什么、怎么用；不写某个布局下物体在哪。

## 常数（见 constants.yaml）
- 例：在手抓取偏移（钥匙尖相对 TCP，接收手系，mm）、插入偏置、相机 / FK 残差。
"""

TEMPLATE_CONST = """# 只放与摆放无关的量：物体坐标系特征点、系统偏差、动作经验。键名不能带 layout / placement / lock_xy / key_xy 等。
constants: {}
# 覆盖 InsertKey 框架配置（点号键 → 值），例：components.insert.lat_m: 0.001
overrides: {}
"""

TEMPLATE_HOOKS = '''"""pi05 限制脚本（可选）。filter_student 每块学生动作执行前调用一次；返回同形状的 rows_sim（仿真零位 14 维）。
抛异常 / 形状不对 / NaN → 框架记录并用原动作。CONSTANTS = constants.yaml 的 constants。"""
import numpy as np


def filter_student(stage, step, q_raw, rows_sim, ctx):
    return rows_sim


def on_event(stage, kind, info):
    pass
'''


def new_pack(root, name: str, hooks: bool = False) -> Path:
    root = Path(root)
    if root.exists() and any(root.iterdir()):
        raise SkillPackError(f"{root} 已存在且非空")
    root.mkdir(parents=True, exist_ok=True)
    (root / "SKILL.md").write_text(TEMPLATE_SKILL.format(name=name), encoding="utf-8")
    (root / "constants.yaml").write_text(TEMPLATE_CONST, encoding="utf-8")
    if hooks:
        (root / "hooks.py").write_text(TEMPLATE_HOOKS, encoding="utf-8")
    return root
