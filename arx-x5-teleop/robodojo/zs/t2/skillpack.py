"""T2 skill pack (T039): what Opus 5.5 learns in the training rounds, frozen for the test period.

A pack is a directory of skills, one sub-directory each (name: [a-z0-9_-]{1,40}):
  <pack>/<skill>/SKILL.md        text experience (goes into the VLM prompt in the test period)
  <pack>/<skill>/params.yaml     numeric constants, keys start with "plug." (e.g. plug.insert_bias_mm: [dx, dy, dz])
  <pack>/<skill>/constraint.py   optional limit script for the pi05 student: def filter(stage, chunk, ctx) -> chunk
  <pack>/overrides.yaml          written by the HUMAN only (python -m zs.t2.skillpack allow ...): checker findings accepted
  <pack>/MANIFEST.json           written by freeze(): md5 of every file, sizes, pack md5

Rules (test plan T2): only layout-independent quantities (object-frame feature points, system biases, action
experience); nothing like "where the object was in some placement". check_skill() is a simple screen for that (station
coordinates, layout / seed names); a finding blocks the skill unless the human accepted it in overrides.yaml.
Limit scripts are pure functions: AST whitelist (numpy / math only, no IO, no dunder, no exec), restricted builtins,
output shape / finiteness checked on every call; a failing skill is skipped and reported, never crashes the run.

API used by the T1/T2 runtime (A line):
  pack = load(pack_dir, frozen=True)      # frozen=True: MANIFEST md5 must match, no extra files, size cap
  pack.params, pack.text, pack.md5, pack.skills
  chunk = pack.filter_chunk(stage, chunk_sim, ctx)   # ctx: q_raw (14), tips_station (2, 3), stage, step, ...
  manifest = freeze(pack_dir)
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import yaml

NAME_RE = re.compile(r"^[a-z0-9_-]{1,40}$")
FILES = ("SKILL.md", "params.yaml", "constraint.py")
MAX_PACK_BYTES = 64 * 1024
MAX_FILE_BYTES = 16 * 1024

# ---- layout-independence screen (heuristic; the human can accept a finding in overrides.yaml)
_BAD_KEY_PARTS = ("layout", "seed", "station", "placement", "world", "abs_", "_abs", "strip_xy", "charger_xy",
                  "strip_pos", "charger_pos", "target_xy", "goal_xy")
_TEXT_PATTERNS = [
    (re.compile(r"(layout|布局|seed|种子)\s*[_#:=：]?\s*[A-Za-z]?\d+", re.I), "提到具体布局 / seed"),
    (re.compile(r"(工位系|工位坐标|站点系|station|world|世界系)[^\n]{0,30}?[-+]?\d*\.\d{2,}", re.I), "疑似站点系绝对坐标"),
    (re.compile(r"(插排|充电器|strip|charger|socket|outlet)[^\n]{0,12}(在|位于|at|located)[^\n]{0,20}?[xy]\s*[=:：]?\s*[-+]?\d*\.\d+", re.I),
     "疑似某次摆放下物体的位置"),
]

# ---- limit-script whitelist
_ALLOWED_IMPORTS = {"numpy", "math"}
_FORBIDDEN_NAMES = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "getattr", "setattr", "delattr",
                    "input", "breakpoint", "vars", "dir", "os", "sys", "subprocess", "socket", "shutil", "pathlib",
                    "importlib", "builtins", "type", "object", "memoryview", "help", "exit", "quit"}
_FORBIDDEN_NODES = (ast.Global, ast.Nonlocal, ast.AsyncFunctionDef, ast.Await, ast.Yield, ast.YieldFrom, ast.ClassDef,
                    ast.With, ast.AsyncWith, ast.Try, ast.Lambda)
_NP_FORBIDDEN_ATTRS = {"load", "save", "savez", "savez_compressed", "loadtxt", "savetxt", "fromfile", "tofile", "memmap",
                       "genfromtxt", "lib", "ctypeslib", "testing", "f2py", "distutils", "DataSource"}
import builtins as _bi  # noqa: E402
_SAFE_BUILTINS = {k: getattr(_bi, k) for k in (
    "abs", "min", "max", "range", "len", "float", "int", "bool", "list", "tuple", "dict", "zip", "enumerate", "round",
    "sum", "any", "all", "isinstance", "ValueError", "reversed", "sorted", "map", "filter", "str")}
_SAFE_BUILTINS["print"] = lambda *a, **k: None          # no output from limit scripts
FILTER_TIME_S = 0.2                                     # per call (only enforced in the main thread)
MAX_CHANGE_RAD = 0.35                                   # a limit script may not move a joint target further than this


class SkillPackError(RuntimeError):
    pass


def _md5_bytes(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


# ------------------------------------------------------------------ checks
def check_params(params, accepted=()) -> list[str]:
    errs = []
    if params is None:
        return errs
    if not isinstance(params, dict):
        return ["params.yaml 必须是映射（键: 值）"]
    for k, v in params.items():
        if not isinstance(k, str) or not k.startswith("plug."):
            errs.append(f"参数键必须以 plug. 开头：{k!r}")
            continue
        low = k.lower()
        if any(p in low for p in _BAD_KEY_PARTS) and k not in accepted:
            errs.append(f"参数 {k} 疑似和具体摆放有关（含 {[p for p in _BAD_KEY_PARTS if p in low]}），只允许物体系 / 系统偏差 / 动作经验")
        flat = np.asarray(v, dtype=object).ravel().tolist() if isinstance(v, (list, tuple)) else [v]
        for x in flat:
            if isinstance(x, (list, tuple, dict)) or not isinstance(x, (int, float, str, bool)) or \
                    (isinstance(x, float) and not math.isfinite(x)):
                errs.append(f"参数 {k} 的值只能是数 / 字符串 / 数列表：{v!r}")
                break
    return errs


def check_text(text: str, accepted=()) -> list[str]:
    errs = []
    for pat, why in _TEXT_PATTERNS:
        for m in pat.finditer(text or ""):
            frag = m.group(0)
            if frag not in accepted and why not in accepted:
                errs.append(f"SKILL.md：{why}：「{frag}」")
    return errs


def check_constraint_src(src: str) -> list[str]:
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return [f"constraint.py 语法错误：{e}"]
    errs = []
    has_filter = False
    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN_NODES):
            errs.append(f"constraint.py 不允许 {type(node).__name__}（第 {getattr(node, 'lineno', '?')} 行）")
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in _ALLOWED_IMPORTS or "." in a.name:
                    errs.append(f"constraint.py 只能 import numpy / math：{a.name}")
        elif isinstance(node, ast.ImportFrom):
            errs.append(f"constraint.py 不允许 from ... import（第 {node.lineno} 行），用 import numpy as np")
        elif isinstance(node, ast.Name) and node.id in _FORBIDDEN_NAMES:
            errs.append(f"constraint.py 不允许名字 {node.id}（第 {node.lineno} 行）")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                errs.append(f"constraint.py 不允许下划线属性 .{node.attr}（第 {node.lineno} 行）")
            if node.attr in _NP_FORBIDDEN_ATTRS:
                errs.append(f"constraint.py 不允许 .{node.attr}（文件 IO / 底层接口）")
        elif isinstance(node, ast.Name) and node.id.startswith("__"):
            errs.append(f"constraint.py 不允许 {node.id}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, (bytes,)):
            errs.append("constraint.py 不允许 bytes 常量")
        if isinstance(node, ast.FunctionDef) and node.name == "filter" and node in tree.body:
            has_filter = True
            if len(node.args.args) != 3:
                errs.append("filter 必须是 filter(stage, chunk, ctx)")
    for node in tree.body:
        if not isinstance(node, (ast.Import, ast.FunctionDef, ast.Assign, ast.AnnAssign, ast.Expr)):
            errs.append(f"constraint.py 顶层只允许 import / def / 常量赋值（第 {node.lineno} 行 {type(node).__name__}）")
        if isinstance(node, ast.Expr) and not (isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)):
            errs.append(f"constraint.py 顶层不允许执行语句（第 {node.lineno} 行）")
    if not has_filter:
        errs.append("constraint.py 必须定义顶层函数 filter(stage, chunk, ctx)")
    return errs


def load_overrides(pack_dir: Path) -> dict:
    p = Path(pack_dir) / "overrides.yaml"
    if not p.is_file():
        return {}
    d = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    return d if isinstance(d, dict) else {}


def check_skill(skill_dir: Path, overrides: dict | None = None) -> list[str]:
    """All findings for one skill directory (empty = ok)."""
    skill_dir = Path(skill_dir)
    name = skill_dir.name
    errs = []
    if not NAME_RE.match(name):
        errs.append(f"skill 名只能用小写字母 / 数字 / _ / -（≤40）：{name!r}")
    acc = (overrides or {}).get(name, []) or []
    present = set()
    for p in sorted(skill_dir.iterdir()):
        if p.name == "__pycache__":
            continue
        if p.name not in FILES or not p.is_file():
            errs.append(f"{name}/{p.name}：skill 里只允许 {FILES}")
            continue
        present.add(p.name)
        if p.stat().st_size > MAX_FILE_BYTES:
            errs.append(f"{name}/{p.name} 超过 {MAX_FILE_BYTES} 字节")
            continue
        txt = p.read_text(encoding="utf-8")
        if p.name == "params.yaml":
            try:
                errs += check_params(yaml.safe_load(txt), acc)
            except yaml.YAMLError as e:
                errs.append(f"{name}/params.yaml 解析失败：{e}")
        elif p.name == "SKILL.md":
            errs += check_text(txt, acc)
        else:
            errs += check_constraint_src(txt)
            errs += check_text("\n".join(l for l in txt.splitlines() if l.lstrip().startswith("#")), acc)
    if "SKILL.md" not in present:
        errs.append(f"{name}：缺少 SKILL.md（每个 skill 至少要有文字说明：做什么、为什么、证据来自哪几次试验）")
    return errs


# ------------------------------------------------------------------ limit scripts
def _compile_filter(src: str, label: str):
    g = {"__builtins__": dict(_SAFE_BUILTINS), "np": np, "numpy": np, "math": math, "__name__": f"skill_{label}"}
    # imports inside the script are executed against a tiny importer that only knows numpy / math
    g["__builtins__"]["__import__"] = lambda n, *a, **k: {"numpy": np, "math": math}[n]
    exec(compile(src, f"<skill {label}/constraint.py>", "exec"), g)  # noqa: S102  (AST-whitelisted above)
    f = g.get("filter")
    if not callable(f):
        raise SkillPackError(f"{label}: 没有 filter")
    return f


class _Timeout(Exception):
    pass


def _call_limited(fn, *args):
    import signal
    import threading
    if threading.current_thread() is not threading.main_thread():
        return fn(*args)

    def on_alarm(signum, frame):
        raise _Timeout()
    old = signal.signal(signal.SIGALRM, on_alarm)
    signal.setitimer(signal.ITIMER_REAL, FILTER_TIME_S)
    try:
        return fn(*args)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


class SkillPack:
    def __init__(self, pack_dir: Path, skills: dict, params: dict, text: str, md5: str, frozen: bool, problems: dict,
                 on_event=None):
        self.dir, self.skills, self.params, self.text, self.md5, self.frozen = Path(pack_dir), skills, params, text, md5, frozen
        self.problems = problems                 # skill -> findings (skills with findings are not loaded)
        self.on_event = on_event or (lambda kind, **kw: None)
        self.disabled: dict[str, str] = {}       # skill -> why (runtime failures)
        self.calls = {n: 0 for n in skills}

    def names(self) -> list[str]:
        return sorted(self.skills)

    def filter_chunk(self, stage: str, chunk_sim, ctx: dict, only=None) -> np.ndarray:
        """Run every enabled limit script in name order. A script that raises, times out, changes the shape, returns
        non-finite values or moves a joint target more than MAX_CHANGE_RAD is disabled for the rest of the run."""
        chunk = np.array(chunk_sim, np.float64, copy=True)
        for name in self.names():
            s = self.skills[name]
            if s.get("filter") is None or name in self.disabled or (only is not None and name not in only):
                continue
            try:
                out = _call_limited(s["filter"], str(stage), chunk.copy(), dict(ctx))
                out = np.asarray(out, np.float64)
                if out.shape != chunk.shape:
                    raise SkillPackError(f"输出形状 {out.shape} ≠ 输入 {chunk.shape}")
                if not np.all(np.isfinite(out)):
                    raise SkillPackError("输出有 NaN / inf")
                dmax = float(np.abs(out - chunk).max()) if out.size else 0.0
                if dmax > MAX_CHANGE_RAD:
                    raise SkillPackError(f"一次改动关节目标 {dmax:.3f} rad > {MAX_CHANGE_RAD}")
                chunk = out
                self.calls[name] += 1
            except (Exception, _Timeout) as e:  # noqa: BLE001
                why = "超时" if isinstance(e, _Timeout) else f"{type(e).__name__}: {e}"
                self.disabled[name] = why
                self.on_event("skill_disabled", skill=name, why=why, stage=str(stage))
        return chunk


def _pack_files(pack_dir: Path) -> list[Path]:
    out = []
    for p in sorted(Path(pack_dir).rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and p.name != "MANIFEST.json":
            out.append(p)
    return out


def pack_md5(file_md5: dict) -> str:
    return _md5_bytes("\n".join(f"{k}:{v}" for k, v in sorted(file_md5.items())).encode())


def load(pack_dir, frozen: bool = True, on_event=None, max_bytes: int = MAX_PACK_BYTES) -> SkillPack:
    pack_dir = Path(pack_dir)
    if not pack_dir.is_dir():
        if frozen:
            raise SkillPackError(f"skill 包不存在：{pack_dir}")
        pack_dir.mkdir(parents=True, exist_ok=True)
    files = _pack_files(pack_dir)
    fmd5 = {str(p.relative_to(pack_dir)).replace("\\", "/"): _md5_bytes(p.read_bytes()) for p in files}
    total = sum(p.stat().st_size for p in files)
    if frozen:
        mp = pack_dir / "MANIFEST.json"
        if not mp.is_file():
            raise SkillPackError(f"{pack_dir} 没有 MANIFEST.json（还没冻结）")
        man = json.loads(mp.read_text(encoding="utf-8"))
        if man.get("files") != fmd5:
            diff = sorted(set(man.get("files", {}).items()) ^ set(fmd5.items()))
            raise SkillPackError(f"skill 包和冻结时不一致（md5 / 文件增减）：{[d[0] for d in diff][:8]}")
        if man.get("pack_md5") != pack_md5(fmd5):
            raise SkillPackError("pack_md5 不一致")
    if total > max_bytes:
        raise SkillPackError(f"skill 包 {total} 字节 > 上限 {max_bytes}")
    overrides = load_overrides(pack_dir)
    skills, params, texts, problems = {}, {}, [], {}
    for d in sorted(p for p in pack_dir.iterdir() if p.is_dir() and p.name != "__pycache__"):
        errs = check_skill(d, overrides)
        if errs:
            problems[d.name] = errs
            if frozen:
                raise SkillPackError(f"冻结的 skill {d.name} 没通过检查：{errs}")
            continue
        s = {"dir": d, "filter": None, "params": {}}
        if (d / "params.yaml").is_file():
            s["params"] = yaml.safe_load((d / "params.yaml").read_text(encoding="utf-8")) or {}
            for k, v in s["params"].items():
                if k in params and params[k] != v:
                    problems.setdefault(d.name, []).append(f"参数 {k} 和别的 skill 冲突（保留先加载的）")
                    continue
                params[k] = v
        if (d / "constraint.py").is_file():
            try:
                s["filter"] = _compile_filter((d / "constraint.py").read_text(encoding="utf-8"), d.name)
            except Exception as e:  # noqa: BLE001
                problems.setdefault(d.name, []).append(f"constraint.py 加载失败：{e!r}")
                if frozen:
                    raise SkillPackError(f"冻结的 skill {d.name} 的 constraint.py 加载失败：{e!r}")
                s["filter"] = None
        texts.append(f"## skill: {d.name}\n\n" + (d / "SKILL.md").read_text(encoding="utf-8").strip() + "\n")
        skills[d.name] = s
    return SkillPack(pack_dir, skills, params, "\n".join(texts), pack_md5(fmd5), frozen, problems, on_event)


def freeze(pack_dir, max_bytes: int = MAX_PACK_BYTES, make_readonly: bool = True) -> dict:
    """Check every skill (a skill with findings blocks the freeze), enforce the size cap, write MANIFEST.json."""
    pack_dir = Path(pack_dir)
    overrides = load_overrides(pack_dir)
    bad = {}
    for d in sorted(p for p in pack_dir.iterdir() if p.is_dir() and p.name != "__pycache__"):
        errs = check_skill(d, overrides)
        if (d / "constraint.py").is_file() and not errs:
            try:
                _compile_filter((d / "constraint.py").read_text(encoding="utf-8"), d.name)
            except Exception as e:  # noqa: BLE001
                errs.append(f"constraint.py 加载失败：{e!r}")
        if errs:
            bad[d.name] = errs
    if bad:
        raise SkillPackError(f"有 skill 没通过检查，不能冻结（删掉或由人在 overrides.yaml 里接受）：{bad}")
    for pc in pack_dir.rglob("__pycache__"):
        import shutil
        shutil.rmtree(pc, ignore_errors=True)
    files = _pack_files(pack_dir)
    total = sum(p.stat().st_size for p in files)
    if total > max_bytes:
        raise SkillPackError(f"skill 包 {total} 字节 > 上限 {max_bytes}")
    fmd5 = {str(p.relative_to(pack_dir)).replace("\\", "/"): _md5_bytes(p.read_bytes()) for p in files}
    man = {"files": fmd5, "total_bytes": total, "max_bytes": max_bytes, "pack_md5": pack_md5(fmd5),
           "skills": sorted(p.name for p in pack_dir.iterdir() if p.is_dir()), "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    (pack_dir / "MANIFEST.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    if make_readonly:
        for p in files + [pack_dir / "MANIFEST.json"]:
            p.chmod(0o444)
    return man


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="T2 skill 包：check / freeze / show / allow（allow 只由人运行）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("check", "freeze", "show"):
        s = sub.add_parser(c)
        s.add_argument("pack")
    s = sub.add_parser("allow", help="人接受某个 skill 的一条检查结果（参数键名、或 SKILL.md 里被标出的片段 / 原因）")
    s.add_argument("pack"); s.add_argument("skill"); s.add_argument("item")
    a = ap.parse_args(argv)
    pack = Path(a.pack)
    if a.cmd == "check":
        ov = load_overrides(pack)
        n = 0
        for d in sorted(p for p in pack.iterdir() if p.is_dir() and p.name != "__pycache__"):
            errs = check_skill(d, ov)
            n += bool(errs)
            print(("✗ " if errs else "✓ ") + d.name + ("" if not errs else "\n    " + "\n    ".join(errs)))
        return 1 if n else 0
    if a.cmd == "freeze":
        man = freeze(pack)
        print(json.dumps({k: man[k] for k in ("pack_md5", "total_bytes", "skills", "frozen_at")}, ensure_ascii=False, indent=1))
        return 0
    if a.cmd == "show":
        p = load(pack, frozen=(pack / "MANIFEST.json").is_file())
        print(f"md5 {p.md5}  frozen {p.frozen}  skills {p.names()}\nparams {json.dumps(p.params, ensure_ascii=False)}\n")
        print(p.text)
        for k, v in p.problems.items():
            print(f"✗ {k}: {v}")
        return 0
    if a.cmd == "allow":
        ov = load_overrides(pack)
        ov.setdefault(a.skill, [])
        if a.item not in ov[a.skill]:
            ov[a.skill].append(a.item)
        (pack / "overrides.yaml").write_text(yaml.safe_dump(ov, allow_unicode=True), encoding="utf-8")
        print(f"已接受 {a.skill}: {a.item}")
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
