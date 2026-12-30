"""configs/pipeline.yaml: which layout, which component implementation, stage parameters.

Only what the framework itself decides lives here. Parameters the existing scripts already read stay where they are
(and keep working for those scripts too):
  configs/real_run.yaml      student constraints (S1 midline, handover guard, anchor ...), kp_insert, recording, home speed
  configs/mirror_run.yaml    mirror world: target socket, insertion offset, home order
  configs/sameside_run.yaml  R: where / how the charger is put down on the other side
A misspelt key is an error (the run does not start), never silently ignored.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent            # robodojo/pipeline
ROBODOJO = HERE.parent                            # robodojo
PATH = Path(os.environ.get("PIPELINE_CONFIG", str(ROBODOJO / "configs" / "pipeline.yaml")))
LAYOUTS = ("opposite", "mirror", "same_left", "same_right")

DEFAULTS = {
    "pipeline": {
        "layout": "opposite",
        "giver_away": False,
        "l2r_mode": "real",
        "student_caps": {"S1": 75, "S2": 75, "S3": 130},
        "student_max_latency_s": 1.0,     # T030: preflight refuses when one student request takes longer (null = no check)
        "data_dir": "data/pipeline",
    },
    "components": {
        "student": {"impl": "pi05_http", "url": "http://127.0.0.1:26520/"},
        "kpnet": {"impl": "kp_server_http", "url_left": "http://127.0.0.1:26530", "url_right": "http://127.0.0.1:26532",
                  "url_mirror": "http://127.0.0.1:26531", "frames": 6},
        "insert": {"impl": "astra",
                   "system": "~/Robodojo/ref/repo/PhysRSI-Eval-code/configs/systems/gpt-6-astra.json",
                   "codex_binary": None, "stage_note": "pipeline/prompts/s456_stage_note.txt", "wall_s": None},  # T030: no wall cap
        "relocate": {"impl": "relocate_script"},
    },
}


class ConfigError(Exception):
    pass


def _merge(base: dict, over: dict, where: str) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if k not in base:
            raise ConfigError(f"{PATH}: 不认识的参数 {where}.{k}（可用: {sorted(base)}）")
        if isinstance(base.get(k), dict) and isinstance(v, dict):
            out[k] = _merge(base[k], v, f"{where}.{k}")
        else:
            out[k] = v
    return out


def load(path: Path | None = None) -> dict:
    """The merged configuration (defaults + file). The component sections are free-form apart from ``impl``: each
    implementation checks its own keys (components.build)."""
    p = Path(path) if path else PATH
    raw: dict = {}
    if p.is_file():
        import yaml
        try:
            raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as e:
            raise ConfigError(f"{p} 格式错误: {e}") from None
    if not isinstance(raw, dict):
        raise ConfigError(f"{p}: 顶层应该是 pipeline: / components: 两节")
    bad = set(raw) - set(DEFAULTS)
    if bad:
        raise ConfigError(f"{p}: 不认识的节 {sorted(bad)}（只有 pipeline / components）")
    cfg = {"pipeline": _merge(DEFAULTS["pipeline"], raw.get("pipeline") or {}, "pipeline")}
    comps = copy.deepcopy(DEFAULTS["components"])
    for kind, sec in (raw.get("components") or {}).items():
        if kind not in comps:
            raise ConfigError(f"{p}: 不认识的组件 components.{kind}（只有 {sorted(comps)}）")
        if not isinstance(sec, dict) or not sec.get("impl"):
            raise ConfigError(f"{p}: components.{kind} 要写 impl: <实现名>")
        if sec["impl"] == comps[kind]["impl"]:
            comps[kind] = {**comps[kind], **sec}      # same implementation: file values over the defaults
        else:
            comps[kind] = dict(sec)                   # another implementation: only what the file says
    cfg["components"] = comps
    pl = cfg["pipeline"]
    if pl["layout"] not in LAYOUTS:
        raise ConfigError(f"{p}: pipeline.layout 只能是 {LAYOUTS}，现在是 {pl['layout']!r}")
    caps = pl["student_caps"]
    if caps is None:                                   # T030 (11-14, user): no step cap on any student stage
        caps = pl["student_caps"] = {"S1": None, "S2": None, "S3": None}
    if not isinstance(caps, dict) or set(caps) != {"S1", "S2", "S3"} or not all(
            v is None or (isinstance(v, int) and not isinstance(v, bool) and v > 0) for v in caps.values()):
        raise ConfigError(f"{p}: pipeline.student_caps 要写成 {{S1: 75, S2: 75, S3: 130}}（正整数；null = 不限步数），现在是 {caps!r}")
    sml = pl["student_max_latency_s"]
    if sml is not None and not (isinstance(sml, (int, float)) and not isinstance(sml, bool) and sml > 0):
        raise ConfigError(f"{p}: pipeline.student_max_latency_s 要是正数（秒）或 null，现在是 {sml!r}")
    if pl["l2r_mode"] not in ("real", "mirror_world"):
        raise ConfigError(f"{p}: pipeline.l2r_mode 只能是 real / mirror_world，现在是 {pl['l2r_mode']!r}")
    if not isinstance(pl["giver_away"], bool):
        raise ConfigError(f"{p}: pipeline.giver_away 只能是 true / false")
    return cfg


def robodojo_path(p: str) -> Path:
    """A path from the config: ~ expanded; relative paths are relative to robodojo/."""
    q = Path(os.path.expanduser(str(p)))
    return q if q.is_absolute() else ROBODOJO / q
