"""真机测试的可调参数（T017，2026-11-11，omen/claude/fbbff244）：读 robodojo/configs/real_run.yaml。

real_run.py 每一步开始前重新读一次（改完保存，下一步就生效，不用重启）；kp_insert.py 启动时自己读 kp_insert 一节，
命令行参数优先于配置文件。换文件：环境变量 REAL_RUN_CONFIG=<路径>。
"""
from __future__ import annotations

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
PATH = Path(os.environ.get("REAL_RUN_CONFIG", str(HERE / "configs" / "real_run.yaml")))


class ConfigError(Exception):
    pass


def load() -> dict:
    """整个文件 -> dict。文件不存在 = 空（全用默认值）；写错了抛 ConfigError（带行号），调用方不要动臂。"""
    if not PATH.is_file():
        return {}
    import yaml
    try:
        cfg = yaml.safe_load(PATH.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise ConfigError(f"配置文件 {PATH} 格式错误: {e}") from None
    if not isinstance(cfg, dict):
        raise ConfigError(f"配置文件 {PATH} 顶层应该是若干节（kp_insert: / student: ...）")
    for k, v in cfg.items():
        if v is not None and not isinstance(v, dict):
            raise ConfigError(f"配置文件 {PATH}: '{k}' 下面应该是缩进的参数，现在是 {v!r}")
    return cfg


def section(name: str, cfg: dict | None = None) -> dict:
    cfg = load() if cfg is None else cfg
    return dict(cfg.get(name) or {})


def xyz(v, what: str) -> list[float]:
    """{x:, y:, z:} 或 [x, y, z] -> [x, y, z]（缺的轴 = 0）。"""
    if isinstance(v, dict):
        bad = set(v) - {"x", "y", "z"}
        if bad:
            raise ConfigError(f"{what}: 只能有 x / y / z，多了 {sorted(bad)}")
        return [float(v.get(k) or 0.0) for k in ("x", "y", "z")]
    if isinstance(v, (list, tuple)) and len(v) == 3:
        return [float(x) for x in v]
    raise ConfigError(f"{what}: 应该写成 {{x: 0, y: 0, z: 0}}，现在是 {v!r}")


def apply_to_parser(ap, name: str, special: dict | None = None) -> dict:
    """把配置文件的 <name> 一节设为 argparse 的默认值（命令行仍然优先）。键名 = 参数名去掉 -- 并把 - 换成 _。
    拼错的键直接报错（不悄悄忽略）。返回实际用上的 {键: 值}。"""
    sec = section(name)
    special = special or {}
    acts = {act.dest: act for act in ap._actions}
    out = {}
    for k, v in sec.items():
        if k in special:
            v = special[k](v, f"{name}.{k}")
        elif k not in acts:
            raise ConfigError(f"配置文件 {PATH}: {name} 一节里没有参数 '{k}'（拼错了？）")
        else:
            act = acts[k]
            try:
                if act.choices is not None and v not in act.choices:
                    raise ValueError(f"只能是 {list(act.choices)}")
                if isinstance(act.default, bool) or act.nargs == 0:
                    v = bool(v)
                elif act.nargs not in (None, "?"):
                    v = [act.type(x) if act.type else x for x in v]
                elif act.type is not None:
                    v = act.type(v)
            except (TypeError, ValueError) as e:
                raise ConfigError(f"配置文件 {PATH}: {name}.{k} = {v!r} 不对: {e}") from None
        out[k] = v
    ap.set_defaults(**out)
    return out
