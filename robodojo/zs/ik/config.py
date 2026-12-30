"""configs/insertkey.yaml loader: known keys only (a misspelt key is an error, not a silent default), --set overrides."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

from zs.ik.components import SLOTS, ConfigError, check_impl

KNOWN = {
    "run": {"flow", "limit", "slow", "settle_steps", "recover", "confirm_each_stage", "confirm_release", "home_tol_deg", "out",
            "judge_check_steps", "judge_check_motion"},
    "robot": {"obs_endpoint", "action_endpoint", "eva_config", "calib", "max_vel", "margin_deg", "block_tip_m",
              "block_rot_rad", "anchor", "anchor_tol_deg", "tcp_offset_m", "table_z_m",
              "student_images", "student_frame", "table_dz_m", "student_grip_closed"},
    "frames": {"sim_to_station_b"},
    "gstkc": {"a2_budget", "student_ask_every", "a25_skip", "a3_freeze_receiver", "student_clear_retries", "a2_holdok", "a2_g1", "a2_g1_max", "a2_r1vis", "a2_retreat", "a2_retreat_dq",
              "a2_retreat_nmax", "a2_recover_max_step", "it5_lastchance", "a3_ktfix", "a25_b1", "fast_a25",
              "fast_a25_dq", "fast_a25_cap", "fast_a25_tol", "a25_rx_bias", "a3_budget", "a3x_exit", "a3x_lock",
              "a3x_n", "a3x_gopen", "a3rv", "a3rv_min", "a3rv_maxrej", "carry_budget", "fast_carry_rate",
              "it5_late_carry", "it5_late_carry_step", "a4_budget",
              "a2_grasp_assist", "a2_grasp_z_m", "a2_grasp_assist_max_m", "a2_grasp_close_steps", "a2_grip_latch",
              "a2_grasp_bow_shift_m", "a2_freeze_receiver", "a2_grasp_axis_align", "a2_grasp_axis_max_m", "a25_kin_measured",
              "a3_recv_bow_shift_m", "carry_pre_lift_m"},   # T043 11-16
    "gripper_thresholds": {"gmin", "hold_max", "lift_min"},
}


def _parse_value(s: str):
    return yaml.safe_load(s)


def load(path, overrides=()) -> dict:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"配置文件不存在: {path}")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    for ov in overrides or ():
        if "=" not in ov:
            raise ConfigError(f"--set 需要 key.path=value，收到 {ov!r}")
        k, v = ov.split("=", 1)
        node = cfg
        parts = k.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
            if not isinstance(node, dict):
                raise ConfigError(f"--set {k}: {p} 不是一节")
        node[parts[-1]] = _parse_value(v)
    validate(cfg)
    cfg["_path"] = str(path)
    return cfg


def validate(cfg: dict):
    top = set(cfg) - {"_path"}
    unknown = top - set(KNOWN) - {"components"}
    if unknown:
        raise ConfigError(f"不认识的配置节 {sorted(unknown)}")
    for sec, keys in KNOWN.items():
        got = cfg.get(sec)
        if not isinstance(got, dict):
            raise ConfigError(f"缺少配置节 {sec}")
        bad = set(got) - keys
        if bad:
            raise ConfigError(f"{sec}: 不认识的键 {sorted(bad)}")
        miss = keys - set(got)
        if miss:
            raise ConfigError(f"{sec}: 缺少键 {sorted(miss)}")
    comps = cfg.get("components")
    if not isinstance(comps, dict):
        raise ConfigError("缺少 components 节")
    if set(comps) != set(SLOTS):
        raise ConfigError(f"components 需要且只要这些槽: {sorted(SLOTS)}；现在 {sorted(comps)}")
    for slot, spec in comps.items():
        check_impl(slot, spec)
    md = cfg["robot"]["margin_deg"]
    if not (isinstance(md, (int, float)) or (isinstance(md, list) and len(md) == 6 and all(isinstance(x, (int, float)) for x in md))):
        raise ConfigError("robot.margin_deg：一个数，或 6 个数（每个关节）")
    r = cfg["run"]
    if not (r["limit"] is None or (isinstance(r["limit"], int) and r["limit"] > 0)):
        raise ConfigError("run.limit 要是正整数，或 null（不限）")
    if r["flow"] not in ("student_first", "gstkc"):
        raise ConfigError("run.flow: student_first / gstkc")
    g = cfg["gstkc"]
    for k in ("a2_budget", "a3_budget", "student_ask_every"):
        if not (g[k] is None or (isinstance(g[k], int) and g[k] > 0)):
            raise ConfigError(f"gstkc.{k} 要是正整数，或 null（不限）")
    if not (isinstance(g["student_clear_retries"], int) and g["student_clear_retries"] >= 0):
        raise ConfigError("gstkc.student_clear_retries 要是 >= 0 的整数")
    if not isinstance(g["a3_freeze_receiver"], bool):
        raise ConfigError("gstkc.a3_freeze_receiver: true / false")
    if not (isinstance(g["a25_skip"], list) and set(g["a25_skip"]) <= {"left", "right"}):
        raise ConfigError("gstkc.a25_skip: 列表，元素 left / right")
    if not (float(r["slow"]) >= 1.0):
        raise ConfigError("run.slow 要 >= 1（真机不比仿真快）")
    if cfg["robot"]["anchor"] not in ("measured", "command"):
        raise ConfigError("robot.anchor: measured / command")
    if comps["insert"].get("ratchet", "none") not in ("left", "right", "both", "none"):
        raise ConfigError("components.insert.ratchet: left / right / both / none")


def dump(cfg: dict) -> str:
    c = copy.deepcopy(cfg)
    c.pop("_path", None)
    return yaml.safe_dump(c, allow_unicode=True, sort_keys=False)
