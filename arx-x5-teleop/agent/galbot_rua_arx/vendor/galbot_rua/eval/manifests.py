"""Exact locked task manifests for Stage 1 Smoke (26), Stage 2 Small-Scale (40/50/50/73=213), and Stage 3 Full (992)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# =============================================================================
# 1. LIBERO-PRO (Smoke=5, Small-Scale=40 x 1, Full=40 x 5 = 200)
# =============================================================================

LIBERO_SMOKE: list[dict[str, Any]] = [
    {"case_id": "lib_smk_01_spatial_swap_t0_s0", "benchmark": "libero", "suite": "libero_spatial_swap", "task": "0", "seed": 0},
    {"case_id": "lib_smk_02_object_swap_t2_s0", "benchmark": "libero", "suite": "libero_object_swap", "task": "2", "seed": 0},
    {"case_id": "lib_smk_03_goal_task_t1_s0", "benchmark": "libero", "suite": "libero_goal_task", "task": "1", "seed": 0},
    {"case_id": "lib_smk_04_10_swap_t0_s0", "benchmark": "libero", "suite": "libero_10_swap", "task": "0", "seed": 0},
    {"case_id": "lib_smk_05_spatial_object_t0_s0", "benchmark": "libero", "suite": "libero_spatial_object", "task": "0", "seed": 0},
]

LIBERO_SMALL16: list[dict[str, Any]] = [
    # libero_spatial (4)
    {"case_id": "lib_s2_01_spatial_swap_t0_s0", "benchmark": "libero", "suite": "libero_spatial_swap", "task": "0", "seed": 0},
    {"case_id": "lib_s2_02_spatial_swap_t7_s0", "benchmark": "libero", "suite": "libero_spatial_swap", "task": "7", "seed": 0},
    {"case_id": "lib_s2_03_spatial_object_t1_s0", "benchmark": "libero", "suite": "libero_spatial_object", "task": "1", "seed": 0},
    {"case_id": "lib_s2_04_spatial_object_t5_s0", "benchmark": "libero", "suite": "libero_spatial_object", "task": "5", "seed": 0},
    # libero_object (4)
    {"case_id": "lib_s2_05_object_swap_t2_s0", "benchmark": "libero", "suite": "libero_object_swap", "task": "2", "seed": 0},
    {"case_id": "lib_s2_06_object_swap_t6_s0", "benchmark": "libero", "suite": "libero_object_swap", "task": "6", "seed": 0},
    {"case_id": "lib_s2_07_object_object_t0_s0", "benchmark": "libero", "suite": "libero_object_object", "task": "0", "seed": 0},
    {"case_id": "lib_s2_08_object_object_t4_s0", "benchmark": "libero", "suite": "libero_object_object", "task": "4", "seed": 0},
    # libero_goal (4)
    {"case_id": "lib_s2_09_goal_swap_t0_s0", "benchmark": "libero", "suite": "libero_goal_swap", "task": "0", "seed": 0},
    {"case_id": "lib_s2_10_goal_swap_t3_s0", "benchmark": "libero", "suite": "libero_goal_swap", "task": "3", "seed": 0},
    {"case_id": "lib_s2_11_goal_task_t1_s0", "benchmark": "libero", "suite": "libero_goal_task", "task": "1", "seed": 0},
    {"case_id": "lib_s2_12_goal_task_t5_s0", "benchmark": "libero", "suite": "libero_goal_task", "task": "5", "seed": 0},
    # libero_10 (4)
    {"case_id": "lib_s2_13_10_swap_t0_s0", "benchmark": "libero", "suite": "libero_10_swap", "task": "0", "seed": 0},
    {"case_id": "lib_s2_14_10_swap_t4_s0", "benchmark": "libero", "suite": "libero_10_swap", "task": "4", "seed": 0},
    {"case_id": "lib_s2_15_10_task_t2_s0", "benchmark": "libero", "suite": "libero_10_task", "task": "2", "seed": 0},
    {"case_id": "lib_s2_16_10_task_t6_s0", "benchmark": "libero", "suite": "libero_10_task", "task": "6", "seed": 0},
]


def build_libero_small40() -> list[dict[str, Any]]:
    """All 40 LIBERO-PRO tasks (4 swap suites x 10 tasks) x 1 seed (seed=0) = 40 instances."""
    out: list[dict[str, Any]] = []
    for suite in ("libero_spatial_swap", "libero_object_swap", "libero_goal_swap", "libero_10_swap"):
        short = suite.replace("libero_", "")
        for t in range(10):
            out.append({
                "case_id": f"lib_s2_{short}_t{t}_s0",
                "benchmark": "libero",
                "suite": suite,
                "task": str(t),
                "seed": 0,
            })
    return out


def build_libero_full200() -> list[dict[str, Any]]:
    """40 LIBERO-PRO tasks (4 swap suites x 10 tasks) x 5 seeds = 200 instances (PyRUA-Lean exact count)."""
    out: list[dict[str, Any]] = []
    for suite in ("libero_spatial_swap", "libero_object_swap", "libero_goal_swap", "libero_10_swap"):
        short = suite.replace("libero_", "")
        for t in range(10):
            for s in range(5):
                out.append({
                    "case_id": f"lib_f_{short}_t{t}_s{s}",
                    "benchmark": "libero",
                    "suite": suite,
                    "task": str(t),
                    "seed": s,
                })
    return out


# =============================================================================
# 2. RoboTwin 2.0 (Smoke=5, Small-Scale=50 x 1, Full=50 x 5 = 250)
# =============================================================================

ROBOTWIN_SMOKE_TASKS = [
    "beat_block_hammer",
    "handover_block",
    "stack_blocks_two",
    "open_microwave",
    "place_dual_shoes",
]

ROBOTWIN_SMALL15_TASKS = [
    # Single-arm pick/rotate (3)
    "adjust_bottle", "move_can_pot", "place_empty_cup",
    # Dual-arm handover/coop (3)
    "handover_block", "handover_mic", "lift_pot",
    # Dual-arm parallel/long (3)
    "place_dual_shoes", "pick_dual_bottles", "blocks_ranking_rgb",
    # Precision stack/hang (3)
    "stack_blocks_two", "stack_bowls_two", "hanging_mug",
    # Articulated/tool (3)
    "open_microwave", "open_laptop", "beat_block_hammer",
]


def _load_robotwin_verified_seeds(demo_randomized_json: str | Path) -> dict[str, list[int]]:
    data = json.loads(Path(demo_randomized_json).read_text(encoding="utf-8"))
    if isinstance(data, dict) and "tasks" in data and isinstance(data["tasks"], dict):
        data = data["tasks"]
    out: dict[str, list[int]] = {}
    if isinstance(data, dict):
        for k, v in data.items():
            if isinstance(v, list):
                out[str(k)] = [int(x["seed"]) if isinstance(x, dict) else int(x) for x in v]
            elif isinstance(v, dict) and isinstance(v.get("seeds"), list):
                out[str(k)] = [int(x["seed"]) if isinstance(x, dict) else int(x) for x in v["seeds"]]
    return out


def build_robotwin_manifest(stage: str, demo_randomized_json: str | Path | None = None) -> list[dict[str, Any]]:
    seeds_map = _load_robotwin_verified_seeds(demo_randomized_json) if (demo_randomized_json and Path(demo_randomized_json).is_file()) else {}

    def _seeds_for(task: str, n: int) -> list[int]:
        arr = seeds_map.get(task) or [100000 + i for i in range(n)]
        return arr[:n]

    if stage == "smoke":
        tasks, n_seeds, pfx = ROBOTWIN_SMOKE_TASKS, 1, "rt_smk"
    elif stage == "small":
        tasks = sorted(seeds_map.keys()) if seeds_map else ROBOTWIN_SMALL15_TASKS
        n_seeds, pfx = 1, "rt_s2"
    elif stage == "full":
        tasks = sorted(seeds_map.keys()) if seeds_map else ROBOTWIN_SMALL15_TASKS
        n_seeds, pfx = 5, "rt_f"
    else:
        raise ValueError(stage)

    out: list[dict[str, Any]] = []
    for idx, t in enumerate(tasks, 1):
        for s in _seeds_for(t, n_seeds):
            out.append({
                "case_id": f"{pfx}_{idx:02d}_{t}_s{s}",
                "benchmark": "robotwin",
                "suite": "demo_randomized",
                "task": t,
                "seed": int(s),
            })
    return out


# =============================================================================
# 3. RoboCasa365 Target50 (Smoke=6, Small-Scale=50 x 1, Full=50 x 5 = 250)
# =============================================================================

ROBOCASA_SMOKE_TASKS = [
    "OpenDrawer",
    "OpenCabinet",
    "TurnOnSinkFaucet",
    "TurnOnMicrowave",
    "PickPlaceCounterToCabinet",
    "NavigateKitchen",
]

ROBOCASA_SMALL18_TASKS = [
    # Atomic-Seen (10)
    "OpenDrawer", "OpenCabinet", "CloseFridge", "TurnOnMicrowave", "TurnOnSinkFaucet",
    "TurnOffStove", "PickPlaceCounterToCabinet", "PickPlaceSinkToCounter",
    "PickPlaceDrawerToCounter", "CoffeeSetupMug",
    # Composite-Seen (4)
    "PrepareCoffee", "LoadDishwasher", "WashLettuce", "SteamInMicrowave",
    # Composite-Unseen (4)
    "HeatKebabSandwich", "MakeIceLemonade", "StoreLeftoversInBowl", "ArrangeBreadBasket",
]


def build_robocasa_manifest(stage: str, target50_json: str | Path | None = None) -> list[dict[str, Any]]:
    if stage == "smoke":
        return [
            {
                "case_id": f"rc_smk_{i:02d}_{t}_s1",
                "benchmark": "robocasa",
                "suite": "target",
                "task": t,
                "seed": 1,
                "max_turns": 100,
                "wall_budget_s": 1800.0,
            }
            for i, t in enumerate(ROBOCASA_SMOKE_TASKS, 1)
        ]
    if stage == "small":
        if target50_json and Path(target50_json).is_file():
            data = json.loads(Path(target50_json).read_text(encoding="utf-8"))
            splits = data.get("splits") or {}
            ref = data.get("reference") or {}
            official_mt = int(ref.get("max_turns") or 100)
            atomic_info = splits.get("atomic") or {}
            comp_seen_info = splits.get("composite_seen") or {}
            comp_unseen_info = splits.get("composite_unseen") or {}
            out = []
            idx = 0
            for split_name, sinfo, def_to in (
                ("atomic", atomic_info, 1800.0),
                ("composite_seen", comp_seen_info, 3600.0),
                ("composite_unseen", comp_unseen_info, 3600.0),
            ):
                tasks = list(sinfo.get("tasks") or [])
                wall_s = float(sinfo.get("timeout_seconds") or def_to)
                for t in tasks:
                    idx += 1
                    out.append({
                        "case_id": f"rc_s2_{idx:02d}_{t}_s1",
                        "benchmark": "robocasa",
                        "suite": "target",
                        "task": t,
                        "seed": 1,
                        "max_turns": official_mt,
                        "wall_budget_s": wall_s,
                        "sub_split": split_name,
                    })
            return out
        out = []
        for i, t in enumerate(ROBOCASA_SMALL18_TASKS, 1):
            is_comp = i > 10
            out.append({
                "case_id": f"rc_s2_{i:02d}_{t}_s1",
                "benchmark": "robocasa",
                "suite": "target",
                "task": t,
                "seed": 1,
                "max_turns": 100,
                "wall_budget_s": 3600.0 if is_comp else 1800.0,
            })
        return out
    if stage == "full":
        official_mt = 100
        split_specs: list[tuple[str, list[str], float]]
        if target50_json and Path(target50_json).is_file():
            data = json.loads(Path(target50_json).read_text(encoding="utf-8"))
            splits = data.get("splits") or {}
            ref = data.get("reference") or {}
            official_mt = int(ref.get("max_turns") or 100)
            split_specs = [
                ("atomic", list((splits.get("atomic") or {}).get("tasks") or []), float((splits.get("atomic") or {}).get("timeout_seconds") or 1800.0)),
                ("composite_seen", list((splits.get("composite_seen") or {}).get("tasks") or []), float((splits.get("composite_seen") or {}).get("timeout_seconds") or 3600.0)),
                ("composite_unseen", list((splits.get("composite_unseen") or {}).get("tasks") or []), float((splits.get("composite_unseen") or {}).get("timeout_seconds") or 3600.0)),
            ]
        else:
            split_specs = [
                ("atomic", ROBOCASA_SMALL18_TASKS[:10], 1800.0),
                ("composite_seen", ROBOCASA_SMALL18_TASKS[10:14], 3600.0),
                ("composite_unseen", ROBOCASA_SMALL18_TASKS[14:], 3600.0),
            ]
        out = []
        # Exact official RoboCasa target50 protocol: max_turns=100, timeout=1800s (atomic) / 3600s (composite)
        for split_name, tasks, wall_s in split_specs:
            for t in tasks:
                for s in (1, 2, 3, 4, 5):
                    out.append({
                        "case_id": f"rc_f_{split_name[:4]}_{t}_s{s}",
                        "benchmark": "robocasa",
                        "suite": "target",
                        "task": t,
                        "seed": s,
                        "max_turns": official_mt,
                        "wall_budget_s": wall_s,
                        "sub_split": split_name,
                    })
        return out
    raise ValueError(stage)


# =============================================================================
# 4. RUABench (Smoke=10, Small-Scale=73 x online-real-time(1x), Full=73 x 4 modes = 292)
# =============================================================================

RUABENCH_SMOKE_OFFLINE = [
    ("C-TR-01", "panda_gripper"),
    ("F-DEV-01", "panda_gripper"),
    ("B-COFFEE-01", "dual_arx5_gripper"),
    ("B-TOOLBOX-01", "dual_arx5_gripper"),
    ("W-U02-DEX", "fr3_sharpa"),
    ("CUP-SEARCH-01-DEX", "fr3_sharpa"),
    ("DX-TEA-01", "dual_arx5_sharpa"),
    ("DX-EGG-01", "dual_arx5_sharpa"),
]
RUABENCH_SMOKE_ONLINE_SLOW = [
    ("C-TR-01", "panda_gripper"),
    ("B-TOOLBOX-01", "dual_arx5_gripper"),
]

RUABENCH_SMALL16 = [
    # panda_gripper (6)
    ("C-TR-01", "panda_gripper"),
    ("C-TR-02", "panda_gripper"),
    ("W-U17", "panda_gripper"),
    ("F-DEV-01", "panda_gripper"),
    ("BASKET-RECOVER-01", "panda_gripper"),
    ("CARTON-SHIP-01", "panda_gripper"),
    # dual_arx5_gripper (4)
    ("B-TOOLBOX-01", "dual_arx5_gripper"),
    ("B-COFFEE-01", "dual_arx5_gripper"),
    ("B-MATCH-LAMP-01", "dual_arx5_gripper"),
    ("B-ROT-INSERT-01", "dual_arx5_gripper"),
    # fr3_sharpa (3)
    ("W-U15-DEX", "fr3_sharpa"),
    ("D-LEAK-02-DEX", "fr3_sharpa"),
    ("W-U08-DEX", "fr3_sharpa"),
    # dual_arx5_sharpa (3)
    ("DX-EGG-01", "dual_arx5_sharpa"),
    ("DX-PETRI-01", "dual_arx5_sharpa"),
    ("DX-TEA-01", "dual_arx5_sharpa"),
]


def _infer_ruabench_robot(task_id: str, config_path: str = "") -> str:
    if task_id.endswith("-DEX") or "single_dex" in config_path:
        return "fr3_sharpa"
    if task_id.startswith("DX-") or "dual_dex" in config_path:
        return "dual_arx5_sharpa"
    if "dual" in config_path or task_id.startswith("B-") or "DUAL" in task_id:
        return "dual_arx5_gripper"
    return "panda_gripper"


def build_ruabench_manifest(
    stage: str,
    *,
    catalogue_json: str | Path | None = None,
    timing_modes: list[str] | None = None,
) -> list[dict[str, Any]]:
    if stage == "smoke":
        out = []
        for i, (tid, rob) in enumerate(RUABENCH_SMOKE_OFFLINE, 1):
            out.append({
                "case_id": f"rua_smk_{i:02d}_{tid}_offline_s0",
                "benchmark": "ruabench",
                "task": tid,
                "suite": "offline",
                "timing_mode": "offline",
                "robot_profile": rob,
                "seed": 0,
            })
        for i, (tid, rob) in enumerate(RUABENCH_SMOKE_ONLINE_SLOW, len(out) + 1):
            out.append({
                "case_id": f"rua_smk_{i:02d}_{tid}_slow_s0",
                "benchmark": "ruabench",
                "task": tid,
                "suite": "online-slow",
                "timing_mode": "online-slow",
                "robot_profile": rob,
                "seed": 0,
            })
        return out

    if stage == "small":
        modes = timing_modes or ["online-real-time"]
        entries: list[tuple[str, str, str]] = []
        if catalogue_json and Path(catalogue_json).is_file():
            cat = json.loads(Path(catalogue_json).read_text(encoding="utf-8"))
            for item in cat:
                tid = str(item["task_id"])
                cfg = str(item.get("config") or "")
                rob = str(item.get("robot") or _infer_ruabench_robot(tid, cfg))
                fam = cfg.split("/")[1] if cfg.count("/") >= 2 else "unknown"
                entries.append((tid, rob, fam))
        else:
            entries = [(tid, rob, "unknown") for tid, rob in RUABENCH_SMALL16]
        out = []
        for m in modes:
            tag_m = m.replace("online-", "").replace("-", "")
            for i, (tid, rob, fam) in enumerate(entries, 1):
                out.append({
                    "case_id": f"rua_s2_{tag_m}_{i:02d}_{tid}_s0",
                    "benchmark": "ruabench",
                    "task": tid,
                    "suite": m,
                    "timing_mode": m,
                    "robot_profile": rob,
                    "capability_family": fam,
                    "seed": 0,
                })
        return out

    if stage == "full":
        modes = timing_modes or ["offline", "online-slow", "online-medium", "online-real-time"]
        entries_f: list[tuple[str, str, str]] = []
        if catalogue_json and Path(catalogue_json).is_file():
            cat = json.loads(Path(catalogue_json).read_text(encoding="utf-8"))
            for item in cat:
                tid = str(item["task_id"])
                cfg = str(item.get("config") or "")
                rob = str(item.get("robot") or _infer_ruabench_robot(tid, cfg))
                fam = cfg.split("/")[1] if cfg.count("/") >= 2 else "unknown"
                entries_f.append((tid, rob, fam))
        else:
            entries_f = [(tid, rob, "unknown") for tid, rob in RUABENCH_SMALL16]
        out = []
        for m in modes:
            tag_m = m.replace("online-", "").replace("-", "")
            for i, (tid, rob, fam) in enumerate(entries_f, 1):
                out.append({
                    "case_id": f"rua_f_{tag_m}_{i:02d}_{tid}_s0",
                    "benchmark": "ruabench",
                    "task": tid,
                    "suite": m,
                    "timing_mode": m,
                    "robot_profile": rob,
                    "capability_family": fam,
                    "seed": 0,
                })
        return out
    raise ValueError(stage)
