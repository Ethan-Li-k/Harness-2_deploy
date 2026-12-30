"""Unified Evaluation Runner for Galbot-RUA (All 6 Simulation Benchmarks + Orthogonal RunConfig).

Supports:
  - `--execution-mode streaming | serial | direct_eef`
  - `--brain-mode tri_speed | l1_only | l2_only | fixed`
  - `--kv-cache-mode shared_append_only | split_no_kv`
  - `--guard-mode full_l0_l3 | l1_only | l1_l2 | aux_vlm | off`
  - `--guard-min-remaining-s <seconds>` (Eq. 4 rollback threshold; e.g. 35.0 on RUABench 1x)
  - Warm env-server reuse across sequential manifest cases (`--manifest`, `--warm-reuse`)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
import traceback
from typing import Any
import uuid

from ..boundary import to_json_safe
from ..config import RunConfig, VALID_BRAIN_MODES, VALID_EXECUTION_MODES, VALID_GUARD_MODES, VALID_KV_CACHE_MODES
from ..core import GalbotRUAEngine, SessionController, SlowStreamResult, UnifiedVLMClient, usage_cache_stats
from ..substrate import SyntheticTabletopAdapter

DEFAULT_UPSTREAM = str(
    os.environ.get("RELXPL_UPSTREAM") or os.environ.get("OPENAI_BASE_URL") or ""
).strip()


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(to_json_safe(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def resolve_api_key(key_file: str | None = None) -> str:
    for env_var in ("MAGPIE_API_KEY", "OPENAI_API_KEY", "GALBOT_DUPLEX_API_KEY"):
        env_k = str(os.environ.get(env_var) or "").strip()
        if env_k:
            return env_k
    for cand in (key_file, os.environ.get("BENCH4_KEY_FILE")):
        if cand and Path(cand).is_file():
            k = Path(cand).read_text(encoding="utf-8").strip()
            if k:
                return k
    raise FileNotFoundError("API key not found: set OPENAI_API_KEY / MAGPIE_API_KEY or pass --gateway-key-file")


def _boot_adapter(args: argparse.Namespace, out_dir: Path, warm_endpoint: str | None = None) -> Any:
    bm = str(args.benchmark or "").strip().lower()
    exec_mode = str(getattr(args, "execution_mode", "streaming") or "streaming").strip().lower()
    # Hard Direct-EEF(B) boundary: never connect to SAM 3.1 even if --sam3-socket was passed
    eff_sam3 = None if exec_mode == "direct_eef" else args.sam3_socket
    assets_fallback = getattr(args, "assets_path", None)
    if bm == "synthetic":
        return SyntheticTabletopAdapter(task=str(args.task or "synthetic_pick_place"))
    if bm in ("libero", "libero_pro"):
        from ..adapters.libero import LiberoProLiveAdapter
        return LiberoProLiveAdapter.boot(
            suite=str(args.suite or "libero_spatial_swap"),
            task_idx=int(args.task),
            seed=int(args.seed),
            out_dir=out_dir,
            rpent_root=str(args.rpent_root),
            sam3_socket=eff_sam3,
            cuda_device=args.cuda_device,
            max_episode_steps=int(args.max_episode_steps),
            libero_type=str(getattr(args, "libero_type", "pro") or "pro"),
            env_endpoint=warm_endpoint or args.env_endpoint,
        )
    if bm == "robotwin":
        from ..adapters.robotwin import RoboTwinLiveAdapter
        return RoboTwinLiveAdapter.boot(
            task=str(args.task),
            suite=str(args.suite or "demo_randomized"),
            seed=int(args.seed),
            out_dir=out_dir,
            rpent_root=str(args.rpent_root),
            robotwin_assets_path=args.robotwin_assets_path or assets_fallback,
            sam3_socket=eff_sam3,
            cuda_device=args.cuda_device,
            max_episode_steps=int(args.max_episode_steps),
            env_endpoint=warm_endpoint or args.env_endpoint,
        )
    if bm == "robocasa":
        from ..adapters.robocasa import RoboCasaLiveAdapter
        return RoboCasaLiveAdapter.boot(
            task=str(args.task),
            suite=str(args.suite or "target"),
            seed=int(args.seed),
            out_dir=out_dir,
            rpent_root=str(args.rpent_root),
            robocasa_assets_path=args.robocasa_assets_path or assets_fallback,
            sam3_socket=eff_sam3,
            cuda_device=args.cuda_device,
            max_episode_steps=int(args.max_episode_steps),
            env_endpoint=warm_endpoint or args.env_endpoint,
        )
    if bm == "ruabench":
        from ..adapters.ruabench import RUABenchLiveAdapter
        rua_assets = str(assets_fallback or os.environ.get("RUABENCH_USD_ASSETS") or "")
        return RUABenchLiveAdapter.boot(
            task_id=str(args.task),
            seed=int(args.seed),
            timing_mode=str(args.timing_mode or "online-real-time"),
            out_dir=out_dir,
            rpent_root=str(args.rpent_root),
            ruabench_root=str(args.ruabench_root),
            assets_dir=rua_assets,
            sam3_socket=eff_sam3,
            robot_profile=getattr(args, "robot_profile", None) or None,
        )
    raise ValueError(
        f"Unsupported benchmark={bm!r} in eval.runner. "
        "(For RoboColiseum II, run `python3 -m galbot_rua.adapters.robocoliseum.server`; "
        "for RoboDojo official Serial, run the untouched f72371d host entrypoint.)"
    )


def build_run_config_from_args(args: argparse.Namespace) -> RunConfig:
    exec_mode = str(args.execution_mode or "streaming").strip().lower()
    guard_mode = str(getattr(args, "guard_mode", "") or "").strip().lower()
    if not guard_mode:
        if exec_mode == "streaming" and bool(getattr(args, "enable_code_as_guard", False)):
            guard_mode = "full_l0_l3"
        elif exec_mode == "streaming" and not bool(getattr(args, "no_guard", False)):
            guard_mode = "full_l0_l3"
        else:
            guard_mode = "off"
    brain_mode = str(getattr(args, "brain_mode", "") or "").strip().lower()
    legacy_ep = str(getattr(args, "effort_policy", "") or "").strip().lower()
    fixed_eff = str(getattr(args, "fixed_effort", "medium") or "medium").strip().lower()
    if not brain_mode:
        if legacy_ep in ("max", "high", "medium", "low", "none"):
            brain_mode = "fixed"
            fixed_eff = legacy_ep
        elif legacy_ep in ("l1_only", "l2_only"):
            brain_mode = legacy_ep
        else:
            brain_mode = "tri_speed"

    return RunConfig(
        execution_mode=exec_mode,
        brain_mode=brain_mode,
        kv_cache_mode=str(getattr(args, "kv_cache_mode", "shared_append_only") or "shared_append_only"),
        guard_mode=guard_mode,
        guard_min_remaining_s=float(getattr(args, "guard_min_remaining_s", 0.0) or 0.0),
        model=str(args.model),
        aux_model=str(getattr(args, "aux_model", "gpt-6.1-terra") or "gpt-6.1-terra"),
        base_url=str(args.upstream or DEFAULT_UPSTREAM),
        fixed_effort=fixed_eff,
        max_turns=int(args.max_turns),
        wall_budget_s=float(args.wall_budget_s),
        cell_timeout_s=float(args.cell_timeout_s),
        direct_eef_enforce_step_bounds=bool(getattr(args, "direct_eef_enforce_step_bounds", False)),
        direct_eef_max_steps_per_call=int(getattr(args, "direct_eef_max_steps_per_call", 0) or 0),
        official_demo_root=str(getattr(args, "official_demo_root", "") or ""),
        sam3_socket=str(getattr(args, "sam3_socket", "") or ""),
        output_dir=str(getattr(args, "out_dir", "") or ""),
        record_mp4=bool(getattr(args, "record_mp4", False)),
    ).validate()


def run_single_episode(args: argparse.Namespace, *, warm_pool: dict[str, Any] | None = None) -> dict[str, Any]:
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    started_at = time.time()
    t0 = time.monotonic()
    usage_jsonl = out_dir / "usage.jsonl"
    result_path = out_dir / "result.json"
    cfg = build_run_config_from_args(args)

    adapter = None
    session = None
    err_str: str | None = None
    ost: dict[str, Any] = {}
    verdict: dict[str, Any] = {}
    call_seq = {"n": 0}
    try:
        api_key = resolve_api_key(args.gateway_key_file)
        warm_ep = (warm_pool or {}).get("endpoint")
        adapter = _boot_adapter(args, out_dir, warm_endpoint=warm_ep)

        def _on_call_complete(_payload: bytes, res: SlowStreamResult) -> None:
            call_seq["n"] += 1
            if res.usage:
                rec = {
                    "call": call_seq["n"],
                    "ts": round(time.time(), 3),
                    "model": res.model,
                    "ttft_s": res.ttft_s,
                    "total_s": res.total_s,
                    "usage": res.usage,
                    "cache": usage_cache_stats(res.usage),
                }
                try:
                    with usage_jsonl.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                except OSError:
                    pass

        client = UnifiedVLMClient(
            base_url=cfg.base_url or DEFAULT_UPSTREAM,
            api_key=api_key,
            slow_model=cfg.model,
            fast_model=cfg.aux_model,
            kv_cache_mode=cfg.kv_cache_mode,
            on_call_complete=_on_call_complete,
        )
        session = SessionController(
            adapter,
            session_id=f"{args.benchmark}_{uuid.uuid4().hex[:8]}",
            out_dir=out_dir,
            record_mp4=cfg.record_mp4,
            disable_recording=(not cfg.record_mp4),
        )
        engine = GalbotRUAEngine(session, client, cfg)
        ost = engine.run_blocking()
        verdict = dict(ost.get("verdict") or adapter.finish() or {})
    except BaseException as exc:
        err_str = f"{type(exc).__name__}: {exc}"
        (out_dir / "fatal_traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
    finally:
        if warm_pool is not None and adapter is not None and hasattr(adapter, "detach_env_server") and err_str is None:
            try:
                daemons, ep = adapter.detach_env_server()
                if ep:
                    warm_pool["endpoint"] = ep
                if daemons:
                    warm_pool["daemons"] = daemons
            except Exception:
                pass
        if session is not None:
            try:
                session.close()
            except Exception:
                pass
        elif adapter is not None:
            try:
                adapter.close()
            except Exception:
                pass

    cells = session.list_cells() if session is not None else []
    py_errors = sum(1 for c in cells if c.get("error") and not c.get("interrupted"))
    summary = {
        "case_id": str(getattr(args, "case_id", "") or f"{args.benchmark}_{args.task}_s{args.seed}"),
        "stage": str(getattr(args, "stage", "") or ""),
        "benchmark": str(args.benchmark),
        "task": str(args.task),
        "suite": str(args.suite or ""),
        "seed": int(args.seed),
        "timing_mode": str(args.timing_mode or ""),
        "config": cfg.to_dict(),
        "success": bool(verdict.get("success")),
        "score": verdict.get("score"),
        "valid": verdict.get("valid", True),
        "turns": int(ost.get("turns", 0)),
        "cells": len(cells),
        "py_errors": py_errors,
        "cache_hit_pct": float(ost.get("cache_hit_pct", 0.0)),
        "tokens_total": int(ost.get("total_tokens", 0)),
        "guard_stats": dict(ost.get("guard_stats") or {}),
        "wall_s": round(time.monotonic() - t0, 2),
        "started_at": started_at,
        "finished_at": time.time(),
        "verdict": verdict,
        "error": err_str or ost.get("error"),
    }
    save_json(result_path, summary)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Galbot-RUA Unified Benchmark Evaluation Runner")
    p.add_argument("--benchmark", required=True, choices=("libero", "libero_pro", "robotwin", "robocasa", "ruabench", "synthetic"))
    p.add_argument("--task", default="0")
    p.add_argument("--suite", default="")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--timing-mode",
        default="online-real-time",
        help="RUABench timing mode: offline | online-slow (1/8x) | online-medium (1/4x) | online-real-time (1x)",
    )
    p.add_argument("--out-dir", required=True)
    p.add_argument("--model", default="gpt-6.3-astra")
    p.add_argument("--aux-model", default="gpt-6.1-terra")
    p.add_argument("--upstream", default=DEFAULT_UPSTREAM)
    p.add_argument("--gateway-key-file", default=None)
    # 5 Orthogonal RunConfig switches
    p.add_argument("--execution-mode", default="streaming", choices=VALID_EXECUTION_MODES)
    p.add_argument("--brain-mode", default="", choices=("",) + VALID_BRAIN_MODES)
    p.add_argument("--kv-cache-mode", default="shared_append_only", choices=VALID_KV_CACHE_MODES)
    p.add_argument("--guard-mode", default="", choices=("",) + VALID_GUARD_MODES)
    p.add_argument("--guard-min-remaining-s", type=float, default=0.0)
    p.add_argument("--fixed-effort", default="medium")
    p.add_argument("--direct-eef-max-steps-per-call", type=int, default=0)
    # Legacy aliases for smooth compatibility
    p.add_argument("--effort-policy", default="")
    p.add_argument("--enable-code-as-guard", action="store_true")
    p.add_argument("--no-guard", action="store_true")
    # Execution budgets (0 = no artificial limit; rely on official benchmark termination) & simulator paths
    p.add_argument("--max-turns", type=int, default=0)
    p.add_argument("--wall-budget-s", type=float, default=0.0)
    p.add_argument("--cell-timeout-s", type=float, default=120.0)
    p.add_argument("--direct-eef-enforce-step-bounds", action="store_true", help="Opt-in 5cm/0.35rad EEF bound validation (disabled by default)")
    p.add_argument("--max-episode-steps", type=int, default=10000)
    p.add_argument("--rpent-root", default=os.environ.get("RPENT_ROOT", ""))
    p.add_argument("--ruabench-root", default=os.environ.get("RUABENCH_ROOT", ""))
    p.add_argument("--assets-path", default=None)
    p.add_argument("--robotwin-assets-path", default=os.environ.get("ROBOTWIN_ASSETS_PATH"))
    p.add_argument("--robocasa-assets-path", default=os.environ.get("ROBOCASA_ASSETS_PATH"))
    p.add_argument("--libero-type", default="pro")
    p.add_argument("--robot-profile", default=None)
    p.add_argument("--case-id", default="")
    p.add_argument("--stage", default="")
    p.add_argument("--sam3-socket", default=os.environ.get("GALBOT_SAM3_SOCKET"))
    p.add_argument("--env-endpoint", default=None)
    p.add_argument("--cuda-device", type=int, default=None)
    p.add_argument("--official-demo-root", default="")
    p.add_argument("--record-mp4", action="store_true")
    p.add_argument("--manifest", default="", help="Optional JSONL manifest of cases to run sequentially")
    p.add_argument("--batch-json", default="", help="Legacy compat JSON array manifest")
    p.add_argument("--warm-reuse", action="store_true", help="Reuse warm env_server across sequential manifest cases")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.manifest or args.batch_json:
        mpath = Path(args.manifest or args.batch_json).expanduser().resolve()
        raw_txt = mpath.read_text(encoding="utf-8").strip()
        cases = json.loads(raw_txt) if raw_txt.startswith("[") else [json.loads(ln) for ln in raw_txt.splitlines() if ln.strip()]
        out_root = Path(args.out_dir).expanduser().resolve()
        warm: dict[str, Any] | None = {} if args.warm_reuse else None
        try:
            for c in cases:
                sub = argparse.Namespace(**vars(args))
                sub.benchmark = c.get("benchmark", args.benchmark)
                sub.task = str(c.get("task", args.task))
                sub.suite = str(c.get("suite", args.suite))
                sub.seed = int(c.get("seed", args.seed))
                if c.get("timing_mode"):
                    sub.timing_mode = str(c["timing_mode"])
                if c.get("robot_profile"):
                    sub.robot_profile = str(c["robot_profile"])
                cid = str(c.get("case_id") or f"{sub.benchmark}_{sub.task}_s{sub.seed}")
                sub.case_id = cid
                sub.out_dir = str(c.get("out_dir") or (out_root / cid))
                res = run_single_episode(sub, warm_pool=warm)
                print(json.dumps({"case_id": cid, "success": res["success"], "score": res["score"], "wall_s": res["wall_s"]}), flush=True)
        finally:
            if warm and warm.get("daemons"):
                for d in reversed(warm["daemons"]):
                    try:
                        d.stop()
                    except Exception:
                        pass
        return 0
    res = run_single_episode(args)
    blob = json.dumps(to_json_safe(res), ensure_ascii=False, indent=2)
    print("__BENCH4_RESULT_JSON_BEGIN__", flush=True)
    print(blob, flush=True)
    print("__BENCH4_RESULT_JSON_END__", flush=True)
    return 0 if res.get("error") is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
