"""Unified Metrics Aggregator & Paper Table Exporter across all 6 Simulation Benchmarks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
from typing import Any


def load_results(run_dir: str | Path) -> list[dict[str, Any]]:
    root = Path(run_dir).expanduser().resolve()
    out: list[dict[str, Any]] = []
    for p in sorted(root.glob("*/result.json")):
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(rec, dict):
                rec.setdefault("_dir", p.parent.name)
                out.append(rec)
        except Exception:
            continue
    if not out and (root / "result.json").is_file():
        out.append(json.loads((root / "result.json").read_text(encoding="utf-8")))
    return out


def summarize_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"n": 0, "valid": 0, "pass": 0, "sr_pct": 0.0}
    valid = [r for r in records if r.get("valid", True) is not False]
    passed = [r for r in valid if bool(r.get("success"))]
    scores = [float(r["score"]) for r in valid if r.get("score") is not None]
    walls = [float(r["wall_s"]) for r in valid if r.get("wall_s") is not None]
    toks = [int(r["tokens_total"]) for r in valid if r.get("tokens_total")]
    kvs = [float(r["cache_hit_pct"]) for r in valid if r.get("cache_hit_pct") is not None]
    py_errs = sum(int(r.get("py_errors") or 0) for r in valid)
    g_aborts = sum(int((r.get("guard_stats") or {}).get("guard_aborts_total") or 0) for r in valid)
    g_ms = [
        float((r.get("guard_stats") or {}).get("guard_cpu_ms_med") or 0.0)
        for r in valid
        if (r.get("guard_stats") or {}).get("guard_cpu_ms_med")
    ]
    return {
        "n": len(records),
        "valid": len(valid),
        "invalid": len(records) - len(valid),
        "pass": len(passed),
        "sr_pct": round(100.0 * len(passed) / max(1, len(valid)), 2),
        "mean_score": round(sum(scores) / len(scores), 2) if scores else None,
        "wall_med_s": round(statistics.median(walls), 1) if walls else None,
        "tokens_med": int(round(statistics.median(toks))) if toks else None,
        "kv_hit_med_pct": round(statistics.median(kvs), 1) if kvs else None,
        "py_errors_total": py_errs,
        "guard_aborts_total": g_aborts,
        "guard_cpu_ms_med": round(statistics.median(g_ms), 2) if g_ms else None,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Aggregate Galbot-RUA result.json metrics")
    p.add_argument("run_dirs", nargs="+", help="One or more OSS run directories")
    args = p.parse_args(argv)
    for d in args.run_dirs:
        recs = load_results(d)
        print(f"=== {d} ===")
        print(json.dumps(summarize_results(recs), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
