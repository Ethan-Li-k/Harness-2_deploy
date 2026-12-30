"""Unified Evaluation Entrypoints, Manifests, and Metrics Aggregator."""
from __future__ import annotations

from typing import Any

__all__ = [
    "DEFAULT_UPSTREAM",
    "build_run_config_from_args",
    "load_results",
    "resolve_api_key",
    "run_single_episode",
    "save_json",
    "summarize_results",
]


def __getattr__(name: str) -> Any:
    if name in ("load_results", "summarize_results"):
        from . import metrics
        return getattr(metrics, name)
    if name in ("DEFAULT_UPSTREAM", "build_run_config_from_args", "resolve_api_key", "run_single_episode", "save_json"):
        from . import runner
        return getattr(runner, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
