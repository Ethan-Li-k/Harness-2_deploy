"""Configuration, package resource loader, and orthogonal RunConfig for Galbot-RUA."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from importlib import resources
import os
from typing import Any, Literal

import yaml


def resource(rel_path: str) -> str:
    return resources.files("galbot_rua").joinpath(rel_path).read_text(encoding="utf-8")


def defaults() -> dict[str, Any]:
    return yaml.safe_load(resource("configs/default.yaml"))


ExecutionMode = Literal["streaming", "serial", "direct_eef"]
BrainMode = Literal["tri_speed", "l1_only", "l2_only", "fixed"]
KVCacheMode = Literal["shared_append_only", "split_no_kv"]
GuardMode = Literal["full_l0_l3", "l1_only", "l1_l2", "aux_vlm", "off"]

VALID_EXECUTION_MODES = ("streaming", "serial", "direct_eef")
VALID_BRAIN_MODES = ("tri_speed", "l1_only", "l2_only", "fixed")
VALID_KV_CACHE_MODES = ("shared_append_only", "split_no_kv")
VALID_GUARD_MODES = ("full_l0_l3", "l1_only", "l1_l2", "aux_vlm", "off")


@dataclass
class RunConfig:
    """Unified orthogonal configuration replacing legacy `skydive_v*` policy branches.

    5 Core Paper Switches:
      1. execution_mode:       "streaming" | "serial" | "direct_eef"
      2. brain_mode:           "tri_speed" | "l1_only" | "l2_only" | "fixed"
      3. kv_cache_mode:        "shared_append_only" | "split_no_kv"
      4. guard_mode:           "full_l0_l3" | "l1_only" | "l1_l2" | "aux_vlm" | "off"
      5. guard_min_remaining_s: Eq. (4) time-budgeted rollback threshold (0.0 offline, 35.0 on RUABench 1x)
    """

    # --- 5 Orthogonal Paper Switches ---
    execution_mode: str = "streaming"
    brain_mode: str = "tri_speed"
    kv_cache_mode: str = "shared_append_only"
    guard_mode: str = "full_l0_l3"
    guard_min_remaining_s: float = 0.0

    # --- Model & Endpoint ---
    model: str = "gpt-6.3-astra"
    aux_model: str = "gpt-6.1-terra"
    base_url: str = ""
    api_key: str = ""
    fixed_effort: str = "medium"

    # --- Episode Budget & Execution (0 = no artificial limit; rely on official benchmark termination) ---
    max_turns: int = 0
    wall_budget_s: float = 0.0
    cell_timeout_s: float = 120.0
    cell_max_wall_s: float | None = None
    max_live_images: int = 36
    evict_live_images: int = 18
    enable_first_finish_audit: bool | None = None
    enable_mid_stream_dispatch: bool | None = None
    enable_speculative_overlap: bool | None = None
    enable_pre_end_lookahead: bool = True
    enable_t0_local_3d: bool = True
    enable_cycle_breaker: bool = True

    # --- Direct-EEF (Option B) Optional Step Bounds (disabled by default: no non-official limits) ---
    direct_eef_max_pos_step_m: float = 0.05
    direct_eef_max_rot_step_rad: float = 0.35
    direct_eef_max_steps_per_call: int = 0
    direct_eef_enforce_step_bounds: bool = False

    # --- Paths & Telemetry ---
    official_demo_root: str = ""
    sam3_socket: str = ""
    output_dir: str = ""
    record_mp4: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> "RunConfig":
        self.execution_mode = str(self.execution_mode or "streaming").strip().lower()
        self.brain_mode = str(self.brain_mode or "tri_speed").strip().lower()
        self.kv_cache_mode = str(self.kv_cache_mode or "shared_append_only").strip().lower()
        self.guard_mode = str(self.guard_mode or "full_l0_l3").strip().lower()
        self.fixed_effort = str(self.fixed_effort or "medium").strip().lower()

        if self.execution_mode not in VALID_EXECUTION_MODES:
            raise ValueError(f"Invalid execution_mode={self.execution_mode!r}; expected one of {VALID_EXECUTION_MODES}")
        if self.brain_mode not in VALID_BRAIN_MODES:
            raise ValueError(f"Invalid brain_mode={self.brain_mode!r}; expected one of {VALID_BRAIN_MODES}")
        if self.kv_cache_mode not in VALID_KV_CACHE_MODES:
            raise ValueError(f"Invalid kv_cache_mode={self.kv_cache_mode!r}; expected one of {VALID_KV_CACHE_MODES}")
        if self.guard_mode not in VALID_GUARD_MODES:
            raise ValueError(f"Invalid guard_mode={self.guard_mode!r}; expected one of {VALID_GUARD_MODES}")

        self.guard_min_remaining_s = max(0.0, float(self.guard_min_remaining_s or 0.0))
        self.max_turns = max(0, int(self.max_turns or 0))
        self.wall_budget_s = max(0.0, float(self.wall_budget_s or 0.0))
        self.cell_timeout_s = max(1.0, float(self.cell_timeout_s))
        self.direct_eef_max_pos_step_m = max(0.005, float(self.direct_eef_max_pos_step_m))
        self.direct_eef_max_rot_step_rad = max(0.05, float(self.direct_eef_max_rot_step_rad))
        self.direct_eef_max_steps_per_call = max(0, int(self.direct_eef_max_steps_per_call or 0))

        if not self.base_url:
            self.base_url = (
                os.environ.get("GALBOT_DUPLEX_BASE_URL")
                or os.environ.get("OPENAI_BASE_URL")
                or ""
            ).strip()
        if not self.api_key:
            self.api_key = (
                os.environ.get("GALBOT_DUPLEX_API_KEY")
                or os.environ.get("OPENAI_API_KEY")
                or ""
            ).strip()
        return self

    @property
    def is_streaming(self) -> bool:
        return self.execution_mode == "streaming"

    @property
    def is_serial(self) -> bool:
        return self.execution_mode == "serial"

    @property
    def is_direct_eef(self) -> bool:
        return self.execution_mode == "direct_eef"

    @property
    def guard_enabled(self) -> bool:
        return self.guard_mode in ("full_l0_l3", "l1_only", "l1_l2")

    @property
    def aux_watcher_enabled(self) -> bool:
        return self.guard_mode == "aux_vlm"

    @property
    def streaming_chunking_enabled(self) -> bool:
        if not self.is_streaming:
            return False
        if self.enable_mid_stream_dispatch is not None:
            return bool(self.enable_mid_stream_dispatch)
        return True

    @property
    def speculative_overlap_enabled(self) -> bool:
        if not self.is_streaming:
            return False
        if self.enable_speculative_overlap is not None:
            return bool(self.enable_speculative_overlap)
        return True

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if d.get("api_key"):
            d["api_key"] = "***REDACTED***"
        return d

    @classmethod
    def from_legacy_policy(cls, policy: str, **kwargs: Any) -> "RunConfig":
        """Map legacy CLI `--effort-policy` names onto clean orthogonal RunConfig switches."""
        p = str(policy or "").strip().lower()
        cfg = cls(**kwargs)
        if p in ("max", "high", "medium", "low", "none"):
            cfg.brain_mode = "fixed"
            cfg.fixed_effort = p
        elif p in ("l1_only", "fast_only", "none_only"):
            cfg.brain_mode = "l1_only"
        elif p in ("l2_only", "slow_only", "smart_max"):
            cfg.brain_mode = "l2_only"
        else:
            # All modern champion & tri-speed policies unify cleanly onto `tri_speed`
            cfg.brain_mode = "tri_speed"
        return cfg.validate()


__all__ = [
    "BrainMode",
    "ExecutionMode",
    "GuardMode",
    "KVCacheMode",
    "RunConfig",
    "VALID_BRAIN_MODES",
    "VALID_EXECUTION_MODES",
    "VALID_GUARD_MODES",
    "VALID_KV_CACHE_MODES",
    "defaults",
    "resource",
]
