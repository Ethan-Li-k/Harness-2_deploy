"""Unified Three-Tier Brain, Streaming Execution, and Code-as-Guard Core (Paper Section 3)."""
from __future__ import annotations

from .aux_watcher import AuxVLMWatcher
from .brain_router import BrainRouter, build_runtime_protocol, build_streaming_tool_tip, is_urgent_countdown
from .engine import GalbotRUAEngine
from .epoch import EpochController, EpochEvent, FrameFreshnessGate
from .guard import CodeAsGuardEngine, GuardVerdict, StageGuardSpec, classify_stage_guard
from .guard_api import CodeAsGuardRuntimeAPI, GuardPruneError
from .session import LiveSessionEngine, SessionController
from .stage_parser import CodeStage, StreamingJsonCodeExtractor, StreamingPythonChunker
from .vlm_client import DuplexModelClient, FastVerdict, SlowStreamResult, UnifiedVLMClient, usage_cache_stats

__all__ = [
    "AuxVLMWatcher",
    "BrainRouter",
    "CodeAsGuardEngine",
    "CodeAsGuardRuntimeAPI",
    "CodeStage",
    "DuplexModelClient",
    "EpochController",
    "EpochEvent",
    "FastVerdict",
    "FrameFreshnessGate",
    "GalbotRUAEngine",
    "GuardPruneError",
    "GuardVerdict",
    "LiveSessionEngine",
    "SessionController",
    "SlowStreamResult",
    "StageGuardSpec",
    "StreamingJsonCodeExtractor",
    "StreamingPythonChunker",
    "UnifiedVLMClient",
    "build_runtime_protocol",
    "build_streaming_tool_tip",
    "classify_stage_guard",
    "is_urgent_countdown",
    "usage_cache_stats",
]
