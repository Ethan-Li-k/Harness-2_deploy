"""Unified XPolicyLab WebSocket Server for RoboDojo (Serial f72371d / Streaming+Guard / Direct-EEF B).

- `execution_mode="serial"`: 100% delegates to untouched `f72371d` `policy/Galbot_RUA/model.py` (`Model`).
- `execution_mode="streaming"` or `"direct_eef"`: implements `XPolicyLab.model_template.ModelTemplate`
  (`reset`, `update_obs`, `get_action`, `on_trial_end`), wraps native `Bridge` + `NativeToolkit` +
  `bwrap` cells in `RoboDojoLiveAdapter` (strictly `rgb_only`, zero depth leakage), and runs `GalbotRUAEngine`.
"""
from __future__ import annotations

from concurrent.futures import Future
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Any
from uuid import uuid4

import numpy as np

_POLICY_DIR = Path(__file__).resolve().parents[2]
if str(_POLICY_DIR) not in sys.path:
    sys.path.insert(0, str(_POLICY_DIR))

try:
    from XPolicyLab.model_template import ModelTemplate
except ImportError:  # unit-test environments without XPolicyLab installed
    class ModelTemplate:  # type: ignore[no-redef]
        pass

from ..boundary import to_json_safe
from ..config import RunConfig
from ..core import GalbotRUAEngine, SessionController, SlowStreamResult, UnifiedVLMClient, usage_cache_stats
from ..driver import SocketArmClient
from ..runtime.hosts.robodojo_native import NativeBackend, NativeToolkit
from ..runtime.hosts.xpolicylab_bridge import Bridge, BridgeEnv, Server
from ..runtime.submission.cells import launch_cells
from ..substrate.sam3_client import RemoteSam3Client
from .robodojo_live import RoboDojoLiveAdapter


def _resolve_api_key() -> str:
    for env_k in ("MAGPIE_API_KEY", "OPENAI_API_KEY", "GALBOT_DUPLEX_API_KEY"):
        val = str(os.environ.get(env_k) or "").strip()
        if val:
            return val
    key_file = os.environ.get("RELXPL_GATEWAY_KEY_FILE") or os.environ.get("GALBOT_GATEWAY_KEY_FILE")
    if key_file and Path(key_file).is_file():
        return Path(key_file).read_text(encoding="utf-8").strip()
    raise FileNotFoundError("API key not found for RoboDojo unified server (set OPENAI_API_KEY or RELXPL_GATEWAY_KEY_FILE)")


class _HeadlessRoboDojoAdapter(RoboDojoLiveAdapter):
    """Signals [] immediately on finish() so native_entry.py grades without deadlocking BridgeEnv."""

    def finish(self) -> dict[str, Any]:
        try:
            self.bridge.finish()
        except Exception:
            pass
        self._verdict = {
            "finished": True,
            "success": bool(self.backend.solved()),
            "score": 100.0 if self.backend.solved() else 0.0,
            "reason": "Handed off to native RoboDojo evaluator",
        }
        return dict(self._verdict)


class UnifiedRoboDojoModel(ModelTemplate):
    """Single-episode XPolicyLab Model running GalbotRUAEngine (Streaming+Guard or Direct-EEF B)."""

    def __init__(self, model_cfg: dict[str, Any] | None = None) -> None:
        super().__init__()
        self.cfg = dict(model_cfg or {})
        self.poll_s = float(self.cfg.get("poll_s") or 20.0)
        self.evidence = Path(os.environ.get("RELXPL_EVIDENCE") or os.environ.get("GALBOT_RUN_DIR", "outputs/galbot_rua")).resolve()
        self.evidence.mkdir(parents=True, exist_ok=True)
        self.task = str(os.environ.get("RELXPL_TASK") or "robodojo_task")
        self.seed = int(os.environ.get("OMNI_EVAL_SEED") or 0)
        self.step_limit = int(os.environ.get("OMNI_STEP_LIMIT") or 1200)
        self.sam3_socket = str(os.environ.get("RELXPL_SAM3_SOCKET") or os.environ.get("GALBOT_SAM3_SOCKET") or "")
        self.run_cfg = RunConfig(
            execution_mode=str(os.environ.get("GALBOT_EXECUTION_MODE") or "streaming"),
            direct_eef_max_steps_per_call=int(os.environ.get("GALBOT_DIRECT_EEF_MAX_STEPS") or 0),
            brain_mode=str(os.environ.get("GALBOT_BRAIN_MODE") or "tri_speed"),
            kv_cache_mode=str(os.environ.get("GALBOT_KV_CACHE_MODE") or "shared_append_only"),
            guard_mode=str(os.environ.get("GALBOT_GUARD_MODE") or "full_l0_l3"),
            model=str(os.environ.get("GALBOT_MODEL") or "gpt-6.3-astra"),
            aux_model=str(os.environ.get("GALBOT_AUX_MODEL") or "gpt-6.1-terra"),
            base_url=str(os.environ.get("RELXPL_UPSTREAM") or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1/responses"),
            max_turns=int(os.environ.get("OMNI_MAX_TURNS") or 0),
            wall_budget_s=float(os.environ.get("OMNI_WALL_BUDGET_S") or 0.0),
            cell_timeout_s=float(os.environ.get("OMNI_CELL_TIMEOUT_S") or 180.0),
            official_demo_root=str(os.environ.get("GALBOT_OFFICIAL_DEMO_ROOT") or ""),
            output_dir=str(self.evidence),
            record_mp4=bool(int(os.environ.get("GALBOT_RECORD_MP4") or "0")),
        ).validate()
        self.bridge = Bridge(poll_s=self.poll_s)
        self._episode: threading.Thread | None = None
        self._outcome: Future[dict[str, Any]] = Future()

    def reset(self) -> None:
        self.bridge.abandon()
        self.bridge = Bridge(poll_s=self.poll_s)
        self._episode = None
        self._outcome = Future()
        self.bridge.reset()

    def update_obs(self, obs: dict[str, Any]) -> None:
        first = self._episode is None
        self.bridge.update_obs(obs)
        if first:
            self._episode = threading.Thread(
                target=self._run_episode,
                args=(self.bridge, self._outcome),
                name="robodojo-unified",
                daemon=True,
            )
            self._episode.start()

    def get_action(self) -> list[dict[str, np.ndarray]]:
        action = self.bridge.get_action()
        if action == []:
            try:
                self._outcome.result(timeout=30.0)
            except Exception:
                pass
        return action

    def on_trial_end(self, result: dict[str, Any] | None = None) -> bool:
        self.bridge.episode_end(result)
        if self._episode is not None:
            self._episode.join(timeout=30.0)
            self._episode = None
        return True

    def update_obs_batch(self, obs_list: Any) -> None:
        raise NotImplementedError("Galbot-RUA runs with eval_batch: false")

    def get_action_batch(self, env_idx_list: Any = None) -> Any:
        raise NotImplementedError("Galbot-RUA runs with eval_batch: false")

    def _run_episode(self, bridge: Bridge, outcome: Future[dict[str, Any]]) -> None:
        t0 = time.monotonic()
        err_s: str | None = None
        ost: dict[str, Any] = {}
        try:
            ep_root = self.evidence / f"ep_{uuid4().hex[:10]}"
            out_dir = ep_root / "policy_logs"
            sandbox_root = ep_root / "sandbox"
            ep_root.mkdir(mode=0o700, parents=True, exist_ok=True)
            out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            sandbox_root.mkdir(mode=0o700, parents=True, exist_ok=True)
            os.chmod(ep_root, 0o700)
            os.chmod(out_dir, 0o700)
            os.chmod(sandbox_root, 0o700)
            stderr_path = out_dir / "python-worker-stderr.txt"

            env = BridgeEnv(bridge)
            sam = None if self.run_cfg.is_direct_eef else (RemoteSam3Client(self.sam3_socket) if self.sam3_socket else None)
            toolkit = NativeToolkit(env, sam3_client=sam, out_dir=out_dir)
            backend = NativeBackend(toolkit)
            api_key = _resolve_api_key()
            usage_jsonl = self.evidence / "usage.jsonl"

            def _on_call(_payload: bytes, res: SlowStreamResult) -> None:
                if res.usage:
                    with usage_jsonl.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps({"model": res.model, "ttft_s": res.ttft_s, "total_s": res.total_s, "cache": usage_cache_stats(res.usage)}) + "\n")

            client = UnifiedVLMClient(
                base_url=self.run_cfg.base_url,
                api_key=api_key,
                slow_model=self.run_cfg.model,
                fast_model=self.run_cfg.aux_model,
                kv_cache_mode=self.run_cfg.kv_cache_mode,
                on_call_complete=_on_call,
            )
            with launch_cells(sandbox_root, backend, stderr=stderr_path) as cells:
                arm = SocketArmClient(cells.connection)
                adapter = _HeadlessRoboDojoAdapter(
                    task=self.task,
                    seed=self.seed,
                    bridge=bridge,
                    backend=backend,
                    toolkit=toolkit,
                    cells=cells,
                    arm=arm,
                    step_limit=self.step_limit,
                )
                session = SessionController(
                    adapter,
                    session_id=f"robodojo_{self.task}_s{self.seed}",
                    out_dir=self.evidence,
                    record_mp4=self.run_cfg.record_mp4,
                    disable_recording=(not self.run_cfg.record_mp4),
                )
                try:
                    engine = GalbotRUAEngine(session, client, self.run_cfg)
                    ost = engine.run_blocking()
                    adapter.finish()
                finally:
                    session.close()
        except BaseException as exc:
            err_s = f"{type(exc).__name__}: {exc}"
        finally:
            try:
                bridge.finish()
            except Exception:
                pass
            summary = {
                "benchmark": "robodojo",
                "task": self.task,
                "seed": self.seed,
                "config": self.run_cfg.to_dict(),
                "turns": int(ost.get("turns", 0)),
                "cache_hit_pct": float(ost.get("cache_hit_pct", 0.0)),
                "tokens_total": int(ost.get("total_tokens", 0)),
                "guard_stats": dict(ost.get("guard_stats") or {}),
                "wall_s": round(time.monotonic() - t0, 2),
                "error": err_s or ost.get("error"),
            }
            (self.evidence / "result.json").write_text(
                json.dumps(to_json_safe(summary), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            if not outcome.done():
                outcome.set_result(summary)


def main() -> int:
    port = int(os.environ["RELXPL_PORT"])
    exec_mode = str(os.environ.get("GALBOT_EXECUTION_MODE") or "streaming").strip().lower()
    if exec_mode == "serial":
        # 100% untouched f72371d Serial XPL path
        import model as frozen_xpl_model
        actor: Any = frozen_xpl_model.Model({"action_type": "joint", "env_cfg_type": "arx_x5"})
    else:
        actor = UnifiedRoboDojoModel({"action_type": "joint", "env_cfg_type": "arx_x5"})
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    server = Server(actor, "127.0.0.1", port)
    try:
        while not stop.wait(0.5):
            if server.error:
                raise server.error
    finally:
        server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
