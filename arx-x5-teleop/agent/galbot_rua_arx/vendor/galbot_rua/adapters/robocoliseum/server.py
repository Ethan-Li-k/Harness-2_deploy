"""Async WebSocket + MessagePack Galbot-RUA Inference Server for RoboColiseum II (Genie Sim 4.0).

Runs on the inference host (with local SAM 3.1 sockets & LLM gateway) and serves
`geniesim benchmark run <TASK> --infer-host=<INFER_HOST>:<PORT>` running on the simulator host.

Supports:
  - `--execution-mode serial` (strict turn-by-turn blocking baseline)
  - `--execution-mode streaming --enable-code-as-guard` (mid-token `# @stage` + speculative overlap + Guard v2)
  - Instant handling of `geniesim benchmark check-inference` probe requests without invoking the VLM
  - Full OSS persistence of per-episode `result.json`, `usage.jsonl`, `guard_audit/` JPEGs, and telemetry
"""
from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import threading
import time
import traceback
from typing import Any
import uuid

import msgpack
import websockets

from ...boundary import to_json_safe
from ...config import RunConfig
from ...core import GalbotRUAEngine, SessionController, SlowStreamResult, UnifiedVLMClient, usage_cache_stats
from ...eval.runner import DEFAULT_UPSTREAM, resolve_api_key as _resolve_api_key, save_json as _save_json
from ...substrate import RemoteSam3Client
from .base import CoRobotEpisodeBridge, RoboColiseumLiveAdapter


def _is_probe_request(params: dict[str, Any]) -> bool:
    """Detect `geniesim benchmark check-inference` synthetic probe payloads so they return in <5ms."""
    tn = str(params.get("task_name") or "").strip().lower()
    prompt = str(params.get("prompt") or "").strip().lower()
    if tn in ("check_inference", "probe", "healthcheck", "__probe__"):
        return True
    if not tn and not prompt and not (params.get("images") or {}):
        return True
    return False


def _probe_hold_reply(params: dict[str, Any]) -> dict[str, Any]:
    states = params.get("states") or {}
    arm = [float(v) for v in (states.get("arm_joint_states") or ([0.0] * 14))]
    grip = [float(v) for v in (states.get("gripper_states") or [0.0, 0.0])]
    ha, hg = max(1, len(arm) // 2), max(1, len(grip) // 2)
    return {
        "result": {
            "left_arm": {"kind": "JOINT_ABS", "values": [arm[:ha]]},
            "right_arm": {"kind": "JOINT_ABS", "values": [arm[ha:]]},
            "left_effector": [grip[:hg]],
            "right_effector": [grip[hg:]],
            "need_depth": True,
        }
    }


class _EpisodeWorker:
    """Owns one active RoboColiseum II episode running NativeToolSkydiveOrchestrator on a background thread."""

    def __init__(
        self,
        *,
        first_params: dict[str, Any],
        args: argparse.Namespace,
        api_key: str,
        sam3_socket: str,
        episode_out_dir: Path,
    ) -> None:
        self.args = args
        self.api_key = api_key
        self.sam3_socket = sam3_socket
        self.out_dir = episode_out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.bridge = CoRobotEpisodeBridge(first_params, action_timeout_s=float(args.action_timeout_s))
        self.started_at = time.time()
        self.t0 = time.monotonic()
        self.result: dict[str, Any] | None = None
        self._thread = threading.Thread(target=self._run, name=f"rc-ep-{self.out_dir.name}", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        args = self.args
        out_dir = self.out_dir
        usage_jsonl = out_dir / "usage.jsonl"
        result_path = out_dir / "result.json"
        call_seq = {"n": 0}
        call_lock = threading.Lock()
        err_429 = {"n": 0}
        adapter: RoboColiseumLiveAdapter | None = None
        engine: SessionController | None = None
        orch: GalbotRUAEngine | None = None
        fatal_err: str | None = None

        try:
            sam_client = (
                RemoteSam3Client(
                    self.sam3_socket,
                    task=self.bridge.initial_obs.task_name or "robocoliseum",
                    case_id=out_dir.name,
                )
                if self.sam3_socket
                else None
            )
            adapter = RoboColiseumLiveAdapter(
                self.bridge,
                sam3_client=sam_client,
                enable_history=bool(args.enable_history),
            )
            exec_mode = str(args.execution_mode).strip().lower()
            is_serial = (exec_mode == "serial")

            def _on_call_complete(payload_bytes: bytes, res: SlowStreamResult) -> None:
                with call_lock:
                    call_seq["n"] += 1
                    num = call_seq["n"]
                if res.usage:
                    u = {
                        "call": num,
                        "ts": round(time.time(), 3),
                        "model": res.model,
                        "ttft_s": round(res.ttft_s, 3) if res.ttft_s is not None else None,
                        "total_s": round(res.total_s, 3),
                        "usage": res.usage,
                        "cache": usage_cache_stats(res.usage),
                    }
                    try:
                        with usage_jsonl.open("a", encoding="utf-8") as fh:
                            fh.write(json.dumps(u, ensure_ascii=False) + "\n")
                    except OSError:
                        pass
                if res.error and "429" in str(res.error):
                    err_429["n"] += 1

            upstream = str(args.upstream or os.environ.get("RELXPL_UPSTREAM") or DEFAULT_UPSTREAM)
            if "sub2api" in upstream.lower():
                raise RuntimeError("Policy violation: sub2api is forbidden; internal Magpie gateway only!")

            rt_kind = self.bridge.profile.runtime_kind
            tn_lo = (self.bridge.initial_obs.task_name or "").lower()
            client_timeout_s = 45.0 if rt_kind == "rubik" else (95.0 if rt_kind == "libuipc" else (240.0 if is_serial else 180.0))
            client = UnifiedVLMClient(
                base_url=upstream,
                api_key=self.api_key,
                slow_model=str(args.model),
                fast_model=str(getattr(args, "aux_model", "gpt-6.1-terra") or "gpt-6.1-terra"),
                slow_effort="medium",
                kv_cache_mode=str(getattr(args, "kv_cache_mode", "shared_append_only") or "shared_append_only"),
                timeout_s=client_timeout_s,
                on_call_complete=_on_call_complete,
            )
            record_mp4 = bool(getattr(args, "record_mp4", False))
            engine = SessionController(
                adapter,
                session_id=f"rc_{uuid.uuid4().hex[:10]}",
                out_dir=out_dir,
                record_mp4=record_mp4,
                disable_recording=(not record_mp4),
            )
            fixed_eff = str(getattr(args, "fixed_effort", "") or ("medium" if rt_kind == "rubik" else "high"))
            if rt_kind == "rubik" and fixed_eff in ("high", "max"):
                fixed_eff = "medium"
            brain_mode = str(getattr(args, "brain_mode", "") or ("fixed" if (rt_kind in ("rubik", "libuipc") or is_serial) else "tri_speed"))
            guard_mode = str(getattr(args, "guard_mode", "") or ("full_l0_l3" if (bool(args.enable_code_as_guard) and exec_mode == "streaming") else "off"))
            run_cfg = RunConfig(
                execution_mode=exec_mode,
                brain_mode=brain_mode,
                kv_cache_mode=str(getattr(args, "kv_cache_mode", "shared_append_only") or "shared_append_only"),
                guard_mode=guard_mode,
                model=str(args.model),
                aux_model=str(getattr(args, "aux_model", "gpt-6.1-terra") or "gpt-6.1-terra"),
                fixed_effort=fixed_eff,
                max_turns=int(args.max_turns),
                wall_budget_s=float(args.wall_budget_s),
                cell_timeout_s=float(args.cell_timeout_s),
                enable_speculative_overlap=(exec_mode == "streaming"),
                enable_mid_stream_dispatch=(exec_mode == "streaming"),
                enable_t0_local_3d=False,
                record_mp4=record_mp4,
            ).validate()
            effort_policy = f"{run_cfg.brain_mode}:{run_cfg.fixed_effort}"
            orch = GalbotRUAEngine(engine, client, run_cfg)
            if run_cfg.is_direct_eef:
                ost = orch.run_blocking()
            else:
                orch.start()
                while True:
                    st = orch.status_dict()
                    if not st.get("running"):
                        break
                    if self.bridge.done:
                        orch.stop()
                        break
                    time.sleep(0.20)
                ost = orch.status_dict()
            verdict = ost.get("verdict") or adapter.finish()
            cells = engine.list_cells()
            py_errors = sum(1 for c in cells if c.get("error") and not c.get("interrupted"))
            self.result = {
                "benchmark": "robocoliseum",
                "task": self.bridge.initial_obs.task_name,
                "episode_idx": int(self.bridge.initial_obs.episode_idx),
                "robot_type": self.bridge.profile.robot_type,
                "ee_type": self.bridge.profile.ee_type,
                "runtime_kind": self.bridge.profile.runtime_kind,
                "profile_group": adapter.runtime_cfg.group,
                "has_depth": self.bridge.profile.has_depth,
                "has_chassis": self.bridge.profile.has_chassis,
                "model": str(args.model),
                "execution_mode": exec_mode,
                "guard_mode": guard_mode,
                "enable_code_as_guard": guard_mode != "off" and not is_serial,
                "effort_policy": effort_policy,
                "instruction": adapter.instruction,
                "dispatches": int(self.bridge.dispatch_count),
                "rows_sent": int(self.bridge.rows_sent),
                "reconnect_reattaches": int(self.bridge.reconnect_reattaches),
                "turns": int(ost.get("turns", ost.get("slow_turns", 0))),
                "cells": len(cells),
                "py_errors": py_errors,
                "err_429": int(err_429["n"]),
                "cache_hit_pct": float(ost.get("cache_hit_pct", 0.0)),
                "spec_overlap_saved_s": float(ost.get("spec_overlap_saved_s", 0.0)),
                "spec_overlap_hits": int(ost.get("spec_overlap_hits", 0)),
                "streamed_overlap_hits": int(ost.get("streamed_overlap_hits", 0)),
                "guard_stats": dict(ost.get("guard_stats") or {}),
                "blind_critic": {
                    "calls": int(ost.get("blind_critic_calls", 0)),
                    "passes": int(ost.get("blind_critic_passes", 0)),
                    "rejects": int(ost.get("blind_critic_rejects", 0)),
                    "errors": int(ost.get("blind_critic_errors", 0)),
                    "last": ost.get("last_blind_critic"),
                },
                "effort_counts": dict(ost.get("effort_counts") or {}),
                "tokens": {
                    "total": int(ost.get("total_tokens", ost.get("slow_tokens", 0))),
                    "input": int(ost.get("input_tokens", 0)),
                    "cached": int(ost.get("cached_tokens", 0)),
                    "reasoning": int(ost.get("reasoning_tokens", 0)),
                },
                "wall_s": round(time.monotonic() - self.t0, 2),
                "started_at": self.started_at,
                "finished_at": time.time(),
                "verdict": verdict,
                "error": ost.get("error"),
            }
        except BaseException as exc:
            fatal_err = f"{type(exc).__name__}: {exc}"
            (out_dir / "fatal_traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
            self.result = {
                "benchmark": "robocoliseum",
                "task": self.bridge.initial_obs.task_name,
                "episode_idx": int(self.bridge.initial_obs.episode_idx),
                "dispatches": int(self.bridge.dispatch_count),
                "rows_sent": int(self.bridge.rows_sent),
                "wall_s": round(time.monotonic() - self.t0, 2),
                "error": fatal_err,
            }
        finally:
            self.bridge.mark_agent_finished("worker_exit" if not fatal_err else f"error:{fatal_err[:80]}")
            if orch is not None:
                try:
                    orch.stop()
                except Exception:
                    pass
            if engine is not None:
                try:
                    engine.close()
                except Exception:
                    pass
            if adapter is not None:
                try:
                    adapter.close()
                except Exception:
                    pass
            if self.result is not None:
                try:
                    _save_json(result_path, self.result)
                except Exception:
                    pass
            eff_guard = str(getattr(self.args, "guard_mode", "") or ("full_l0_l3" if self.args.enable_code_as_guard else "off"))
            print(
                f"[RC-EP DONE] {out_dir.name} task={self.bridge.initial_obs.task_name} "
                f"mode={self.args.execution_mode} guard={eff_guard} "
                f"dispatches={self.bridge.dispatch_count} rows={self.bridge.rows_sent} "
                f"reattaches={self.bridge.reconnect_reattaches} "
                f"turns={(self.result or {}).get('turns', 0)} wall={round(time.monotonic() - self.t0, 1)}s "
                f"err={fatal_err}",
                flush=True,
            )

    def shutdown(self) -> None:
        self.bridge.close_from_ws()
        self._thread.join(timeout=10.0)


class RoboColiseumServer:
    """WebSocket + MessagePack server multiplexing episodes with zero-amnesia WS reconnect persistence."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.api_key = _resolve_api_key(args.gateway_key_file)
        self.out_root = Path(args.out_root).expanduser().resolve()
        self.out_root.mkdir(parents=True, exist_ok=True)
        self._sam3_sockets = [s.strip() for s in str(args.sam3_sockets or "").split(",") if s.strip()]
        self._rr_lock = threading.Lock()
        self._rr_idx = 0
        self._executor = ThreadPoolExecutor(max_workers=int(args.max_workers), thread_name_prefix="rc-ws")
        self._workers: dict[tuple[str, int], _EpisodeWorker] = {}
        self._workers_lock = asyncio.Lock()

    def _pick_sam3_socket(self) -> str:
        if not self._sam3_sockets:
            return ""
        with self._rr_lock:
            sock = self._sam3_sockets[self._rr_idx % len(self._sam3_sockets)]
            self._rr_idx += 1
            return sock

    async def _get_or_create_worker(
        self,
        ep_key: tuple[str, int],
        params: dict[str, Any],
        loop: asyncio.AbstractEventLoop,
    ) -> _EpisodeWorker:
        to_shutdown: list[_EpisodeWorker] = []
        async with self._workers_lock:
            now = time.monotonic()
            # Reap finished or long-abandoned workers (>900s idle) from other keys so memory never grows
            for k, w in list(self._workers.items()):
                if k == ep_key:
                    continue
                if (w.bridge.done and not w.bridge.agent_finished_hold) or (now - w.bridge.last_activity_mono) > 900.0:
                    to_shutdown.append(self._workers.pop(k))

            existing = self._workers.get(ep_key)
            force_new = (
                existing is None
                or bool(params.get("on_reset"))
                or bool(params.get("episode_start"))
                or (existing.bridge.done and not existing.bridge.agent_finished_hold and not bool(params.get("episode_done")))
                or existing.bridge.is_stale_restart(params)
                or ((now - existing.bridge.last_activity_mono) > 900.0)
            )
            if not force_new and existing is not None:
                worker = existing
            else:
                if existing is not None:
                    to_shutdown.append(self._workers.pop(ep_key))
                safe_task = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in ep_key[0])[:64]
                ep_tag = f"{safe_task}__ep{ep_key[1]}_{time.strftime('%H%M%S')}_{uuid.uuid4().hex[:6]}"
                ep_dir = self.out_root / ep_tag
                sam_sock = self._pick_sam3_socket()
                eff_guard = str(getattr(self.args, "guard_mode", "") or ("full_l0_l3" if self.args.enable_code_as_guard else "off"))
                print(
                    f"[RC-EP START] {ep_tag} robot={params.get('robot_type')} ee={params.get('ee_type')} "
                    f"mode={self.args.execution_mode} guard={eff_guard} sam={sam_sock}",
                    flush=True,
                )
                worker = _EpisodeWorker(
                    first_params=params,
                    args=self.args,
                    api_key=self.api_key,
                    sam3_socket=sam_sock,
                    episode_out_dir=ep_dir,
                )
                self._workers[ep_key] = worker

        for w in to_shutdown:
            await loop.run_in_executor(self._executor, w.shutdown)
        return worker

    async def _retire_worker(
        self,
        ep_key: tuple[str, int],
        worker: _EpisodeWorker,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        removed = None
        async with self._workers_lock:
            if self._workers.get(ep_key) is worker:
                removed = self._workers.pop(ep_key)
        if removed is not None:
            await loop.run_in_executor(self._executor, removed.shutdown)

    async def handle_client(self, websocket: Any) -> None:
        peer = getattr(websocket, "remote_address", "unknown")
        print(f"[RC-SRV] client connected: {peer}", flush=True)
        loop = asyncio.get_running_loop()
        req_count = 0
        last_ep_key: tuple[str, int] | None = None
        conn_abort = threading.Event()

        try:
            async for raw_msg in websocket:
                if not isinstance(raw_msg, (bytes, bytearray)):
                    await websocket.send(msgpack.packb({"error": "binary msgpack frame required"}, use_bin_type=True))
                    continue
                payload = msgpack.unpackb(raw_msg, raw=False)
                if not isinstance(payload, dict) or payload.get("method") != "infer":
                    await websocket.send(msgpack.packb({"error": "expected method=infer"}, use_bin_type=True))
                    continue
                params = payload.get("params") or {}
                req_count += 1

                if _is_probe_request(params) or self.args.dry_run_hold:
                    reply = _probe_hold_reply(params)
                    await websocket.send(msgpack.packb(to_json_safe(reply), use_bin_type=True))
                    continue

                ep_key = (str(params.get("task_name") or "unknown"), int(params.get("episode_idx") or 0))
                last_ep_key = ep_key
                # Short-circuit trailing standalone `episode_done=True` notifications after a worker already retired
                # so we never spawn a 0.1s phantom episode directory!
                if bool(params.get("episode_done")) and ep_key not in self._workers:
                    reply = _probe_hold_reply(params)
                    await websocket.send(msgpack.packb(to_json_safe(reply), use_bin_type=True))
                    continue
                worker = await self._get_or_create_worker(ep_key, params, loop)

                exec_fut = loop.run_in_executor(
                    self._executor,
                    lambda w=worker, p=params, ev=conn_abort: w.bridge.await_reply_for_request(p, abort_event=ev),
                )
                wait_closed_fn = getattr(websocket, "wait_closed", None)
                if callable(wait_closed_fn):
                    close_task = asyncio.create_task(wait_closed_fn())
                    done_set, _ = await asyncio.wait({exec_fut, close_task}, return_when=asyncio.FIRST_COMPLETED)
                    if close_task in done_set and exec_fut not in done_set:
                        # Client closed WS (e.g. 120s recv timeout) while agent is still thinking:
                        # abort ONLY this dead waiter thread; keep `_EpisodeWorker` alive for 1.2s reconnect!
                        conn_abort.set()
                        try:
                            await exec_fut
                        except Exception:
                            pass
                        print(
                            f"[RC-SRV] peer={peer} closed mid-think on {ep_key}; preserving worker "
                            f"(disp={worker.bridge.dispatch_count}, rows={worker.bridge.rows_sent}) for reconnect",
                            flush=True,
                        )
                        break
                    close_task.cancel()
                    try:
                        await close_task
                    except BaseException:
                        pass
                reply, ack_token, was_reattach = await exec_fut
                if was_reattach:
                    print(
                        f"[RC-EP REATTACH] {worker.out_dir.name} peer={peer} reattach#{worker.bridge.reconnect_reattaches} "
                        f"(zero-amnesia handoff, disp={worker.bridge.dispatch_count}, rows={worker.bridge.rows_sent})",
                        flush=True,
                    )
                if reply is None:
                    # Superseded by a newer reconnect waiter on the same episode
                    break

                await websocket.send(msgpack.packb(to_json_safe(reply), use_bin_type=True))
                if ack_token > 0:
                    worker.bridge.ack_reply_sent(ack_token)

                if bool(params.get("episode_done")):
                    await self._retire_worker(ep_key, worker, loop)
        except websockets.ConnectionClosed:
            conn_abort.set()
        except Exception as exc:
            conn_abort.set()
            print(f"[RC-SRV ERROR] peer={peer} exc={exc}\n{traceback.format_exc()}", flush=True)
        finally:
            conn_abort.set()
            # NEVER shut down live `_EpisodeWorker` on WS disconnect! `CoRobotPolicy.infer` drops & retries
            # on its 120s recv timeout; preserving `self._workers[ep_key]` gives 100% zero-amnesia continuity.
            print(f"[RC-SRV] client disconnected: {peer} after {req_count} reqs (last_ep={last_ep_key})", flush=True)

    async def serve_forever(self) -> None:
        host, port_s = str(self.args.listen).rsplit(":", 1)
        port = int(port_s)
        async with websockets.serve(
            self.handle_client,
            host,
            port,
            compression=None,
            max_size=None,
            ping_interval=30,
            ping_timeout=120,
        ):
            eff_guard = str(getattr(self.args, "guard_mode", "") or ("full_l0_l3" if self.args.enable_code_as_guard else "off"))
            print(
                f"[RC-SRV READY] ws://{host}:{port} mode={self.args.execution_mode} "
                f"guard={eff_guard} model={self.args.model} "
                f"sam3={self._sam3_sockets} out={self.out_root}",
                flush=True,
            )
            await asyncio.Future()


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Galbot-RUA CoRobot WebSocket/MsgPack Server for RoboColiseum II")
    p.add_argument("--listen", default="0.0.0.0:8999", help="host:port to listen on")
    p.add_argument("--out-root", required=True, help="OSS directory for per-episode logs, results, and guard_audit/")
    p.add_argument("--sam3-sockets", default="", help="Comma-separated local SAM 3.1 Unix sockets (round-robin)")
    p.add_argument("--model", default="gpt-6.3-astra")
    p.add_argument("--execution-mode", default="streaming", choices=("streaming", "serial", "direct_eef"))
    p.add_argument("--fixed-effort", default="")
    p.add_argument("--brain-mode", default="", choices=("", "tri_speed", "l1_only", "l2_only", "fixed"))
    p.add_argument("--kv-cache-mode", default="shared_append_only", choices=("shared_append_only", "split_no_kv"))
    p.add_argument("--guard-mode", default="", choices=("", "full_l0_l3", "l1_only", "l1_l2", "aux_vlm", "off"))
    p.add_argument("--aux-model", default="gpt-6.1-terra")
    p.add_argument("--effort-policy", default="")
    p.add_argument("--visual-effort", default="", choices=("", "medium", "high", "max"))
    p.add_argument("--enable-code-as-guard", action="store_true")
    p.add_argument("--record-mp4", action="store_true", help="Record server-side multi-view rollout.mp4 per episode")
    p.add_argument("--enable-history", action="store_true", default=True)
    p.add_argument("--upstream", default=DEFAULT_UPSTREAM)
    p.add_argument("--gateway-key-file", default=None)
    p.add_argument("--max-turns", type=int, default=0, help="0 = unbounded; simulator native StepOut/episode_done governs termination")
    p.add_argument("--wall-budget-s", type=float, default=0.0, help="0 = unbounded; no artificial client wall-clock cap")
    p.add_argument("--cell-timeout-s", type=float, default=3600.0)
    p.add_argument("--action-timeout-s", type=float, default=3600.0)
    p.add_argument("--max-workers", type=int, default=16)
    p.add_argument("--dry-run-hold", action="store_true", help="Respond with hold-still without calling VLM (protocol test)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    srv = RoboColiseumServer(args)
    asyncio.run(srv.serve_forever())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
