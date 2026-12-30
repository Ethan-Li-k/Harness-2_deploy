"""Unified Abortable SSE Streaming VLM Client (Shared Append-Only KV & No-KV Ablation)."""
from __future__ import annotations

from base64 import b64encode
from dataclasses import dataclass, field
import http.client
import json
import os
import random
import re
import socket
import threading
import time
from typing import Any, Callable
from urllib.parse import urlparse
import uuid

import cv2
import numpy as np


def encode_rgb_jpeg_b64(rgb: np.ndarray, *, max_edge: int = 512, quality: int = 78) -> str:
    h, w = rgb.shape[:2]
    if max(h, w) > max_edge:
        scale = max_edge / float(max(h, w))
        rgb = cv2.resize(rgb, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return b64encode(bytes(enc)).decode("ascii") if ok else ""


def build_dual_strip_jpeg_b64(
    head_rgb: np.ndarray | None,
    wrist_rgb: np.ndarray | None,
    *,
    tile_w: int = 384,
    tile_h: int = 288,
    quality: int = 76,
    head_label: str = "CAM_HEAD",
    wrist_label: str = "WRIST",
) -> str:
    """Build a compact side-by-side `[LEFT_TILE | RIGHT_TILE]` JPEG for Aux VLM Watcher."""
    tiles: list[np.ndarray] = []
    for img, lbl in ((head_rgb, head_label), (wrist_rgb, wrist_label)):
        if img is None:
            continue
        t = cv2.resize(img[:, :, :3], (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(t, (4, 4), (156, 24), (10, 14, 22), -1)
        cv2.putText(t, lbl, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 240, 120), 1, cv2.LINE_AA)
        tiles.append(t)
    if not tiles:
        return ""
    if len(tiles) == 1:
        strip = tiles[0]
    else:
        sep = np.full((tile_h, 4, 3), (24, 30, 44), dtype=np.uint8)
        strip = np.concatenate([tiles[0], sep, tiles[1]], axis=1)
    return encode_rgb_jpeg_b64(strip, max_edge=tile_w * 2 + 8, quality=quality)


def usage_cache_stats(usage: dict[str, Any] | None) -> dict[str, int]:
    """Extract normalized token & KV prefix cache statistics from an OpenAI Responses usage dict."""
    u = usage or {}
    in_toks = int(u.get("input_tokens") or u.get("prompt_tokens") or 0)
    out_toks = int(u.get("output_tokens") or u.get("completion_tokens") or 0)
    tot_toks = int(u.get("total_tokens") or (in_toks + out_toks))
    in_det = u.get("input_tokens_details") or u.get("prompt_tokens_details") or {}
    out_det = u.get("output_tokens_details") or u.get("completion_tokens_details") or {}
    cached = int(in_det.get("cached_tokens") or u.get("cached_tokens") or 0)
    reasoning = int(out_det.get("reasoning_tokens") or u.get("reasoning_tokens") or 0)
    fresh = max(0, in_toks - cached)
    return {
        "input_tokens": in_toks,
        "cached_tokens": cached,
        "fresh_input_tokens": fresh,
        "output_tokens": out_toks,
        "reasoning_tokens": reasoning,
        "total_tokens": tot_toks,
    }


@dataclass
class SlowStreamResult:
    full_text: str
    ttft_s: float | None
    total_s: float
    aborted: bool = False
    model: str = ""
    usage: dict[str, Any] = field(default_factory=dict)
    output_items: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None


@dataclass
class FastVerdict:
    verdict: str  # CONTINUE | STEER | PREEMPT
    arm: str | None = None
    dxyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    reason: str = ""
    latency_s: float = 0.0
    model: str = ""
    usage: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


def _extract_json_obj(text: str) -> dict[str, Any] | None:
    s = (text or "").strip()
    if not s:
        return None
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.IGNORECASE).strip()
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    m = re.search(r"\{[\s\S]*\}", s)
    if m:
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else None
        except Exception:
            pass
    return None


class UnifiedVLMClient:
    """Pure-stdlib abortable SSE Responses API client supporting Shared-KV and Split-No-KV modes."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        slow_model: str = "gpt-6.3-astra",
        fast_model: str = "gpt-6.1-terra",
        slow_effort: str = "medium",
        fast_effort: str = "none",
        kv_cache_mode: str = "shared_append_only",
        timeout_s: float = 180.0,
        max_retries: int = 5,
        on_call_complete: Callable[[bytes, "SlowStreamResult"], None] | None = None,
    ) -> None:
        raw_url = (
            base_url
            or os.environ.get("GALBOT_DUPLEX_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or "https://api.openai.com/v1/responses"
        ).strip()
        if not raw_url.endswith("/responses"):
            raw_url = raw_url.rstrip("/") + "/responses"
        self.endpoint_url = raw_url
        self.api_key = (
            api_key
            or os.environ.get("GALBOT_DUPLEX_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        ).strip()
        self.slow_model = slow_model
        self.fast_model = fast_model
        self.slow_effort = slow_effort
        self.fast_effort = fast_effort
        self.kv_cache_mode = str(kv_cache_mode or "shared_append_only").strip().lower()
        self.timeout_s = float(timeout_s)
        self.max_retries = max(1, int(max_retries))
        self.on_call_complete = on_call_complete
        self._sticky_lock = threading.Lock()
        self._turn_states: dict[str, str] = {}
        self._active_conns_lock = threading.Lock()
        self._active_conns: set[http.client.HTTPConnection] = set()
        self._active_socks: set[socket.socket] = set()
        self.sse_active_aborts: int = 0
        self.stream_idle_timeout_s = 25.0
        self.max_ttft_s = 120.0
        self.max_stream_wall_s = 180.0
        self.max_stream_chars = 16000
        self.max_single_line_chars = 1500

    def _effective_cache_key(self, prompt_cache_key: str | None) -> tuple[str | None, bool]:
        """Resolve `(cache_key, use_sticky_turn_state)` honoring `kv_cache_mode`."""
        if self.kv_cache_mode == "split_no_kv":
            # Ablation Table 4C: force unique prefix key per request & disable sticky turn state
            return f"nokv-{uuid.uuid4().hex[:12]}", False
        return prompt_cache_key, bool(prompt_cache_key)

    def _open_conn(self) -> tuple[http.client.HTTPConnection, str]:
        parsed = urlparse(self.endpoint_url)
        scheme = (parsed.scheme or "http").lower()
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if scheme == "https" else 80)
        path = parsed.path or "/v1/responses"
        if parsed.query:
            path += "?" + parsed.query
        if scheme == "https":
            conn: http.client.HTTPConnection = http.client.HTTPSConnection(host, port, timeout=self.timeout_s)
        else:
            conn = http.client.HTTPConnection(host, port, timeout=self.timeout_s)
        return conn, path

    def abort_active_streams(self) -> int:
        """Immediately shut down active SSE TCP sockets (<2 ms) so blocked reads abort right away."""
        with self._active_conns_lock:
            conns = list(self._active_conns)
            socks = list(self._active_socks)
        n = 0
        for sock in socks:
            try:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                sock.close()
                n += 1
            except Exception:
                pass
        for c in conns:
            try:
                sock = getattr(c, "sock", None)
                if sock is not None and sock not in socks:
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                    n += 1
                c.close()
            except Exception:
                pass
        if n > 0:
            self.sse_active_aborts += n
        return n

    def stream_slow_plan(
        self,
        *,
        instructions: str,
        history: list[dict[str, Any]],
        on_delta: Callable[[str], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
        effort: str | None = None,
        prompt_cache_key: str | None = None,
        model: str | None = None,
        include_reasoning: bool = True,
    ) -> SlowStreamResult:
        req_model = str(model or self.slow_model)
        eff_val = effort or self.slow_effort
        eff_key, use_sticky = self._effective_cache_key(prompt_cache_key)
        body: dict[str, Any] = {
            "model": req_model,
            "reasoning": {"effort": eff_val},
            "stream": True,
            "instructions": instructions,
            "input": history,
            "store": False,
        }
        if include_reasoning and str(eff_val).strip().lower() != "none":
            body["include"] = ["reasoning.encrypted_content"]
        if eff_key:
            body["prompt_cache_key"] = eff_key

        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        retryable_statuses = {408, 429, 500, 502, 503, 504}
        t0 = time.monotonic()
        last_res: SlowStreamResult | None = None

        def _finish(res: SlowStreamResult) -> SlowStreamResult:
            if self.on_call_complete is not None:
                try:
                    self.on_call_complete(payload, res)
                except Exception:
                    pass
            return res

        for attempt in range(1, self.max_retries + 1):
            if cancel_check is not None and cancel_check():
                return _finish(SlowStreamResult(
                    full_text="", ttft_s=None, total_s=round(time.monotonic() - t0, 3), aborted=True, model=req_model,
                ))
            headers = {
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "Accept-Encoding": "identity",
            }
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            if use_sticky and eff_key:
                headers["session_id"] = eff_key
                with self._sticky_lock:
                    ts = self._turn_states.get(eff_key)
                if ts:
                    headers["x-codex-turn-state"] = ts

            ttft: float | None = None
            parts: list[str] = []
            total_chars = 0
            cur_line_chars = 0
            usage: dict[str, Any] = {}
            output_items: list[dict[str, Any]] = []
            actual_model = req_model
            conn: http.client.HTTPConnection | None = None
            raw_sock: socket.socket | None = None
            attempt_t0 = time.monotonic()
            retry_now = False
            try:
                conn, path = self._open_conn()
                with self._active_conns_lock:
                    self._active_conns.add(conn)
                conn.request("POST", path, body=payload, headers=headers)
                if conn.sock is not None:
                    raw_sock = conn.sock
                    with self._active_conns_lock:
                        self._active_socks.add(raw_sock)
                resp = conn.getresponse()
                if use_sticky and eff_key:
                    new_ts = resp.getheader("x-codex-turn-state")
                    if new_ts:
                        with self._sticky_lock:
                            self._turn_states[eff_key] = new_ts
                if resp.status != 200:
                    err_txt = resp.read(2048).decode("utf-8", errors="ignore")
                    last_res = SlowStreamResult(
                        full_text="", ttft_s=None, total_s=round(time.monotonic() - t0, 3),
                        error=f"HTTP {resp.status}: {err_txt[:300]}",
                    )
                    if resp.status in retryable_statuses and attempt < self.max_retries:
                        retry_now = True
                    else:
                        return _finish(last_res)
                else:
                    for raw in resp:
                        elapsed_now = time.monotonic() - attempt_t0
                        if (ttft is None and elapsed_now > self.max_ttft_s) or elapsed_now > self.max_stream_wall_s:
                            return _finish(SlowStreamResult(
                                full_text="".join(parts), ttft_s=round(ttft, 3) if ttft is not None else None,
                                total_s=round(time.monotonic() - t0, 3), model=actual_model, usage=usage,
                                error=f"Slow stream wall-clock cap exceeded ({elapsed_now:.1f}s)",
                            ))
                        if cancel_check is not None and cancel_check():
                            return _finish(SlowStreamResult(
                                full_text="".join(parts), ttft_s=round(ttft, 3) if ttft is not None else None,
                                total_s=round(time.monotonic() - t0, 3), aborted=True, model=actual_model, usage=usage,
                            ))
                        if not raw.startswith(b"data: {"):
                            continue
                        try:
                            ev = json.loads(raw[6:])
                        except json.JSONDecodeError:
                            continue
                        et = ev.get("type")
                        if et == "response.output_text.delta":
                            delta = str(ev.get("delta") or "")
                            if delta:
                                if ttft is None:
                                    ttft = time.monotonic() - t0
                                    try:
                                        if conn is not None and conn.sock is not None:
                                            conn.sock.settimeout(self.stream_idle_timeout_s)
                                    except Exception:
                                        pass
                                parts.append(delta)
                                total_chars += len(delta)
                                cur_line_chars = len(delta.rsplit("\n", 1)[-1]) if "\n" in delta else (cur_line_chars + len(delta))
                                if on_delta is not None:
                                    on_delta(delta)
                                if total_chars > self.max_stream_chars or cur_line_chars > self.max_single_line_chars:
                                    return _finish(SlowStreamResult(
                                        full_text="".join(parts), ttft_s=round(ttft, 3) if ttft is not None else None,
                                        total_s=round(time.monotonic() - t0, 3), model=actual_model, usage=usage,
                                        error="Aborted runaway SSE stream",
                                    ))
                        elif et == "response.completed":
                            r = ev.get("response") or {}
                            actual_model = str(r.get("model") or actual_model)
                            usage = dict(r.get("usage") or {})
                            raw_out = r.get("output")
                            if isinstance(raw_out, list):
                                output_items = [dict(x) for x in raw_out if isinstance(x, dict)]
                        elif et in ("error", "response.failed"):
                            err_s = f"Stream {et}: {str(ev)[:300]}"
                            last_res = SlowStreamResult(
                                full_text="".join(parts), ttft_s=round(ttft, 3) if ttft is not None else None,
                                total_s=round(time.monotonic() - t0, 3), model=actual_model, error=err_s,
                            )
                            if (not parts) and attempt < self.max_retries:
                                retry_now = True
                                break
                            return _finish(last_res)
                    if not retry_now:
                        return _finish(SlowStreamResult(
                            full_text="".join(parts), ttft_s=round(ttft, 3) if ttft is not None else None,
                            total_s=round(time.monotonic() - t0, 3), model=actual_model, usage=usage, output_items=output_items,
                        ))
            except Exception as exc:
                last_res = SlowStreamResult(
                    full_text="".join(parts), ttft_s=round(ttft, 3) if ttft is not None else None,
                    total_s=round(time.monotonic() - t0, 3), error=f"{type(exc).__name__}: {exc}",
                )
                if (not parts) and attempt < self.max_retries:
                    retry_now = True
                else:
                    return _finish(last_res)
            finally:
                if raw_sock is not None:
                    with self._active_conns_lock:
                        self._active_socks.discard(raw_sock)
                if conn is not None:
                    with self._active_conns_lock:
                        self._active_conns.discard(conn)
                    try:
                        conn.close()
                    except Exception:
                        pass
            if retry_now:
                wait_s = min(2.0 * attempt + random.uniform(0.3, 1.8), 16.0)
                deadline = time.monotonic() + wait_s
                while time.monotonic() < deadline:
                    if cancel_check is not None and cancel_check():
                        return _finish(SlowStreamResult(
                            full_text="", ttft_s=None, total_s=round(time.monotonic() - t0, 3), aborted=True, model=req_model,
                        ))
                    time.sleep(0.15)
        return _finish(last_res or SlowStreamResult(full_text="", ttft_s=None, total_s=round(time.monotonic() - t0, 3), error="Unknown transport failure"))

    def stream_native_tools(
        self,
        *,
        instructions: str,
        history: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        on_text_delta: Callable[[str], None] | None = None,
        on_tool_call_start: Callable[[str, str], None] | None = None,
        on_tool_arg_delta: Callable[[str, str, str], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
        effort: str | None = None,
        prompt_cache_key: str | None = None,
        model: str | None = None,
        include_reasoning: bool = True,
    ) -> SlowStreamResult:
        """Stream native Responses API tool calls over abortable SSE with optional Shared-KV."""
        req_model = str(model or self.slow_model)
        eff_val = effort or self.slow_effort
        eff_key, use_sticky = self._effective_cache_key(prompt_cache_key)
        body: dict[str, Any] = {
            "model": req_model,
            "reasoning": {"effort": eff_val},
            "stream": True,
            "instructions": instructions,
            "input": history,
            "tools": tools,
            "parallel_tool_calls": False,
            "store": False,
        }
        if include_reasoning and str(eff_val).strip().lower() != "none":
            body["include"] = ["reasoning.encrypted_content"]
        if eff_key:
            body["prompt_cache_key"] = eff_key

        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        retryable_statuses = {408, 429, 500, 502, 503, 504}
        t0 = time.monotonic()
        last_res: SlowStreamResult | None = None

        def _finish(res: SlowStreamResult) -> SlowStreamResult:
            if self.on_call_complete is not None:
                try:
                    self.on_call_complete(payload, res)
                except Exception:
                    pass
            return res

        for attempt in range(1, self.max_retries + 1):
            if cancel_check is not None and cancel_check():
                return _finish(SlowStreamResult(
                    full_text="", ttft_s=None, total_s=round(time.monotonic() - t0, 3), aborted=True, model=req_model,
                ))
            headers = {
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "Accept-Encoding": "identity",
            }
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            if use_sticky and eff_key:
                headers["session_id"] = eff_key
                with self._sticky_lock:
                    ts = self._turn_states.get(eff_key)
                if ts:
                    headers["x-codex-turn-state"] = ts

            ttft: float | None = None
            text_parts: list[str] = []
            arg_chars = 0
            saw_any_delta = False
            usage: dict[str, Any] = {}
            output_items: list[dict[str, Any]] = []
            actual_model = req_model
            active_calls: dict[str, tuple[str, str]] = {}
            last_call: tuple[str, str] = ("", "")
            conn: http.client.HTTPConnection | None = None
            raw_sock: socket.socket | None = None
            attempt_t0 = time.monotonic()
            retry_now = False
            try:
                conn, path = self._open_conn()
                with self._active_conns_lock:
                    self._active_conns.add(conn)
                conn.request("POST", path, body=payload, headers=headers)
                if conn.sock is not None:
                    raw_sock = conn.sock
                    with self._active_conns_lock:
                        self._active_socks.add(raw_sock)
                resp = conn.getresponse()
                if use_sticky and eff_key:
                    new_ts = resp.getheader("x-codex-turn-state")
                    if new_ts:
                        with self._sticky_lock:
                            self._turn_states[eff_key] = new_ts
                if resp.status != 200:
                    err_txt = resp.read(2048).decode("utf-8", errors="ignore")
                    last_res = SlowStreamResult(
                        full_text="", ttft_s=None, total_s=round(time.monotonic() - t0, 3),
                        error=f"HTTP {resp.status}: {err_txt[:300]}",
                    )
                    if resp.status in retryable_statuses and attempt < self.max_retries:
                        retry_now = True
                    else:
                        return _finish(last_res)
                else:
                    for raw in resp:
                        elapsed_now = time.monotonic() - attempt_t0
                        if (ttft is None and elapsed_now > self.max_ttft_s) or elapsed_now > self.max_stream_wall_s:
                            return _finish(SlowStreamResult(
                                full_text="".join(text_parts), ttft_s=round(ttft, 3) if ttft is not None else None,
                                total_s=round(time.monotonic() - t0, 3), model=actual_model, usage=usage,
                                output_items=output_items, error=f"Slow tool stream wall-clock cap exceeded ({elapsed_now:.1f}s)",
                            ))
                        if cancel_check is not None and cancel_check():
                            return _finish(SlowStreamResult(
                                full_text="".join(text_parts), ttft_s=round(ttft, 3) if ttft is not None else None,
                                total_s=round(time.monotonic() - t0, 3), aborted=True, model=actual_model,
                                usage=usage, output_items=output_items,
                            ))
                        if not raw.startswith(b"data: {"):
                            continue
                        try:
                            ev = json.loads(raw[6:])
                        except json.JSONDecodeError:
                            continue
                        et = ev.get("type")
                        if et == "response.output_item.added":
                            it = ev.get("item") or {}
                            if it.get("type") == "function_call":
                                nm = str(it.get("name") or "")
                                cid = str(it.get("call_id") or "")
                                iid = str(it.get("id") or ev.get("item_id") or cid)
                                active_calls[iid] = (nm, cid)
                                last_call = (nm, cid)
                                if on_tool_call_start is not None:
                                    on_tool_call_start(nm, cid)
                        elif et == "response.function_call_arguments.delta":
                            delta = str(ev.get("delta") or "")
                            if delta:
                                saw_any_delta = True
                                if ttft is None:
                                    ttft = time.monotonic() - t0
                                    try:
                                        if conn is not None and conn.sock is not None:
                                            conn.sock.settimeout(self.stream_idle_timeout_s)
                                    except Exception:
                                        pass
                                arg_chars += len(delta)
                                iid = str(ev.get("item_id") or "")
                                nm, cid = active_calls.get(iid, last_call)
                                if on_tool_arg_delta is not None:
                                    on_tool_arg_delta(nm, cid, delta)
                                if arg_chars > max(self.max_stream_chars, 24000):
                                    return _finish(SlowStreamResult(
                                        full_text="".join(text_parts), ttft_s=round(ttft, 3) if ttft is not None else None,
                                        total_s=round(time.monotonic() - t0, 3), model=actual_model, usage=usage,
                                        error=f"Aborted runaway tool argument stream (>{arg_chars} chars)",
                                    ))
                        elif et == "response.output_text.delta":
                            delta = str(ev.get("delta") or "")
                            if delta:
                                saw_any_delta = True
                                if ttft is None:
                                    ttft = time.monotonic() - t0
                                    try:
                                        if conn is not None and conn.sock is not None:
                                            conn.sock.settimeout(self.stream_idle_timeout_s)
                                    except Exception:
                                        pass
                                text_parts.append(delta)
                                if on_text_delta is not None:
                                    on_text_delta(delta)
                        elif et == "response.completed":
                            r = ev.get("response") or {}
                            actual_model = str(r.get("model") or actual_model)
                            usage = dict(r.get("usage") or {})
                            raw_out = r.get("output")
                            if isinstance(raw_out, list):
                                output_items = [dict(x) for x in raw_out if isinstance(x, dict)]
                        elif et in ("error", "response.failed"):
                            err_s = f"Stream {et}: {str(ev)[:300]}"
                            last_res = SlowStreamResult(
                                full_text="".join(text_parts), ttft_s=round(ttft, 3) if ttft is not None else None,
                                total_s=round(time.monotonic() - t0, 3), model=actual_model, error=err_s,
                            )
                            if (not saw_any_delta) and attempt < self.max_retries:
                                retry_now = True
                                break
                            return _finish(last_res)
                    if not retry_now:
                        aborted_now = bool(cancel_check is not None and cancel_check())
                        return _finish(SlowStreamResult(
                            full_text="".join(text_parts), ttft_s=round(ttft, 3) if ttft is not None else None,
                            total_s=round(time.monotonic() - t0, 3), aborted=aborted_now, model=actual_model,
                            usage=usage, output_items=output_items,
                        ))
            except Exception as exc:
                if cancel_check is not None and cancel_check():
                    return _finish(SlowStreamResult(
                        full_text="".join(text_parts), ttft_s=round(ttft, 3) if ttft is not None else None,
                        total_s=round(time.monotonic() - t0, 3), aborted=True, model=actual_model,
                        usage=usage, output_items=output_items,
                    ))
                last_res = SlowStreamResult(
                    full_text="".join(text_parts), ttft_s=round(ttft, 3) if ttft is not None else None,
                    total_s=round(time.monotonic() - t0, 3), error=f"{type(exc).__name__}: {exc}",
                )
                if (not saw_any_delta) and attempt < self.max_retries:
                    retry_now = True
                else:
                    return _finish(last_res)
            finally:
                if raw_sock is not None:
                    with self._active_conns_lock:
                        self._active_socks.discard(raw_sock)
                if conn is not None:
                    with self._active_conns_lock:
                        self._active_conns.discard(conn)
                    try:
                        conn.close()
                    except Exception:
                        pass
            if retry_now:
                wait_s = min(2.0 * attempt + random.uniform(0.3, 1.8), 16.0)
                deadline = time.monotonic() + wait_s
                while time.monotonic() < deadline:
                    if cancel_check is not None and cancel_check():
                        return _finish(SlowStreamResult(
                            full_text="", ttft_s=None, total_s=round(time.monotonic() - t0, 3), aborted=True, model=req_model,
                        ))
                    time.sleep(0.15)
        return _finish(last_res or SlowStreamResult(full_text="", ttft_s=None, total_s=round(time.monotonic() - t0, 3), error="Unknown transport failure"))

    def supervise_fast(
        self,
        *,
        instructions: str,
        prompt_text: str,
        image_b64: str,
        cancel_check: Callable[[], bool] | None = None,
        prompt_cache_key: str | None = None,
        model: str | None = None,
    ) -> FastVerdict:
        """Cloud Aux VLM visual check used exclusively by `AuxVLMWatcher` (Paper Table 4B ablation)."""
        req_model = str(model or self.fast_model)
        content: list[dict[str, Any]] = [{"type": "input_text", "text": prompt_text}]
        if image_b64:
            content.append({"type": "input_image", "image_url": f"data:image/jpeg;base64,{image_b64}"})
        body: dict[str, Any] = {
            "model": req_model,
            "reasoning": {"effort": self.fast_effort},
            "stream": True,
            "instructions": instructions,
            "input": [{"role": "user", "content": content}],
            "store": False,
        }
        if prompt_cache_key:
            body["prompt_cache_key"] = prompt_cache_key

        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        t0 = time.monotonic()
        parts: list[str] = []
        usage: dict[str, Any] = {}
        actual_model = req_model
        conn: http.client.HTTPConnection | None = None
        try:
            conn, path = self._open_conn()
            conn.request("POST", path, body=payload, headers=headers)
            resp = conn.getresponse()
            if resp.status != 200:
                err_txt = resp.read(1024).decode("utf-8", errors="ignore")
                return FastVerdict(
                    verdict="CONTINUE", reason="aux_http_error",
                    latency_s=round(time.monotonic() - t0, 3), error=f"HTTP {resp.status}: {err_txt[:200]}",
                )
            for raw in resp:
                elapsed_now = time.monotonic() - t0
                if elapsed_now > 12.0:
                    return FastVerdict(
                        verdict="CONTINUE", reason="aux_timeout",
                        latency_s=round(elapsed_now, 3), model=actual_model, error="Aux VLM timeout",
                    )
                if cancel_check is not None and cancel_check():
                    return FastVerdict(
                        verdict="CONTINUE", reason="cancelled_stale_epoch",
                        latency_s=round(time.monotonic() - t0, 3), model=actual_model,
                    )
                if not raw.startswith(b"data: {"):
                    continue
                try:
                    ev = json.loads(raw[6:])
                except json.JSONDecodeError:
                    continue
                et = ev.get("type")
                if et == "response.output_text.delta":
                    parts.append(str(ev.get("delta") or ""))
                elif et == "response.completed":
                    r = ev.get("response") or {}
                    actual_model = str(r.get("model") or actual_model)
                    usage = dict(r.get("usage") or {})
            txt = "".join(parts).strip()
            obj = _extract_json_obj(txt)
            if not obj:
                return FastVerdict(
                    verdict="CONTINUE", reason=f"unparsed: {txt[:80]}",
                    latency_s=round(time.monotonic() - t0, 3), model=actual_model, usage=usage,
                )
            v = str(obj.get("verdict") or "CONTINUE").strip().upper()
            if v not in ("CONTINUE", "PREEMPT"):
                v = "CONTINUE"
            return FastVerdict(
                verdict=v,
                reason=str(obj.get("reason") or "")[:200],
                latency_s=round(time.monotonic() - t0, 3),
                model=actual_model,
                usage=usage,
            )
        except Exception as exc:
            return FastVerdict(
                verdict="CONTINUE", reason="aux_exception",
                latency_s=round(time.monotonic() - t0, 3), error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass


# Backward-compatible alias
DuplexModelClient = UnifiedVLMClient

__all__ = [
    "DuplexModelClient",
    "FastVerdict",
    "SlowStreamResult",
    "UnifiedVLMClient",
    "build_dual_strip_jpeg_b64",
    "encode_rgb_jpeg_b64",
    "usage_cache_stats",
]
