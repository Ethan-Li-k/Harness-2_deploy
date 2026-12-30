"""Read-only live Web dashboard for ARX-X5 Galbot-RUA runs (modeled on Galbot-RUA 18786 UI).

Strictly read-only:
  - Connects ONLY to ZMQ OBS_EP (:5555), NEVER connects to ACT_EP (:5556).
  - Never touches .run.lock or sends any robot commands.
  - Reads hardware.log, live agent/galbot_rua_arx/runs/*, and robodojo/zs/trials/*.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import mimetypes
import os
import re
import subprocess
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
VENDOR_DIR = HERE / "vendor"
for p in (str(VENDOR_DIR), str(HERE.parent), str(REPO_ROOT / "robodojo"), str(REPO_ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from zs import common as C
from zs import go
from zs.link import NodeLink
from galbot_rua.runtime.hosts import robodojo_kinematics as kin
from galbot_rua_arx.align import load_alignment, ARMS, GRIP_IDX

RUNS_DIR = HERE / "runs"
TRIALS_DIR = C.ZS_DIR / "trials"
HW_LOG = C.ROBODOJO / "logs" / "hardware.log"

_BJ_TZ = dt.timezone(dt.timedelta(hours=8))


def _fmt_bj(ts: float | None) -> str:
    if not ts:
        return "--:--:--"
    try:
        return dt.datetime.fromtimestamp(float(ts), tz=_BJ_TZ).strftime("%H:%M:%S")
    except Exception:
        return "--:--:--"


def _read_jsonl(path: Path, max_lines: int = 500) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        for line in lines[-max_lines:]:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    except Exception:
        pass
    return out


def _active_runner_info() -> dict[str, Any]:
    """Check running galbot_rua_arx.runner process via ps (without touching .run.lock)."""
    try:
        out = subprocess.check_output(
            ["ps", "-eo", "pid,etime,args"], text=True, stderr=subprocess.DEVNULL
        )
        for line in out.splitlines():
            if "galbot_rua_arx.runner" in line and "--check" not in line and "grep" not in line:
                parts = line.strip().split(None, 2)
                if len(parts) >= 3:
                    return {"running": True, "pid": int(parts[0]), "etime": parts[1], "cmd": parts[2]}
    except Exception:
        pass
    return {"running": False, "pid": None, "etime": None, "cmd": ""}


def _port_5556_count() -> int:
    try:
        out = subprocess.check_output(
            ["ss", "-Htn", "state", "established", "( sport = :5556 )"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return len([l for l in out.splitlines() if l.strip()])
    except Exception:
        return -1


def _parse_hardware_log() -> dict[str, Any]:
    info: dict[str, Any] = {
        "online": False,
        "stale_s": None,
        "obs_hz": None,
        "actions_hz": None,
        "left_temp_c": None,
        "right_temp_c": None,
        "left_curr_a": None,
        "right_curr_a": None,
        "left_grip_sdk": None,
        "right_grip_sdk": None,
        "raw_line": "",
    }
    if not HW_LOG.is_file():
        return info
    try:
        info["stale_s"] = round(max(0.0, time.time() - HW_LOG.stat().st_mtime), 2)
        lines = subprocess.check_output(["tail", "-n", "15", str(HW_LOG)], text=True).splitlines()
        hw_lines = [l for l in lines if "Hardware status:" in l]
        if not hw_lines:
            return info
        line = hw_lines[-1]
        info["raw_line"] = line
        info["online"] = info["stale_s"] < 3.0 and line.count("=online(") >= 5
        m_obs = re.search(r"obs=([0-9.]+)Hz", line)
        m_act = re.search(r"actions=([0-9.]+)Hz", line)
        if m_obs:
            info["obs_hz"] = float(m_obs.group(1))
        if m_act:
            info["actions_hz"] = float(m_act.group(1))
        for side in ("left", "right"):
            ms = re.search(
                rf"{side}_arm=online\(current_max=([0-9.]+)@\w+\s+gripper_sdk=([-0-9.]+)\s+temp_max=([0-9.]+)C",
                line,
            )
            if ms:
                info[f"{side}_curr_a"] = float(ms.group(1))
                info[f"{side}_grip_sdk"] = float(ms.group(2))
                info[f"{side}_temp_c"] = float(ms.group(3))
    except Exception:
        pass
    return info


class MonitorState:
    def __init__(self) -> None:
        self.align, self.cfg = load_alignment()
        self.link = NodeLink(go.OBS_EP, None)
        self._lock = threading.Lock()
        self._jpeg_cache: dict[str, tuple[float, bytes]] = {}
        try:
            self.link.wait_ready(timeout=3.0)
        except Exception:
            pass

    def close(self) -> None:
        try:
            self.link.close()
        except Exception:
            pass

    def get_jpeg(self, cam: str) -> bytes | None:
        if cam not in ("cam_high", "cam_left_wrist", "cam_right_wrist"):
            return None
        now = time.monotonic()
        with self._lock:
            cached = self._jpeg_cache.get(cam)
            if cached and now - cached[0] < 0.25:
                return cached[1]
        try:
            _q, _t, _fault, ims, ts = self.link.snapshot()
            rgb = ims.get(cam)
            if rgb is None:
                return None
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            # Stamp Beijing time subtly on corner
            stamp = dt.datetime.now(_BJ_TZ).strftime("%H:%M:%S")
            cv2.rectangle(bgr, (6, 6), (112, 28), (17, 35, 55), -1)
            cv2.putText(bgr, stamp, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (230, 245, 255), 1, cv2.LINE_AA)
            ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if not ok:
                return None
            data = bytes(enc)
            with self._lock:
                self._jpeg_cache[cam] = (now, data)
            return data
        except Exception:
            return None

    def telemetry(self) -> dict[str, Any]:
        hw = _parse_hardware_log()
        out: dict[str, Any] = {
            "hw": hw,
            "port_5556_conns": _port_5556_count(),
            "arms": {},
            "home_err_deg": None,
            "fault": "",
            "obs_age_ms": None,
            "cameras_online": [],
        }
        try:
            q, t, fault, ims, ts = self.link.snapshot()
            now = time.monotonic()
            out["fault"] = str(fault or "")
            if q is not None:
                out["obs_age_ms"] = round(max(0.0, (now - t) * 1000.0), 1)
                out["home_err_deg"] = round(
                    float(np.rad2deg(np.max(np.abs((q - C.home_raw())[np.r_[0:6, 7:13]])))), 2
                )
                out["cameras_online"] = [c for c in C.CAMS if c in ims and (now - ts.get(c, 0.0)) < 1.0]
                for i, arm in enumerate(ARMS):
                    q6_sim = self.align.raw_to_sim_q6(q, arm)
                    T6 = kin.fk(arm, q6_sim)
                    tcp = kin.tcp(T6)
                    opening = self.align.to_sim_opening(q[GRIP_IDX[i]])
                    q_raw_deg = np.rad2deg(q[C.ARM_JOINTS[i]]).round(1).tolist()
                    out["arms"][arm] = {
                        "tcp_sim_mm": [round(float(v) * 1000.0, 1) for v in tcp],
                        "tcp_sim_m": [round(float(v), 4) for v in tcp],
                        "grip_pct": round(opening * 100.0, 1),
                        "grip_raw": round(float(q[GRIP_IDX[i]]), 3),
                        "joints_raw_deg": q_raw_deg,
                        "temp_c": hw.get(f"{arm}_temp_c"),
                        "curr_a": hw.get(f"{arm}_curr_a"),
                    }
        except Exception as exc:
            out["fault"] = f"obs_error: {exc}"
        return out

    def list_runs(self) -> list[dict[str, Any]]:
        if not RUNS_DIR.is_dir():
            return []
        runs = []
        for d in sorted(RUNS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if not d.is_dir() or d.name.startswith("_"):
                continue
            res_p = d / "result.json"
            runs.append({
                "id": d.name,
                "mtime": d.stat().st_mtime,
                "has_result": res_p.is_file(),
                "has_videos": (d / "videos" / "all_3views.mp4").is_file(),
            })
        return runs[:30]

    def _find_matching_trial(self, run_id: str) -> Path | None:
        if not TRIALS_DIR.is_dir():
            return None
        matches = sorted(
            [d for d in TRIALS_DIR.iterdir() if d.is_dir() and run_id in d.name],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        return matches[0] if matches else None

    def inspect_run(self, run_id: str | None) -> dict[str, Any]:
        proc = _active_runner_info()
        runs = self.list_runs()
        if not run_id or run_id == "latest":
            run_id = runs[0]["id"] if runs else None
        if not run_id:
            return {
                "proc": proc,
                "runs": runs,
                "selected_run": None,
                "phase": "IDLE",
                "phase_label": "待命 · 尚无运行记录",
                "is_active_run": False,
                "timeline": [],
            }

        run_dir = (RUNS_DIR / run_id).resolve()
        if not run_dir.is_dir() or run_dir.parent != RUNS_DIR.resolve():
            return {"proc": proc, "runs": runs, "selected_run": None, "phase": "NOT_FOUND", "timeline": []}

        res_path = run_dir / "result.json"
        result = None
        if res_path.is_file():
            try:
                result = json.loads(res_path.read_text(encoding="utf-8"))
            except Exception:
                result = None

        is_latest = bool(runs and runs[0]["id"] == run_id)
        is_active_run = bool(proc["running"] and is_latest and result is None)

        events = _read_jsonl(run_dir / "events.jsonl", 600)
        cells = _read_jsonl(run_dir / "cells.jsonl", 300)
        traces = _read_jsonl(run_dir / "galbot_rua_trace.jsonl", 600)
        usages = _read_jsonl(run_dir / "usage.jsonl", 300)

        # Match zs trial for gate_refused / gate_stop counts
        trial_dir = self._find_matching_trial(run_id)
        trial_events = _read_jsonl(trial_dir / "events.jsonl", 200) if trial_dir else []
        trial_summary = None
        if trial_dir and (trial_dir / "summary.json").is_file():
            try:
                trial_summary = json.loads((trial_dir / "summary.json").read_text(encoding="utf-8"))
            except Exception:
                pass

        # Parse run_id metadata
        m_id = re.match(r"(\d{8}_\d{6})_(serial|streaming)_([a-z0-9_]+)_(none|low|medium|high|max)_(live|dry)", run_id)
        run_meta = {
            "mode": m_id.group(2) if m_id else "unknown",
            "guard": m_id.group(3) if m_id else "unknown",
            "effort": m_id.group(4) if m_id else "none",
            "live": (m_id.group(5) == "live") if m_id else None,
            "model": self.cfg["vlm"]["model"],
            "task": self.cfg["default_task"],
        }
        if result:
            rc = result.get("config") or {}
            run_meta["mode"] = rc.get("execution_mode", run_meta["mode"])
            run_meta["guard"] = rc.get("guard_mode", run_meta["guard"])
            run_meta["model"] = rc.get("model", run_meta["model"])
            run_meta["effort"] = rc.get("fixed_effort", run_meta["effort"])
            run_meta["live"] = result.get("live", run_meta["live"])

        # Extract task from cell output if present or result
        if cells:
            for c in cells[:5]:
                so = c.get("stdout") or ""
                if "Pick up" in so:
                    run_meta["task"] = so.splitlines()[0].strip()
                    break
        if trial_dir and (trial_dir / "meta.json").is_file():
            try:
                tm = json.loads((trial_dir / "meta.json").read_text(encoding="utf-8"))
                if tm.get("instruction"):
                    run_meta["task"] = tm["instruction"]
            except Exception:
                pass

        # Detect currently running cell (cell_start without cell_end)
        ended_ids = {e.get("cell_id") for e in events if e.get("kind") == "cell_end"}
        active_cell = None
        for e in reversed(events):
            if e.get("kind") == "cell_start" and e.get("cell_id") not in ended_ids:
                active_cell = {
                    "cell_id": e.get("cell_id"),
                    "code": e.get("code", ""),
                    "started_ts": e.get("ts"),
                    "running_s": round(max(0.0, time.time() - float(e.get("ts", time.time()))), 1),
                }
                break

        # Compute live stats
        turn_ends = [t for t in traces if t.get("kind") == "turn_end"]
        n_turns = len(turn_ends)
        last_ts = max(
            [float(x.get("ts") or 0) for x in (events[-1:] + traces[-1:])] or [run_dir.stat().st_mtime]
        )
        first_ts = min(
            [float(x.get("ts") or time.time()) for x in (events[:1] + traces[:1])] or [run_dir.stat().st_mtime]
        )
        elapsed_s = (
            float((result or {}).get("status", {}).get("elapsed_s") or 0.0)
            if result
            else round(max(0.0, (time.time() if is_active_run else last_ts) - first_ts), 1)
        )
        since_last_s = round(max(0.0, time.time() - last_ts), 1)

        ttfts = [float(t["ttft_s"]) for t in turn_ends if t.get("ttft_s") is not None]
        avg_ttft = round(sum(ttfts) / len(ttfts), 2) if ttfts else None
        tot_toks = sum(int(u.get("cache", {}).get("input_tokens", 0)) for u in usages)
        cached_toks = sum(int(u.get("cache", {}).get("cached_tokens", 0)) for u in usages)
        cache_pct = round(100.0 * cached_toks / tot_toks, 1) if tot_toks > 0 else None

        # Determine clear human-readable phase
        if is_active_run:
            if active_cell:
                code_head = active_cell["code"].strip().splitlines()[0][:60] if active_cell["code"] else ""
                phase = "EXECUTING_CELL"
                phase_label = f"运行中 · 正在执行 Cell #{active_cell['cell_id']} ({active_cell['running_s']}s): {code_head}"
            elif n_turns == 0 and not events:
                phase = "STARTING"
                phase_label = f"启动中 · 加载 SAM3 / 首帧观测 ({since_last_s}s)"
            else:
                phase = "VLM_THINKING"
                phase_label = f"运行中 · VLM 正在思考第 {n_turns + 1} 轮 (已等待 {since_last_s}s)"
        elif result is not None:
            st = result.get("status") or {}
            err = st.get("error")
            phase = "ERROR" if err else "FINISHED"
            phase_label = f"已结束 · {'出错: ' + str(err)[:60] if err else 'FINISHED'} ({st.get('turns', n_turns)} 轮 / {elapsed_s:.1f}s)"
        else:
            phase = "STOPPED"
            phase_label = f"已停止（进程不在，未写 result.json，最后更新 {since_last_s}s 前）"

        # Build unified timeline (matching 18786 #events)
        cell_by_id = {c.get("cell_id"): c for c in cells}
        timeline: list[dict[str, Any]] = []

        for e in events:
            kind = e.get("kind", "")
            ts = float(e.get("ts") or 0)
            if kind == "cell_start":
                cid = e.get("cell_id")
                code_1 = (e.get("code") or "").strip().replace("\n", " ; ")
                timeline.append({
                    "ts": ts,
                    "time": _fmt_bj(ts),
                    "tag": f"Cell #{cid}",
                    "level": "info",
                    "text": f"执行代码: {code_1[:140]}",
                    "detail": e.get("code") or "",
                })
            elif kind == "cell_end":
                cid = e.get("cell_id")
                st = e.get("status", "")
                cobj = cell_by_id.get(cid, {})
                out_s = (cobj.get("stdout") or "").strip()
                err_s = (cobj.get("error") or "").strip()
                steps = cobj.get("steps_used", 0)
                dt_s = e.get("elapsed_s", 0)
                if st == "error" or err_s:
                    last_err = err_s.splitlines()[-1] if err_s else "error"
                    timeline.append({
                        "ts": ts,
                        "time": _fmt_bj(ts),
                        "tag": f"Cell #{cid} 报错",
                        "level": "err",
                        "text": f"{last_err[:150]} ({dt_s}s)",
                        "detail": err_s or out_s,
                    })
                else:
                    summary_out = out_s.replace("\n", " | ")[:140] if out_s else "(无打印输出)"
                    timeline.append({
                        "ts": ts,
                        "time": _fmt_bj(ts),
                        "tag": f"Cell #{cid} 完成",
                        "level": "ok" if steps else "muted",
                        "text": f"[{dt_s}s, steps={steps}] {summary_out}",
                        "detail": out_s,
                    })
            elif kind in ("halt", "finish"):
                timeline.append({
                    "ts": ts,
                    "time": _fmt_bj(ts),
                    "tag": kind.upper(),
                    "level": "ok" if kind == "finish" else "warn",
                    "text": e.get("reason") or json.dumps(e, ensure_ascii=False)[:140],
                    "detail": json.dumps(e, ensure_ascii=False, indent=2),
                })

        for t in traces:
            kind = t.get("kind", "")
            ts = float(t.get("ts") or 0)
            if kind == "turn_end":
                ttft = t.get("ttft_s")
                tot = t.get("total_s")
                toks = t.get("tokens", 0)
                ctoks = t.get("cached_tokens", 0)
                err = t.get("error")
                timeline.append({
                    "ts": ts,
                    "time": _fmt_bj(ts),
                    "tag": f"Turn {t.get('turn')}",
                    "level": "err" if err else "vlm",
                    "text": (
                        f"VLM 轮次结束 ({t.get('effort')}) · TTFT {ttft}s / 总 {tot}s · tokens {toks} (cache {ctoks})"
                        + (f" · ERR: {err}" if err else "")
                    ),
                    "detail": json.dumps(t, ensure_ascii=False, indent=2),
                })
            elif kind and kind not in ("episode_done",):
                timeline.append({
                    "ts": ts,
                    "time": _fmt_bj(ts),
                    "tag": kind,
                    "level": "warn" if "guard" in kind or "preempt" in kind or "abort" in kind else "info",
                    "text": json.dumps({k: v for k, v in t.items() if k not in ("ts",)}, ensure_ascii=False)[:160],
                    "detail": json.dumps(t, ensure_ascii=False, indent=2),
                })

        for te in trial_events:
            kind = te.get("kind", "")
            if kind in ("gate_refused", "gate_stop", "operator", "trial_time_limit"):
                ts = float(te.get("wall") or 0)
                timeline.append({
                    "ts": ts,
                    "time": _fmt_bj(ts),
                    "tag": f"安全闸门 {kind}",
                    "level": "err" if "stop" in kind or "refused" in kind else "warn",
                    "text": "; ".join(te.get("reasons", [])) or json.dumps(te, ensure_ascii=False)[:140],
                    "detail": json.dumps(te, ensure_ascii=False, indent=2),
                })

        timeline.sort(key=lambda x: x["ts"])

        # Videos available for selected run
        vdir = run_dir / "videos"
        videos = []
        if vdir.is_dir():
            for name in ("all_3views.mp4", "cam_high.mp4", "cam_left_wrist.mp4", "cam_right_wrist.mp4"):
                vp = vdir / name
                if vp.is_file() and vp.stat().st_size > 0:
                    videos.append({"name": name, "size_mb": round(vp.stat().st_size / (1024 * 1024), 1)})

        return {
            "proc": proc,
            "runs": runs,
            "selected_run": run_id,
            "is_active_run": is_active_run,
            "phase": phase,
            "phase_label": phase_label,
            "meta": run_meta,
            "stats": {
                "turns": n_turns,
                "cells": len(cells),
                "elapsed_s": round(elapsed_s, 1),
                "since_last_s": since_last_s,
                "avg_ttft_s": avg_ttft,
                "cache_hit_pct": cache_pct,
                "trial_counts": (trial_summary or {}).get("counts"),
                "guard_stats": (result or {}).get("status", {}).get("guard_stats"),
            },
            "active_cell": active_cell,
            "latest_cell": cells[-1] if cells else None,
            "timeline": timeline[-200:],
            "videos": videos,
            "has_result": result is not None,
        }


HTML_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Galbot-RUA · ARX-X5 (192.168.94.97)</title>
<style>
  :root {
    --bg: #f1f5f9; --card: #ffffff; --navy: #112337; --ink: #0f172a; --muted: #64748b;
    --line: #e2e8f0; --teal: #0f766e; --teal-bg: #ccfbf1; --ok: #15803d; --ok-bg: #dcfce7;
    --warn: #b45309; --warn-bg: #fef3c7; --err: #b91c1c; --err-bg: #fee2e2; --vlm: #4338ca; --vlm-bg: #e0e7ff;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Noto Sans SC", sans-serif; background: var(--bg); color: var(--ink); font-size: 14px; }
  header {
    background: var(--navy); color: #f8fafc; padding: 12px 20px;
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
    position: sticky; top: 0; z-index: 20; box-shadow: 0 2px 8px rgba(0,0,0,.18);
  }
  .h-left { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }
  .brand { font-weight: 700; font-size: 16px; letter-spacing: .2px; }
  .sub { color: #94a3b8; font-size: 13px; }
  .h-right { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  .pill {
    display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px;
    border-radius: 999px; font-size: 12px; font-weight: 600; white-space: nowrap;
  }
  .pill-run { background: #14532d; color: #86efac; border: 1px solid #22c55e; }
  .pill-idle { background: #1e293b; color: #cbd5e1; border: 1px solid #475569; }
  .pill-ok { background: #064e3b; color: #a7f3d0; }
  .pill-warn { background: #78350f; color: #fde68a; }
  .pill-err { background: #7f1d1d; color: #fecaca; }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: currentColor; }
  .pulse { animation: pulse 1.3s infinite; }
  @keyframes pulse { 0%,100% { opacity: 1; transform: scale(1); } 50% { opacity: .35; transform: scale(.85); } }

  main { max-width: 1480px; margin: 16px auto; padding: 0 16px 32px; display: flex; flex-direction: column; gap: 14px; }
  .card { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 14px 16px; box-shadow: 0 1px 3px rgba(15,23,42,.04); }
  .card-hd { display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 10px; }
  .card-title { font-size: 15px; font-weight: 700; margin: 0; }
  .tag { font-size: 12px; padding: 3px 9px; border-radius: 999px; font-weight: 600; background: #f1f5f9; color: #334155; }
  .tag-ok { background: var(--ok-bg); color: var(--ok); }
  .tag-warn { background: var(--warn-bg); color: var(--warn); }
  .tag-err { background: var(--err-bg); color: var(--err); }
  .tag-vlm { background: var(--vlm-bg); color: var(--vlm); }

  .summary-row { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }
  .task-box { flex: 1 1 360px; background: #f8fafc; border: 1px solid var(--line); border-radius: 8px; padding: 8px 12px; font-size: 13px; color: #1e293b; }
  .kpi-row { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 10px; }
  .kpi { background: #f8fafc; border: 1px solid var(--line); border-radius: 8px; padding: 6px 12px; min-width: 112px; }
  .kpi .k { font-size: 11px; color: var(--muted); }
  .kpi .v { font-size: 15px; font-weight: 700; margin-top: 2px; }

  .grid { display: grid; grid-template-columns: 1.55fr 1fr; gap: 14px; align-items: start; }
  @media (max-width: 1050px) { .grid { grid-template-columns: 1fr; } }
  .col { display: flex; flex-direction: column; gap: 14px; }

  .btn {
    border: 1px solid var(--line); background: #fff; color: var(--ink); padding: 5px 11px;
    border-radius: 7px; font-size: 12px; font-weight: 600; cursor: pointer;
  }
  .btn-teal { background: var(--teal); border-color: var(--teal); color: #fff; }
  select { padding: 5px 8px; border-radius: 7px; border: 1px solid var(--line); background: #fff; font-size: 12px; color: var(--ink); }

  .cams-main { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .cam-box { background: #0f172a; border-radius: 8px; overflow: hidden; position: relative; aspect-ratio: 4/3; cursor: zoom-in; }
  .cam-box.wide { grid-column: 1 / -1; aspect-ratio: 16/9; max-height: 390px; }
  .cam-box img { width: 100%; height: 100%; object-fit: contain; display: block; }
  .cam-lbl { position: absolute; bottom: 6px; left: 8px; background: rgba(15,23,42,.75); color: #e2e8f0; padding: 2px 7px; border-radius: 5px; font-size: 11px; font-weight: 600; }

  pre.code {
    margin: 0; background: #0f172a; color: #e2e8f0; border-radius: 8px; padding: 10px 12px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px;
    overflow-x: auto; max-height: 220px; white-space: pre-wrap; word-break: break-word;
  }
  pre.out {
    margin: 8px 0 0; background: #f8fafc; color: #0f172a; border: 1px solid var(--line);
    border-radius: 8px; padding: 8px 10px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12px; max-height: 220px; overflow: auto; white-space: pre-wrap; word-break: break-word;
  }
  pre.err { background: #fef2f2; color: #991b1b; border-color: #fecaca; }

  .arm-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .arm-box { background: #f8fafc; border: 1px solid var(--line); border-radius: 8px; padding: 8px 10px; font-size: 12px; }
  .arm-box h4 { margin: 0 0 6px; font-size: 13px; display: flex; justify-content: space-between; }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }

  #events { max-height: 600px; overflow-y: auto; display: flex; flex-direction: column; gap: 6px; padding-right: 4px; }
  .entry {
    border: 1px solid var(--line); border-radius: 8px; padding: 7px 9px; background: #fff;
    cursor: pointer; transition: background .12s;
  }
  .entry:hover { background: #f8fafc; }
  .entry.lv-err { border-left: 3px solid var(--err); background: #fffafa; }
  .entry.lv-warn { border-left: 3px solid var(--warn); background: #fffdf5; }
  .entry.lv-ok { border-left: 3px solid var(--ok); }
  .entry.lv-vlm { border-left: 3px solid var(--vlm); }
  .entry.lv-info { border-left: 3px solid var(--teal); }
  .e-top { display: flex; align-items: center; gap: 6px; font-size: 12px; }
  .e-time { color: var(--muted); font-family: ui-monospace, monospace; font-size: 11px; }
  .e-tag { font-weight: 700; font-size: 11px; padding: 1px 6px; border-radius: 4px; background: #f1f5f9; }
  .e-text { margin-top: 3px; font-size: 12px; color: #1e293b; word-break: break-word; }
  .e-detail { display: none; margin-top: 6px; }
  .entry.open .e-detail { display: block; }

  video { width: 100%; border-radius: 8px; background: #000; max-height: 360px; }
  .modal { display: none; position: fixed; inset: 0; background: rgba(0,0,0,.82); z-index: 100; align-items: center; justify-content: center; padding: 20px; }
  .modal.open { display: flex; }
  .modal img { max-width: 95vw; max-height: 92vh; border-radius: 8px; }
</style>
</head>
<body>
<header>
  <div class="h-left">
    <span class="brand">Galbot-RUA · ARX-X5</span>
    <span class="sub">192.168.94.97 · 只读实时监控（不占 5556 控制端）</span>
    <span id="runPill" class="pill pill-idle"><span class="dot"></span>连接中…</span>
  </div>
  <div class="h-right">
    <span id="hwPill" class="pill pill-idle">硬件检查中</span>
    <span id="tempPill" class="pill pill-idle">温度 --</span>
    <span id="ratePill" class="pill pill-idle">obs -- / act --</span>
    <select id="runSelect" title="选择实验记录"><option value="latest">自动追踪最新 Run</option></select>
  </div>
</header>

<main>
  <!-- Top full-width status card -->
  <section class="card">
    <div class="card-hd">
      <h2 class="card-title">当前实验状态</h2>
      <div style="display:flex;gap:8px;align-items:center;">
        <span id="stackMeta" class="sub">gpt-6.3-astra-tag · none · SAM3</span>
        <span id="phaseBadge" class="tag">加载中…</span>
      </div>
    </div>
    <div class="summary-row">
      <div class="task-box"><b>任务：</b><span id="taskText">-</span></div>
    </div>
    <div class="kpi-row">
      <div class="kpi"><div class="k">实验是否在继续</div><div class="v" id="kpiRunning">-</div></div>
      <div class="kpi"><div class="k">模式 / Guard</div><div class="v" id="kpiMode">-</div></div>
      <div class="kpi"><div class="k">已完成轮数 / Cells</div><div class="v" id="kpiTurns">-</div></div>
      <div class="kpi"><div class="k">已运行耗时</div><div class="v" id="kpiElapsed">-</div></div>
      <div class="kpi"><div class="k">平均 TTFT / Cache</div><div class="v" id="kpiVlm">-</div></div>
      <div class="kpi"><div class="k">安全闸门 (ticks/拒绝)</div><div class="v" id="kpiGate">-</div></div>
    </div>
  </section>

  <div class="grid">
    <!-- Left Column -->
    <div class="col">
      <section class="card">
        <div class="card-hd">
          <h2 class="card-title">实时三路预览（旁路 5555 观测）</h2>
          <div style="display:flex;gap:8px;align-items:center;">
            <select id="camLayout">
              <option value="all">三路同屏</option>
              <option value="cam_high">仅顶部相机</option>
              <option value="cam_left_wrist">仅左腕相机</option>
              <option value="cam_right_wrist">仅右腕相机</option>
            </select>
            <button id="toggleCam" class="btn btn-teal">暂停预览</button>
          </div>
        </div>
        <div class="cams-main" id="camsGrid">
          <div class="cam-box wide" data-cam="cam_high"><img id="img_cam_high" alt="顶部相机"><span class="cam-lbl">顶部 cam_high</span></div>
          <div class="cam-box" data-cam="cam_left_wrist"><img id="img_cam_left_wrist" alt="左腕相机"><span class="cam-lbl">左腕 cam_left_wrist</span></div>
          <div class="cam-box" data-cam="cam_right_wrist"><img id="img_cam_right_wrist" alt="右腕相机"><span class="cam-lbl">右腕 cam_right_wrist</span></div>
        </div>
        <div class="sub" style="margin-top:8px;">仅只读订阅 5555 观测流，不会抢占 5556 控制权限；点击任意画面可放大查看。</div>
      </section>

      <section class="card">
        <div class="card-hd">
          <h2 class="card-title">当前 / 最新执行单元（VLM 生成代码与返回）</h2>
          <span id="cellBadge" class="tag">-</span>
        </div>
        <pre id="cellCode" class="code">等待执行单元…</pre>
        <pre id="cellOut" class="out" style="display:none;"></pre>
      </section>

      <section class="card" id="videoCard" style="display:none;">
        <div class="card-hd">
          <h2 class="card-title">本次实验三路录像回放</h2>
          <div id="videoBtns" style="display:flex;gap:6px;flex-wrap:wrap;"></div>
        </div>
        <video id="videoPlayer" controls preload="metadata"></video>
      </section>
    </div>

    <!-- Right Column -->
    <div class="col">
      <section class="card">
        <div class="card-hd">
          <h2 class="card-title">双臂实时状态与安全监控</h2>
          <span id="homeBadge" class="tag">HOME --</span>
        </div>
        <div class="arm-grid" id="armGrid">
          <div class="arm-box"><h4>左臂 Left <span id="lTemp">--</span></h4><div id="lInfo" class="mono">-</div></div>
          <div class="arm-box"><h4>右臂 Right <span id="rTemp">--</span></h4><div id="rInfo" class="mono">-</div></div>
        </div>
        <div id="hwWarn" style="margin-top:8px;display:none;" class="tag tag-warn"></div>
      </section>

      <section class="card">
        <div class="card-hd">
          <h2 class="card-title">Agent 运行过程（实时时间线）</h2>
          <div style="display:flex;gap:6px;align-items:center;">
            <span id="evCount" class="sub">0 条</span>
            <button id="toggleOrder" class="btn">最新在前</button>
          </div>
        </div>
        <div id="events"></div>
        <div class="sub" style="margin-top:8px;">Run ID: <span id="runIdFoot" class="mono">-</span> · 点击任意日志条展开完整代码/输出</div>
      </section>
    </div>
  </div>
</main>

<div class="modal" id="zoomModal"><img id="zoomImg" alt="放大预览"></div>

<script>
let selectedRun = "latest";
let camPlaying = true;
let newestFirst = true;
let currentVideoKey = "";

const $ = id => document.getElementById(id);

$("runSelect").addEventListener("change", e => { selectedRun = e.target.value; currentVideoKey = ""; pollState(); });
$("toggleCam").addEventListener("click", () => {
  camPlaying = !camPlaying;
  $("toggleCam").textContent = camPlaying ? "暂停预览" : "开启预览";
  $("toggleCam").className = camPlaying ? "btn btn-teal" : "btn";
});
$("camLayout").addEventListener("change", e => {
  const v = e.target.value;
  document.querySelectorAll("#camsGrid .cam-box").forEach(box => {
    const c = box.dataset.cam;
    if (v === "all") {
      box.style.display = "";
      box.classList.toggle("wide", c === "cam_high");
    } else {
      box.style.display = (c === v) ? "" : "none";
      box.classList.toggle("wide", c === v);
    }
  });
});
$("toggleOrder").addEventListener("click", () => {
  newestFirst = !newestFirst;
  $("toggleOrder").textContent = newestFirst ? "最新在前" : "时间正序";
  pollState();
});
document.querySelectorAll("#camsGrid .cam-box").forEach(box => {
  box.addEventListener("click", () => {
    const img = box.querySelector("img");
    if (img && img.src) { $("zoomImg").src = img.src; $("zoomModal").classList.add("open"); }
  });
});
$("zoomModal").addEventListener("click", () => $("zoomModal").classList.remove("open"));

function refreshFrames() {
  if (!camPlaying) return;
  const ts = Date.now();
  const layout = $("camLayout").value;
  ["cam_high", "cam_left_wrist", "cam_right_wrist"].forEach(c => {
    if (layout !== "all" && layout !== c) return;
    $("img_" + c).src = `/api/frame/${c}?t=${ts}`;
  });
}

function esc(s) {
  return String(s ?? "").replace(/[&<>"]/g, ch => ({ "&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;" }[ch]));
}

async function pollState() {
  try {
    const resp = await fetch(`/api/state?run=${encodeURIComponent(selectedRun)}`, { cache: "no-store" });
    const d = await resp.json();
    render(d);
  } catch (e) {
    $("runPill").className = "pill pill-err";
    $("runPill").innerHTML = `<span class="dot"></span>监控连接断开`;
  }
}

function render(d) {
  const run = d.run || {};
  const tel = d.telemetry || {};
  const hw = tel.hw || {};
  const st = run.stats || {};
  const meta = run.meta || {};

  // Header run status pill
  if (run.is_active_run) {
    $("runPill").className = "pill pill-run";
    $("runPill").innerHTML = `<span class="dot pulse"></span>实验运行中 · Turn ${st.turns ?? 0} · ${st.elapsed_s ?? 0}s`;
    $("kpiRunning").innerHTML = `<span style="color:var(--ok);">● 正在继续 (PID ${run.proc.pid})</span>`;
  } else if (run.phase === "FINISHED") {
    $("runPill").className = "pill pill-idle";
    $("runPill").innerHTML = `<span class="dot"></span>已结束 (FINISHED)`;
    $("kpiRunning").innerHTML = `<span style="color:var(--muted);">已结束 (${st.turns ?? 0} 轮)</span>`;
  } else if (run.phase === "ERROR" || run.phase === "STOPPED") {
    $("runPill").className = "pill pill-err";
    $("runPill").innerHTML = `<span class="dot"></span>已停止 (${run.phase})`;
    $("kpiRunning").innerHTML = `<span style="color:var(--err);">已停止 (${run.phase})</span>`;
  } else {
    $("runPill").className = "pill pill-idle";
    $("runPill").innerHTML = `<span class="dot"></span>待命 · 无运行中实验`;
    $("kpiRunning").textContent = "待命";
  }

  // Hardware pills
  $("hwPill").className = hw.online ? "pill pill-ok" : "pill pill-err";
  $("hwPill").textContent = hw.online ? `双臂在线 · 5556(${tel.port_5556_conns})` : "硬件节点离线/异常";
  const maxT = Math.max(hw.left_temp_c || 0, hw.right_temp_c || 0);
  $("tempPill").className = maxT >= 60 ? "pill pill-err" : (maxT >= 52 ? "pill pill-warn" : "pill pill-ok");
  $("tempPill").textContent = `温度 L ${hw.left_temp_c ?? "--"}°C / R ${hw.right_temp_c ?? "--"}°C`;
  $("ratePill").className = (hw.actions_hz || 0) > 0.5 ? "pill pill-run" : "pill pill-idle";
  $("ratePill").textContent = `obs ${hw.obs_hz ?? "--"}Hz / act ${hw.actions_hz ?? "--"}Hz`;

  // Run dropdown
  const sel = $("runSelect");
  const wantOpts = [{ id: "latest", label: "自动追踪最新 Run" }].concat(
    (run.runs || []).map(r => ({ id: r.id, label: r.id + (r.has_result ? "" : " (进行中/未收尾)") }))
  );
  if (sel.options.length !== wantOpts.length || (wantOpts[1] && sel.options[1]?.value !== wantOpts[1].id)) {
    const cur = selectedRun;
    sel.innerHTML = wantOpts.map(o => `<option value="${esc(o.id)}">${esc(o.label)}</option>`).join("");
    sel.value = cur;
  }

  // Top summary card
  $("stackMeta").textContent = `${meta.model || "-"} · ${meta.effort || "-"} · SAM3`;
  $("phaseBadge").textContent = run.phase_label || "-";
  $("phaseBadge").className = "tag " + (run.is_active_run ? "tag-ok" : (run.phase === "ERROR" ? "tag-err" : ""));
  $("taskText").textContent = meta.task || "-";
  $("kpiMode").textContent = `${meta.mode || "-"} / ${meta.guard || "-"}`;
  $("kpiTurns").textContent = `${st.turns ?? 0} 轮 / ${st.cells ?? 0} cells`;
  $("kpiElapsed").textContent = `${st.elapsed_s ?? 0} s`;
  $("kpiVlm").textContent = `${st.avg_ttft_s ?? "--"}s / ${st.cache_hit_pct ?? "--"}%`;
  const tc = st.trial_counts;
  $("kpiGate").textContent = tc ? `${tc.ticks} ticks / 拒 ${tc.refused}` : "--";
  $("runIdFoot").textContent = run.selected_run || "-";

  // Arms telemetry
  $("homeBadge").textContent = `HOME 偏差 ${tel.home_err_deg ?? "--"}°`;
  $("homeBadge").className = "tag " + ((tel.home_err_deg ?? 0) <= 5 ? "tag-ok" : "tag-warn");
  for (const [side, pre] of [["left", "l"], ["right", "r"]]) {
    const a = (tel.arms || {})[side];
    if (!a) { $(pre + "Info").textContent = "无观测"; continue; }
    $(pre + "Temp").textContent = `${a.temp_c ?? "--"}°C · ${a.curr_a ?? "--"}A`;
    $(pre + "Info").innerHTML =
      `TCP(mm): ${a.tcp_sim_mm.join(" / ")}<br>` +
      `夹爪: ${a.grip_pct}% (raw ${a.grip_raw})<br>` +
      `J1-6: ${a.joints_raw_deg.join(", ")}`;
  }
  const warnBox = $("hwWarn");
  if (!run.is_active_run && (tel.home_err_deg || 0) > 10) {
    warnBox.style.display = "inline-block";
    warnBox.textContent = `提示：当前不在 HOME（偏差 ${tel.home_err_deg}°），若实验已结束建议回零释放 J2 负载（bash robodojo/zs/ik_real.sh home）`;
  } else if (tel.fault) {
    warnBox.style.display = "inline-block";
    warnBox.className = "tag tag-err";
    warnBox.textContent = `硬件告警：${tel.fault}`;
  } else {
    warnBox.style.display = "none";
  }

  // Active / Latest Cell
  const ac = run.active_cell;
  const lc = run.latest_cell;
  if (ac) {
    $("cellBadge").className = "tag tag-ok";
    $("cellBadge").textContent = `⚡ 正在执行 Cell #${ac.cell_id} (${ac.running_s}s)`;
    $("cellCode").textContent = ac.code || "(无代码)";
    $("cellOut").style.display = "none";
  } else if (lc) {
    $("cellBadge").className = "tag " + (lc.error ? "tag-err" : "tag-ok");
    $("cellBadge").textContent = `最近完成 Cell #${lc.cell_id} · ${lc.elapsed_s}s · steps=${lc.steps_used}`;
    $("cellCode").textContent = lc.code || "";
    const outBox = $("cellOut");
    outBox.style.display = "block";
    if (lc.error) {
      outBox.className = "out err";
      outBox.textContent = lc.error;
    } else {
      outBox.className = "out";
      outBox.textContent = lc.stdout || "(无 stdout 输出)";
    }
  } else {
    $("cellBadge").className = "tag";
    $("cellBadge").textContent = "等待首个 Cell";
    $("cellCode").textContent = "等待 VLM 生成首段 Python 代码…";
    $("cellOut").style.display = "none";
  }

  // Timeline
  const evs = (run.timeline || []).slice();
  if (newestFirst) evs.reverse();
  $("evCount").textContent = `${evs.length} 条`;
  const evEl = $("events");
  const openKeys = new Set(Array.from(evEl.querySelectorAll(".entry.open")).map(n => n.dataset.k));
  evEl.innerHTML = evs.map((e, i) => {
    const k = `${e.ts}_${e.tag}_${i}`;
    const cls = `entry lv-${esc(e.level || "info")}${openKeys.has(k) ? " open" : ""}`;
    return `<div class="${cls}" data-k="${esc(k)}" onclick="this.classList.toggle('open')">
      <div class="e-top"><span class="e-time">${esc(e.time)}</span><span class="e-tag">${esc(e.tag)}</span></div>
      <div class="e-text">${esc(e.text)}</div>
      ${e.detail ? `<div class="e-detail"><pre class="out">${esc(e.detail)}</pre></div>` : ""}
    </div>`;
  }).join("");

  // Videos (show when run has finished & mp4s exist)
  const vids = run.videos || [];
  if (vids.length && !run.is_active_run && run.selected_run) {
    $("videoCard").style.display = "";
    const vkey = run.selected_run + ":" + vids.map(v => v.name).join(",");
    if (vkey !== currentVideoKey) {
      currentVideoKey = vkey;
      $("videoBtns").innerHTML = vids.map((v, idx) =>
        `<button class="btn ${idx===0?'btn-teal':''}" onclick="playVid('${esc(run.selected_run)}','${esc(v.name)}',this)">${esc(v.name)} (${v.size_mb}MB)</button>`
      ).join("");
      $("videoPlayer").src = `/api/video/${encodeURIComponent(run.selected_run)}/${encodeURIComponent(vids[0].name)}`;
    }
  } else {
    $("videoCard").style.display = "none";
  }
}

function playVid(runId, name, btn) {
  document.querySelectorAll("#videoBtns .btn").forEach(b => b.className = "btn");
  btn.className = "btn btn-teal";
  const vp = $("videoPlayer");
  vp.src = `/api/video/${encodeURIComponent(runId)}/${encodeURIComponent(name)}`;
  vp.play().catch(() => {});
}

pollState();
refreshFrames();
setInterval(pollState, 1000);
setInterval(refreshFrames, 450);
</script>
</body>
</html>
"""


def make_handler(state: MonitorState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_bytes(self, body: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _serve_video(self, run_id: str, name: str) -> None:
            if "/" in run_id or ".." in run_id or "/" in name or ".." in name:
                self.send_error(HTTPStatus.BAD_REQUEST)
                return
            vp = (RUNS_DIR / run_id / "videos" / name).resolve()
            if not vp.is_file() or RUNS_DIR.resolve() not in vp.parents:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            size = vp.stat().st_size
            ctype = mimetypes.guess_type(str(vp))[0] or "video/mp4"
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                spec = rng.split("=", 1)[1].split(",")[0].strip()
                s_str, e_str = spec.split("-", 1)
                start = int(s_str) if s_str else 0
                end = int(e_str) if e_str else size - 1
                end = min(end, size - 1)
                if start > end or start >= size:
                    self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    return
                length = end - start + 1
                self.send_response(HTTPStatus.PARTIAL_CONTENT)
                self.send_header("Content-Type", ctype)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.send_header("Content-Length", str(length))
                self.end_headers()
                with vp.open("rb") as fh:
                    fh.seek(start)
                    rem = length
                    while rem > 0:
                        chunk = fh.read(min(262144, rem))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        rem -= len(chunk)
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(size))
            self.end_headers()
            with vp.open("rb") as fh:
                while True:
                    chunk = fh.read(262144)
                    if not chunk:
                        break
                    self.wfile.write(chunk)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            if path in ("/", "/index.html"):
                self._send_bytes(HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
                return
            if path == "/api/state":
                qs = parse_qs(parsed.query)
                run_id = (qs.get("run") or ["latest"])[0]
                payload = {
                    "now_bj": _fmt_bj(time.time()),
                    "telemetry": state.telemetry(),
                    "run": state.inspect_run(run_id),
                }
                self._send_bytes(
                    json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                    "application/json; charset=utf-8",
                )
                return
            if path.startswith("/api/frame/"):
                cam = unquote(path[len("/api/frame/"):])
                jpg = state.get_jpeg(cam)
                if jpg is None:
                    self.send_error(HTTPStatus.SERVICE_UNAVAILABLE, "camera frame unavailable")
                    return
                self._send_bytes(jpg, "image/jpeg")
                return
            if path.startswith("/api/video/"):
                rest = path[len("/api/video/"):].split("/", 1)
                if len(rest) == 2:
                    self._serve_video(unquote(rest[0]), unquote(rest[1]))
                    return
            self.send_error(HTTPStatus.NOT_FOUND)

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description="ARX-X5 Galbot-RUA Read-Only Live Monitor")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=18788)
    args = ap.parse_args()
    state = MonitorState()
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"ARX-X5 Live Monitor listening on http://{args.host}:{args.port} (read-only OBS :5555)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        state.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
