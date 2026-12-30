"""T2 training round (T039): kind t2_explore. go.py (A line) dispatches: run_t2_explore(link, gate, trial, card, keys).

One card = one round. The human has already seen the card and pressed y (go.py). Then:
  1. checks: round number valid (1..rounds, not done before unless params.redo), skill pack not frozen;
  2. World (zs/world.py) on the motion link -> every motion tool goes keys -> gate -> record;
  3. tool service on 127.0.0.1 + endpoint file; Opus 5.5 started (claude / external / scripted);
  4. main loop: execute queued tool calls; between calls watch the operator keys (space = pause, q = end round) and the
     deadline; at the deadline the arms hold and every motion tool is refused, Opus gets a short grace to end_round;
  5. record: t2/ workspace (images, calls.jsonl, notes.md, drafts), round_summary.md, a copy of the skill pack after the
     round, Opus transcript, budget (robot seconds, tool calls, VLM turns / cost) -> zs/t2/run/rounds.json.

Card params: round (int, required), minutes (default t2.yaml), agent (claude | external), focus (text for Opus),
redo (bool), grace_s (after the deadline, default 90).
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import yaml

from .. import common as C
from ..world import World, ZsStop
from . import agent as A
from . import skillpack as SP
from .service import ToolService
from .toolbox import Toolbox

T2_DIR = Path(__file__).resolve().parent
CALIB = C.ROBODOJO / "calib" / "calibration_v3.1.json"


def load_cfg(path: Path | None = None) -> dict:
    return yaml.safe_load(Path(path or T2_DIR / "t2.yaml").read_text(encoding="utf-8"))


def rounds_state(t2_dir: Path = T2_DIR) -> list:
    p = t2_dir / "run" / "rounds.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else []


def _save_rounds(st: list, t2_dir: Path):
    p = t2_dir / "run" / "rounds.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(p)


def precheck(card: dict, cfg: dict, t2_dir: Path = T2_DIR) -> list[str]:
    errs = []
    p = card.get("params", {})
    try:
        r = int(p.get("round"))
    except (TypeError, ValueError):
        return ["t2_explore 卡要写 params.round（1..rounds）"]
    if not 1 <= r <= int(cfg["rounds"]):
        errs.append(f"round {r} 不在 1..{cfg['rounds']}（训练期总轮数由 t2.yaml rounds 定）")
    done = [x for x in rounds_state(t2_dir) if x.get("round") == r and x.get("outcome") not in ("not_started",)]
    if done and not p.get("redo"):
        errs.append(f"第 {r} 轮已经跑过（{done[-1].get('trial')}）；确实要重跑请在卡上写 params.redo: true（计入预算）")
    if (t2_dir / "run" / "frozen.json").is_file() or (t2_dir / cfg["pack_dir"] / "MANIFEST.json").is_file():
        errs.append("训练期 skill 包已经冻结（run/frozen.json 存在），训练期已结束")
    mode = p.get("agent", cfg["agent"]["mode"])
    if mode not in ("claude", "external", "scripted"):
        errs.append(f"agent 只能是 claude / external：{mode}")
    return errs


def run_t2_explore(link, gate, trial, card, keys, cfg: dict | None = None, components: dict | None = None,
                   scripted_agent=None, t2_dir: Path = T2_DIR, calib_path=None) -> tuple[str, dict]:
    cfg = dict(cfg or load_cfg(t2_dir / "t2.yaml"))
    p = card.get("params", {})
    errs = precheck(card, cfg, t2_dir)
    if errs:
        trial.event("t2_precheck_failed", errors=errs)
        print("✗ T2 预检不通过：" + "；".join(errs))
        return "refused_precheck", {"errors": errs}
    round_no = int(p["round"])
    minutes = float(p.get("minutes", cfg["minutes"]))
    cfg["minutes"] = minutes
    mode = "scripted" if scripted_agent is not None else p.get("agent", cfg["agent"]["mode"])
    grace_s = float(p.get("grace_s", 90))
    ws = Path(trial.dir) / "t2"
    ws.mkdir(parents=True, exist_ok=True)
    zs_dir = t2_dir.parent

    world = World(link, gate, trial, keys)
    t0 = time.monotonic()
    deadline = t0 + minutes * 60
    tb = Toolbox(world, gate, trial, keys, cfg, t2_dir, ws, deadline,
                 calib_path=calib_path or (CALIB if CALIB.is_file() else None), components=components)
    svc = ToolService(int(cfg.get("port", 0)), info_fn=lambda: {"round": round_no, "time_left_s": round(tb.time_left(), 1)})
    svc.write_endpoint(t2_dir / "run" / "current.json", round=round_no, ws=str(ws), trial=str(trial.dir))

    prev = [x.get("summary", "") for x in sorted(rounds_state(t2_dir), key=lambda x: x.get("round", 0))
            if x.get("round", 0) < round_no and x.get("summary")]
    pack = SP.load(tb.pack_dir, frozen=False, max_bytes=10 ** 9)
    sys_txt, user_txt = A.build_prompts(cfg, round_no, ws, zs_dir / "t2" / "tool.py", zs_dir / "trials", prev,
                                        pack.names(), str(p.get("focus", "")), gate.cfg)
    (ws / "PROMPT_system.md").write_text(sys_txt, encoding="utf-8")
    (ws / "PROMPT_user.md").write_text(user_txt, encoding="utf-8")
    shutil.copytree(tb.pack_dir, ws / "pack_before", dirs_exist_ok=True)

    st = rounds_state(t2_dir)
    rec = {"round": round_no, "trial": str(trial.dir), "started": time.strftime("%Y-%m-%d %H:%M:%S"), "minutes": minutes,
           "agent": mode, "outcome": "running"}
    st.append(rec)
    _save_rounds(st, t2_dir)
    trial.event("t2_round_start", round=round_no, minutes=minutes, agent=mode, url=svc.url, pack=pack.names(), pack_md5=pack.md5)
    print(f"\nT2 第 {round_no}/{cfg['rounds']} 轮开始：{minutes:.0f} 分钟，agent = {mode}。空格 = 暂停，q = 结束本轮（两臂保持），急停随时可用。")

    if mode == "claude":
        proc = A.ClaudeProc(cfg, sys_txt, user_txt, ws, zs_dir, trial.dir, svc.endpoint(), round_no)
    elif mode == "external":
        proc = A.ExternalProc(ws, zs_dir, sys_txt, user_txt)
    else:
        proc = A.ScriptedProc(scripted_agent, svc.endpoint(), ws)

    outcome, why = "ok", ""
    last_print = 0.0
    after_deadline = None
    try:
        while True:
            job = svc.next_job(0.1)
            if job is not None:
                job.result = tb.call(job.cmd, job.args)
                job.done.set()
            now = time.monotonic()
            if keys is not None and keys.quit.is_set():
                keys.quit.clear()
                world.hold()
                trial.event("operator", key="q")
                tb._stop("操作员按 q 结束本轮")   # noqa: SLF001
                outcome, why = "operator_end", "操作员按 q"
                break
            if keys is not None and keys.pause.is_set():
                world.hold()
                trial.event("operator", key="space")
                k = keys.ask("T2 已暂停（两臂保持，Opus 的工具调用会排队等待）：c 继续 / q 结束本轮", "cq")
                keys.pause.clear()
                trial.event("operator", key=k)
                if k == "q":
                    tb._stop("操作员暂停后结束本轮")   # noqa: SLF001
                    outcome, why = "operator_end", "操作员暂停后结束"
                    break
            if tb.ended:
                outcome, why = "ok", "Opus 调用了 end_round"
                break
            if not proc.alive() and job is None and svc.jobs.empty():
                outcome, why = ("ok" if tb.ended else "agent_exited"), "agent 进程结束"
                break
            if now >= deadline:
                if after_deadline is None:
                    after_deadline = now
                    world.hold()
                    trial.event("t2_deadline")
                    print(f"\n■ 第 {round_no} 轮时间到：两臂保持，动臂工具全部拒绝；给 Opus {grace_s:.0f} s 写总结。")
                if now - after_deadline > grace_s:
                    outcome, why = "timeout", "到点后宽限期用完"
                    break
            if now - last_print > 60:
                last_print = now
                print(f"  [T2 第 {round_no} 轮] 剩 {max(0, deadline - now) / 60:4.1f} 分钟 | 工具调用 {sum(tb.n_calls.values())} | "
                      f"机械臂 {tb.robot_s:.0f} s{' | 已停止动臂：' + tb.stopped if tb.stopped else ''}", flush=True)
    except ZsStop as e:
        outcome, why = "stopped", f"{type(e).__name__}: {e}"
    finally:
        world.hold()
        if tb.ended or outcome != "ok":
            time.sleep(0.5)
        svc.close()
        try:
            if proc.alive():
                time.sleep(min(10.0, grace_s) if tb.ended else 0)
            proc.stop()
        except Exception as e:  # noqa: BLE001
            trial.event("t2_agent_stop_error", error=repr(e))
        (t2_dir / "run" / "current.json").unlink(missing_ok=True)

    agent_res = proc.result()
    if agent_res.get("login_problem"):
        print("✗ franka 上的 claude CLI 没有登录：人在 franka 终端运行 ~/.local/bin/claude，输入 /login 登录后重跑本轮"
              "（或把卡的 params.agent 改成 external）。")
    summary = tb.summary_text.strip()
    if not summary:
        summary = "（Opus 没有写本轮总结，以下是自动整理的笔记）\n" + "\n".join(f"- {n}" for n in tb.notes)
    (ws / "round_summary.md").write_text(summary, encoding="utf-8")
    shutil.copytree(tb.pack_dir, ws / "pack_after", dirs_exist_ok=True)
    pack_after = SP.load(tb.pack_dir, frozen=False, max_bytes=10 ** 9)
    det = {"round": round_no, "why": why, "minutes_used": round((time.monotonic() - t0) / 60, 2), "robot_s": round(tb.robot_s, 1),
           "tool_calls": tb.n_calls, "stopped": tb.stopped, "skills_after": pack_after.names(), "pack_md5_after": pack_after.md5,
           "agent": {k: v for k, v in agent_res.items() if k != "final_text"},
           "budget": {"robot_minutes": round(tb.robot_s / 60, 2), "vlm_calls": agent_res.get("num_turns")}}
    trial.save_json("t2_round.json", dict(det, summary=summary))
    rec.update(outcome=outcome, ended=time.strftime("%Y-%m-%d %H:%M:%S"), summary=summary, robot_s=det["robot_s"],
               tool_calls=sum(tb.n_calls.values()), skills_after=det["skills_after"], pack_md5_after=pack_after.md5)
    st = rounds_state(t2_dir)
    for i, x in enumerate(st):
        if x.get("trial") == rec["trial"]:
            st[i] = rec
    _save_rounds(st, t2_dir)
    trial.event("t2_round_end", outcome=outcome, why=why, robot_s=det["robot_s"])
    print(f"\nT2 第 {round_no} 轮结束：{outcome}（{why}）；机械臂 {det['robot_s']:.0f} s，skill：{', '.join(det['skills_after']) or '无'}")
    return outcome, det
