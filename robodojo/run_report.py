"""T029（2026-11-13，win/claude/3a270389）：真机测试日志。每局结束后在记录目录写一份 REPORT.md，人和 agent 都读它来分析。

内容：
  1. 结论：结果、判分、停在哪个阶段、原因、用时；
  2. 怎么跑的：命令行、布局 / 摆放、组件、Astra 裁判设置；
  3. 用到的脚本和配置：每个文件的 md5、修改时间；和上一局比改过的文件单独标出（logs/<框架>_scripts_last.json）；
  4. 时间线：阶段开始 / 结束、工具结果、恢复动作、Astra 裁判的每次决定（谁答的、理由、用时），子记录（学生、kp_insert）里的关键事件；
  5. 问题：失败 / 故障 / 中止的事件、报错堆栈、硬件节点日志里这局时间段内的 WARNING / ERROR；
  6. 文件：记录目录里的东西（事件、图、录像、裁判的问题和图）；
  7. 检查命令：之后排查用的命令。
另外每局一行追加到 robodojo/logs/real_test_reports.md（索引）。

重新生成 / 看旧的记录（只读，不动臂）：
    python3 robodojo/run_report.py <记录目录>          # 重写这一局的 REPORT.md 并打印
    python3 robodojo/run_report.py --last [pipeline|insertkey]   # 最近一局
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent              # robodojo/
REPO = HERE.parent
INDEX = HERE / "logs" / "real_test_reports.md"
HW_LOG = HERE / "logs" / "hardware.log"

SCRIPTS = {
    "pipeline": ["pipeline/*.py", "pipeline/prompts/*.txt", "pipeline_run.py", "pipeline_run.sh", "plug_run.sh", "kp_insert.py",
                 "kp_insert_arm.py", "astra_run.py", "student_rollout.py", "real_run.py", "auto_run.py", "s1_midline.py",
                 "handover_guard.py", "mirror_run.py", "mirror_exec.py", "mirror_shim.py", "mirror_geom.py", "sameside_run.py",
                 "relocate.py", "astra_judge.py", "run_report.py", "configs/pipeline.yaml", "configs/real_run.yaml",
                 "configs/mirror_run.yaml", "configs/sameside_run.yaml", "configs/astra_judge.yaml", "calib/*.json"],
    "insertkey": ["insertkey/*.py", "insertkey_run.py", "insertkey_run.sh", "insertkey_real.sh", "insertkey_prep.sh", "ik_kp.sh",
                  "ik_student.sh", "student_rollout.py", "handover_guard.py", "astra_judge.py", "run_report.py",
                  "configs/insertkey.yaml", "configs/insertkey_reach.yaml", "configs/insertkey_placements.yaml",
                  "configs/astra_judge.yaml", "calib/*.json", "run/insertkey_*.args"],
}
BAD = ("failed", "fault", "aborted", "budget", "error", "refused", "operator_stop", "hardware_fault", "estop", "jammed",
       "stalled", "not_inserted", "stopped")
SUB_KINDS = ("result", "verdict", "seated", "jam", "stall", "touch", "released", "home_requested", "end_question", "end",
             "human", "phase_done", "error", "fault", "safety")


def _md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def manifest(framework: str) -> dict:
    out = {}
    for pat in SCRIPTS.get(framework, []):
        for f in sorted(glob.glob(str(HERE / pat))):
            p = Path(f)
            if p.is_file():
                out[str(p.relative_to(HERE))] = dict(md5=_md5(p), mtime=time.strftime("%m-%d %H:%M", time.localtime(p.stat().st_mtime)))
    return out


def _events(p: Path) -> list[dict]:
    out = []
    if not p.is_file():
        return out
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def _short(v, n=160) -> str:
    s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, default=str)
    s = s.replace("\n", " ")
    return s if len(s) <= n else s[: n - 3] + "..."


def _is_bad(e: dict) -> bool:
    txt = " ".join(str(e.get(k, "")) for k in ("status", "result", "outcome", "kind"))
    if e.get("success") is False:                       # a refused / failed tool call (e.g. robodojo_act rejected)
        return True
    rep = e.get("reply")
    if isinstance(rep, dict) and rep.get("status") not in (None, "ok"):
        return True
    return any(b in txt for b in BAD) or bool(e.get("traceback") or (e.get("info") or {}).get("traceback"))


def _timing(evs: list[dict], result: dict) -> list[str]:
    """Where the time went: per stage, and inside an Astra S4-S6 turn model time vs. tool (arm / measurement) time."""
    out = []
    for e in evs:
        if e.get("kind") == "stage_end" and e.get("seconds") is not None:
            out.append(f"- {e.get('stage')}：{e['seconds']} s（{e.get('status')}）")
    tool_s = sum(float(e.get("seconds") or 0) for e in evs if e.get("kind") == "tool_done")
    calls = [e for e in evs if e.get("kind") in ("tool_call", "tool_done")]
    if calls:
        t_first = calls[0]["t"]
        t_last = calls[-1]["t"]
        acts = sum(1 for e in evs if e.get("kind") == "tool_done" and e.get("tool") == "robodojo_act")
        meas = sum(1 for e in evs if e.get("kind") == "tool_done" and e.get("tool") == "measure_plug_offset")
        span = t_last - t_first
        out.append(f"- Astra 执行回合：第一次到最后一次工具调用 {span:.0f} s，其中工具（动臂 {acts} 次、测量 {meas} 次）"
                   f"{tool_s:.0f} s，模型思考约 {span - tool_s:.0f} s（{(span - tool_s) / span * 100 if span else 0:.0f}%）")
    tools = [e for e in evs if e.get("kind") == "tool" and e.get("steps") is not None]
    if tools and not out:
        st: dict = {}
        for e in tools:
            st.setdefault(e.get("stage"), [0, 0])
            st[e.get("stage")][0] += int(e.get("steps") or 0)
            st[e.get("stage")][1] += 1
        out.append("- 各阶段仿真步：" + "，".join(f"{k} {v[0]} 步 / {v[1]} 次工具" for k, v in st.items()))
    return out


def _blocks(d: Path, t0: float, n: int = 6) -> list[str]:
    """The last student blocks of a record (gripper reading, holding, lift, scaling) — what A2 / S1 actually did."""
    bl = [e for e in _events(d / "events.jsonl") if e.get("kind") in ("student_block", "block")]
    if not bl:
        return []
    keys = ("step", "stage", "grip_raw", "gm", "holding", "giver_lift_mm", "frac", "fracs", "track_err_deg", "infer_s",
            "latency_s", "scaled")
    out = [f"学生推理段 {len(bl)} 段，最后 {min(n, len(bl))} 段："]
    for e in bl[-n:]:
        parts = [f"{k}={_short(e[k], 40)}" for k in keys if k in e]
        t = e.get("t")
        out.append(f"   {(t - t0) if isinstance(t, (int, float)) and t0 else 0:7.1f}s  " + (" ".join(parts) or _short(e, 180)))
    return out


def _line(e: dict, t0: float) -> str:
    t = e.get("t")
    dt = f"{t - t0:7.1f}s" if isinstance(t, (int, float)) and t0 else "      ?"
    kind = e.get("kind", "?")
    skip = {"t", "kind", "info", "traceback", "frames", "uv", "vis", "args", "argv", "q_pre_raw", "q", "cmd"}
    parts = [f"{k}={_short(v, 60)}" for k, v in e.items() if k not in skip and v not in (None, "", [], {})]
    return f"{dt}  {kind:<14} " + _short(" ".join(parts), 200)


def _hw_lines(t_start: float, t_end: float, n: int = 40) -> list[str]:
    """WARNING / ERROR lines of the hardware node log within the run (reads only the last 30 MB)."""
    if not HW_LOG.is_file() or not t_start:
        return []
    out = []
    a = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t_start - 5))
    b = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t_end + 5))
    try:
        with open(HW_LOG, "rb") as f:
            f.seek(max(0, os.path.getsize(HW_LOG) - 30 * (1 << 20)))
            for raw in f:
                s = raw.decode(errors="replace").rstrip()
                if len(s) < 19 or not (a <= s[:19] <= b):
                    continue
                if " WARNING " in s or " ERROR " in s or "fault" in s.lower() or "Traceback" in s:
                    out.append(_short(s, 220))
    except OSError:
        return []
    return out[-n:]


def _judge_rows(run_dir: Path) -> list[dict]:
    rows = []
    for a in sorted(glob.glob(str(run_dir / "judge" / "**" / "answer.json"), recursive=True)):
        d = Path(a).parent
        try:
            q = json.loads((d / "question.json").read_text(encoding="utf-8"))
            r = json.loads(Path(a).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        rows.append(dict(t=q.get("t"), kind=q.get("kind"), question=q.get("question"), choice=r.get("choice"), by=r.get("by"),
                         astra=r.get("astra_choice"), reason=r.get("astra_reason"), astra_s=r.get("astra_s"),
                         error=r.get("astra_error"), dir=str(d.relative_to(run_dir)), opts=dict(q.get("options") or [])))
    return rows


def _sub_dirs(evs: list[dict], result: dict) -> list[Path]:
    """Records of the stages' own scripts (student blocks, kp_insert) referenced from the events."""
    out = []
    for e in evs:
        info = e.get("info") or {}
        for v in (info.get("dir"), e.get("dir") if e.get("kind") != "start" else None):
            if isinstance(v, str) and Path(v).is_dir() and (Path(v) / "events.jsonl").is_file() and Path(v) not in out:
                out.append(Path(v))
    for t in result.get("trace") or []:
        v = (t.get("info") or {}).get("dir")
        if isinstance(v, str) and Path(v).is_dir() and (Path(v) / "events.jsonl").is_file() and Path(v) not in out:
            out.append(Path(v))
    return out


def write(run_dir, framework: str, result: dict, judge=None, argv=None, regen: bool = False) -> Path | None:
    """Write <run_dir>/REPORT.md (never raises: a report problem must not disturb the run). regen = rewrite an old
    record: keep its saved script manifest, do not touch the 'last run' file or the index."""
    try:
        return _write(Path(run_dir), framework, result or {}, judge, argv, regen)
    except Exception as e:  # noqa: BLE001
        print(f"(测试日志没写成: {type(e).__name__}: {e})", flush=True)
        return None


def _final_frames(run_dir: Path, judge) -> list[str]:
    """The three cameras at the end of the run (after homing), saved next to the report."""
    if judge is None or getattr(judge, "grab", None) is None:
        return []
    try:
        from PIL import Image
        imgs = judge.grab() or {}
    except Exception:  # noqa: BLE001
        return []
    out = []
    for c, rgb in imgs.items():
        try:
            Image.fromarray(rgb).save(run_dir / f"final_{c}.jpg", quality=85)
            out.append(f"final_{c}.jpg")
        except Exception:  # noqa: BLE001
            pass
    return out


def _write(run_dir: Path, framework: str, result: dict, judge, argv, regen: bool = False) -> Path:
    if not regen:
        _final_frames(run_dir, judge)
    evs = _events(run_dir / "events.jsonl")
    ts = [e["t"] for e in evs if isinstance(e.get("t"), (int, float))]
    t0, t1 = (min(ts), max(ts)) if ts else (0.0, 0.0)
    L: list[str] = []
    title = run_dir.name
    outcome = result.get("outcome")
    success = result.get("success", (result.get("finish") or {}).get("verdict"))
    where = result.get("stopped_at") or result.get("fail_stage")
    why = result.get("why")
    if not why and where:
        why = next((t.get("note") for t in reversed(result.get("trace") or []) if t.get("stage") == where), None)
    L.append(f"# 真机测试日志 {title}（{framework}）")
    L.append("")
    L.append(f"生成于 {time.strftime('%F %H:%M:%S')}，由 robodojo/run_report.py 写入。重新生成：`python3 robodojo/run_report.py {run_dir}`")
    L.append("")
    L.append("## 1. 结论")
    L.append(f"- 结果：**{outcome}**；判分：**{ {True: '成功', False: '失败', None: '没判'}.get(success, success) }**"
             + (f"；停在 **{where}**" if where else "") + (f"；原因：{why}" if why else ""))
    if t0:
        L.append(f"- 时间：{time.strftime('%F %H:%M:%S', time.localtime(t0))} – {time.strftime('%H:%M:%S', time.localtime(t1))}"
                 f"（{t1 - t0:.0f} s）")
    for t in result.get("stages") or result.get("trace") or []:
        if isinstance(t, dict) and t.get("stage"):
            L.append(f"  - {t['stage']}（第 {t.get('attempt', 1)} 次）：{t.get('status')}" + (f"，{t['note']}" if t.get("note") else ""))
    if result.get("steps") is not None:
        L.append(f"- 仿真步：{result.get('steps')}" + (f"；用时 {result.get('seconds')} s" if result.get("seconds") else ""))
    if result.get("recoveries"):
        L.append(f"- 恢复动作：{_short(result['recoveries'], 400)}")
    if result.get("video"):
        L.append(f"- 录像：{_short(result['video'], 300)}")

    L.append("")
    L.append("## 2. 怎么跑的")
    start = next((e for e in evs if e.get("kind") == "start"), {})
    cl = argv or start.get("argv") or (None if regen else sys.argv)
    L.append(f"- 命令行：`{' '.join(map(str, cl))}`" if cl else "- 命令行：（记录里没有保存）")
    stu = next((e for e in evs if e.get("kind") == "student" and e.get("cli")), None)
    if stu:
        L.append(f"- 学生参数：`{' '.join(map(str, stu['cli']))}`")
    for k in ("layout", "placement", "impl", "components"):
        v = result.get(k) if result.get(k) is not None else start.get(k)
        if v is not None:
            L.append(f"- {k}：{_short(v, 300)}")
    kp = start.get("kpnet")
    if kp:
        L.append(f"- KPNet：{_short(kp, 300)}")
    if judge is not None:
        L.append(f"- Astra 裁判：mode {judge.cfg.get('mode')}，effort {judge.cfg.get('effort')}，veto {judge.cfg.get('veto_s')} s，"
                 f"timeout {judge.cfg.get('timeout_s')} s；{judge.summary()}")

    L.append("")
    L.append("## 3. 用到的脚本和配置（md5 / 修改时间）")
    saved = run_dir / "scripts_manifest.json"
    if regen and saved.is_file():
        man = json.loads(saved.read_text())
        L.append("- （重新生成：脚本清单是这局当时保存的）")
    else:
        man = manifest(framework)
        if regen:
            L.append("- （重新生成：这局当时没有保存脚本清单，下面是现在的文件，可能和当时不同）")
    last_f = HERE / "logs" / f"{framework}_scripts_last.json"
    try:
        last = json.loads(last_f.read_text()) if last_f.is_file() and not regen else {}
    except (OSError, json.JSONDecodeError):
        last = {}
    prev = last.get("files", {})
    changed = [f for f, v in man.items() if f in prev and prev[f]["md5"] != v["md5"]]
    new = [f for f in man if prev and f not in prev]
    if prev:
        L.append(f"- 和上一局（{last.get('run')}）比：" + ("没有改动" if not (changed or new) else
                 f"改过 {len(changed)} 个：{', '.join(changed) or '-'}；新增 {len(new)} 个：{', '.join(new) or '-'}"))
    L.append("")
    L.append("| 文件 | md5 | 修改时间 |")
    L.append("|---|---|---|")
    for f, v in man.items():
        L.append(f"| {f}{' **（改过）**' if f in changed else ''} | `{v['md5']}` | {v['mtime']} |")
    if not regen:
        saved.write_text(json.dumps(man, indent=1, ensure_ascii=False))
        last_f.parent.mkdir(parents=True, exist_ok=True)
        last_f.write_text(json.dumps(dict(run=str(run_dir), files=man), ensure_ascii=False))

    tm = _timing(evs, result)
    if tm:
        L.append("")
        L.append("## 用时")
        L.extend(tm)

    L.append("")
    L.append("## 4. 时间线（相对开始的秒数；!! = 失败 / 被拒 / 故障）")
    L.append("```")
    keep = []
    counts: dict = {}
    for e in evs:
        k = e.get("kind", "?")
        if k in ("student_block", "block", "kpnet", "obs", "tick", "tool_call", "target_shift") and not _is_bad(e):
            counts[k] = counts.get(k, 0) + 1
            continue
        keep.append(e)
    for e in keep[:300]:
        L.append(("!! " if _is_bad(e) else "   ") + _line(e, t0))
    if len(keep) > 300:
        L.append(f"   ……另有 {len(keep) - 300} 条，见 events.jsonl")
    if counts:
        L.append("   （省略的常规事件：" + "，".join(f"{k} {n} 条" for k, n in counts.items()) + "）")
    L.append("```")
    bl = _blocks(run_dir, t0)
    if bl:
        L.append("```")
        L.extend(bl)
        L.append("```")
    subs = _sub_dirs(evs, result)
    for d in subs:
        sev = [e for e in _events(d / "events.jsonl") if e.get("kind") in SUB_KINDS or _is_bad(e)]
        bl = _blocks(d, t0, 4)
        if not sev and not bl:
            continue
        L.append(f"子记录 `{d}`：")
        L.append("```")
        for e in sev[-40:]:
            L.append(("!! " if _is_bad(e) else "   ") + _line(e, t0))
        L.extend(bl)
        L.append("```")

    rows = _judge_rows(run_dir)
    L.append("")
    L.append(f"## 5. Astra 裁判的决定（{len(rows)} 次）")
    if rows:
        L.append("| 时间 | 决定 | 最后选择 | 谁定的 | Astra 选 / 用时 | Astra 理由 | 目录 |")
        L.append("|---|---|---|---|---|---|---|")
        for r in rows:
            ch = f"{r['choice']} {r['opts'].get(r['choice'], '')}"
            a = f"{r['astra'] or '-'} / {r['astra_s'] if r['astra_s'] is not None else '-'} s" + (f"（{r['error']}）" if r["error"] else "")
            L.append(f"| {str(r['t'])[11:]} | {r['kind']} | {_short(ch, 40)} | {r['by']} | {_short(a, 60)} | "
                     f"{_short(r['reason'] or '', 120)} | {r['dir']} |")
        L.append("")
        L.append("谁定的：astra = 按 Astra 执行；operator_override / operator_takeover = 人抢答或在倒数里取消；"
                 "operator_fallback = Astra 没答上（超时 / 出错）；operator_rule = 规则要求人确认；operator = 这一项没交给 Astra。")
    else:
        L.append("（没有）")

    L.append("")
    L.append("## 6. 问题")
    bad = [e for e in evs if _is_bad(e)]
    tb = [(t.get("stage"), (t.get("info") or {}).get("traceback")) for t in result.get("trace") or [] if (t.get("info") or {}).get("traceback")]
    tb += [(e.get("stage"), (e.get("info") or {}).get("traceback") or e.get("traceback")) for e in evs
           if (e.get("info") or {}).get("traceback") or e.get("traceback")]
    if not bad and not tb and outcome in ("completed",) and success is not False:
        L.append("- 没有失败 / 故障事件。")
    for e in bad[:30]:
        L.append(f"- {_line(e, t0).strip()}")
    seen = set()
    for st, t in tb:
        if t and t not in seen:
            seen.add(t)
            L.append(f"- {st} 报错堆栈：")
            L.append("```")
            L.extend(t.rstrip().splitlines()[-25:])
            L.append("```")
    hw = _hw_lines(t0, t1)
    if hw:
        L.append(f"- 硬件节点日志（logs/hardware.log）这局时间段内的 WARNING / ERROR（最后 {len(hw)} 条）：")
        L.append("```")
        L.extend(hw)
        L.append("```")

    L.append("")
    L.append("## 7. 文件")
    for p in sorted(run_dir.iterdir()):
        if p.is_dir():
            n = sum(1 for _ in p.rglob("*") if _.is_file())
            L.append(f"- `{p.name}/`（{n} 个文件）")
        else:
            L.append(f"- `{p.name}`（{p.stat().st_size // 1024} KB）")
    for d in subs:
        L.append(f"- 子记录 `{d}`")

    L.append("")
    L.append("## 8. 检查命令（只读）")
    L.append(f"- 看这份日志：`less {run_dir}/REPORT.md`；所有事件：`less {run_dir}/events.jsonl`")
    L.append(f"- Astra 每次决定看到的图和答案：`ls {run_dir}/judge/*/`（question.json、answer.json、*.jpg）")
    L.append(f"- 这局时间段的硬件节点日志：`grep -n \"{time.strftime('%Y-%m-%d %H:%M', time.localtime(t0)) if t0 else ''}\" robodojo/logs/hardware.log | head`")
    if framework == "pipeline":
        L.append("- 各局汇总：`tail -5 robodojo/logs/pipeline_runs.jsonl`；对话记录：`ls -t robodojo/logs/pipeline_*.txt | head -1`")
    else:
        L.append("- 各局汇总：`tail -5 robodojo/logs/insertkey_runs.jsonl`；结果：`cat " + str(run_dir) + "/RESULT.json`")
    L.append("- Astra 裁判全部决定：`tail -20 robodojo/logs/astra_judge.jsonl`")

    out = run_dir / "REPORT.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    if regen:
        return out
    INDEX.parent.mkdir(parents=True, exist_ok=True)
    new_idx = not INDEX.is_file()
    with open(INDEX, "a", encoding="utf-8") as f:
        if new_idx:
            f.write("# 真机测试日志索引（每局一行；详情见各局 REPORT.md）\n\n")
        f.write(f"- {time.strftime('%F %H:%M', time.localtime(t0 or time.time()))} | {framework} | "
                f"{result.get('layout') or result.get('placement') or start.get('placement') or '-'} | {outcome} | "
                f"判分 { {True: '成功', False: '失败', None: '没判'}.get(success, success) }"
                + (f" | 停在 {where}" if where else "") + f" | {out}\n")
    print(f"\033[1;36m测试日志：{out}\033[0m", flush=True)
    return out


def _main(argv) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    if argv[0] == "--last":
        fw = argv[1] if len(argv) > 1 else None
        dirs = []
        if fw in (None, "pipeline"):
            dirs += [Path(p) for p in glob.glob(str(HERE / "data" / "pipeline" / "2*_run*"))]
        if fw in (None, "insertkey"):
            dirs += [Path(p) for p in glob.glob(str(HERE / "data" / "insertkey" / "2*")) if "_dry_" not in p]
        if not dirs:
            print("没有记录")
            return 1
        run_dir = max(dirs, key=lambda p: p.stat().st_mtime)
    else:
        run_dir = Path(argv[0]).resolve()
    fw = "pipeline" if "pipeline" in str(run_dir) else "insertkey"
    res = {}
    for name in ("summary.json", "RESULT.json"):
        if (run_dir / name).is_file():
            res = json.loads((run_dir / name).read_text(encoding="utf-8"))
    out = write(run_dir, fw, res, regen=True)
    if out:
        print(out.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
