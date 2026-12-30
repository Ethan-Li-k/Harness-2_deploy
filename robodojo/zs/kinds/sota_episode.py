"""T044: one real-robot episode of a RoboDojo SOTA policy (zero-shot; the only adaptation is the table height, made on
the policy server). go.sh card kind sota_episode.

Card fields:
  params.method   prsi_key | go3_plug | pyrua_egg  (zs/configs/sota.yaml)
  layout          the official layout the scene was set up after (s<seed>_L<n>; information for the record and the
                  policy's additional_info.layout, the policy does not get coordinates)
  params.judge    astra (default) | human
  params.record   set by go.py's r / y choice (three-camera mp4)
  params.set      {dotted.key: value} on top of sota.yaml (e.g. client.slow: 4)
Flow: arms at HOME (auto-home <= 20 deg) -> websocket to the policy server (franka tunnel -> lzk5090) -> the method's
own evaluation loop drives zs.sota.taskenv.RealTaskEnv (every 30 Hz command through the zs gate) -> at the sim step
limit / when the policy holds still: Astra (or the operator) decides go on / end -> the scene is judged as the policy
left it (Astra, three cameras; RoboDojo success criterion of the task) -> open the grippers, lift, both arms HOME.
"""
from __future__ import annotations

import sys
import time
import traceback
import uuid
from pathlib import Path

import numpy as np

from zs.kinds.insertkey_stages import record_wanted, start_recording, stop_recording

MOVES_ARM = True
DESCRIPTION = "RoboDojo 仿真榜 SOTA 方法零样本上真机（只改桌面 −10 mm）：PhysicalRSI 钥匙 / GO-3 插头 / PyRUA-Lean 蛋"
RECORD_CHOICE = True
AUTO_HOME_MAX_DEG = 20.0


def load_config(zs_dir: Path, card: dict) -> dict:
    import yaml
    cfg = yaml.safe_load((Path(zs_dir) / "configs" / "sota.yaml").read_text(encoding="utf-8"))
    for k, v in ((card.get("params") or {}).get("set") or {}).items():
        d = cfg
        ks = k.split(".")
        for kk in ks[:-1]:
            d = d[kk]
        if ks[-1] not in d:
            raise KeyError(f"params.set: 没有这个配置项 {k}")
        d[ks[-1]] = v
    return cfg


def _method(cfg, card):
    m = (card.get("params") or {}).get("method")
    if m not in cfg["methods"]:
        raise KeyError(f"params.method 必须是 {sorted(cfg['methods'])}")
    meth = cfg["methods"][m]
    return m, meth, cfg["tasks"][meth["task"]]


def layout_index(layout) -> int:
    try:
        return int(str(layout).split("_L")[-1])
    except (TypeError, ValueError):
        return 0


def consent_text(card) -> str:
    from zs import common as ZC
    try:
        cfg = load_config(ZC.ZS_DIR, card)
        m, meth, task = _method(cfg, card)
    except Exception as e:  # noqa: BLE001
        return f"（读取 sota.yaml 失败：{e}）"
    cl = cfg["client"]
    judge = (card.get("params") or {}).get("judge", cl.get("judge", "astra"))
    b = meth["board"]
    lines = ["", "══════════ 本局会做的全部事情（按一次 y = 同意以下全部）══════════",
             f"方法：{meth['name']}（{meth['team']}），RoboDojo 仿真榜 {meth['task']} 第 {b['rank']} 名，仿真成功率 {b['success_rate']}%。",
             f"零样本：策略服务（lzk5090 端口 {meth['port']}）原样运行，只把桌面高度从 0.765 改成 0.755（真机桌面低 10 mm）。",
             f"布局：{card.get('layout') or '（没给）'}。任务指令：\"{task['instruction']}\"",
             "动臂的完全是这个方法自己：它看三路相机（已映射到仿真相机）和关节 / 末端状态，每 1/25 s 仿真步给一个关节目标；"
             f"真机每步执行 {0.04 * float(cl['slow']):.2f} s。它可以用任意一只手、任意顺序。",
             "开始前：两臂若不在 HOME（偏 5°–20°），先张爪、两臂回 HOME。",
             f"到仿真步数上限 {task['step_lim']} 步、或策略连续 {cl['idle_steps']} 步不动时：" +
             ("Astra 看三路相机决定继续还是结束（答不上来问你）。" if judge == "astra" else "问你继续还是结束。"),
             "闸门拒绝 / 安全停止 / 你按 q：本局结束，两臂保持。",
             "结束：先按策略留下的样子判成功与否（" + ("Astra" if judge == "astra" else "你") + f"；成功 = {task['success']}），"
             "然后张爪（夹着的东西会掉）、抬起、两臂回 HOME。",
             "安全：每条 30 Hz 指令都过 zs 安全闸门（已批准的 safety.yaml）；单局时长上限只算手臂在动的时间（策略思考时两臂保持不动）。",
             "你随时可以：空格 = 暂停（c 继续 / q 结束）；q = 结束本局两臂保持；物理急停。",
             "录像（开始时选）：r = 录像并开始；y = 不录像直接开始。",
             "═" * 60]
    return "\n".join(lines)


def _mk_judge(ctx, cfg, card, zs_task):
    import importlib
    import os
    from zs import common as ZC
    from zs.astra_zs import Judge, KeysAdapter, load_cfg as astra_cfg
    judge_mode = (card.get("params") or {}).get("judge", cfg["client"].get("judge", "astra"))
    if judge_mode != "astra":
        return None
    fac = os.environ.get("ZS_JUDGE_FACTORY")
    if fac:
        m_, f_ = fac.split(":")
        judge = getattr(importlib.import_module(m_), f_)()
    else:
        judge = Judge(astra_cfg(), out=ctx.trial.dir / "astra", task=zs_task).warm()
    judge.zs_consent = True
    judge.grab = lambda: {c: ctx.link.image_obs(c)[0] for c in ZC.CAMS}
    judge._keys_adapter = KeysAdapter(ctx.keys) if ctx.keys is not None else None
    return judge


def run(ctx):
    from zs import common as ZC
    from zs.camadapt import build_all
    from zs.sota.loops import LOOPS
    from zs.sota.taskenv import RealTaskEnv
    card, trial, keys = ctx.card, ctx.trial, ctx.keys
    p = card.get("params") or {}
    try:
        cfg = load_config(ctx.zs_dir, card)
        m, meth, task = _method(cfg, card)
    except Exception as e:  # noqa: BLE001
        return "invalid", {"why": str(e)}
    cl = cfg["client"]
    trial.save_json("sota_config.json", {"method": m, **cfg})
    if ctx.calib is None:
        return "refused", {"why": "没有标定文件（camadapt 要用）"}
    adapters = build_all(ctx.calib)

    # ---- the policy server (websocket through the franka tunnel)
    sys.path.insert(0, str(Path(ctx.zs_dir) / "sota" / "xpl"))
    from client_server.ws.model_client import WsModelClient
    url = f"ws://127.0.0.1:{int(meth['port'])}"
    try:
        client = WsModelClient(url=url, evaluation_id=f"zs-sota-{m}-{uuid.uuid4().hex[:8]}", trial_id=trial.dir.name,
                               action_case_id=f"{meth['task']}_case", repeat_index=0,
                               connect_timeout_s=float(cl["connect_timeout_s"]), request_timeout_s=float(cl["request_timeout_s"]),
                               max_connect_attempts=3)
    except Exception as e:  # noqa: BLE001
        return "refused", {"why": f"连不上策略服务 {url}：{e}（bash robodojo/zs/sota_up.sh {m}）"}
    trial.event("sota_server", url=url, method=m)

    judge = None
    try:
        judge = _mk_judge(ctx, cfg, card, task["zs_task"])
    except Exception as e:  # noqa: BLE001
        print(f"Astra 裁判没起来（{e}），改为问人", flush=True)
    if judge is not None:
        print(f"Astra 裁判：{judge.status(wait=0.5)}", flush=True)

    world = ctx.make_world(slow=float(cl["slow"]))
    q0 = world.observe().q
    home_err = float(np.degrees(np.abs((q0 - ZC.home_raw())[np.r_[0:6, 7:13]]).max()))
    if home_err > AUTO_HOME_MAX_DEG:
        client.close() if hasattr(client, "close") else None
        judge is not None and judge.close()
        return "refused", {"why": f"两臂离 HOME {home_err:.1f}°（> {AUTO_HOME_MAX_DEG:.0f}°）：先用 EVA 回 HOME"}
    if home_err > float(cl["home_tol_deg"]):
        print(f"两臂离 HOME {home_err:.1f}°：先张爪、回 HOME（已在开局同意）", flush=True)
        if not world.go_home(open_grippers=True):
            judge is not None and judge.close()
            return "stopped", {"why": "开局回 HOME 没到位"}

    spec = dict(task_name=meth["task"], instruction=task["instruction"], step_lim=task["step_lim"],
                layout_index=layout_index(card.get("layout")), eval_seed=0)

    def checkpoint(why, facts):
        q = (f"策略已走到仿真步数上限（{facts.get('steps')} 步，仿真里这时本局就结束了）" if why == "step_lim"
             else f"策略已经连续 {facts.get('idle_steps')} 步不动（共 {facts.get('steps')} 步）")
        q += f"。任务：{task['instruction']} 现在让它继续，还是结束本局去判结果？"
        opts = [("c", "continue: the policy is visibly still working on the task (not done, not stuck)"),
                ("e", "end: the task looks done, or the policy is stuck / repeating / doing nothing useful")]
        if judge is not None:
            k = judge.ask("next_stage", q, opts, images=judge.grab(), facts=dict(method=meth["name"], **facts), safe="e",
                          keys=judge._keys_adapter, note=f"Success = {task['success']}.")
        else:
            k = keys.ask(q + " c 继续 / e 结束", "ce") if keys is not None else "e"
        print(f"检查点（{why}）：{'继续' if k == 'c' else '结束'}", flush=True)
        return k == "c"

    env = RealTaskEnv(world, ctx.link, adapters, spec, trial, keys=keys, cfg=cl, checkpoint=checkpoint)
    rec = None
    if record_wanted(card) and not ctx.fake:
        rec = start_recording(ctx.zs_dir.parent, f"sota_{m}_{card.get('layout') or 'nolayout'}")
    res = {}
    try:
        print(f"开始：{meth['name']} · {meth['task']}（服务 {url}）", flush=True)
        try:
            LOOPS[meth["loop"]](env, client)
            env.end("policy_loop_returned" if not env.program_finished else "program_finished")
        except Exception as e:  # noqa: BLE001
            world.hold()
            env.end("client_error", why=f"{type(e).__name__}: {e}")
            res["trace"] = traceback.format_exc()[-3000:]
        res.update(env.stats())
        world.hold()
        print(f"本局：{res['end_reason']}，{res['steps']} 步（动臂 {res['moving_s']} s，策略思考 {res['think_s']} s）", flush=True)

        # ---- verdict on the scene as the policy left it (RoboDojo judges at the episode end)
        verdict = None
        if res["end_reason"] not in ("hardware_fault",):
            keys is not None and keys.quit.clear()
            keys is not None and keys.pause.clear()
            q = f"本局结束（{res['end_reason']}）。按 RoboDojo 的成功判据判这一局：{task['success']}。成功还是失败？"
            opts = [("g", f"success: {task['success']}"), ("f", "failure: the task is not done")]
            t0 = time.monotonic()
            if judge is not None:
                k = judge.ask("grade", q, opts, images=judge.grab(), safe="f", keys=judge._keys_adapter,
                              facts=dict(method=meth["name"], steps=res["steps"], end_reason=res["end_reason"]),
                              note="Judge only the final scene. Partial progress is a failure.")
            else:
                k = keys.ask(q + " g 成功 / f 失败", "gf") if keys is not None else "f"
            res["judge_s"] = round(time.monotonic() - t0, 1)
            verdict = {"g": "success", "f": "failure"}[k]
            print(f"判定：{verdict}", flush=True)
        res["verdict"] = verdict
        env.success[0] = verdict == "success"

        if res["end_reason"] != "hardware_fault":
            try:
                world.t_start = time.monotonic()
                res["home"] = world.go_home(open_grippers=True)
                print("已回 HOME" if res["home"] else "回 HOME 没到位（两臂保持；之后 bash robodojo/zs/ik_real.sh home）", flush=True)
            except Exception as ex:  # noqa: BLE001
                res["home"] = f"{type(ex).__name__}: {ex}"
                print(f"回 HOME 停止：{ex}（两臂保持）", flush=True)
    finally:
        if rec is not None:
            res["video"] = stop_recording(rec)
        try:
            client.close()
        except Exception:  # noqa: BLE001
            pass
        res.update(method=m, method_name=meth["name"], task=meth["task"], layout=card.get("layout"))
        trial.save_json("sota_result.json", res)
        judge is not None and print(judge.summary(), flush=True)
        judge is not None and judge.close()
    det = {k: res.get(k) for k in ("method", "task", "layout", "verdict", "end_reason", "steps", "moving_s", "think_s", "home")}
    det.update(verdict_by="astra" if judge is not None else "human")
    return "ok", det
