"""T047 (2026-11-21, win/claude/e4c243f4): one real-robot episode of a FULL-TASK pi05 (PlugCharger / InsertKey /
FillEggHolder). The fine-tuned pi05 drives the whole task alone: no KPNet, no Astra / top-level VLM, no scripted stage.

Card fields:
  params.task     plug | insertkey | fillegg   (zs/configs/pi05_full.yaml)
  params.record   set by go.py's r / y choice (three-camera mp4)
  params.set      {dotted.key: value} on top of pi05_full.yaml (e.g. client.exec_rows: 10)
  layout          free text, only recorded
Model conventions = training data (real_to_full.py, T047), i.e. the same as the T030 deployed real-data students:
  state  = measured raw joints + v3.1 zero offsets (common.JOINT_ZERO_OFFSET_RAD), then sim zero (J1 -+ pi/2);
           gripper = last sent (binary) command clipped to measured +- 0.2
  action = chunk (50 x 14, 120 ms per row = sim step 40 ms x slow 3) - J1 offset - v3.1 offsets; grippers binary at 0.5
  images = cam_high / cam_left_wrist / cam_right_wrist, letterbox 224 with PIL bilinear (letterbox224 below, = training)
Loop (synchronous chunks, as zs/plug/stages.py): arms still -> infer -> execute the first exec_rows rows (30 Hz linear
interpolation, every tick through World: keys -> zs gate -> record) -> re-infer. Per block the fingertip motion is capped
(block_tip_m, block_rot_rad: scale toward the block start). Nothing else is added around the policy.
The only limit is `max_blocks` steps (one step = one inference, 200 since 11-23): reaching it ends the episode as an automatic
FAILURE (operator only says how far it got). No idle / periodic continue questions (removed 11-23). Otherwise the episode
ends when the operator presses q (then grades success / failure on the scene as the policy left it), on a safety stop or a
client error -> HOME the ik_real.sh home way (go_home below: open, both arms lift / back out, both arms to HOME together with margin 0).
"""
from __future__ import annotations

import time
import traceback
from pathlib import Path

import numpy as np

from zs.kinds.insertkey_stages import record_wanted, start_recording, stop_recording

MOVES_ARM = True
DESCRIPTION = "T047 全程 pi05（真机遥操微调）：PlugCharger / InsertKey / FillEggHolder，KPNet 和顶层 VLM 都不参与"
RECORD_CHOICE = True
AUTO_HOME_MAX_DEG = 20.0


def load_config(zs_dir: Path, card: dict) -> dict:
    import yaml
    cfg = yaml.safe_load((Path(zs_dir) / "configs" / "pi05_full.yaml").read_text(encoding="utf-8"))
    for k, v in ((card.get("params") or {}).get("set") or {}).items():
        d = cfg
        ks = k.split(".")
        for kk in ks[:-1]:
            d = d[kk]
        if ks[-1] not in d:
            raise KeyError(f"params.set: 没有这个配置项 {k}")
        d[ks[-1]] = v
    return cfg


def _task(cfg, card):
    t = (card.get("params") or {}).get("task") or card.get("task")
    if t not in cfg["tasks"]:
        raise KeyError(f"params.task 必须是 {sorted(cfg['tasks'])}")
    return t, cfg["tasks"][t]


def consent_text(card) -> str:
    from zs import common as ZC
    try:
        cfg = load_config(ZC.ZS_DIR, card)
        t, task = _task(cfg, card)
    except Exception as e:  # noqa: BLE001
        return f"（读取 pi05_full.yaml 失败：{e}）"
    cl = cfg["client"]
    row_s = ZC.SIM_DT * float(cl["slow"])
    lines = ["", "══════════ 本局会做的全部事情（按一次 y = 同意以下全部）══════════",
             f"任务：{task['name']}。指令：\"{task['prompt']}\"。摆放：{card.get('layout') or '（没给）'}",
             f"模型：T047 全程 pi05（真机遥操 {task['train_note']} 微调，SigLIP + 动作专家打开），服务 127.0.0.1:{task['port']}"
             f"（178 上的 {task['expect']}）。",
             "全程只有这个模型在动臂：它看三路相机和关节状态，每次给 50 步关节目标；"
             f"真机执行前 {cl['exec_rows']} 步（每步 {row_s:.2f} s），两臂停住再推理下一段。KPNet、Astra / VLM、脚本阶段都不参与。",
             f"每段指尖移动最多 {cl['block_tip_m'] * 100:.1f} cm、末端转动最多 {np.degrees(cl['block_rot_rad']):.0f}°（超出就按比例缩小）。",
             "开始前：两臂若不在 HOME（偏 5°–20°），先用同样的方式回 HOME（张爪 → 两手同时抬起 / 后退 → 两臂同时回 HOME）。",
             f"步数上限：每局最多 {cl['max_blocks']} 步（一步 = 一次推理 + 执行 {cl['exec_rows']} 行，约 "
             f"{int(cl['max_blocks']) * int(cl['exec_rows']) * row_s:.0f} s 动臂）；跑满还没结束 = 自动判失败。"
             "中途不再问继续 / 结束（两臂不动也不问），你觉得做完了或没希望了就按 q 结束去判结果。",
             f"回 HOME 即结束：两臂离开过 HOME（> {cl['home_end_left_deg']}°）后，又回到 HOME 附近（≤ {cl['home_end_deg']}°）"
             f"并连续保持 {cl['home_end_blocks']} 步，本局自动结束，再由你判成功 / 失败（训练演示都以回 HOME 结尾）。",
             "闸门拒绝某条指令：这一段停下、两臂保持，重新推理；连续多次拒绝时问你继续还是结束。安全停止 / 你按 q：本局结束，两臂保持。",
             f"结束：你按模型留下的样子判成功与否（成功 = {task['success']}；判失败再问做到哪一步：数字键），然后回 HOME（和 ik_real.sh home 一样）："
             "张爪（夹着的东西会掉）→ 两手同时抬起或沿手指后退 6 cm → 两臂同时关节直线回 HOME（回零速度，最后这段不留限位余量）；"
             "闸门不放行同时动作时（如交接后两臂太近）才改为右臂、左臂依次。",
             "安全：每条 30 Hz 指令都过 zs 安全闸门（已批准的 safety.yaml）。",
             "你随时可以：空格 = 暂停（c 继续 / q 结束）；q = 结束本局两臂保持；物理急停。",
             "录像（开始时选）：r = 录像并开始；y = 不录像直接开始。",
             "═" * 60]
    return "\n".join(lines)


def go_home(world) -> bool:
    """11-23 (user: "参考 ik_real.sh home 修复归零"): World.go_home ended every real run in move_timeout ~4.7 deg -- its last
    joint line to HOME ran with the gate's 5 deg limit margin and HOME's j2 0.2 / j3 0.5 deg lie inside that band, so the
    gate held both shoulders / elbows ~5 deg short. Use zs.plug.home.go_home = the port of ik.router.go_start (what
    ik_real.sh home runs): open both grippers, each arm up / back along its fingers / up + back 6 cm (exact IK + clearance
    check), then a joint line to HOME in home mode with limit margin 0; ok = every arm within 5 deg of HOME.
    11-23 later (user: "两臂一起归零，不要一个等另一个"): both arms lift / back out AT THE SAME TIME and then go to HOME AT
    THE SAME TIME (one joint line each, run together). Only if the clearance check rejects the combined lift, or the gate
    refuses a combined command on the way home (e.g. the arms still close after a handover), it falls back to one arm
    after the other (right first) from where the arms are -- the go_start order -- instead of stopping."""
    from zs import common as ZC
    from zs.plug.home import _q, _step, clear_ok, joint_line
    from zs.world import Refused
    g, fk = world.gate, world.gate.fk
    grips = np.array([1.0, 1.0])
    out = {"lifts": {}, "lift": None, "home": None, "steps": 0}
    c = world.last.copy()
    c[list(ZC.GRIPS)] = 1.0
    for _ in range(8):                                   # open both grippers first (as go_start)
        _step(world, c)
    # 1. lift / back out: each arm's first exact-IK candidate that keeps the combined command clear, both at once
    q = _q(world)
    margin = np.asarray(g.margin, np.float64) + np.radians(1.0)
    full = world.last.copy()
    full[list(ZC.GRIPS)] = grips
    single = {}
    for arm in (1, 0):
        T6 = fk.link6(q, arm)
        back = -T6[:3, 0]                                # link6 x = along the fingers
        cands = (("up", np.array([0.0, 0.0, HOME_LIFT_M])), ("back", back * HOME_LIFT_M),
                 ("up_back", np.array([0.0, 0.0, HOME_LIFT_M * 0.7]) + back * HOME_LIFT_M * 0.7))
        for name, dp in cands:
            T = T6.copy()
            T[:3, 3] += dp
            qs, ep, _ = fk.solve_link6(q, arm, T, margin_rad=margin, iters=60, lam=0.02)
            if ep >= 0.005:
                continue
            cmd = full.copy()
            cmd[ZC.ARM_JOINTS[arm]] = qs[ZC.ARM_JOINTS[arm]]
            if not clear_ok(world, cmd):
                continue
            full = cmd
            single[arm] = qs
            out["lifts"][ZC.ARM_NAMES[arm]] = name
            break
        else:
            out["lifts"][ZC.ARM_NAMES[arm]] = None
    if single:
        if clear_ok(world, full):
            out["steps"] += joint_line(world, full, tuple(sorted(single)), grips)
            out["lift"] = "together"
        else:                                            # combined lift not clear: one after the other
            for arm in (1, 0):
                if arm in single:
                    cmd = world.last.copy()
                    cmd[ZC.ARM_JOINTS[arm]] = single[arm][ZC.ARM_JOINTS[arm]]
                    out["steps"] += joint_line(world, cmd, (arm,), grips)
            out["lift"] = "one_by_one"
    # 2. both arms to HOME together (home mode, limit margin 0: HOME's j2 / j3 sit inside the 5 deg run margin)
    home = ZC.home_raw()
    run_mode, run_margin = g.mode, g.margin.copy()
    g.mode, g.margin = "home", np.zeros_like(run_margin)
    trial = world.trial
    trial.event("gate_mode", mode="home", margin_deg=[0.0] * 6)
    try:
        try:
            out["steps"] += joint_line(world, home, (0, 1), grips)
            out["home"] = "together"
        except Refused as e:                             # e.g. arm gap after a handover: finish one by one
            trial.event("home_together_refused", why=str(e))
            print(f"  两臂同时回 HOME 被闸门拦下（{e}），改为右臂、左臂依次", flush=True)
            for arm in (1, 0):
                out["steps"] += joint_line(world, home, (arm,), grips)
            out["home"] = "together_then_one_by_one"
    finally:
        g.mode, g.margin = run_mode, run_margin
        trial.event("gate_mode", mode=run_mode, margin_deg=np.degrees(run_margin).round(2).tolist())
    err = home_err_deg(world)
    out["err_deg"] = round(err, 2)
    ok = err <= 5.0
    trial.event("home_done" if ok else "home_failed", how="pi05_both_arms", **out)
    print(f"  回 HOME（两臂同时）：抬起 {out['lifts']}（{out['lift']}），回 HOME {out['home']}，离 HOME {err:.1f}°", flush=True)
    return ok


HOME_LIFT_M = 0.06


def home_err_deg(world) -> float:
    from zs import common as ZC
    q = world.link.snapshot()[0]
    return float(np.degrees(np.abs((q - ZC.home_raw())[np.r_[0:6, 7:13]]).max()))


def _dq14():
    from zs import common as ZC
    d = np.zeros(14)
    d[0:6] = ZC.JOINT_ZERO_OFFSET_RAD["left_arm"]
    d[7:13] = ZC.JOINT_ZERO_OFFSET_RAD["right_arm"]
    return d


def model_state(q_raw, last_cmd_raw):
    """14-D model input (training convention, real_to_full.student_states)."""
    from zs import common as ZC
    from zs.plug.student import GRIP_STATE_BAND
    dq = _dq14()
    s = ZC.to_sim(np.asarray(q_raw, np.float64) + dq)
    for g in ZC.GRIPS:
        meas = float(q_raw[g])
        s[g] = float(np.clip(last_cmd_raw[g], meas - GRIP_STATE_BAND, meas + GRIP_STATE_BAND))
    return s


def chunk_to_raw(chunk_sim, n):
    """First n rows of a model chunk -> raw joint targets; grippers binary (training actions were binarised at 0.5)."""
    from zs import common as ZC
    rows = ZC.to_raw(np.asarray(chunk_sim[:n], np.float64)) - _dq14()
    for g in ZC.GRIPS:
        rows[:, g] = (np.asarray(chunk_sim[:n, g]) >= 0.5).astype(np.float64)
    return rows


def letterbox224(frame):
    """EXACTLY the training letterbox (real_to_full.py = real_to_s13.letterbox224 = student_rollout.letterbox_all):
    PIL bilinear (antialiased when shrinking), int() sizes, centred, black bars. NOT zs.common.letterbox224 (cv2
    INTER_LINEAR, no antialiasing: visibly sharper / more aliased at 640 -> 224 than what the model was trained on)."""
    from PIL import Image
    h, w = frame.shape[:2]
    r = max(w / 224, h / 224)
    nh, nw = int(h / r), int(w / r)
    small = np.asarray(Image.fromarray(np.ascontiguousarray(frame)).resize((nw, nh), Image.BILINEAR), np.uint8)
    out = np.zeros((224, 224, 3), np.uint8)
    top, left = (224 - nh) // 2, (224 - nw) // 2
    out[top:top + nh, left:left + nw] = small
    return out


def _tips(fk, q):
    return np.array([fk.tip(q, a) for a in (0, 1)])


def _rot(fk, q0, q1, a):
    R0, R1 = fk.link6(q0, a)[:3, :3], fk.link6(q1, a)[:3, :3]
    return float(np.arccos(np.clip((np.trace(R0.T @ R1) - 1) / 2, -1.0, 1.0)))


def run(ctx):
    from zs import common as ZC
    from zs.plug.student import StudentClient, interpolate, scale_block
    from zs.world import OperatorStop, Refused, SafetyStop
    card, trial, keys = ctx.card, ctx.trial, ctx.keys
    try:
        cfg = load_config(ctx.zs_dir, card)
        t, task = _task(cfg, card)
    except Exception as e:  # noqa: BLE001
        return "invalid", {"why": str(e)}
    cl = cfg["client"]
    trial.save_json("pi05_full_config.json", {"task": t, **cfg})

    # ---- the model server (franka tunnel -> 5090-178), checked against the expected checkpoint
    url = f"http://127.0.0.1:{int(task['port'])}"
    client = StudentClient(url, timeout=float(cl["request_timeout_s"]))
    try:
        info = client.ready()
    except Exception as e:  # noqa: BLE001
        return "refused", {"why": f"连不上模型服务 {url}：{e}（先 bash robodojo/zs/pi05_full_up.sh {t}）"}
    if task.get("expect") and task["expect"] not in str(info.get("trained", "")):
        return "refused", {"why": f"服务 {url} 加载的是 {info.get('trained')}，不是 {task['expect']}"}
    if info.get("prompt") and info["prompt"] != task["prompt"]:
        return "refused", {"why": f"服务的指令是 {info['prompt']!r}，不是 {task['prompt']!r}"}
    trial.event("pi05_server", url=url, info=info)

    # moving-time backstop only (never the binding limit): 1.5 x the arm time of max_blocks full blocks + 60 s
    backstop_s = 1.5 * int(cl["max_blocks"]) * int(cl["exec_rows"]) * ZC.SIM_DT * float(cl["slow"]) + 60.0
    world = ctx.make_world(slow=float(cl["slow"]), max_trial_s=backstop_s)
    fk = world.gate.fk
    q0 = world.observe().q
    home_err = float(np.degrees(np.abs((q0 - ZC.home_raw())[np.r_[0:6, 7:13]]).max()))
    if home_err > AUTO_HOME_MAX_DEG:
        return "refused", {"why": f"两臂离 HOME {home_err:.1f}°（> {AUTO_HOME_MAX_DEG:.0f}°）：先用 EVA 回 HOME"}
    if home_err > float(cl["home_tol_deg"]):
        print(f"两臂离 HOME {home_err:.1f}°：先张爪、回 HOME（已在开局同意）", flush=True)
        try:
            ok = go_home(world)
        except Exception as ex:  # noqa: BLE001
            world.hold()
            return "stopped", {"why": f"开局回 HOME 停止：{type(ex).__name__}: {ex}"}
        if not ok:
            return "stopped", {"why": f"开局回 HOME 没到位（离 HOME {home_err_deg(world):.1f}°）"}

    world.t_start = time.monotonic()        # the trial clock starts with the model
    rec = None
    if record_wanted(card) and not ctx.fake:
        rec = start_recording(ctx.zs_dir.parent, f"pi05full_{t}")
    n_exec = int(cl["exec_rows"])
    step_s = ZC.SIM_DT * float(cl["slow"])
    res = dict(task=t, layout=card.get("layout"), ckpt=str(info.get("trained")), exec_rows=n_exec, blocks=0, rows=0,
               refusals=0, latency_ms=[], end_reason=None)
    log = dict(state=[], chunk=[], q=[], scale=[])
    res["max_blocks"] = int(cl["max_blocks"])
    home_q, ARMS12 = ZC.home_raw(), np.r_[0:6, 7:13]
    left_home, at_home = False, 0
    t_think = t_move = 0.0
    try:
        print(f"开始：{task['name']}（模型服务 {url}，{info.get('trained')}）", flush=True)
        while True:
            if res["blocks"] >= int(cl["max_blocks"]):
                res["end_reason"] = "max_blocks"
                print(f"跑满 {cl['max_blocks']} 步上限还没结束：自动判失败", flush=True)
                break
            obs = world.observe()
            q = np.asarray(obs.q, np.float64)
            imgs = np.stack([letterbox224(obs.images[c]) for c in ZC.CAMS])
            s_in = model_state(q, world.last)
            t0 = time.monotonic()
            chunk = client.infer(imgs, s_in)
            lat = time.monotonic() - t0
            t_think += lat
            world.t_start += lat            # the trial time cap (safety.yaml max_trial_s) counts arm-moving time only
            res["latency_ms"].append(round(lat * 1000))
            rows = chunk_to_raw(chunk, n_exec)
            tips_now = _tips(fk, q)
            disp = np.linalg.norm(_tips(fk, rows[-1]) - tips_now, axis=1)
            rot = np.array([_rot(fk, q, rows[-1], a) for a in (0, 1)])
            rows, fracs = scale_block(world.last, rows, disp, rot, float(cl["block_tip_m"]), float(cl["block_rot_rad"]))
            log["state"].append(s_in.astype(np.float32)); log["chunk"].append(chunk.astype(np.float32))
            log["q"].append(q.astype(np.float32)); log["scale"].append(fracs)
            # ---- execute the block (30 Hz, every tick through the gate)
            stop = None
            start = world.last.copy()
            n_ticks = int(round(len(rows) * step_s * ZC.PUBLISH_HZ))
            tb = time.monotonic()
            for i in range(1, n_ticks + 1):
                try:
                    world._send(interpolate(start, rows, step_s, i / ZC.PUBLISH_HZ))
                except Refused as e:
                    res["refusals"] += 1
                    stop = f"refused: {e}"
                    break
                time.sleep(max(0.0, tb + i / ZC.PUBLISH_HZ - time.monotonic()))
            t_move += time.monotonic() - tb
            res["blocks"] += 1
            res["rows"] += len(rows)
            qa = world.link.snapshot()[0]
            moved = float(np.max(np.linalg.norm(_tips(fk, qa) - tips_now, axis=1)))
            # ---- back at HOME = the task is over (the demos all end at HOME): once the arms have been away (> home_end_left_deg),
            # both arms within home_end_deg of HOME after home_end_blocks blocks in a row ends the episode (11-23 user)
            herr = float(np.degrees(np.abs((qa - home_q)[ARMS12]).max()))
            left_home = left_home or herr > float(cl["home_end_left_deg"])
            at_home = at_home + 1 if (left_home and herr <= float(cl["home_end_deg"])) else 0
            trial.event("pi05_block", n=res["blocks"], latency_s=round(lat, 3), scale=[round(f, 3) for f in fracs],
                        tip_move_mm=round(moved * 1000, 1), grip_cmd=rows[-1, list(ZC.GRIPS)].tolist(),
                        grip_meas=[round(float(qa[g]), 3) for g in ZC.GRIPS], home_err_deg=round(herr, 1), at_home=at_home,
                        stop=stop)
            print(f"  [{res['blocks']}/{cl['max_blocks']}] {lat * 1000:.0f} ms | 指尖移动 {moved * 1000:.0f} mm | 缩放 {fracs[0]:.2f}/{fracs[1]:.2f} | "
                  f"夹爪指令 {rows[-1, 6]:.0f}/{rows[-1, 13]:.0f} 实测 {qa[6]:.2f}/{qa[13]:.2f} | 离 HOME {herr:.0f}°"
                  + (f"（在 HOME 附近 {at_home}/{cl['home_end_blocks']}）" if at_home else "") + (f" | {stop}" if stop else ""),
                  flush=True)
            if at_home >= int(cl["home_end_blocks"]):
                res["end_reason"] = "back_home"
                res["back_home_block"] = res["blocks"]
                print(f"两臂回到 HOME 附近（≤ {cl['home_end_deg']}°）并保持 {at_home} 步：本局结束", flush=True)
                break
            if stop:
                if world.gate.too_many_refusals():
                    ta = time.monotonic()
                    k = keys.ask(f"  闸门连续拒绝 {world.gate.refusals_in_a_row} 次（两臂保持）：c 继续 / q 结束本局", "cq") \
                        if keys is not None else "q"
                    world.t_start += time.monotonic() - ta
                    trial.event("operator", key=k, why="too_many_refusals")
                    if k == "q":
                        res["end_reason"] = "refused"
                        break
    except OperatorStop as e:
        res["end_reason"] = f"operator_stop: {e}"
    except SafetyStop as e:
        res["end_reason"] = f"safety_stop: {e}"
    except Exception as e:  # noqa: BLE001
        world.hold()
        res["end_reason"] = f"client_error: {type(e).__name__}: {e}"
        res["trace"] = traceback.format_exc()[-3000:]
    try:
        world.hold()
        lm = res.pop("latency_ms")
        res.update(latency_ms_median=float(np.median(lm)) if lm else None, think_s=round(t_think, 1), moving_s=round(t_move, 1))
        print(f"本局结束：{res['end_reason']}，{res['blocks']} 段 / {res['rows']} 步（动臂 {res['moving_s']} s，推理 {res['think_s']} s）",
              flush=True)
        verdict = None
        hw_fault = "fault" in str(res["end_reason"]).lower()
        if res["end_reason"] == "max_blocks":
            verdict = "failure"             # over the step cap = failure, no operator grading
            res["verdict_auto"] = f"跑满 {cl['max_blocks']} 步上限"
        if keys is not None and not hw_fault:
            keys.quit.clear()
            keys.pause.clear()
            if verdict is None:
                k = keys.ask(f"按模型留下的场景判这一局（成功 = {task['success']}）：g 成功 / f 失败", "gf")
                verdict = {"g": "success", "f": "failure"}[k]
            else:
                print(f"本局判失败（{res['verdict_auto']}）", flush=True)
            stages = list(task.get("stages") or [])
            if verdict == "success":
                res["progress"] = len(stages)
            elif stages:
                opts = "".join(str(i) for i in range(len(stages)))
                menu = " / ".join([f"0 = 「{stages[0]}」都没完成"] + [f"{i} = 完成到「{stages[i - 1]}」"
                                                                  for i in range(1, len(stages))])
                res["progress"] = int(keys.ask(f"做到哪一步：{menu}", opts))
            res["stages"] = stages
        res["verdict"] = verdict
        if log["chunk"]:
            np.savez_compressed(trial.dir / "pi05_blocks.npz", state=np.stack(log["state"]), chunk=np.stack(log["chunk"]),
                                q=np.stack(log["q"]), scale=np.asarray(log["scale"], np.float32))
        if not hw_fault and not str(res["end_reason"]).startswith("safety_stop"):
            try:
                world.t_start = time.monotonic()
                res["home"] = go_home(world)
                res["home_err_deg"] = home_err_deg(world)
                print(f"已回 HOME（离 HOME {res['home_err_deg']:.1f}°）" if res["home"] else
                      f"回 HOME 没到位（离 HOME {res['home_err_deg']:.1f}°，两臂保持；之后 bash robodojo/zs/ik_real.sh home）", flush=True)
            except Exception as ex:  # noqa: BLE001
                res["home"] = f"{type(ex).__name__}: {ex}"
                print(f"回 HOME 停止：{ex}（两臂保持）", flush=True)
        else:
            res["home"] = "skipped (安全停止 / 硬件故障：两臂保持，人处理)"
            print(res["home"], flush=True)
    finally:
        if rec is not None:
            res["video"] = stop_recording(rec)
        trial.save_json("pi05_full_result.json", res)
    det = {k: res.get(k) for k in ("task", "layout", "ckpt", "verdict", "progress", "end_reason", "blocks", "rows", "refusals", "moving_s",
                                   "think_s", "latency_ms_median", "home", "video")}
    det["verdict_by"] = "auto (max_blocks)" if res.get("verdict_auto") else "human"
    return "ok", det
