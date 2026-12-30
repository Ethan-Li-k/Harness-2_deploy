"""T040 T1: InsertKey staged / full run on the zs chain (go.sh card kind insertkey_stages).

Card fields:
  layout          placement id from zs/configs/insertkey_placements.yaml (official 165: s<seed>_L<n>)   [required]
  stop_after      perceive | plan | settle | a2 | a3 | carry | a4 (default: full run)
  params.start_at carry  (+ params.giver left|right: the person puts the key into the receiver)
  params.set      {dotted.config.key: value} on top of zs/configs/t1_insertkey.yaml (after the skill pack's overrides)
  params.config   another config file under zs/configs/ (default t1_insertkey.yaml)
  params.record   true (default) = three-camera video via robodojo/cam_record.py (read-only on the node stream)
  components.skills   T2 skill pack dir (zs/skills.py); params.require_frozen true = test phase (frozen packs only)
Flow = the simulator's gstkc route (zs.ik.router, copied from robodojo/insertkey): every stage is confirmed by the operator
(y / h home / q), every 30 Hz command goes through the zs gate and the trial record; at the end the operator grades
(g / f / s) and chooses h (release, lift, back to the start pose) or n.
Records: <trial>/ik/<time>_ik/ (events.jsonl, RESULT.json, config.yaml, frames/*.jpg) + the zs trial files.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

MOVES_ARM = True
DESCRIPTION = "InsertKey（T1 零样本）：仿真 pi05 学生 A2/A3 + 仿真 A2.5 + KPNet(kp_t1) 搬运 / A4，按仿真 gstkc 路由，可 stop_after"


def _sets(d: dict) -> list[str]:
    return [f"{k}={json.dumps(v)}" for k, v in (d or {}).items()]


def load_config(zs_dir: Path, card: dict, pack=None):
    from zs.ik import config
    p = card.get("params", {})
    name = p.get("config", "t1_insertkey.yaml")
    path = (Path(zs_dir) / "configs" / name).resolve()
    if Path(zs_dir).resolve() / "configs" not in path.parents:
        raise ValueError(f"params.config 必须在 zs/configs/ 下：{name}")
    over = (_sets(pack.overrides()) if pack is not None else []) + _sets(p.get("set"))
    cfg = config.load(path, over)
    if card.get("layout"):
        cfg["components"]["scene"]["placement"] = str(card["layout"])
    return cfg


def start_recording(robodojo: Path, tag: str):
    """Three-camera recording (zs/cam_record_zs.py, read-only on the node's observation stream): cam_high.mp4 (head),
    cam_left_wrist.mp4, cam_right_wrist.mp4 and 3cams.mp4 (side by side), H.264 30 fps, in robodojo/data/videos/<dir>/."""
    d = robodojo / "data" / "videos" / f"{time.strftime('%Y%m%d_%H%M%S')}_zsik_{tag}"
    script = robodojo / "zs" / "cam_record_zs.py"
    if not script.is_file():
        print(f"录像脚本不在：{script}，这局不录", flush=True)
        return None
    (robodojo / "logs").mkdir(exist_ok=True)
    p = subprocess.Popen(["nice", "-n", "10", sys.executable, str(script), "--out", str(d), "--crf", "14", "--preset", "faster"],
                         cwd=str(robodojo.parent), stdin=subprocess.DEVNULL, stdout=open(robodojo / "logs" / "cam_record.txt", "a"),
                         stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(60):
        if (d / "3cams.mp4").exists() or p.poll() is not None:
            break
        time.sleep(0.1)
    if p.poll() is not None:
        print(f"录像没起来（退出码 {p.returncode}），这局不录", flush=True)
        return None
    print(f"● 录像中 {d}", flush=True)
    return p, d


def stop_recording(rec) -> dict:
    import signal
    p, d = rec
    p.send_signal(signal.SIGINT)
    try:
        p.wait(90)
    except subprocess.TimeoutExpired:
        p.terminate()
        p.wait(10)
    out = dict(dir=str(d), head=str(d / "cam_high.mp4"), file=str(d / "3cams.mp4"), rc=p.returncode,
               files={c: str(d / f"{c}.mp4") for c in ("cam_high", "cam_left_wrist", "cam_right_wrist", "3cams") if (d / f"{c}.mp4").exists()})
    try:
        out["duration_s"] = json.loads((d / "info.json").read_text()).get("duration_s")
    except (OSError, ValueError):
        pass
    print(f"录像已保存（{out.get('duration_s')} s）：头部 {out['head']}\n  左腕 / 右腕 / 三路并排：同目录 cam_left_wrist.mp4、"
          f"cam_right_wrist.mp4、3cams.mp4", flush=True)
    return out


RECORD_CHOICE = True       # T040 (user 11-15): go.py asks before the start: r = record and start / y = start without
AUTO_HOME_MAX_DEG = 20.0   # T040: a start up to this far from HOME is moved to HOME first (consented); farther = refused


def record_wanted(card) -> bool:
    """params.record: True / False set by go.py's r / y choice; absent (e.g. non-interactive tests) = no recording."""
    return bool((card.get("params") or {}).get("record", False))


def _placement(zs_dir: Path, layout):
    import yaml
    t = yaml.safe_load((Path(zs_dir) / "configs" / "insertkey_placements.yaml").read_text(encoding="utf-8"))["placements"]
    return t.get(str(layout))


def hands_text(e) -> str:
    if e is None:
        return "（摆放表里没有这个布局）"
    if e["giver"] == "right":
        return "右手抓钥匙（钥匙在桌子右侧）→ 交给左手 → 左手插锁（锁在左侧）"
    return "左手抓钥匙（钥匙在桌子左侧）→ 交给右手 → 右手插锁（锁在右侧）"


def marked_head(rgb, e, calib_path):
    """Head image with the layout drawn on it: orange circle = where the key should lie, blue = the lock (calibration
    v3.1 cam_high, table height). Returns (image, {key: (u, v), lock: (u, v)})."""
    import cv2
    from zs.camadapt import load_real
    c = load_real(calib_path)["cam_high"]
    T = np.linalg.inv(c["T_parent_cam"])                  # station -> camera
    rv, _ = cv2.Rodrigues(T[:3, :3])
    z = -0.010
    out, px = rgb.copy(), {}
    for name, (x, y, _), r_m, col in (("key", e["key"], 0.045, (255, 122, 26)), ("lock", e["lock"], 0.065, (59, 155, 255))):
        ring = np.array([[x + r_m * np.cos(a), y + r_m * np.sin(a), z] for a in np.linspace(0, 2 * np.pi, 48)] + [[x, y, z]])
        p, _ = cv2.projectPoints(ring.reshape(-1, 1, 3), rv, T[:3, 3], c["K"], c["dist"])
        p = p.reshape(-1, 2)
        cv2.polylines(out, [np.round(p[:-1]).astype(np.int32)], True, col, 3)
        cv2.putText(out, name, (int(p[-1][0]) - 18, int(p[-1][1]) - int(r_m * 900)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
        px[name] = (round(float(p[-1][0])), round(float(p[-1][1])))
    return out, px


def scene_check(judge, ctx, trial, card, e):
    """Before anything moves: does the table match the typed layout? (T040: 11-15 22:10 the run used s0_L4 = left giver
    while the objects were laid out for a recommended right-giver layout.) Returns None = ok, else the reason to stop."""
    rgb = ctx.link.image_obs("cam_high")[0]
    if rgb is None or ctx.calib is None:
        return None
    img, px = marked_head(rgb, e, ctx.calib)
    trial.image("scene_check_cam_high", img)
    side = {"right": "the robot's RIGHT arm side", "left": "the robot's LEFT arm side"}
    k = judge.ask("scene_check", f"开跑前核对：桌上的钥匙和锁是否在布局 {card.get('layout')} 要求的位置？",
                  [("y", "yes: the key lies inside / near the orange circle and the lock inside / near the blue circle"),
                   ("n", "no: a circle is empty, or the key / lock lies somewhere else (e.g. on the other side of the table)")],
                  images={"cam_high": img}, facts=dict(layout=card.get("layout"), giver=e["giver"],
                                                       key_should_be=f"on {side[e['giver']]} of the table, near pixel {px['key']}",
                                                       lock_should_be=f"on the other side, near pixel {px['lock']}"),
                  safe="n", keys=None if ctx.keys is None else __import__("zs.astra_zs", fromlist=["KeysAdapter"]).KeysAdapter(ctx.keys),
                  note="The head camera image has two circles drawn on it from the layout: orange 'key' and blue 'lock'. "
                       "A few centimetres off is fine. Answer n if the key is clearly not at the orange circle or the lock "
                       "not at the blue one (for instance key and lock swapped, or placed for a different layout).")
    trial.event("scene_check", choice=k, px=px, giver=e["giver"])
    if k != "y":
        return (f"桌上的摆放和布局 {card.get('layout')} 不一致（{hands_text(e)}；钥匙应在头部画面像素 {px['key']} 附近、锁在 {px['lock']} 附近，"
                f"见 {trial.dir / 'img' / 'scene_check_cam_high.jpg'}）。没有动臂。")
    return None


def consent_text(card) -> str:
    """T040 (user 11-15): everything the run will do, shown once; one y = consent to all of it."""
    stop = card.get("stop_after")
    astra = (card.get("params") or {}).get("judge", "astra") == "astra"
    stages = ["A1 读摆放表（不动臂）", "可达检查（不动臂）", "settle：两爪张开、姿态复位",
              "A2：仿真 pi05 学生控制递出手抓起钥匙", "A2.5：脚本把钥匙举到交接位", "A3：仿真 pi05 学生交接，接收手夹住、递出手松开",
              "搬运：脚本把钥匙送到锁孔上方", "A4：KPNet 测量对孔、插入并顺时针转约 30°（转不够时会松手换握再转）"]
    keys_ = ["perceive", "plan", "settle", "a2", "a2", "a3", "carry", "a4"]
    if stop in keys_:
        stages = stages[:max(i for i, k in enumerate(keys_) if k == stop) + 1]
    from zs import common as ZC
    e = None
    try:
        e = _placement(ZC.ZS_DIR, card.get("layout"))
    except Exception:  # noqa: BLE001
        pass
    lines = ["", "══════════ 本局会做的全部事情（按一次 y = 同意以下全部，中途不再问你）══════════",
             f"布局 {card.get('layout')}：{hands_text(e)}"
             + ("" if e is None else f"；钥匙 x {e['key'][0] * 100:.1f} / y {e['key'][1] * 100:+.1f} cm，锁 x {e['lock'][0] * 100:.1f} / y {e['lock'][1] * 100:+.1f} cm"),
             ("开跑前 Astra 先看头部相机核对桌上摆放和这个布局一致，不一致就不开始（不动臂）。" if astra else ""),
             f"开始前：两臂若不在 HOME（偏 5°–{AUTO_HOME_MAX_DEG:.0f}°），先张爪、两臂回 HOME（偏更多就不开始，请先用 EVA 回 HOME）。",
             "流程：" + " → ".join(stages) + (f"（停在 {stop}）" if stop else "")]
    if astra:
        lines += ["判定：每个阶段结束由 Astra（gpt-6-astra，看三路相机 + 脚本数据）决定：进入下一步 / 让学生继续 / 回撤重抓"
                  "（递出手张开、两臂后退、重新抓，钥匙会留在桌上）/ 交接时张开递出手 / 再插一次 / 结束；步数预算和夹爪刻度只作参考。",
                  "  Astra 选的会动臂的决定直接执行（不倒数）；它 45 s 内答不上来才会问你。"]
    lines += ["结束：Astra 判成功 / 失败（不再让你判）；然后自动张开两爪、抬起、两臂回 HOME（手里夹着的钥匙会掉在桌上）。",
              "安全：每条 30 Hz 指令都过 zs 安全闸门（已批准的 safety.yaml：关节余量、速度、桌面 / 两臂间隙、工作区）；"
              "单局动臂时间上限按 safety.yaml（Astra 思考时两臂静止，不计时）。",
              "你随时可以：空格 = 暂停（之后 c 继续 / h 归零 / q 结束）；q = 立刻停住两臂保持（之后只问你一次要不要归零）；物理急停。",
              "录像（开始时选）：r = 录像并开始，三路相机 RGB 全程录成 mp4（头部 cam_high.mp4、左腕 / 右腕各一个、三路并排 3cams.mp4，"
              "30 fps，存 robodojo/data/videos/<时间>_zsik_<布局>/）；y = 不录像直接开始。", "═" * 60]
    return "\n".join(lines)


def run(ctx):
    from zs import common as ZC
    from zs.ik import components as CP
    from zs.ik import frames as F
    from zs.ik.router import STAGE_TITLES, STAGES, Router, finish
    from zs.ik.session import RunLog, Session
    from zs.ik.world_zs import ZsIkWorld
    card, trial, keys = ctx.card, ctx.trial, ctx.keys
    p = card.get("params", {})
    if not card.get("layout") and p.get("start_at") != "carry":
        return "invalid", {"why": "试验卡缺 layout（zs/configs/insertkey_placements.yaml 里的编号）"}
    if card.get("stop_after") and card["stop_after"] not in STAGES:
        return "invalid", {"why": f"stop_after 必须是 {STAGES}"}
    # ---- skill pack (T2); empty pack = no-op
    pack = None
    sk = (card.get("components") or {}).get("skills")
    try:
        from zs.skills import SkillPack
        pack = SkillPack.load(sk or None, require_frozen=bool(p.get("require_frozen", False)))
    except ImportError:
        if sk:
            return "invalid", {"why": "zs/skills.py 不在，不能用 skill 包"}
    except Exception as e:  # noqa: BLE001
        return "invalid", {"why": f"skill 包：{e}"}
    cfg = load_config(ctx.zs_dir, card, pack)
    # T040 (user 11-15): one consent for the whole run (go.py y), Astra decides every stage result; no per-stage y
    judge = None
    if p.get("judge", "astra") == "astra":
        import os
        from zs.astra_zs import Judge, load_cfg as astra_cfg
        fac = os.environ.get("ZS_JUDGE_FACTORY")          # offline tests only: module:function -> a stand-in judge
        if fac:
            import importlib
            m_, f_ = fac.split(":")
            judge = getattr(importlib.import_module(m_), f_)()
        else:
            judge = Judge(astra_cfg(), out=trial.dir / "astra", task="insertkey").warm()
        judge.zs_consent = True
        judge.grab = lambda: {c: ctx.link.image_obs(c)[0] for c in ZC.CAMS}
        cfg["run"]["confirm_each_stage"] = False
        print(f"Astra 裁判：{judge.status(wait=0.5)}（Codex 后台启动中，第一次判定会等它）", flush=True)
    trial.save_json("ik_config.json", {k: v for k, v in cfg.items()})
    if pack is not None:
        trial.event("skills", **{k: v for k, v in pack.record().items() if k != "files"}, files=pack.record()["files"])
    # ---- world: the zs World (gate + record + keys) sets the time cap (T2 caps it at the round's remaining time)
    zw = ctx.make_world(slow=float(cfg["run"]["slow"]))
    from zs.astra_zs import KeysAdapter
    world = ZsIkWorld(cfg, KeysAdapter(keys) if keys is not None else None, ctx.link, ctx.gate, trial, ctx.calib,
                      max_trial_s=zw.max_trial_s)
    q0 = world.observe().q
    home_err = float(np.degrees(np.abs((q0 - ZC.home_raw())[np.r_[0:6, 7:13]]).max()))
    # T040 (11-15 22:37 two refusals at 5.2 deg): a start a few degrees off HOME is fixed by moving to HOME first (part of
    # the consented run); only a start far from HOME (> AUTO_HOME_MAX_DEG) is refused (use EVA / the home card)
    need_home = home_err > float(cfg["run"]["home_tol_deg"]) and p.get("start_at") != "carry"
    if need_home and home_err > AUTO_HOME_MAX_DEG:
        return "refused", {"why": f"两臂离 HOME {home_err:.1f}°（> {AUTO_HOME_MAX_DEG:.0f}°，太远不自动回）：先用 EVA 回 HOME"}
    run = RunLog(trial.dir / "ik", "ik")
    ss = F.SimStation(cfg["frames"]["sim_to_station_b"])
    cctx = CP.Ctx(cfg=cfg, fk=world.fk, ss=ss, out=run.dir)
    comps = {slot: CP.build(slot, spec, cctx) for slot, spec in cfg["components"].items()}
    # services: students must serve the expected checkpoints; KPNet only needed from carry on
    info = {}
    for slot in ("student_a2", "student_a3"):
        try:
            info[slot] = comps[slot].ready()
            comps[slot].new_episode(str(card.get("layout")))
        except Exception as e:  # noqa: BLE001
            return "refused", {"why": f"学生 {slot} 没就绪：{e}（bash robodojo/zs/t1_up.sh）"}
    kp = comps["kpnet"].ready()
    info["kpnet"] = kp
    needs_kp = card.get("stop_after") not in ("perceive", "plan", "settle", "a2")
    if needs_kp and not kp.get("ready"):
        print(f"注意：KPNet 没就绪（{kp.get('why')}）：A3RV 会直接放行，A4 会拒绝开始", flush=True)
    trial.event("services", **info)
    sess = Session(world, cfg, comps, cctx, run)
    sess.skills = pack
    sess.judge = judge                       # Session.confirm (release / a2_holding) and the router's stage results -> Astra
    sess.layout_id = card.get("layout")
    sess.home_q_raw = ZC.home_raw()          # finish() / go_start end every run AT HOME (not at this run's start pose)
    (run.dir / "config.yaml").write_text(json.dumps({k: v for k, v in cfg.items()}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    run.event("start", card=card, components={k: v.impl_name for k, v in comps.items()}, kpnet=kp,
              skills=None if pack is None else pack.record())
    print(f"InsertKey 记录：{run.dir}", flush=True)
    if pack is not None and pack.path is not None:
        print(f"skill 包：{pack.name}（md5 {pack.md5}，{'已冻结' if pack.frozen else '未冻结'}）", flush=True)

    def gate(stage, info_):
        if pack is not None:
            pack.on_event(stage, "stage_start", info_ if isinstance(info_, dict) else {"info": info_})
        trial.event("stage_start", stage=stage, info=info_)
        if not cfg["run"]["confirm_each_stage"]:
            return "y"
        k = keys.ask(f"开始 [{stage}] {STAGE_TITLES.get(stage, stage)}？y 执行 / h 结束本局并两臂归零 / q 结束本局（两臂保持）", "yhq")
        trial.event("stage_gate", stage=stage, answer=k)
        return k

    e = _placement(ctx.zs_dir, card.get("layout")) if card.get("layout") else None
    if e is not None:
        print(f"布局 {card.get('layout')}：{hands_text(e)}", flush=True)
        if judge is not None:
            why = scene_check(judge, ctx, trial, card, e)
            if why:
                print(f"✗ {why}", flush=True)
                judge.close()
                run.write_json("RESULT.json", dict(outcome="refused_scene", why=why))
                run.close()
                return "refused_scene", {"why": why, "verdict": None, "verdict_by": "none"}
    if need_home:
        from zs.ik.router import go_start
        print(f"两臂离 HOME {home_err:.1f}°：先张爪、两臂回 HOME（已在开局同意）", flush=True)
        trial.event("auto_home", home_err_deg=round(home_err, 2))
        try:
            hr = go_start(sess)
        except Exception as ex:  # noqa: BLE001  (OperatorStop / SafetyStop / fault: arms hold, nothing else runs)
            judge is not None and judge.close()
            run.close()
            return "stopped", {"why": f"开局回 HOME 时停止：{type(ex).__name__}: {ex}", "verdict": None, "verdict_by": "none"}
        sess.obs = world.observe()
        sess.last_cmd = F.to_sim(sess.obs.q)
        sess.last_cmd[list(F.GRIPS)] = 1.0
        sess.start_q_raw = sess.obs.q.copy()
        err2 = float(np.degrees(np.abs((sess.obs.q - ZC.home_raw())[np.r_[0:6, 7:13]]).max()))
        trial.event("auto_home_done", err_deg=round(err2, 2), steps=hr.get("steps"))
        print(f"  已回 HOME（离 HOME {err2:.1f}°）", flush=True)
    rec = None
    if record_wanted(card) and not ctx.fake:
        rec = start_recording(ctx.zs_dir.parent, str(card.get("layout") or "carry"))
    res = {}
    try:
        giver = p.get("giver")
        router = Router(sess, gate, card.get("stop_after"), p.get("start_at"), None if giver is None else ("left", "right").index(giver))
        res = router.run()
        keys.quit.clear()
        keys.pause.clear()
        print(f"结果：{res['outcome']}" + (f"（{res.get('fail_stage')}: {res.get('why')}）" if res.get("why") else "") + f"，{res['steps']} 步", flush=True)
        trial.event("stage_result", stage=res.get("fail_stage") or card.get("stop_after") or "a4", result=res.get("outcome"),
                    why=res.get("why"), steps=res.get("steps"))
        if pack is not None:
            pack.on_event(res.get("fail_stage") or "end", "result", {"outcome": res.get("outcome"), "why": res.get("why")})
        res["finish"] = finish(sess, res, world.ask, judge)     # world.ask: an answer clears stale q / space (T040)
    finally:
        if rec is not None:
            res["video"] = stop_recording(rec)
            run.event("video", **res["video"])
        if pack is not None:
            for r in pack.drain_log():
                trial.event("skill_log", detail=r)
            res["skills"] = pack.record()
        res.update(layout=card.get("layout"), run_dir=str(run.dir), kpnet=kp)
        run.write_json("RESULT.json", res)
        run.event("end", outcome=res.get("outcome"), verdict=(res.get("finish") or {}).get("verdict"))
        run.close()
    verdict = (res.get("finish") or {}).get("verdict")
    det = {k: res.get(k) for k in ("outcome", "fail_stage", "why", "steps", "seconds", "lock", "key_flip", "turned_deg")}
    det.update(verdict=verdict, verdict_by=(res.get("finish") or {}).get("verdict_by", "operator"), ik_dir=str(run.dir),
               home=(res.get("finish") or {}).get("home"))
    if judge is not None:
        det["astra"] = judge.summary()
        print(judge.summary(), flush=True)
        judge.close()
    out = res.get("outcome", "error")
    return ("ok" if out == "completed" or str(out).startswith("stopped_after") else out), det
