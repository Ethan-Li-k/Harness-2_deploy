"""InsertKey on the real arms (T024). Entry: bash robodojo/insertkey_run.sh

    bash robodojo/insertkey_run.sh --plan                      # no robot: stages, components, gstkc switches
    bash robodojo/insertkey_run.sh --preflight                 # read-only: EVA, node, HOME, students, KPNet, calib, placements
    bash robodojo/insertkey_run.sh --dry-run --placement P     # no motion: perceive, reach check, one A2 / A3 inference, KPNet
    bash robodojo/insertkey_run.sh --placement P [--stop-after a2] [--start-at carry --giver right]   # MOVES (E-stop!)
    bash robodojo/insertkey_run.sh --grip-calib [--arm left|right|both]    # MOVES THE GRIPPERS ONLY: scale calibration
    options: --config FILE, --set section.key=value (repeatable), --limit N

--stop-after perceive|plan|settle|a2|a3|carry|a4 and --start-at carry are the staged acceptance of deploy_real.md §5.1
(S2: --stop-after a2; S3: --stop-after a3; S4/S5: --start-at carry with the key put into the receiver by hand).
Keys while the arms move: space pause (c continue / q end), q end. Before each stage (run.confirm_each_stage): y / q.
T029 --judge astra|human (default configs/astra_judge.yaml): the questions the operator used to answer (before each
stage, A2 "key in hand?", opening a closed gripper on a retreat, the verdict, going back) go to the Astra referee
first; while it thinks the option keys answer instead, space = do not wait; a moving answer is shown with a countdown
(any key cancels). Putting the key in a hand, clearance stops, pauses and the gripper calibration stay with the person.
Records: robodojo/data/insertkey/<time>_<placement>/ (events.jsonl, RESULT.json, config.yaml, frames/*.jpg = what
the models saw: student inputs, A3RV / carry / A4 wrist frames -> also KPNet training material); one line per run in
robodojo/logs/insertkey_runs.jsonl."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROBODOJO = Path(__file__).resolve().parent.parent
REPO = ROBODOJO.parent
for _p in (str(ROBODOJO), str(REPO), str(REPO / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from insertkey import components as C  # noqa: E402
from insertkey import config  # noqa: E402
from insertkey import frames as F  # noqa: E402
from insertkey.router import STAGE_TITLES, STAGES, Router, finish  # noqa: E402

DEFAULT_CFG = ROBODOJO / "configs" / "insertkey.yaml"
# T032 run.flow student_first: what the referee is told at the three gates (start / carry / a4)
STUDENT_FIRST_NOTE = (
    "Flow: start -> the pi0.5 student grasps the key with the giver and hands it to the receiver in one go (no stop) -> "
    "kpnet_solve (no motion) -> carry (script: receiver brings the key above the keyhole, refining the lock with KPNet) "
    "-> a4 (script: insert and turn clockwise ~30 deg). "
    "start: y when key and lock lie on the table, both grippers are open and nobody is near the arms. "
    "carry: facts.kpnet_solution has the KPNet solution after the handover (receiver_holding, key / lock points "
    "visible in the receiver wrist camera, the keyhole fitted by KPNet vs the layout, reach = whether the pre-insert / "
    "seat poses are inside the joint limits and the clockwise turn room; ratchet_needed = true is normal, A4 then turns "
    "in several re-grips). y when the receiver holds the key, the giver has let go and reach.pre_insert_and_seat_reachable "
    "is not false; the lock is often not yet in the receiver's "
    "wrist view right after the handover, that alone is no reason for q. "
    "a4: facts.kpnet_solution.carry has the carry result (lock source: wrist_kpnet = refined by KPNet, keyway branch, "
    "which way round the key sits in the hand; joint_err_max_deg / tip_err_xy_mm = how far the arm settled from the "
    "planned pre-insert pose). carry.status 'budget' only means the arm stopped a little off its joint target: a few "
    "degrees / under about 15 mm is fine, A4 first touches the lock top and aligns with KPNet. y when the key hangs "
    "blade-down above or right next to the keyhole. q when a person is near the arms, the key is not in the receiver, "
    "or it is clearly far from the lock (several cm).")
RUNS = ROBODOJO / "logs" / "insertkey_runs.jsonl"


def load_cfg(a):
    cfg = config.load(a.config, a.set or ())
    if a.limit:
        cfg["run"]["limit"] = int(a.limit)
    if a.placement is not None:
        cfg["components"]["scene"]["placement"] = str(a.placement)
    return cfg


def plan(cfg, a):
    print(f"配置: {cfg['_path']}")
    if cfg["run"].get("flow") == "student_first":
        g = cfg["gstkc"]
        print("流程 student_first（T032）：[Astra 放行 start] 感知（不动臂）→ settle → A2 学生抓取 → A3 学生交接（中间不停"
              f"{'，左手给出不跑 A2.5' if 'left' in (g.get('a25_skip') or ()) else ''}）→ KPNet 解算（不动臂，交给 Astra）"
              "→ [Astra 放行 carry] 搬运 → [Astra 放行 a4] 插入 + 转 → 判分 → 归零")
        print(f"学生步数上限 A2 {g['a2_budget']} / A3 {g['a3_budget']}（null = 不限）；没进展时每 {g['student_ask_every']} 步问 Astra；"
              f"全程上限 {cfg['run']['limit']}")
    print("阶段（固定顺序，仿真 gstkc 路由）:" if cfg["run"].get("flow") != "student_first" else "阶段名（--stop-after 可用）:")
    for s in STAGES:
        skip = a.start_at == "carry" and s == "a2"
        print(f"  {s:<9}{'(跳过) ' if skip else ''}{STAGE_TITLES[s]}" + ("  <- --start-at：钥匙由人放进接收手" if a.start_at == "carry" and s == "a3" else "")
              + ("  <- --stop-after" if a.stop_after == s else ""))
    print("组件:")
    for slot, spec in cfg["components"].items():
        extra = {k: v for k, v in spec.items() if k in ("url", "ckpt", "url_right", "url_left", "placement", "placements")}
        print(f"  {slot:<11} {spec['impl']:<16} {extra if extra else ''}")
    g = cfg["gstkc"]
    print("gstkc 开关: " + ", ".join(f"{k}={v}" for k, v in g.items()))
    r = cfg["run"]
    print(f"预算 {r['limit']} 仿真步；真机每步 {0.04 * r['slow']:.2f} s（slow {r['slow']}）；阶段前确认 {r['confirm_each_stage']}")
    kpc = cfg["components"]["kpnet"]
    if kpc["impl"] == "placeholder":
        print("注意：kpnet = placeholder：A3RV 直接放行，搬运用名义抓取 + A1 锁位，A4 会拒绝开始")
    elif kpc["impl"] == "http":
        print(f"KPNet: 右腕 {kpc.get('url_right')}  左腕 {kpc.get('url_left')}  要求权重 …{kpc.get('expect')}"
              "（服务：bash robodojo/ik_kp.sh up；没有 KPNet 的接收手 A4 会拒绝开始）")
    return 0


def build_components(cfg, ctx):
    comps = {}
    for slot, spec in cfg["components"].items():
        comps[slot] = C.build(slot, spec, ctx)
    return comps


def preflight(cfg, a) -> int:
    import student_rollout as sr
    rows = []

    def add(name, ok, detail=""):
        rows.append((name, ok, detail))
        print(f"{'✔' if ok else '✘'} {name}  {detail}", flush=True)

    add("EVA 没在运行", not sr.eva_running(), "（运行中会和本脚本抢同一个硬件节点）")
    calib = REPO / cfg["robot"]["calib"]
    add("标定文件", calib.is_file(), str(calib))
    world = None
    try:
        from insertkey.world import RealWorld
        world = RealWorld(cfg, None, dry=True)
        q = world.observe().q
        err = sr.home_error_deg(q)
        add("硬件节点 + 三路相机", True, f"夹爪读数 {q[6]:.2f} / {q[13]:.2f}")
        add("两臂在 HOME", err <= cfg["run"]["home_tol_deg"], f"{err:.1f} deg")
    except Exception as e:  # noqa: BLE001
        add("硬件节点 + 三路相机", False, f"{type(e).__name__}: {e}")
    ctx = C.Ctx(cfg=cfg, fk=None if world is None else world.fk, ss=F.SimStation(cfg["frames"]["sim_to_station_b"]))
    for slot in ("student_a2", "student_a3"):
        try:
            info = C.build(slot, cfg["components"][slot], ctx).ready()
            add(f"学生 {slot}", True, f"{info['trained']}")
        except Exception as e:  # noqa: BLE001
            add(f"学生 {slot}", False, f"{type(e).__name__}: {e}（bash robodojo/ik_student.sh up）")
    try:
        kp = C.build("kpnet", cfg["components"]["kpnet"], ctx)
        info = kp.ready(1)
        if info.get("ready"):
            ri = info["receivers"]["right"]
            add("KPNet 右腕", True, f"{ri.get('model')} sha256 {ri.get('sha256')}")
        else:
            add("KPNet 右腕", False, str(info.get("why") or json.dumps(info, ensure_ascii=False)[:200])
                + "（没就绪时 A4 不能跑，其余阶段可以）")
    except Exception as e:  # noqa: BLE001
        add("KPNet", False, f"{type(e).__name__}: {e}")
    try:
        sc = C.build("scene", cfg["components"]["scene"], ctx)
        add("A1 场景组件", True, f"{sc.impl_name}" + (f"，摆放表 {len(sc.table)} 个" if hasattr(sc, "table") else ""))
    except Exception as e:  # noqa: BLE001
        add("A1 场景组件", False, f"{type(e).__name__}: {e}")
    for slot in ("gripper", "exchange", "carry", "insert"):
        try:
            C.build(slot, cfg["components"][slot], ctx)
            add(f"组件 {slot}", True, cfg["components"][slot]["impl"])
        except Exception as e:  # noqa: BLE001
            add(f"组件 {slot}", False, f"{type(e).__name__}: {e}")
    if world is not None:
        world.close()
    bad = [r for r in rows if not r[1] and r[0] != "KPNet"]
    print("预检通过" if not bad else f"预检没通过: {[r[0] for r in bad]}")
    return 0 if not bad else 1


def make_session(cfg, world, out_tag, keys=None):
    from insertkey.session import RunLog, Session
    ss = F.SimStation(cfg["frames"]["sim_to_station_b"])
    run = RunLog(REPO / cfg["run"]["out"], out_tag)
    ctx = C.Ctx(cfg=cfg, fk=world.fk, ss=ss, out=run.dir)
    comps = build_components(cfg, ctx)
    sess = Session(world, cfg, comps, ctx, run)
    return sess, run


def dry_run(cfg, a) -> int:
    import numpy as np
    from insertkey import tools as T
    from insertkey.world import RealWorld
    world = RealWorld(cfg, None, dry=True)
    sess, run = make_session(cfg, world, f"dry_{cfg['components']['scene'].get('placement')}")
    try:
        print(f"记录目录: {run.dir}")
        r = T.perceive_scene(sess)
        print("perceive_scene:", {k: v for k, v in r.items()})
        if sess.side is None:
            return 1
        r = T.plan_reach(sess)
        print("plan_reach:", {k: v for k, v in r.items() if k != "pre_view"}, "| pre_view", {k: v for k, v in r["pre_view"].items() if k != "px"})
        g = cfg["gstkc"]
        print(f"真机每仿真步关节上限 {sess.step_cap:.3f} rad（max_vel {cfg['robot']['max_vel']} rad/s × {0.04 * cfg['run']['slow']:.2f} s）："
              f"A2.5 {g['fast_a25_dq']}→{sess.rate(g['fast_a25_dq']):.3f}（上限 {g['fast_a25_cap']}→{sess.scaled(g['fast_a25_cap'], g['fast_a25_dq'])} 步），"
              f"回撤 {g['a2_retreat_dq']}→{sess.rate(g['a2_retreat_dq']):.3f}，搬运 {g['fast_carry_rate']}→{sess.rate(g['fast_carry_rate']):.3f}")
        sess.G_nom = T.nominal_giver_grasp(sess)
        try:
            p = sess.c["exchange"].plan(sess, sess.G_nom[:3, 3], bool(g["fast_a25"]), 40)
            # keys differ per impl (joint_line: IK errors / margin; demo_median: target / clipped_deg / max_travel_deg)
            print(f"A2.5 交接位（{p.get('target', '仿真规范姿态在真机限位内的最近解')}）:",
                  {k: v for k, v in p.items() if k not in ("target", "giver_tcp_target")})
        except RuntimeError as e:
            print("A2.5 交接位:", e)
        for slot in ("student_a2", "student_a3"):
            st = sess.c[slot]
            if hasattr(st, "bind"):           # T030 pi05_by_giver
                st.bind(sess)
            print(f"{slot}: {st.ready()}")
            t0 = time.monotonic()
            ch = st.infer(sess.images224(), sess.world.student_state(sess.obs, sess.last_cmd, anchor=getattr(st, "anchor", None)))
            d = np.degrees(np.abs(ch[:st.exec] - sess.q_sim())[:, np.r_[F.ARM_JOINTS[0], F.ARM_JOINTS[1]]].max(axis=1))
            print(f"  推理 {1e3 * (time.monotonic() - t0):.0f} ms，块 {ch.shape}，前 {st.exec} 行离当前关节最大 {np.round(d, 1)} deg，"
                  f"夹爪 {np.round(ch[:st.exec, 6], 2)} / {np.round(ch[:st.exec, 13], 2)}")
        kp = sess.c["kpnet"]
        info = kp.ready(sess.receiver)
        if info.get("ready"):
            rgb, _ = sess.wrist(sess.receiver)
            dd = kp.detect(rgb, sess.receiver)
            print(f"KPNet detect (接收手腕，{getattr(kp, 'last_ms', 0) or 0:.0f} ms):",
                  None if dd is None else np.round(dd, 2).tolist())
            if dd is not None:
                print("  可见(>=0.5)：钥匙", int((dd[:5, 2] >= 0.5).sum()), "/ 5，锁", int((dd[5:, 2] >= 0.5).sum()), "/ 3"
                      "（dry-run 时钥匙还没到接收手，看不到属正常）")
        else:
            print("KPNet:", info)
        return 0
    finally:
        world.close()
        run.close()


def grip_calib(cfg, a) -> int:
    """Gripper scale calibration (moves the GRIPPERS only, the arms hold where they are; operator at the E-stop).
    Per arm: closed on nothing, closed on the key as the students grasp it, closed on the key crosswise. Prints the
    real_opening parameters (impl_gripper.suggest) and saves them in robodojo/data/insertkey/<time>_gripcalib/."""
    import numpy as np
    import student_rollout as sr
    from insertkey.impl_gripper import suggest
    from insertkey.session import RunLog
    from insertkey.world import RealWorld
    if sr.eva_running():
        print("EVA 在运行：先停 EVA（bash robodojo/stop_stack.sh）")
        return 2
    arms = {"left": (0,), "right": (1,), "both": (0, 1)}[a.arm]
    cases = (("empty", "两指之间什么都不放"), ("key", "把钥匙像学生抓取那样放在两指之间（平放、两指夹钥匙柄）"),
             ("wide", "把钥匙横着放在两指之间（宽的一面朝两指）"))
    run = RunLog(REPO / cfg["run"]["out"], "gripcalib")
    out = {}
    with sr.Keys() as keys:
        world = RealWorld(cfg, keys)
        try:
            def grip(arm, value, n):
                cmd = F.to_sim(world.observe().q)
                cmd[list(F.GRIPS)] = world.last[list(F.GRIPS)]
                cmd[F.GRIPS[arm]] = value
                vals = []
                for _ in range(n):
                    vals.append(float(world.step(cmd).q[F.GRIPS[arm]]))
                return vals
            for arm in arms:
                name = F.NM[arm]
                rd = {}
                for case, how in cases:
                    grip(arm, 1.0, 12)
                    k = keys.ask(f"[{name}] {how}；放好按 c 夹紧，s 跳过这一项，q 结束", "csq")
                    if k == "q":
                        raise KeyboardInterrupt
                    if k == "s":
                        continue
                    vals = grip(arm, 0.0, 25)
                    rd[case] = float(np.median(vals[-10:]))
                    print(f"  [{name}] {case}: 读数 {rd[case]:.3f}（最后 10 步 {np.round(vals[-10:], 3).tolist()}）", flush=True)
                    run.event("grip_calib", arm=name, case=case, readings=vals)
                    grip(arm, 1.0, 12)
                    if case != "empty":
                        keys.ask(f"[{name}] 把钥匙取出，按 c 继续", "c")
                out[name] = dict(readings=rd)
                if len(rd) == 3:
                    try:
                        out[name]["suggest"] = suggest(rd["empty"], rd["key"], rd["wide"], float(cfg["components"]["gripper"].get("open_min", 0.5)))
                    except ValueError as e:
                        out[name]["error"] = str(e)
        except KeyboardInterrupt:
            print("中止（两臂保持）")
        finally:
            world.close()
    run.write_json("grip_calib.json", out)
    run.close()
    for name, v in out.items():
        print(f"{name}: {v}")
        s = v.get("suggest")
        if s:
            print(f"  配置（configs/insertkey.yaml components.gripper.{name}，或每次 --set）："
                  f"--set components.gripper.{name}.hold_band=[{s['hold_band'][0]},{s['hold_band'][1]}]"
                  f" --set components.gripper.{name}.key_reading={s['key_reading']}")
    print(f"记录: {run.dir}")
    return 0


def start_recording(tag: str):
    """T032: three-camera video for this run (robodojo/cam_record.py, read-only on the node's observation stream), as
    auto_run.start_recording does for the plug runs. Returns (process, dir) or None."""
    import subprocess
    d = ROBODOJO / "data" / "videos" / f"{time.strftime('%Y%m%d_%H%M%S')}_ik_{tag}"
    (ROBODOJO / "logs").mkdir(exist_ok=True)
    cmd = ["nice", "-n", "10", sys.executable, str(ROBODOJO / "cam_record.py"), "--out", str(d), "--crf", "14", "--preset", "faster"]
    p = subprocess.Popen(cmd, cwd=str(REPO), stdin=subprocess.DEVNULL, stdout=open(ROBODOJO / "logs" / "cam_record.txt", "a"),
                         stderr=subprocess.STDOUT, start_new_session=True)     # own session: Ctrl-C stays with the arms
    for _ in range(60):
        if (d / "3cams.mp4").exists() or p.poll() is not None:
            break
        time.sleep(0.1)
    if p.poll() is not None:
        print(f"\033[1;31m录像没起来（退出码 {p.returncode}，看 robodojo/logs/cam_record.txt），这局不录。\033[0m", flush=True)
        return None
    print(f"\033[1;31m● 录像中\033[0m {d}（相机网页 http://<franka>:8090 顶部会显示录制中）", flush=True)
    return p, d


def stop_recording(rec) -> dict:
    import signal
    import subprocess
    p, d = rec
    p.send_signal(signal.SIGINT)
    try:
        p.wait(90)
    except subprocess.TimeoutExpired:
        p.terminate()
        p.wait(10)
    try:
        info = json.loads((d / "info.json").read_text())
    except (OSError, ValueError):
        info = {}
    print(f"录像已保存: {d / '3cams.mp4'}（{info.get('duration_s')} s，补帧 {info.get('filled_frames')}）"
          + ("" if p.returncode == 0 else f"，录像程序退出码 {p.returncode}"), flush=True)
    return dict(dir=str(d), file=str(d / "3cams.mp4"), duration_s=info.get("duration_s"), ok=p.returncode == 0)


def real_run(cfg, a) -> int:
    import student_rollout as sr
    from insertkey.router import Router
    from insertkey.world import RealWorld
    if sr.eva_running():
        print("EVA 在运行：它和本脚本控制同一个硬件节点。先停 EVA（bash robodojo/stop_stack.sh）")
        return 2
    sc = cfg["components"]["scene"]
    if sc["impl"] == "manual_layout" and sc.get("placement") is None:
        sc["placement"] = input("摆放编号（configs/insertkey_placements.yaml）: ").strip()
    import astra_judge
    try:                                   # T029: the referee; its Codex app-server starts in the background now
        judge = astra_judge.Judge(astra_judge.load_cfg(mode=a.judge), task="insertkey").warm()
    except astra_judge.ConfigError as e:
        print(f"配置错误: {e}")
        return 2
    try:
        return _real_run(cfg, a, sr, Router, RealWorld, sc, judge)
    finally:
        if judge.stats["n"]:
            print(judge.summary())
        judge.close()


def _real_run(cfg, a, sr, Router, RealWorld, sc, judge) -> int:
    with sr.Keys() as keys:
        world = RealWorld(cfg, keys)
        err = sr.home_error_deg(world.observe().q)
        if err > cfg["run"]["home_tol_deg"]:
            print(f"两臂离 HOME {err:.1f} deg（> {cfg['run']['home_tol_deg']}）：先用 EVA 回 HOME")
            world.close()
            return 2
        want = a.record                    # T032: record like the plug runs (r = record and start)
        if want == "ask":
            k = keys.ask("开始本局：r 录制并开始 / s 开始（不录制）/ q 退出", "rsq")
            if k == "q":
                world.close()
                return 0
            want = "yes" if k == "r" else "no"
        rec = start_recording(str(sc.get("placement"))) if want == "yes" else None
        try:
            return _real_run_body(cfg, a, sr, Router, world, sc, judge, keys, rec)
        finally:
            if rec is not None and rec[0].poll() is None:
                stop_recording(rec)


def _real_run_body(cfg, a, sr, Router, world, sc, judge, keys, rec) -> int:
    if True:
        sess, run = make_session(cfg, world, f"{sc.get('placement')}", keys)
        for slot in ("student_a2", "student_a3"):
            sess.c[slot].ready()
            sess.c[slot].new_episode(str(sc.get("placement")))
        (run.dir / "config.yaml").write_text(config.dump(cfg), encoding="utf-8")
        run.event("start", argv=sys.argv, placement=sc.get("placement"),
                  components={k: v.impl_name for k, v in sess.c.items()}, kpnet=sess.c["kpnet"].ready())
        print(f"记录目录: {run.dir}")
        judge.out = run.dir / "judge"
        judge.grab = lambda: {c: world.node.image_obs(c)[0] for c in ("cam_high", "cam_left_wrist", "cam_right_wrist")}
        sess.judge = judge
        print(f"Astra 裁判：{judge.status()}（configs/astra_judge.yaml；它思考时按选项键 = 你来答，空格 = 不等它；"
              f"会动臂的回答倒数 {judge.cfg['veto_s']:g} s，按任意键取消）", flush=True)
        prev = {"stage": None}

        def gate(stage, info):
            if not cfg["run"]["confirm_each_stage"]:
                return "y"
            q = f"  开始 [{stage}]？y 执行 / h 结束本局并两臂归零 / q 结束本局（两臂保持）"
            k = judge.ask("next_stage", f"开始 [{stage}] {STAGE_TITLES.get(stage, stage)}？", [("y", "执行"), ("q", "结束本局")],
                          operator_only=[("h", "结束本局并两臂归零（张爪、抬起、回开始位姿）")],
                          facts=dict(sess.judge_facts(), next_stage=stage, info=info, previous_stage=prev["stage"],
                                     placement=sc.get("placement")),
                          moves="y", safe="q", keys=keys, human=lambda: keys.ask(q, "yhq"),
                          note=(STUDENT_FIRST_NOTE if cfg["run"].get("flow") == "student_first" else
                                "Stages: perceive (look at key and lock), plan, settle (arms to the start pose), a2 (giver "
                                "grasps and lifts the key), a3 (handover to the receiver), carry (receiver brings the key "
                                "above the lock), a4 (insert and turn). Answer y when the scene allows the next stage: the "
                                "previous stage's result is visible (e.g. before a3 the giver holds the key in the air; "
                                "before carry the receiver holds it) and nobody is near the arms. Otherwise q."))
            prev["stage"] = stage
            return k

        router = Router(sess, gate, a.stop_after, a.start_at, None if a.giver is None else ("left", "right").index(a.giver))
        res = router.run()
        keys.quit.clear()
        keys.pause.clear()
        print(f"结果: {res['outcome']}" + (f"（{res.get('fail_stage')}: {res.get('why')}）" if res.get("why") else "") + f"，{res['steps']} 步")
        res["finish"] = finish(sess, res, keys.ask, judge)
        if rec is not None:                # the video covers the run and the homing
            res["video"] = stop_recording(rec)
            run.event("video", **res["video"])
        res.update(placement=sc.get("placement"), components={k: v.impl_name for k, v in sess.c.items()}, run_dir=str(run.dir))
        run.write_json("RESULT.json", res)
        run.event("end", outcome=res["outcome"], verdict=res["finish"].get("verdict"))
        RUNS.parent.mkdir(parents=True, exist_ok=True)
        with open(RUNS, "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(t=time.strftime("%Y-%m-%d %H:%M:%S"), placement=sc.get("placement"), outcome=res["outcome"],
                                    fail_stage=res.get("fail_stage"), why=res.get("why"), steps=res["steps"],
                                    verdict=res["finish"].get("verdict"), run_dir=str(run.dir)), ensure_ascii=False) + "\n")
        world.close()
        run.close()
        import run_report                  # T029: REPORT.md in the run folder (scripts + md5, timeline, referee, problems)
        run_report.write(run.dir, "insertkey", res, judge=judge)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CFG))
    ap.add_argument("--set", action="append", metavar="section.key=value")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--record", choices=("ask", "yes", "no"), default="ask",
                    help="T032: three-camera video of the run (robodojo/data/videos/<time>_ik_<placement>/3cams.mp4); "
                         "ask = before the run: r record and start / s start without / q quit")
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--placement")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--stop-after", choices=STAGES)
    ap.add_argument("--start-at", choices=("carry",))
    ap.add_argument("--giver", choices=("left", "right"), help="--start-at carry: which hand would have given the key")
    ap.add_argument("--grip-calib", action="store_true", help="gripper scale calibration (moves the grippers only)")
    ap.add_argument("--arm", choices=("left", "right", "both"), default="both", help="--grip-calib: which gripper(s)")
    ap.add_argument("--judge", choices=("astra", "human"), default=None,
                    help="T029: who answers the operator questions (default configs/astra_judge.yaml judge.mode)")
    a = ap.parse_args(argv)
    try:
        cfg = load_cfg(a)
    except C.ConfigError as e:
        print(f"配置错误: {e}")
        return 2
    if a.plan:
        return plan(cfg, a)
    if a.preflight:
        return preflight(cfg, a)
    if a.dry_run:
        return dry_run(cfg, a)
    if a.grip_calib:
        return grip_calib(cfg, a)
    if a.start_at and not a.giver:
        print("--start-at carry 需要 --giver left|right")
        return 2
    return real_run(cfg, a)


if __name__ == "__main__":
    sys.exit(main())
