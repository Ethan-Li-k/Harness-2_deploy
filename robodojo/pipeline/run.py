"""plug_in_charger on the real arms, fixed stage machine (T022). Entry: bash robodojo/pipeline_run.sh

    bash robodojo/pipeline_run.sh --plan [--layout L]   # no robot: print the stage sequence and the components
    bash robodojo/pipeline_run.sh --preflight [...]     # read-only: services, node, HOME, configs, Astra files / login
    bash robodojo/pipeline_run.sh --check-agent         # Codex handshake with the S4-S6 tool list (no turn, no arm)
    bash robodojo/pipeline_run.sh --lock-check --layout L  # no motion: lock the strip with the inserting wrist (arms at HOME)
    bash robodojo/pipeline_run.sh [--layout L] [--insert astra|kp_insert]   # MOVES (operator at the E-stop)

L = opposite (charger right, strip left) / mirror (charger left, strip right) / same_left / same_right; default
configs/pipeline.yaml pipeline.layout. The operator only: starts each run (r record / s / q), answers when a stage
did not reach its milestone (r retry / c continue / e end), grades when the executor did not, and decides about
going home. Keys while the arms are driven in-process: space / q stop, h stop and home afterwards, g success (S4-S6).

Records: robodojo/data/pipeline/<time>_<layout>_run<N>/ (events.jsonl stage by stage, config.json, summary.json,
student/ the student blocks, astra/ the Codex events and observations); one line per run in
robodojo/logs/pipeline_runs.jsonl; the dialogue in robodojo/logs/pipeline_<time>.txt.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

ROBODOJO = Path(__file__).resolve().parent.parent
REPO = ROBODOJO.parent
for _p in (str(ROBODOJO), str(REPO), str(REPO / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pipeline import components, config, layouts  # noqa: E402
from pipeline.core import CONTINUE, END, RETRY, StateMachine  # noqa: E402
import astra_judge  # noqa: E402  (T029: Astra referee for the questions the operator used to answer)

RUNS = ROBODOJO / "logs" / "pipeline_runs.jsonl"
KINDS = ("student", "kpnet", "insert", "relocate")
INS_TXT = {"astra": "Astra 接管", "kp_insert": "脚本 + KPNet"}


def load_cfg(a) -> dict:
    cfg = config.load()
    if a.layout:
        cfg["pipeline"]["layout"] = a.layout
    if a.insert and a.insert != cfg["components"]["insert"]["impl"]:
        cfg["components"]["insert"] = dict(config.DEFAULTS["components"]["insert"]) if a.insert == "astra" else {"impl": a.insert}
    return cfg


KP_UP = {"left": "bash robodojo/sim2real_run.sh up", "right": "bash robodojo/kp_right.sh up",
         "mirror": "bash robodojo/mirror_kp.sh up"}


def print_plan(cfg: dict):
    layout = cfg["pipeline"]["layout"]
    stages, final = layouts.plan(layout, cfg)
    n = needs(cfg)
    print(f"布局 {layout}：{layouts.TEXT[layout]}")
    print(f"模式 l2r_mode = {layouts.mode(cfg)}；世界: {', '.join(n['used'])}；插入: {n['insert_world']} 世界的"
          f"{('左', '右')[n['insert_arm']]}臂，KPNet {n['kp_key']} 实例（{n['kp_url']}）")
    print("阶段（固定顺序）:")
    for i, s in enumerate(stages, 1):
        print(f"  {i:2d}. {s.describe()}")
    for s in final:
        print(f"  末尾 {s.describe()}")
    print("组件:")
    for k in KINDS:
        sec = comp_spec(cfg, k)                # T030: the section this layout actually uses (by_layout resolved)
        print(f"  {k:<8} {sec['impl']:<16} {json.dumps({x: v for x, v in sec.items() if x != 'impl'}, ensure_ascii=False)}")
    caps = ", ".join(f"{k} {v if v else '不限'}" for k, v in cfg["pipeline"]["student_caps"].items())
    ins = comp_spec(cfg, "insert")
    wall = (f"；S4-S6 Astra 墙钟上限 {ins.get('wall_s') or '不限'}" + (" s" if ins.get("wall_s") else "")) if ins["impl"] == "astra" else ""
    print(f"学生阶段步数上限 {caps}{wall}；giver_away {cfg['pipeline']['giver_away']}")
    right_ins = n["insert_world"] == "mirror" or n["insert_arm"] == 1
    print(f"配置: {config.PATH}（本框架）；configs/real_run.yaml（学生约束、录像、回零速度"
          + ("" if right_ins else "、插入偏置 kp_insert.target_shift_mm、回零顺序") + "）"
          + ("；configs/mirror_run.yaml（右手插：插入偏置 target_shift_real_mm、target_socket、回零顺序）" if right_ins else "")
          + ("；configs/sameside_run.yaml（R 搬运）" if layout.startswith("same") else ""))


def comp_spec(cfg: dict, k: str) -> dict:
    """T030: components.<k>.by_layout {<layout>: {impl ...}, default: {impl ...}} picks the section of the current
    layout (the real-data student only has right-grasp demos -> opposite; the other layouts keep the sim student)."""
    sec = cfg["components"][k]
    bl = sec.get("by_layout")
    if not bl:
        return sec
    sub = bl.get(cfg["pipeline"]["layout"], bl.get("default"))
    if not isinstance(sub, dict) or not sub.get("impl"):
        raise config.ConfigError(f"components.{k}.by_layout 没有布局 {cfg['pipeline']['layout']} 也没有 default（要写 impl）")
    return sub


def build_components(cfg: dict) -> dict:
    return {k: components.build(k, comp_spec(cfg, k)) for k in KINDS}


def robot_modules():
    """Import the existing scripts (sameside_run imports mirror_run -> auto_run -> real_run) and point the dialogue
    log at this run's file (each of them sets real_run.LOGF on import)."""
    import astra_run  # noqa: F401  (puts ~/Robodojo/ref/repo/PhysRSI-Eval-code on sys.path, stubs msgpack)
    import sameside_run  # noqa: F401
    import real_run as rr
    rr.LOGF = ROBODOJO / "logs" / f"pipeline_{time.strftime('%Y%m%d_%H%M%S')}.txt"
    return rr


def _port(url: str) -> int:
    from urllib.parse import urlparse
    return int(urlparse(url).port or 80)


def needs(cfg: dict) -> dict:
    from pipeline import worlds
    layout = cfg["pipeline"]["layout"]
    tw, ta = layouts.target(layout, cfg)
    used = layouts.worlds_used(layout, cfg)
    key = worlds.make(tw).kp_key(ta)
    kp_url = cfg["components"]["kpnet"].get(f"url_{key}")
    return dict(used=used, insert_world=tw, insert_arm=ta, kp_key=key, kp_url=kp_url, mirror="mirror" in used,
                student_port=_port(comp_spec(cfg, "student").get("url", "http://127.0.0.1:26520/")),
                kp_port=_port(kp_url) if kp_url else None)


def preflight(cfg: dict, comps: dict, rr) -> list[str]:
    import mirror_run as mrn
    import sameside_run as ss
    import student_rollout as sr
    from pipeline import worlds
    n = needs(cfg)
    bad = []
    rr.reload_cfg()
    if rr.CFG_ERR:
        bad.append(f"configs/real_run.yaml: {rr.CFG_ERR}")
    try:
        if n["mirror"] or n["insert_arm"] == 1:
            mrn.mcfg()
        if cfg["pipeline"]["layout"].startswith("same"):
            ss.scfg()
    except rr.run_config.ConfigError as e:
        bad.append(str(e))
    if sr.eva_running():
        bad.append("EVA 客户端在运行（会和本脚本抢着发指令）：bash robodojo/stop_stack.sh")
    rb = rr.robot()
    if not rb or not rb.get("node"):
        bad.append("读不到硬件节点（bash robodojo/sim2real_run.sh up）")
    else:
        if rb["fault"]:
            bad.append(f"硬件故障: {rb['fault']}")
        he = mrn.home_errors(rb)
        print(f"两臂离真实 HOME {he['real']:.1f} 度，离镜像 HOME {he['mirror']:.1f} 度；夹爪 左 {rb['grip_l']:.2f} / 右 {rb['grip_r']:.2f}")
    if not rr.service(n["student_port"]):
        up = "bash robodojo/sim2real_run.sh up" if n["student_port"] == 26520 else "bash robodojo/plug_student_ft.sh up"
        bad.append(f"学生服务没起来（127.0.0.1:{n['student_port']}）：{up}")
    if n["kp_port"] and not rr.service(n["kp_port"]):
        bad.append(f"KPNet {n['kp_key']} 实例（127.0.0.1:{n['kp_port']}）没起来：{KP_UP[n['kp_key']]}")
    for w in n["used"]:
        if not worlds.make(w).calib.is_file():
            bad.append(f"缺标定: {worlds.make(w).calib}")
    if cfg["pipeline"]["layout"].startswith("same") and not (ROBODOJO / "relocate.py").is_file():
        bad.append("缺 robodojo/relocate.py（T021）")
    for k in KINDS:
        f = getattr(comps[k], "preflight", None)
        if f:
            bad += [f"{k}: {x}" for x in f()]
    if rr.service(n["student_port"]):
        msg = student_latency(cfg, comps["student"])
        if msg:
            bad.append(msg)
    return bad


def student_latency(cfg: dict, student) -> str | None:
    """T030 (11-14): one request of the real size (3 x 224 x 224 x 3 uint8 + state, ~440 KB) to the student, as each
    block sends it. The stages run synchronous chunks: the arms hold still while the student infers, then 5 rows
    (0.6 s at slow 3) run. On 11-14 the franka uplink (USB NIC behind a 12M hub) lost 20-30 % of full-size packets,
    one request took 5-26 s through the tunnel (0.07-0.13 s on lzk5090 itself) and S1-S3 moved in jerks."""
    import numpy as np
    lim = cfg["pipeline"].get("student_max_latency_s")
    img = np.random.default_rng(0).integers(0, 255, (3, 224, 224, 3), dtype=np.uint8)
    ts = []
    for _ in range(2):
        t0 = time.monotonic()
        try:
            student.infer(img, np.zeros(14))
        except Exception as e:  # noqa: BLE001
            return f"学生服务推理失败：{type(e).__name__}: {e}"
        ts.append(time.monotonic() - t0)
    best = min(ts)
    print(f"学生推理往返 {', '.join(f'{t:.2f}' for t in ts)} s（每块执行 5 行约 0.6 s；上限 {lim} s）", flush=True)
    if lim and best > float(lim):
        return (f"学生推理往返 {best:.1f} s > {lim} s：手臂每动 0.6 s 要停 {best:.1f} s 等下一块，会一卡一卡。"
                f"模型在 lzk5090 本机约 0.1 s，慢在 franka 的网络：检查 franka 网卡（11-14 是 USB 网卡挂在 12M 集线器上，"
                f"大包丢 20-30 %），把网线插主板网口 eno1 或把 USB 网卡直插主板蓝色 USB3 口。"
                f"确实要先跑：configs/pipeline.yaml 的 pipeline.student_max_latency_s 改大或设 null")
    return None


def bring_up(cfg: dict, rr) -> bool:
    import mirror_run as mrn
    import student_rollout as sr
    n = needs(cfg)
    while True:
        rr.reload_cfg()
        rb = rr.robot()
        sv = {"硬件节点": bool(rb and rb.get("node")), "学生服务": rr.service(n["student_port"])}
        kpname = f"KPNet {n['kp_key']}"
        if n["kp_port"]:
            sv[kpname] = rr.service(n["kp_port"])
        if all(sv.values()):
            break
        print("服务: " + "，".join(f"{k} {'就绪' if v else '没起来'}" for k, v in sv.items()))
        k = rr.ask("要拉起服务吗？硬件节点没在运行时会被启动，启动时不在零位的臂会自动慢速回零（人站在急停旁）。",
                   [("y", "拉起服务"), ("q", "退出")], None)
        if k == "q":
            return False
        if not (sv["硬件节点"] and (sv["学生服务"] or n["student_port"] != 26520)) or (n["kp_key"] == "left" and not sv.get(kpname, True)):
            rr.run(["bash", ROBODOJO / "sim2real_run.sh", "up"], "拉起服务")
        if n["student_port"] != 26520 and not rr.service(n["student_port"]):
            rr.run(["bash", ROBODOJO / "plug_student_ft.sh", "up"], "拉起真机微调学生服务（T030）")
        if n["kp_key"] == "right" and not rr.service(n["kp_port"]):
            rr.run(["bash", ROBODOJO / "kp_right.sh", "up"], "拉起 KPNet 右腕实例")
        if n["kp_key"] == "mirror" and not rr.service(n["kp_port"]):
            rr.run(["bash", ROBODOJO / "mirror_kp.sh", "up"], "拉起 KPNet 镜像实例")
    if sr.eva_running():
        if rr.ask("EVA 在运行，会和本脚本抢着给机械臂发指令。", [("s", "停掉 EVA"), ("q", "退出")], None) == "q":
            return False
        rr.run(["bash", ROBODOJO / "stop_stack.sh"], "停 EVA")
    if n["mirror"] and not mrn.shim_up():
        mc = mrn.mcfg()
        if not mrn.start_shim(float(mc["plane_z_m"]), bool(mc["wrist_gray_world"])):
            print("\033[1;31m镜像中转没起来（看 robodojo/logs/mirror_shim.txt），不能开始。\033[0m")
            return False
    return True


def check_agent(cfg: dict, comps: dict) -> int:
    ins = comps["insert"]
    if ins.impl_name != "astra":
        print(f"components.insert 是 {ins.impl_name}，不是 astra：没有可握手的模型")
        return 2
    import astra_run as A
    from physrsi_eval.agent import CodexAgent
    AstraHost, P = A.make_host_class()
    system = A.codex_system(Path(ins.system_file), ins.codex_binary)
    prompt, tools = ins.tools(P)
    d = ROBODOJO / "data" / "pipeline" / ("check_" + time.strftime("%Y%m%d_%H%M%S"))
    agent = CodexAgent(system, d / "agent")
    try:
        agent.start_thread(tools)
        r = json.loads((d / "agent" / "thread-start.json").read_text())
        print(f"握手成功: thread {agent.thread_id} | model {r.get('model')} | effort {r.get('reasoningEffort')} | "
              f"codex {system.get('codex_version')} | 工具 {[t['name'] for t in tools]}")
    finally:
        agent.close()
    return 0


def banner(rr):
    def f(t: str):
        print(f"\n\033[1;36m{t}\033[0m", flush=True)
        rr.log(t, echo=False)
    return f


GRIP_NOTE = "gripper reading 1.0 = open, about 0.4 = closed on the charger, about 0 = closed on nothing"


def grips(rb) -> dict:
    """Gripper readings for the referee's facts (real arms)."""
    if not rb or not rb.get("node"):
        return {}
    return dict(left_gripper=round(float(rb["grip_l"]), 2), right_gripper=round(float(rb["grip_r"]), 2), gripper_scale=GRIP_NOTE,
                left_arm_from_home_deg=round(float(rb["left_err"]), 1), right_arm_from_home_deg=round(float(rb["right_err"]), 1))


def closed(rb) -> bool:
    """A gripper is (partly) closed: opening it may drop what it holds."""
    return bool(rb and rb.get("node") and min(float(rb["grip_l"]), float(rb["grip_r"])) < 0.9)


def judge_cams(judge):
    """The referee's cameras: a read-only node link on the real arms (no action port), opened on first use."""
    import student_rollout as sr
    st: dict = {}

    def grab():
        if "n" not in st:
            st["n"] = sr.NodeLink("tcp://127.0.0.1:5555", None)
            st["n"].wait_ready(3.0)
        _, _, images = st["n"].wait_fresh(time.monotonic() - 0.005, 0.5)
        return {c: images[c] for c in sr.CAMS if c in images}

    judge.grab = grab
    return st


def one_run(n: int, record: bool, cfg: dict, base: dict, rr, judge=None) -> dict | None:
    judge = judge or astra_judge.Judge(mode="human", task="plug")
    import astra_run as A
    import auto_run as ar
    import mirror_run as mrn
    from pipeline.stages import RunContext
    layout = cfg["pipeline"]["layout"]
    nd = needs(cfg)
    rr.reload_cfg()
    comps = build_components(cfg)
    bad = [b for b in preflight(cfg, comps, rr) if not b.startswith("EVA")]
    if bad:
        print("\033[1;31m不开始:\n  " + "\n  ".join(bad) + "\033[0m")
        return None
    rb = rr.robot()
    if nd["mirror"] and not mrn.shim_up():
        mc = mrn.mcfg()
        if not mrn.start_shim(float(mc["plane_z_m"]), bool(mc["wrist_gray_world"])):
            print("\033[1;31m镜像中转没在运行，不开始。\033[0m")
            return None
    he = mrn.home_errors(rb)
    if min(he.values()) > rr.HOME_TOL:
        q = f"两臂不在 HOME（离真实 HOME {he['real']:.1f} 度）。"
        opts = [("h", "张开夹爪并归零，然后开始"), ("b", "取消这次")]
        k = judge.ask("home_start", q, opts, facts=dict(layout=layout, **grips(rb)), moves="h", safe="b",
                      need_operator="h" if closed(rb) else "", human=lambda: rr.ask(q, opts, None),
                      note="Both arms must reach home before a run starts. h opens both grippers first: anything they "
                           "hold falls. Choose b if a person is near the arms.")
        if k == "b" or ar.go_home("open") != 0:
            return None
        rb = rr.robot() or rb
        he = mrn.home_errors(rb)
        if min(he.values()) > rr.HOME_TOL:
            print("\033[1;31m两臂没回到 HOME，这次不做。\033[0m")
            return None
    run_dir = config.robodojo_path(cfg["pipeline"]["data_dir"]) / f"{time.strftime('%Y%m%d_%H%M%S')}_{layout}_run{n}"
    run_dir.mkdir(parents=True, exist_ok=True)
    ev = open(run_dir / "events.jsonl", "a")
    lk = threading.Lock()

    def log(kind, **f):
        import numpy as np
        f = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in f.items()}
        with lk:
            ev.write(json.dumps(dict(t=time.time(), kind=kind, **f), ensure_ascii=False, default=str) + "\n")
            ev.flush()

    s_args, s_cli = A.student_args()
    if getattr(comps["student"], "anchor", None):          # T030: per-student anchor (real-data student: measured)
        s_args.anchor = comps["student"].anchor
        s_cli = list(s_cli) + ["--anchor", s_args.anchor]
    comps.update(kin=base["kin"], limits=base["limits"], student_args=s_args)
    log("student", info=comps["student"].ready(), cli=s_cli)
    (run_dir / "config.json").write_text(json.dumps(dict(cfg=cfg, layout=layout, student_cli=s_cli, student_args=vars(s_args),
                                                         impl={k: comps[k].impl_name for k in KINDS}),
                                                    ensure_ascii=False, indent=1, default=str))
    rc = RunContext(cfg, layout, run_dir, n, record, log, A.Flags(), comps, target=layouts.target(layout, cfg))
    rc.judge = judge                       # T029: Finish asks the referee for grading / going home
    judge.out = run_dir / "judge"
    stages, final = layouts.plan(layout, cfg)

    def decide(st, res) -> str:
        nxt = (res.info or {}).get("next")
        if st.key == "S456" and nxt in ("retry", "reset"):   # T031: already decided by Astra right after its S4-S6 turn
            log("decision_from_insert_judge", stage=st.key, next=nxt)
            return RETRY if nxt == "retry" else END
        q = f"[{st.key}] {st.title} 没完成：{res.note or res.status}。臂保持在原地。"
        opts = [("r", "重试本阶段"), ("c", "继续下一阶段"), ("e", "结束本局（之后问是否回零）")]
        info = {k: v for k, v in (res.info or {}).items() if k in ("result", "reached", "steps", "cap", "giver", "seconds",
                                                                 "kp_result", "inserted", "exit_code")}
        k = judge.ask("stage_failed", q, opts, facts=dict(layout=layout, stage=st.key, stage_title=st.title, status=res.status,
                                                         note=res.note, info=info, done_before=[t for t in rc.results],
                                                         **grips(rr.robot())),
                      moves="rc", safe="e", cap=("r", st.key), human=lambda: rr.ask(q, opts, None),
                      note="r runs the same stage again from where the arms are now; c skips to the next stage (only "
                           "sensible when the stage's goal is visibly reached, e.g. the charger is held as the next stage "
                           "needs); e ends the run. S1 = grasp the charger and lift it; S2 = carry it to the handover "
                           "point; S3 = hand it over to the other hand; S456 = carry, align, insert, release.")
        log("judge", stage=st.key, decision="stage_failed", choice=k)
        return {"r": RETRY, "c": CONTINUE, "e": END}[k]

    machine = StateMachine(stages, final, decide, log, announce=banner(rr))
    try:
        out = machine.run(rc)
    finally:
        rc.close()
        ev.close()
    summary = dict(t=time.strftime("%F %H:%M:%S"), run=n, layout=layout, dir=str(run_dir),
                   impl={k: comps[k].impl_name for k in KINDS}, outcome=out["outcome"], stopped_at=out["stopped_at"],
                   success=rc.success, stages=[dict(stage=t["stage"], attempt=t["attempt"], status=t["status"], note=t["note"])
                                               for t in out["trace"]], video=rc.video)
    (run_dir / "summary.json").write_text(json.dumps(dict(summary, trace=out["trace"]), ensure_ascii=False, indent=1, default=str))
    RUNS.parent.mkdir(exist_ok=True)
    with open(RUNS, "a") as f:
        f.write(json.dumps(summary, ensure_ascii=False, default=str) + "\n")
    rr.log(f"第 {n} 次（{layout}）: {out['outcome']}" + (f"，停在 {out['stopped_at']}" if out["stopped_at"] else "")
           + f" | 成功 {rc.success} | {run_dir}")
    import run_report                      # T029: REPORT.md in the run folder (scripts + md5, timeline, referee, problems)
    rep = run_report.write(run_dir, "pipeline", dict(summary, trace=out["trace"]), judge=judge)
    if rep:
        rr.log(f"测试日志: {rep}", echo=False)
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layout", choices=config.LAYOUTS, default=None)
    ap.add_argument("--insert", choices=sorted(components.IMPLS["insert"]), default=None,
                    help="S4-S6 executor (default: configs/pipeline.yaml components.insert.impl)")
    ap.add_argument("--plan", action="store_true", help="print the stage sequence and components, no robot")
    ap.add_argument("--preflight", action="store_true", help="read-only checks, no motion")
    ap.add_argument("--check-agent", action="store_true", help="Codex handshake with the S4-S6 tools (no turn, no arm)")
    ap.add_argument("--lock-check", action="store_true",
                    help="no motion: lock the strip with the inserting hand's wrist (arms at HOME), print the target socket")
    ap.add_argument("--record", choices=("ask", "yes", "no"), default="ask")
    ap.add_argument("--no-cams", action="store_true")
    ap.add_argument("--judge", choices=("astra", "human"), default=None,
                    help="T029: who answers the operator questions (default configs/astra_judge.yaml judge.mode)")
    a = ap.parse_args(argv)
    try:
        cfg = load_cfg(a)
    except config.ConfigError as e:
        print(f"\033[1;31m{e}\033[0m")
        return 2
    if a.plan:
        print_plan(cfg)
        return 0
    os.chdir(REPO)
    rr = robot_modules()
    comps = build_components(cfg)
    if a.check_agent:
        return check_agent(cfg, comps)
    print_plan(cfg)
    if a.preflight:
        bad = preflight(cfg, comps, rr)
        print("预检: " + ("通过" if not bad else "没通过\n  " + "\n  ".join(bad)))
        return 0 if not bad else 2
    if a.lock_check:
        # no motion: lock the strip with the inserting hand's wrist (arms at HOME), print where the target socket is
        import numpy as np
        from pipeline import worlds
        n = needs(cfg)
        if n["mirror"]:
            print("l2r_mode: mirror_world 时用 bash robodojo/mirror_run.sh --check")
            return 2
        W = worlds.make(n["insert_world"])
        if not W.lock_strip(n["insert_arm"], n["kp_url"]):
            return 1
        T = np.asarray(W.strip_T(n["insert_arm"]), float)
        shift = W.target_shift_mm(n["insert_arm"]) / 1000.0
        seat = T[:3, 3] + 0.021 * T[:3, 0]
        print(f"锁定文件 {W.strip_file(n['insert_arm'])}；右数第二片中心 x {seat[0]:.3f} / y {seat[1]:+.3f} m；"
              f"加上目标偏置后瞄准 x {seat[0] + shift[0]:.3f} / y {seat[1] + shift[1]:+.3f} m"
              f"（偏置 {np.round(shift * 1000, 1).tolist()} mm）")
        return 0
    import auto_run as ar
    import mirror_run as mrn
    import student_rollout as sr
    from examples.hardware.arx_x5.robot import ARX_X5_ARM_JOINT_LIMITS
    rr.log(f"pipeline_run 开始（{cfg['pipeline']['layout']}），记录 {rr.LOGF}")
    if not bring_up(cfg, rr):
        return 0
    try:                                   # T029: the referee; its Codex app-server starts in the background now
        judge = astra_judge.Judge(astra_judge.load_cfg(mode=a.judge), task="plug").warm()
    except astra_judge.ConfigError as e:
        print(f"\033[1;31m{e}\033[0m")
        return 2
    cams_st = judge_cams(judge)
    print("loading FK / clearance (first call compiles, ~10 s) ...", flush=True)
    s_args, _ = __import__("astra_run").student_args()
    base = dict(kin=sr.Kin(s_args.eva_config), limits=ARX_X5_ARM_JOINT_LIMITS)
    if not a.no_cams and ar.cfg("real_run").get("cams", True):
        rr.start_cams()
    print(f"Astra 裁判：{judge.status()}（configs/astra_judge.yaml；它思考时按选项键 = 你来答，空格 = 不等它；"
          f"会动臂的回答倒数 {judge.cfg['veto_s']:g} s，按任意键取消）", flush=True)
    done: list[dict] = []
    n = 0
    try:
        while True:
            try:
                cfg = load_cfg(a)
                layout = cfg["pipeline"]["layout"]
                ok = sum(1 for s in done if s.get("success"))
                ins = cfg["components"]["insert"]["impl"]
                other = "kp_insert" if ins == "astra" else "astra"
                q = (f"第 {n + 1} 次全程（{layouts.TEXT[layout]}；S1-S3 = pi05 学生；S4-S6 = {INS_TXT.get(ins, ins)}）"
                     + (f"；本次会话 {len(done)} 次，成功 {ok} 次" if done else ""))
                opts = [("r", "录制并开始"), ("s", "开始（不录制）"), ("i", f"S4-S6 改用 {INS_TXT.get(other, other)}"), ("q", "退出")]
                if a.record != "ask":
                    k = {"yes": "r", "no": "s"}[a.record]
                elif judge.enabled("ready") and judge.cfg["auto_start"]:
                    # T029 auto_start: Astra looks at the scene; ready -> countdown -> start. r / s / i / q stay with the person.
                    judge.out = config.robodojo_path(cfg["pipeline"]["data_dir"]) / f"judge_ready_{time.strftime('%Y%m%d')}"
                    k = judge.ask("ready", q + "。场景摆好、可以开始吗？",
                                  [("g", "场景就绪、工作区没人：开始" + ("（录制）" if judge.cfg["auto_record"] else "（不录制）")),
                                   ("w", "还没摆好 / 有人在工作区：等一会再看")],
                                  facts=dict(layout=layout, layout_text=layouts.TEXT[layout], **grips(rr.robot())),
                                  moves="g", safe="w", operator_only=opts, human=lambda: rr.ask(q, opts, None),
                                  note="Ready = the charger lies on the table on its start side and the power strip is on "
                                       "the table (layout_text says which side is which: 插头 = charger, 插排 = strip), both "
                                       "arms are folded at home with open grippers, and nobody's hand or arm is over the table.")
                    if k == "w":
                        time.sleep(float(judge.cfg["start_poll_s"]))
                        continue
                    if k == "g":
                        k = "r" if judge.cfg["auto_record"] else "s"
                else:
                    k = rr.ask(q, opts, None)
                if k == "q":
                    break
                if k == "i":                     # T026: switch the S4-S6 executor for the next runs
                    a.insert = other
                    print(f"S4-S6 改为 {INS_TXT.get(other, other)}", flush=True)
                    continue
                n += 1
                s = one_run(n, k == "r", cfg, base, rr, judge)
                if s:
                    done.append(s)
                if a.record != "ask":
                    break
            except config.ConfigError as e:
                print(f"\033[1;31m{e}\033[0m")
                if rr.ask("改好配置后继续？", [("y", "再读一次配置"), ("q", "退出")], None) == "q":
                    break
            except KeyboardInterrupt:
                print("\n(Ctrl-C) 回到开始提示；再按一次 Ctrl-C 退出。")
                try:
                    time.sleep(1.5)
                except KeyboardInterrupt:
                    break
        if rr.ask("退出前要停服务吗？", [("n", "不停，保持运行"), ("y", "停掉服务（两臂应在 HOME）")], None) == "y":
            kk = needs(cfg)["kp_key"]
            if kk == "mirror":
                rr.run(["bash", ROBODOJO / "mirror_kp.sh", "down"], "停 KPNet 镜像实例")
            if kk == "right":
                rr.run(["bash", ROBODOJO / "kp_right.sh", "down"], "停 KPNet 右腕实例")
            rr.run(["bash", ROBODOJO / "sim2real_run.sh", "down"], "停服务")
        rr.log(f"pipeline_run 退出：{n} 次全程，成功 {sum(1 for s in done if s.get('success'))} 次")
    finally:
        mrn.stop_shim()
        rr.stop_cams()
        rr.log(judge.summary())
        judge.close()
        if "n" in cams_st:
            cams_st["n"].close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
