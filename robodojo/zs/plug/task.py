"""zs/plug task cards (T039): kind `plug_stages` (moves the arms) and `plug_kp_check` (read-only).

plug_stages, the T1 flow (same stage order as the sim harness, layout R->L by default: right hand grasps, hands over,
left hand inserts):
  0. services: sim student (26520) and the T1 KPNet (26560 / 26561) answer; arms near HOME
  1. strip lock from the inserting wrist at HOME (read-only) + head-camera placement snapshot
  2. S1 grasp -> S2 carry -> S3 handover: sim pi05 student (stages.run_student)
  3. the giver opens and goes HOME (the receiver keeps the charger)
  4. S4 approach -> S5 align -> S6 insert + release + lift (insert.Inserter, KPNet)
  5. both arms HOME (grippers open)
stop_after: S1 / S2 / S3 / S4 / S5 / S6 (default S6). On any stop the operator chooses: h both arms HOME / o open the
grippers and HOME / s hold (every stop has a home option, user 11-13).
T2 test-time (tier T2): the frozen skill pack (zs/t2/testtime.load_for_card, md5-checked): its chunk filter goes to the
student, its `plug.*` params override the defaults (plug.insert_bias_mm -> an extra target shift, plug.student.<name>,
plug.insert.<name>).

Card fields used: params.insert_arm (left|right, default left), params.layout_socket [x, y, yaw_deg] (sanity check of the
strip lock), params.target_outlet, params.student {...}, params.insert {...}, components.student_url, components.kp_url,
components.skillpack / skillpack_md5 (T2).
"""
from __future__ import annotations

import time

import numpy as np

from .. import common as C
from ..world import World, ZsStop
from .insert import (Inserter, lock_strip, look_pose, stream, strip_center_from_layout, strip_vs_layout,
                     wrist_T_link6_cam)
from .kpclient import DEFAULT_URLS, KpClient
from .stages import run_student
from .student import StudentClient

ORDER = ("S0", "S1", "S2", "S3", "S4", "S5", "S6")      # S0 = strip lock only (look pose if needed)
INSERT_STOP = {"S4": "approach", "S5": "align", "S6": "release"}
HOME_TOL_DEG = 8.0
PARALLEL_GIVER_HOME = True   # win/claude 11-17: receiver starts S4 right after the giver backed out (home.BgHome)


def _arm(v, default=0) -> int:
    if v in (None, ""):
        return default
    return {"left": 0, "right": 1, 0: 0, 1: 1}[v]


def _home_dev_deg(q) -> float:
    return float(np.degrees(np.abs((q - C.home_raw())[np.r_[0:6, 7:13]]).max()))


def load_skills(card, trial):
    """(chunk_filter, student_params, insert_params, extra_shift_mm) from the frozen T2 skill pack (T2 test-time cards:
    tier T2 or components.skillpack; md5 checked against the freeze record / components.skillpack_md5) or Nones."""
    comp = card.get("components") or {}
    if card.get("tier") != "T2" and not comp.get("skillpack"):
        return None, {}, {}, None
    from ..t2 import testtime  # T039 C line
    pack = testtime.load_for_card(card, on_event=trial.event)
    trial.event("skills_loaded", md5=pack.md5, skills=pack.names(), params=pack.params)
    sp, ip, shift = {}, {}, None
    for k, v in pack.params.items():
        if not k.startswith("plug."):
            continue
        name = k[5:]
        if name == "insert_bias_mm":
            shift = np.asarray(v, float)
        elif name.startswith("student."):
            sp[name[8:]] = v
        elif name.startswith("insert."):
            ip[name[7:]] = v
    return pack.filter_chunk, sp, ip, shift


def go_home(world, open_grippers: bool = False, order=(1, 0)) -> bool:
    """T045: the ik_real.sh home way (zs/plug/home.py = zs/ik/router.go_start): per arm lift / back out 6 cm (the one the
    gate's clearance accepts), then per arm a straight joint line to HOME in home mode (margin 0), done after a short
    settle. Was World.go_home (tip to 12 cm, then HOME sent as the target: the gate's per-joint clipping bent the path,
    11-16 trial 310 refused at the table floor, 311 move_timeout at 1.1 deg)."""
    from .home import go_home as _home
    return _home(world, open_grippers=open_grippers, order=order)


def offer_home(link, gate, trial, keys, why: str) -> dict:
    """After a stop: h HOME / o open grippers + HOME / s hold. A fresh World (the trial clock may have run out)."""
    if keys is None or link.read_only:
        return {"home": "skipped"}
    print(f"\n■ 停止：{why}（两臂保持）", flush=True)
    k = keys.ask("  h 两臂归零（夹爪不动）/ o 张开两个夹爪再归零（先用手接住充电器）/ s 保持不动", "hos")
    trial.event("operator", key=k, why="after_stop")
    if k == "s":
        return {"home": "held"}
    keys.quit.clear()
    keys.pause.clear()
    try:
        w = World(link, gate, trial, keys)
        if k == "o":
            goal = w.last.copy()
            goal[list(C.GRIPS)] = 1.0
            stream(w, goal, 0.4, min_time=1.0)
        ok = go_home(w, open_grippers=(k == "o"))
        return {"home": "ok" if ok else "failed"}
    except ZsStop as e:
        print(f"  归零也停了：{e}（两臂保持）", flush=True)
        return {"home": f"stopped: {e}"}


HAND = {0: ("left", "左"), 1: ("right", "右")}


def make_judge(card, link, keys, trial):
    """T045 (user 11-16): the Astra referee for the handover, as in the InsertKey / FillEggHolder zs frameworks
    (zs/astra_zs.Judge, configs/astra_zs.yaml; ZS_JUDGE_FACTORY = module:function for offline tests). params.judge:
    astra (default) | human (the same questions on the terminal) | off (no checkpoint: the script milestone decides)."""
    mode = str((card.get("params") or {}).get("judge", "astra"))
    if mode == "off" or ORDER.index(str(card.get("stop_after") or "S6")) < ORDER.index("S3"):
        return None
    import importlib
    import os
    from ..astra_zs import Judge, KeysAdapter, load_cfg
    fac = os.environ.get("ZS_JUDGE_FACTORY")
    if fac:
        m_, f_ = fac.split(":")
        judge = getattr(importlib.import_module(m_), f_)()
    else:
        judge = Judge(load_cfg(mode=mode), out=trial.dir / "astra", task="plug").warm()
    judge.zs_consent = True
    judge.grab = lambda: {c: link.image_obs(c)[0] for c in C.CAMS}
    judge._keys_adapter = KeysAdapter(keys) if keys is not None else None
    trial.event("judge", mode=mode, status=judge.status(wait=0.0))
    print(f"Astra 裁判（交接检查点）：{judge.status(wait=0.5)}", flush=True)
    return judge


def student_with_handover_judge(world, student, trial, sp, chunk_filter, st, judge, link) -> dict:
    """S1-S2 as before (script milestones); then the handover in checkpoints of params.student.handover_checkpoint_steps
    (default 100 sim steps, no limit on their number: real runs have no sim step budget). At every checkpoint, and when
    the script's S3 milestone fires, Astra looks at the three cameras and decides: y the receiver holds the charger (go on:
    the giver opens and goes HOME, then S4-S6) / c the handover is still in progress (the student goes on) / h end + HOME
    menu / q stop. A drop or a gate refusal ends the student part as before."""
    r = run_student(world, student, trial, stop_after="S2", params=sp, chunk_filter=chunk_filter, state=st)
    if not r["result"].startswith("reached"):
        return r
    chk = int(sp.get("handover_checkpoint_steps", 100))
    ms, seg = st["ms"], 0
    while True:
        r = run_student(world, student, trial, stop_after="S3", params={**sp, "max_steps": chk},
                        chunk_filter=chunk_filter, state=st)
        seg += 1
        if r["result"] == "drop" or r["result"].startswith("refused"):
            return r
        g = ms.giver
        rc = 1 - g
        q = link.snapshot()[0]
        fk = world.gate.fk
        from .student import holding
        tips = np.stack([fk.tip(q, 0), fk.tip(q, 1)])
        facts = dict(script_milestones=dict(ms.reached), script_says_handed_over="S3" in ms.reached, segment=seg,
                     student_steps=ms.step, giver=HAND[g][0], receiver=HAND[rc][0],
                     receiver_gripper_raw=round(float(q[C.GRIPS[rc]]), 3), giver_gripper_raw=round(float(q[C.GRIPS[g]]), 3),
                     receiver_holding_by_scale=holding(world.last, q, rc), giver_holding_by_scale=holding(world.last, q, g),
                     fingertip_distance_mm=round(float(np.linalg.norm(tips[0] - tips[1])) * 1000),
                     receiver_tip_height_mm=round(float(tips[rc, 2] - C.TABLE_Z_M) * 1000),
                     giver_tip_height_mm=round(float(tips[g, 2] - C.TABLE_Z_M) * 1000))
        opts = [("y", f"the {HAND[rc][0]} (receiving) hand has closed on the charger and holds it: the handover is done "
                      f"(next the {HAND[g][0]} hand opens and goes home, then the {HAND[rc][0]} hand inserts the charger)"),
                ("c", "the handover is still in progress (the receiving hand has not closed on the charger yet, or it "
                      "holds only the very edge): let the student continue"),
                ("h", "something went wrong (the charger fell, the hands are stuck or collide): end the run, home menu"),
                ("q", "stop here, the arms hold")]
        k = judge.ask("a3_result",                     # the existing zs kind "A3 交接后" (astra_zs.py unchanged)
                      f"交接检查点（第 {seg} 段，学生共 {ms.step} 步；脚本判定{'已交接' if 'S3' in ms.reached else '还没交接'}）："
                      f"充电器交到{HAND[rc][1]}手了吗？", opts, facts=facts, moves="yc", safe="c",
                      keys=getattr(judge, "_keys_adapter", None),
                      note=f"Look at both wrist cameras and cam_high. The charger (white/grey block with two metal prongs) "
                           f"is held by the {HAND[rc][0]} hand when it sits between that hand's closed fingers; the "
                           f"{HAND[g][0]} hand may still be closed on it (it is opened right after 'y').")
        trial.event("astra", decision="a3_result", what="plug_handover", choice=k, facts=facts)
        if k == "y":
            ms.reached.setdefault("S3", ms.step)
            r.update(result="reached S3", reached=dict(ms.reached), giver=g)
            return r
        if k == "c":
            ms.reached.pop("S3", None)
            ms._s3 = 0
            continue
        r.update(result="judge_home" if k == "h" else "judge_stop", reached=dict(ms.reached))
        return r


def run_plug_stages(link, gate, trial, card, keys) -> tuple[str, dict]:
    box = {}
    try:
        return _run_plug_stages(link, gate, trial, card, keys, box)
    finally:
        j = box.get("judge")
        if j is not None:
            try:
                trial.event("judge_summary", summary=j.summary())
            finally:
                j.close()


def _run_plug_stages(link, gate, trial, card, keys, box) -> tuple[str, dict]:
    p = card.get("params") or {}
    comp = card.get("components") or {}
    stop_after = str(card.get("stop_after") or "S6")
    if stop_after not in ORDER:
        return "invalid", {"why": f"stop_after 必须是 {ORDER}"}
    need_insert = ORDER.index(stop_after) >= ORDER.index("S4")
    need_kp = need_insert or stop_after == "S0"
    arm_ins = _arm(p.get("insert_arm"), 0)
    det = {"stop_after": stop_after, "insert_arm": C.ARM_NAMES[arm_ins], "stages": {}}

    # 0. services
    student = StudentClient(comp.get("student_url", "http://127.0.0.1:26520"))
    try:
        det["student"] = student.ready()
    except Exception as e:  # noqa: BLE001
        return "service_down", {"why": f"学生服务没有响应：{e!r}（先运行 bash robodojo/zs/plug_up.sh）"}
    kp = None
    if need_kp:
        kp = KpClient(comp.get("kp_url", DEFAULT_URLS[arm_ins]))
        try:
            det["kpnet"] = kp.get()
        except Exception as e:  # noqa: BLE001
            return "service_down", {"why": f"KPNet 服务没有响应：{e!r}（先运行 bash robodojo/zs/plug_up.sh）"}
    chunk_filter, sp, ip, shift = load_skills(card, trial)
    sp = {**(p.get("student") or {}), **sp}
    sp.setdefault("midline_arm", 1 - arm_ins)          # T045: the S1 midline guard watches the giver
    ip = {**(p.get("insert") or {}), **ip, "stop_after": INSERT_STOP.get(stop_after, "release")}
    trial.event("plug_config", student=sp, insert=ip, extra_shift_mm=None if shift is None else shift.tolist(), det=det)
    box["judge"] = make_judge(card, link, keys, trial)     # Codex warms up in the background during S0-S2

    q = link.snapshot()[0]
    dev = _home_dev_deg(q)
    if dev > HOME_TOL_DEG:
        return "not_at_home", {"why": f"两臂离 HOME 最大 {dev:.1f}°（> {HOME_TOL_DEG}°），先跑回零卡", **det}

    # 1. placement snapshot + strip lock (S0)
    rgb_h = link.image_obs("cam_high")[0]
    trial.image("placement_cam_high", rgb_h)
    world = World(link, gate, trial, keys)
    t0 = time.monotonic()
    try:
        if need_kp:
            s = lock_strip(link, kp, arm_ins, trial, seconds=float(p.get("home_lock_s", 3.0)))
            how = "home"
            if s.get("T") is None and p.get("layout_socket") is not None and p.get("look_lock", True):
                # the real wrist camera looks almost horizontally at HOME: go to a look pose above the layout's strip
                tgt = strip_center_from_layout(p["layout_socket"])
                q_look, info = look_pose(gate.fk, world.last, arm_ins, tgt, wrist_T_link6_cam(arm_ins))
                trial.event("look_pose", target=tgt.tolist(), **info)
                print(f"  HOME 视角锁不到插排 → 观察位姿 {info}", flush=True)
                if q_look is not None:
                    goal = world.last.copy()
                    goal[C.ARM_JOINTS[arm_ins]] = q_look[C.ARM_JOINTS[arm_ins]]
                    world.move_raw(goal, mode="run", timeout_s=20.0)
                    time.sleep(0.5)
                    s = lock_strip(link, kp, arm_ins, trial)
                    how = "look_pose"
                    if not go_home(world, open_grippers=False):
                        det["strip_lock"] = {"locked": s.get("T") is not None, "how": how}
                        det["why"] = "观察位姿锁插排后回 HOME 没有完成"
                        det.update(offer_home(link, gate, trial, keys, det["why"]))
                        return "home_failed", det
            det["strip_lock"] = {"locked": s.get("T") is not None, "how": how,
                                 "vs_layout": strip_vs_layout(s.get("T"), p.get("layout_socket"))}
            det["stages"]["S0"] = det["strip_lock"]["locked"]
            print(f"  插排锁定：{det['strip_lock']}", flush=True)
            if stop_after == "S0":
                return ("ok" if det["strip_lock"]["locked"] else "strip_not_locked"), det
            if s.get("T") is None:
                k = keys.ask("  插排没锁定。c 照样继续（每帧现拟合，插入时容易测不到）/ q 结束（两臂在 HOME）", "cq")
                trial.event("operator", key=k, why="strip_not_locked")
                if k == "q":
                    return "strip_not_locked", det
        if need_insert and p.get("target_outlet") is not None:
            det["target_outlet"] = kp.set_target(int(p["target_outlet"]))
        world.t_start = time.monotonic()        # the trial clock starts with the student
        # 2. S1-S3
        st = {}
        judge = box.get("judge")
        if judge is not None:
            r = student_with_handover_judge(world, student, trial, sp, chunk_filter, st, judge, link)
        else:
            r = run_student(world, student, trial, stop_after=min(stop_after, "S3", key=ORDER.index), params=sp,
                            chunk_filter=chunk_filter, state=st)
        det["student_run"] = r
        for s_ in ("S1", "S2", "S3"):
            det["stages"][s_] = s_ in r["reached"]
        if not r["result"].startswith("reached"):
            det["why"] = f"学生段结束：{r['result']}"
            det.update(offer_home(link, gate, trial, keys, det["why"]))
            return f"student_{r['result'].split(':')[0]}", det
        if not need_insert:
            det.update(offer_home(link, gate, trial, keys, f"到达 {stop_after}（试验卡停在这里）"))
            return "ok", det
        giver = r["giver"]
        recv = 1 - giver
        if recv != arm_ins:
            trial.event("receiver_mismatch", expected=arm_ins, got=recv)
            det["why"] = f"学生让 {C.ARM_NAMES[recv]} 接了充电器（卡上插入手是 {C.ARM_NAMES[arm_ins]}），插排锁定是另一只手的视角"
            det.update(offer_home(link, gate, trial, keys, det["why"]))
            return "receiver_mismatch", det

        # 3. giver opens and goes HOME, receiver keeps the charger
        goal = world.last.copy()
        goal[C.GRIPS[giver]] = 1.0
        goal[C.GRIPS[recv]] = 0.0
        stream(world, goal, 0.4, min_time=0.8)
        # T045: back out along the fingers first (then up), then a joint line to HOME; the receiver keeps its command
        # win/claude 11-17 (user: 左臂不用等右臂完全 home): giver only backs out here; its way to HOME rides along the
        # receiver's S4-S6 commands (home.BgHome). If the back-out found no move, the old full HOME first.
        from .home import BgHome, go_home as _home
        bg = None
        lifted = _home(world, open_grippers=False, order=(giver,), arms=(giver,), moves=("back", "up_back", "up"),
                       to_home=not PARALLEL_GIVER_HOME)
        if PARALLEL_GIVER_HOME and lifted:
            bg = BgHome(world, giver).attach()
            g_ok = "parallel"
        elif PARALLEL_GIVER_HOME:
            g_ok = _home(world, open_grippers=False, order=(giver,), arms=(giver,), moves=("back", "up_back", "up"))
        else:
            g_ok = lifted
        trial.event("giver_home", arm=giver, ok=g_ok)

        # 4. S4-S6
        ins = Inserter(world, kp, trial, arm=recv, params=ip, extra_shift_mm=shift)
        try:
            res = ins.run()
        finally:
            if bg is not None:
                bg.detach()
        det["insert_result"] = res
        det["stages"]["S4"] = any(x.startswith("approach") for x in ins.phases_done)
        det["stages"]["S5"] = any(x.startswith("align") for x in ins.phases_done)
        det["stages"]["S6"] = res in ("released", "seated")
        if stop_after != "S6" and res == INSERT_STOP[stop_after]:
            det.update(offer_home(link, gate, trial, keys, f"到达 {stop_after}（试验卡停在这里）"))
            return "ok", det
        if res != "released":
            det["why"] = f"S4-S6：{res}"
            det.update(offer_home(link, gate, trial, keys, det["why"]))
            return f"insert_{res}", det

        # 5. HOME
        world2 = World(link, gate, trial, keys)          # fresh clock for the way home
        ok = go_home(world2, open_grippers=True)
        det["home"] = "ok" if ok else "failed"
        det["seconds"] = round(time.monotonic() - t0, 1)
        return ("ok" if ok else "home_failed"), det
    except ZsStop as e:
        det["why"] = f"{type(e).__name__}: {e}"
        det.update(offer_home(link, gate, trial, keys, det["why"]))
        return "stopped", det


def run_plug_kp_check(link, gate, trial, card, keys) -> tuple[str, dict]:
    """Read-only (P1 static check): services, strip lock from the inserting wrist, a few KPNet measurements (charger in
    the hand if any), saved images. Nothing is published."""
    p = card.get("params") or {}
    comp = card.get("components") or {}
    arm = _arm(p.get("insert_arm"), 0)
    det = {}
    try:
        det["student"] = StudentClient(comp.get("student_url", "http://127.0.0.1:26520")).ready()
    except Exception as e:  # noqa: BLE001
        det["student"] = f"down: {e!r}"
    kp = KpClient(comp.get("kp_url", DEFAULT_URLS[arm]))
    try:
        det["kpnet"] = kp.get()
    except Exception as e:  # noqa: BLE001
        return "service_down", {"why": f"KPNet 服务没有响应：{e!r}", **det}
    s = lock_strip(link, kp, arm, trial)
    det["strip_lock"] = {"locked": s.get("T") is not None, "T": s.get("T"),
                         "vs_layout": strip_vs_layout(s.get("T"), p.get("layout_socket"))}
    cam = C.WRISTS[arm]
    meas = []
    for i in range(int(p.get("frames", 5))):
        rgb, _, q = link.image_obs(cam)
        r = kp.measure(rgb, q[C.ARM_JOINTS[arm]])
        k = kp.kp(rgb, q[C.ARM_JOINTS[arm]])
        trial.image(f"kpcheck_{i}", _overlay(rgb, k))
        meas.append({kk: v for kk, v in r.items() if kk not in ("uv", "vis", "uv_real", "uv_sim")})
        time.sleep(0.2)
    det["measure"] = meas
    trial.event("kp_check", **det)
    print(f"  KPNet：{det['kpnet'].get('model')}\n  插排锁定：{det['strip_lock']['locked']} 与布局差 {det['strip_lock']['vs_layout']}\n"
          f"  测量 ok：{[m.get('ok') for m in meas]}  原因：{[m.get('why') for m in meas]}", flush=True)
    return ("ok" if det["strip_lock"]["locked"] else "strip_not_locked"), det


def _overlay(rgb, k):
    """Keypoints (uv_real) on the real image: visible green, invisible red."""
    import cv2
    img = np.ascontiguousarray(rgb.copy())
    uv, vis = k.get("uv_real") or [], k.get("vis") or []
    for i, (u, v) in enumerate(uv):
        if u is None or not np.isfinite(u) or not np.isfinite(v):
            continue
        ok = i < len(vis) and vis[i] > 0.5
        cv2.circle(img, (int(round(u)), int(round(v))), 4, (0, 255, 0) if ok else (255, 0, 0), -1)
        cv2.putText(img, str(i), (int(u) + 5, int(v) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
    return img
