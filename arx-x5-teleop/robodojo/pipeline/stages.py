"""The concrete stages and the run context they share.

In-process stages (student S1/S2/S3, giver away, Astra S4-S6) drive the arms through the world's node link with the
student_rollout / astra_run checks (joint margin, speed, lead cap, EVA station clearance, S1 midline guard, handover
guard, GripLock). Script stages (strip lock, homing, relocate, kp_insert) run the existing scripts as subprocesses
with the terminal (their own keys and questions work as before); after one, the in-process command state is re-read
from the measured joints.

Keys during in-process stages (astra_run.AstraKeys): space / q = stop (arms hold, the run ends), h = stop and go home
afterwards (asked once), g = the operator confirms success (only meaningful during S4-S6).
"""
from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pipeline import worlds
from pipeline.core import ABORTED, FAILED, FAULT, OK, Stage, StageResult

ARMS = ("left", "right")
NO_CAP = 10 ** 9          # T030: student stage without a step cap (pipeline.student_caps.Sx = null)


def real_hand(world: str, arm: int) -> str:
    """Name of the real hand that is arm ``arm`` (0 left, 1 right) of the world."""
    real = arm if world == "real" else 1 - arm
    return ("左手", "右手")[real]


# ----------------------------------------------------------------------------- run context

class Session:
    """One world's node link and command state (astra_run.Mover: ``last`` = last command, raw joints)."""

    def __init__(self, world: worlds.World, rc):
        import astra_run as A
        import student_rollout as sr
        self.world = world
        self.node = sr.NodeLink(world.obs, world.act)
        self.node.wait_ready()
        self.ck = A.CalibKin(world.calib, rc.limits)
        self.tick = sr.TickFilter(rc.limits, math.radians(A.JOINT_MARGIN_DEG), 0.4 / sr.PUBLISH_HZ)
        self.mover = A.Mover(self.node, rc.kin, self.tick, rc.flags, rc.log)

    def resync(self, rc):
        import astra_run as A
        self.mover = A.Mover(self.node, rc.kin, self.tick, rc.flags, rc.log)

    def close(self):
        self.node.close()


class RunContext:
    """Everything one run shares. Built by run.py; the stages read and write it."""

    def __init__(self, cfg: dict, layout: str, run_dir: Path, run_no: int, record: bool, log, flags, comps: dict,
                 target: tuple = ("real", 0)):
        self.cfg, self.layout, self.run_dir, self.run_no, self.record = cfg, layout, run_dir, run_no, record
        self.target = target                # (world, inserting arm 0 left / 1 right) of this layout
        self.log, self.flags = log, flags
        self.student, self.insert, self.relocate = comps["student"], comps["insert"], comps["relocate"]
        self._kpnet = comps["kpnet"]
        self.kin = comps["kin"]
        self.limits = comps["limits"]
        self.student_args = comps["student_args"]
        self._worlds: dict[str, worlds.World] = {}
        self._sessions: dict[str, Session] = {}
        self._active: str | None = None
        self._dirty = True
        self.handoff: dict = {"s1": {}}     # giver, carry_pose, s1 records, strip poses
        self.results: dict = {}
        self.outcome = self.stopped_at = None
        self.success = None                 # operator grading of the whole task, when known
        self.home_hint = None               # 'y' / 'n' from the S4-S6 executor; None = ask
        self.graded_by = None               # T031: 'insert_result' = Astra judged right after the S4-S6 turn
        self.insert_attempt = 0             # T031: S4-S6 Astra turns in this run
        self.judge = None                   # T029: set by run.py
        self.rec = None
        self.video = None
        self._n = 0

    def next_id(self) -> int:
        self._n += 1
        return self._n

    def world(self, name: str) -> worlds.World:
        if name not in self._worlds:
            self._worlds[name] = worlds.make(name)
        return self._worlds[name]

    def kpnet(self, world: worlds.World, arm: int):
        """The KPNet component bound to the inserting arm's wrist in this world, with that lock's strip pose."""
        k = self._kpnet.bind(world.kp_key(arm))
        k.set_strip(world.strip_T(arm))
        return k

    def kp_url(self, world: worlds.World, arm: int) -> str:
        return self._kpnet.urls[world.kp_key(arm)]

    def session(self, world: worlds.World) -> Session:
        if world.name not in self._sessions:
            self._sessions[world.name] = Session(world, self)
        elif self._active != world.name or self._dirty:
            self._sessions[world.name].resync(self)      # the arms moved outside this session
        self._active, self._dirty = world.name, False
        return self._sessions[world.name]

    @property
    def active_world(self) -> str | None:
        return self._active

    def mark_external(self):
        """A subprocess may have moved the arms: the next in-process stage re-reads the measured joints."""
        self._dirty = True

    def close(self):
        for s in self._sessions.values():
            try:
                s.close()
            except Exception:  # noqa: BLE001
                pass
        self._sessions.clear()


def _stream_status(st: str, rc) -> StageResult | None:
    if st == "done":
        return None
    if st.startswith("hardware_fault"):
        return StageResult(FAULT, note=st)
    if st == "estop":
        return StageResult(ABORTED, note=rc.flags.reason() or "estop")
    return StageResult(FAILED, note=st)


# ----------------------------------------------------------------------------- script stages

class WorldHome(Stage):
    """Both (empty) arms to the HOME of a world: real HOME, or T020's mirror HOME (<= ~5 deg away). Skipped when
    already there. MOVES (force_home / mirror_exec home)."""

    def __init__(self, key: str, world: str):
        self.key, self.world = key, world
        self.title = "两臂到 HOME" if world == "real" else "两臂到镜像 HOME（最多约 5 度）"

    def run(self, rc) -> StageResult:
        if rc.flags.reason():
            return StageResult(ABORTED, note=rc.flags.reason())
        ok = rc.world(self.world).go_home_small()
        rc.mark_external()
        return StageResult(OK if ok else FAILED, note="" if ok else "没到 HOME")


class LockStrip(Stage):
    """Lock the strip pose in the world where the charger will be inserted (no motion; arms at that world's HOME)."""

    def __init__(self, world: str, arm: int = 0):
        self.key, self.world, self.arm = f"lock_{world}" + ("_right" if arm == 1 else ""), world, arm
        self.title = ("锁定插排（镜像世界 = 右腕看，要看到 4 片）" if world == "mirror" else
                      "锁定插排（左腕看）" if arm == 0 else "锁定插排（右腕看，右腕 KPNet 实例）")

    def run(self, rc) -> StageResult:
        W = rc.world(self.world)
        if not W.lock_strip(self.arm, rc.kp_url(W, self.arm)):
            return StageResult(FAILED, note="插排没锁定")
        T = W.strip_T(self.arm)
        rc.handoff.setdefault("strip", {})[f"{W.name}_{self.arm}"] = T
        return StageResult(OK, info=dict(strip_T=T, file=str(W.strip_file(self.arm))))


class StartRecording(Stage):
    key, title = "record", "开始录像（三路相机）"

    def run(self, rc) -> StageResult:
        if not rc.record:
            return StageResult(OK, note="不录")
        import auto_run
        rc.rec = auto_run.start_recording(rc.run_no)
        return StageResult(OK, note="" if rc.rec else "录像没起来，这次不录")


class Relocate(Stage):
    """Same-side stage R: the grasping hand puts the charger down on the other side, then goes HOME."""

    def __init__(self, side: str):
        self.key, self.side, self.world = "R", side, "real"
        self.title = ("左手把充电器搬到右侧放下、回 HOME" if side == "left" else "右手把充电器搬到左侧放下、回 HOME")

    def run(self, rc) -> StageResult:
        if rc.flags.reason():
            return StageResult(ABORTED, note=rc.flags.reason())
        s1 = rc.handoff["s1"].get("S1P") or {}
        d = Path(s1["dir"]) if s1.get("dir") else None
        res = rc.relocate.run(rc, self.side, d, s1.get("world") == "mirror")
        rc.mark_external()
        return res


# ----------------------------------------------------------------------------- in-process stages

class StudentStage(Stage):
    """One student stage (S1 / S2 / S3) as the simulator tools run it: the pi05 student executes, the simulator's
    stop rule (student_rollout.Milestones) ends the stage, step cap = pipeline.student_caps. The constraints are the
    auto_run ones (configs/real_run.yaml student: S1 midline, handover guard, GripLock, anchor ...); the S1 midline
    guard is put on ``picker``, the hand expected to grasp (0 left / 1 right of the world; pipeline.guards)."""

    def __init__(self, key: str, stage: str, world: str, title: str, picker: int = 1):
        self.key, self.stage, self.world, self.title, self.picker = key, stage, world, title, picker

    def run(self, rc) -> StageResult:
        import astra_run as A
        import student_rollout as sr
        if rc.flags.reason():
            return StageResult(ABORTED, note=rc.flags.reason())
        rc.flags.success.clear()
        W = rc.world(self.world)
        s = rc.session(W)
        q, _, fault, _, _ = s.node.snapshot()
        if fault:
            rc.flags.fault = str(fault)
            return StageResult(FAULT, note=f"hardware fault: {fault}")
        held = [sr.holding(s.mover.last, q, a) for a in (0, 1)]
        giver = None
        if self.stage == "S1":
            if any(held):
                return StageResult(FAILED, note="已经有夹爪夹着东西：S1 只从两手都空开始")
            if q[sr.GRIPS[0]] < 0.9 or q[sr.GRIPS[1]] < 0.9:
                goal = s.mover.last.copy()
                goal[list(sr.GRIPS)] = 1.0
                with A.AstraKeys(rc.flags):
                    bad = _stream_status(s.mover.stream(goal, 1.5), rc)
                if bad:
                    return bad
                q, _, _, _, _ = s.node.snapshot()
        else:
            hs = [i for i in (0, 1) if held[i]]
            if len(hs) != 1:
                return StageResult(FAILED, note="没有一只手夹着充电器" if not hs else "两只手都夹着东西，分不出递出手")
            giver = hs[0]
        a = copy.copy(rc.student_args)
        cap = rc.cfg["pipeline"]["student_caps"][self.stage]   # T030: null = no step cap (milestone / operator / guard end it)
        a.stop_after, a.max_steps = self.stage, (int(cap) if cap else NO_CAP)
        a.calib, a.obs_endpoint, a.action_endpoint = str(W.calib), W.obs, W.act
        ms = sr.Milestones()
        tips = rc.kin.tips(q)
        if self.stage == "S2":
            ms.reached, ms.giver = {"S1": 0}, giver
            ms._s2_free0, ms._prev_tip = tips[1 - giver].copy(), tips[giver].copy()
        elif self.stage == "S3":
            ms.reached, ms.giver = {"S1": 0, "S2": 0}, giver
        run = sr.Run(SimpleNamespace(out=str(rc.run_dir / "student" / f"{rc.next_id():02d}_{self.key}_{W.name}")))
        run.event("start", stage=self.stage, key=self.key, world=W.name, cap=(a.max_steps if a.max_steps < NO_CAP else None), giver=giver, args=vars(a))
        lock = None if a.no_grip_lock else sr.GripLock(
            min_closed=a.grip_min_closed, open_confirm=a.grip_open_confirm, zone_m=a.handover_zone_m,
            interlock=not a.no_release_interlock, hold_band=tuple(a.hold_band))
        last = s.mover.last.copy()
        if lock is not None:
            lock.start(last)
        from pipeline import guards
        filters = guards.build_filters(a, run, rc.kin, q, rc.limits, s.node, self.picker)
        tick = sr.TickFilter(rc.limits, math.radians(a.margin_deg), a.max_vel / sr.PUBLISH_HZ)
        t0 = time.monotonic()
        result = "not_started"
        try:
            with A.AstraKeys(rc.flags) as keys:
                result, last = sr.run_sync(a, run, s.node, rc.student, rc.kin, tick, keys, ms, lock, last, [], filters)
        finally:
            filters.close()
            s.mover.last = np.asarray(last, float).copy()
            run.event("result", result=result, reached=ms.reached, giver=ms.giver, steps=ms.step, verdict="stage_machine")
            run.event("end")
        info = dict(result=result, reached=ms.reached, steps=ms.step, cap=(a.max_steps if a.max_steps < NO_CAP else None), giver=ms.giver,
                    seconds=round(time.monotonic() - t0, 1), dir=str(run.dir),
                    inferences=len(list((run.dir / "blocks").glob("*.npz"))))
        if result.startswith("hardware_fault"):
            rc.flags.fault = result
            return StageResult(FAULT, info, result)
        if result == "operator_quit" or rc.flags.estop.is_set():
            return StageResult(ABORTED, info, rc.flags.reason() or result)
        if self.stage not in ms.reached:
            return StageResult(FAILED, info, f"{result}（{ms.step} 步，上限 {a.max_steps if a.max_steps < NO_CAP else '不限'}）")
        qe, _, _, _, _ = s.node.snapshot()
        if self.stage == "S1":
            rc.handoff["s1"][self.key] = dict(dir=str(run.dir), world=W.name, giver=ms.giver)
            rc.handoff["giver"] = ms.giver
        elif self.stage == "S2":
            p, quat, _ = s.ck.eef(ms.giver, qe[sr.ARM_JOINTS[ms.giver]])
            rc.handoff["carry_pose"] = dict(world=W.name, arm=ARMS[ms.giver], position=np.round(p, 4).tolist(),
                                            quaternion_wxyz=np.round(quat, 5).tolist(),
                                            joints_rad=np.round(qe[sr.ARM_JOINTS[ms.giver]], 4).tolist())
        else:
            rc.handoff["giver"] = ms.giver
        return StageResult(OK, info, f"{ms.step} 步")


class GiverAway(Stage):
    """Optional (pipeline.giver_away): after S3 the empty giving arm opens and goes straight to HOME in joint space
    (kp_insert --right-away, validated on 11-11); the receiving arm holds the charger."""

    def __init__(self, world: str):
        self.key, self.world = "giver_home", world
        self.title = "递出手张开、关节直线回 HOME（接物手不动）"

    def run(self, rc) -> StageResult:
        import astra_run as A
        import student_rollout as sr
        if rc.flags.reason():
            return StageResult(ABORTED, note=rc.flags.reason())
        W = rc.world(self.world)
        s = rc.session(W)
        g = rc.handoff.get("giver")
        if g is None:
            return StageResult(FAILED, note="不知道哪只是递出手（S3 没记录）")
        idx = sr.ARM_JOINTS[g]
        goal = s.mover.last.copy()
        goal[idx] = sr.home_pose()[idx]
        goal[sr.GRIPS[g]] = 1.0
        vel = 0.3
        dur = max(1.5, float(np.abs(goal[idx] - s.mover.last[idx]).max()) / vel)
        with A.AstraKeys(rc.flags):
            bad = _stream_status(s.mover.stream(goal, dur), rc)
        return bad or StageResult(OK, dict(arm=ARMS[g], seconds=round(dur, 1)))


class Insert(Stage):
    """S4-S6 by the configured executor (components.insert)."""

    def __init__(self, world: str, arm: int = 0):
        self.key, self.world, self.arm = "S456", world, arm
        self.title = f"S4-S6：{('左手', '右手')[arm if world == 'real' else 1 - arm]}对齐、插入、松手（插好后由收尾归零）"

    def run(self, rc) -> StageResult:
        if rc.flags.reason():
            return StageResult(ABORTED, note=rc.flags.reason())
        rc.flags.success.clear()
        rc.insert_attempt = getattr(rc, "insert_attempt", 0) + 1
        res = rc.insert.run(rc, rc.world(self.world), self.arm)
        if res.status != OK or getattr(rc.insert, "impl_name", "") != "astra":
            return res
        return self.after_astra(rc, res)

    def after_astra(self, rc, res: StageResult) -> StageResult:
        """T031 (2026-11-14, user): after the Astra S4-S6 turn Astra first judges whether the charger is seated.
        Seated -> both arms go home (Finish, no further question). Not seated -> Astra picks: a new insertion attempt
        (this stage again, a new Astra turn from where the arms are) or a scene reset (the run ends, Finish opens and
        homes the arms under the T029 hard rules, a person puts the charger back, the next run starts from S1)."""
        import real_run as rr
        from pipeline.run import grips
        judge = getattr(rc, "judge", None)
        if judge is None:
            import astra_judge
            judge = astra_judge.Judge(mode="human", task="plug")
        rb = rr.robot()
        facts = dict(layout=rc.layout, insert_attempt=rc.insert_attempt, astra_turn=res.note,
                     astra_turn_says_success=rc.success, **grips(rb))
        q = f"S4-S6 Astra 回合结束（第 {rc.insert_attempt} 次插入）：充电器插好了吗？"
        opts = [("y", "插好了：两个插脚完全插进右数第二个插孔，充电器坐在插排上"), ("n", "没插好")]
        k = judge.ask("insert_result", q, opts, facts=facts, safe="n", human=lambda: rr.ask(q, opts, None),
                      note=("Seated (y) = both prongs fully inside the second socket from the right, the charger body "
                            "sits on the strip (not resting on its top, not tilted at a hole's edge, not lying on the "
                            "table). The arms are not home yet: that comes after your answer. Look closely at the "
                            "inserting wrist camera and the head camera."))
        rc.log("judge", stage=self.key, decision="insert_result", choice=k, attempt=rc.insert_attempt)
        rc.graded_by = "insert_result"
        if k == "y":
            rc.success, rc.home_hint = True, "y"
            return StageResult(OK, dict(res.info, insert_result="seated"), f"{res.note}；判插好 -> 两臂归零")
        rc.success = False
        q2 = "没插好：重新插入，还是场景 reset 重新开始？"
        opts2 = [("r", "重新插入：从现在的位置再开一个 S4-S6 Astra 回合（充电器还在手里、能直接再插时）"),
                 ("x", "场景 reset：结束本局，张爪、两臂归零，人把充电器放回原处后从 S1 重新开始")]
        k2 = judge.ask("insert_next", q2, opts2, facts=dict(facts, **grips(rr.robot())), moves="r", safe="x",
                       human=lambda: rr.ask(q2, opts2, None),
                       note=("r starts a new S4-S6 Astra turn from the current arm poses: sensible when the inserting hand "
                             "still holds the charger firmly and in a usable orientation (or it can be inserted again "
                             "from where it is). x ends this run and resets the scene: choose it when the charger was "
                             "dropped, lies on the table or the strip, is twisted in the hand, or the strip was pushed."))
        rc.log("judge", stage=self.key, decision="insert_next", choice=k2, attempt=rc.insert_attempt)
        if k2 == "r":
            return StageResult(FAILED, dict(res.info, insert_result="not_seated", next="retry"),
                               f"{res.note}；没插好 -> 重新插入")
        return StageResult(FAILED, dict(res.info, insert_result="not_seated", next="reset"),
                           f"{res.note}；没插好 -> 场景 reset")


class Finish(Stage):
    """Always runs last: grading (when the executor did not grade), going home (asked; h during the run = home
    after confirming), stopping the recording."""
    key, title = "finish", "收尾：判分、回 HOME、停录像"

    def run(self, rc) -> StageResult:
        import real_run as rr
        from pipeline.run import closed, grips
        info: dict = {}
        judge = getattr(rc, "judge", None)
        if judge is None:
            import astra_judge
            judge = astra_judge.Judge(mode="human", task="plug")
        gq = "判分：充电器完全插好（不是歪在孔口）且两臂已复位？"
        gopts = [("y", "成功"), ("n", "失败")]
        gnote = ("Success = both prongs of the charger are fully inside the second socket from the right of the strip (the "
                 "charger body sits on the strip, not resting on its top or tilted at a hole's edge) and both arms are back "
                 "at home. A charger lying on the table or still held above the strip is a failure.")
        if rc.success is None and rc.outcome == "completed" and "S456" in rc.results:
            # T029: Astra grades from the cameras (the person can answer instead while it thinks)
            k = judge.ask("grade", gq, gopts, facts=dict(layout=rc.layout, s456=rc.results["S456"].note, **grips(rr.robot())),
                          safe="n", human=lambda: rr.ask(gq, gopts, None), note=gnote)
            rc.success = k == "y"
            info["graded_here"] = True
        elif getattr(rc, "graded_by", None) == "insert_result":
            info["graded_by"] = "insert_result"           # T031: Astra already judged right after the S4-S6 turn
        elif rc.success is True and judge.enabled("grade") and judge.cfg.get("regrade", True):
            # T029: the executor said success; Astra re-checks the cameras. If it disagrees, a person decides.
            k = judge.ask("grade", "复核：S4-S6 执行器判成功。" + gq, gopts,
                          facts=dict(layout=rc.layout, s456=rc.results.get("S456").note if "S456" in rc.results else None,
                                     executor_says="success", **grips(rr.robot())),
                          safe="y", need_operator="n", human=lambda: rr.ask("复核：" + gq, gopts, None), note=gnote)
            info["regraded"] = k
            rc.success = k == "y"
        elif rc.success is None:
            rc.success = False
        info["success"] = rc.success
        tw, tarm = rc.target
        hw = rc.world(tw)
        go = None
        if rc.flags.home.is_set():
            go = rr.ask("（h）托住手里的东西，确认回零路径通畅后开始回零？", [("y", "开始回零"), ("n", "不动")], None) == "y"
        elif rc.home_hint in ("y", "n"):
            go = rc.home_hint == "y"
        else:
            hq = "张开夹爪并归零？"
            hopts = [("y", "张开两个夹爪 -> 两臂回 HOME（手里的东西会掉，先托住）"), ("n", "不动（臂保持在原地）")]
            rb = rr.robot()
            # hard rules (T029): after an operator stop a person decides; a closed gripper is only opened by Astra when
            # the task was graded a success (the charger is in the strip), otherwise Astra only suggests (home_drop: ask)
            stopped = rc.flags.estop.is_set() or rc.outcome in ("aborted", "fault")
            drop = closed(rb) and not rc.success and judge.cfg.get("home_drop", "ask") == "ask"
            k = judge.ask("home", hq, hopts, facts=dict(layout=rc.layout, success=rc.success, outcome=rc.outcome,
                                                        stopped_at=rc.stopped_at, **grips(rb)),
                          moves="y", safe="n", need_operator="y" if (drop or stopped) else "",
                          human=lambda: rr.ask(hq, hopts, None),
                          note="y is the normal end of a run when nothing would fall in a harmful way and nobody is near "
                               "the arms. Choose n if a person is near the arms or an arm looks stuck against something.")
            go = k == "y"
        if go:
            info["home_rc"] = hw.go_home_end(tarm, "open")
            rc.mark_external()
        info["home"] = bool(go)
        s456 = rc.results.get("S456")
        if s456 is not None and (s456.info or {}).get("next") == "reset":   # T031
            info["scene_reset"] = True
            print("\033[1;33m场景 reset：把充电器放回 S1 的抓取位置（插排不要动，动了要重新锁定），"
                  "然后在下一次全程的提示里开始（从 S1 重新做）。\033[0m", flush=True)
        if rc.rec:
            import auto_run
            rc.video = auto_run.stop_recording(rc.rec)
            info["video"] = rc.video
        return StageResult(OK, info)
