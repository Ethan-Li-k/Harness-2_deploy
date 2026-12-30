"""The fixed-order stage machine of InsertKey: the simulator router rgb_harness.py (gstkc) on the real robot.

  PERCEIVE -> PLAN -> settle -> A2 grasp_lift (+ A2.5 exchange_pose) -> A3 handover -> CARRY carry_to_lock -> A4 insert + turn

Recovery (proprio / RGB detected, inside the step budget, each kind at most once per run, run.recover):
  A2 failed / budget               -> [retreat] + perceive_scene again + grasp_lift (last chance) (only at step <= a2_recover_max_step)
  A3 failed, giver still holding   -> exchange_pose + handover again
  A3 failed, key dropped           -> [retreat] + perceive_scene + grasp_lift + exchange_pose + handover
  A2 budget but holding            -> ok (a2_holdok);  A2.5 fast cap hit while holding -> 40 more steps (a25_b1)
  carry starting after step 150    -> faster carry rate (it5_late_carry)
Differences to the simulator: no 'ended' / native success (the operator grades in finish); an operator gate before every
stage (run.confirm_each_stage); --stop-after <stage> / --start-at carry for the staged acceptance (deploy_real.md §5.1);
operator stop / hardware fault / safety stop end the run with the arms holding, then finish runs.

T032 (11-14, run.flow: student_first, the default now): the state machine stays on top, Astra only referees.
  [gate start] -> perceive (no motion) -> settle -> A2 student grasp_lift -> A3 student handover (no stop in between, no
  A2.5 script for the givers in gstkc.a25_skip, no step budgets) -> kpnet_solve (receiver wrist KPNet + reach, no motion,
  given to Astra) -> [gate carry] -> carry -> [gate a4] -> A4 -> finish (grade, home).
  A student running gstkc.student_ask_every steps without its milestone asks the referee: continue / regrasp / end."""
from __future__ import annotations

import time
import traceback

import numpy as np

from zs.ik import frames as F
from zs.ik import tools as T
from zs.ik.session import HardwareFault, HomeRequest, OperatorStop, SafetyStop

STAGES = ("perceive", "plan", "settle", "a2", "a3", "carry", "a4")
STAGE_TITLES = {"perceive": "A1 感知（头部相机：钥匙、锁、给出手）", "plan": "可达检查（接收手预插入 / 落座 / 转 35°）",
                "settle": "settle（复位姿态、双爪张开）", "a2": "A2 学生抓取提起 + A2.5 交接位脚本",
                "a3": "A3 学生交接（互锁 + A3RV）", "carry": "搬运到锁孔上方（几何伺服）", "a4": "A4 漏斗插入 + 顺时针转",
                "start": "开始：感知（不动臂）后学生直接抓取 + 交接", "kpnet": "KPNet 解算（接收手腕部相机 + 可达，不动臂）"}
STAGE_TITLES_SF = {"a2": "A2 学生抓取提起（之后直接交接，不停）", "a3": "A3 学生交接（互锁 + A3RV）"}   # T032 student_first


Q_TEXT = ("stop now and leave both arms standing where they are - ONLY if a person's hand or body is in the arms' work "
          "area or an arm / the key is pressing on something")      # T040: otherwise h (end + home)


class StageFail(Exception):
    def __init__(self, stage, why):
        super().__init__(f"{stage}: {why}")
        self.stage, self.why = stage, why


class StopAfter(Exception):
    pass


class _Done(Exception):
    """The student_first body finished all stages."""


class Router:
    def __init__(self, sess, gate=None, stop_after: str | None = None, start_at: str | None = None, giver: int | None = None):
        self.s, self.cfg, self.g = sess, sess.cfg, sess.cfg["gstkc"]
        self.gate = gate or (lambda stage, info: "y")
        self.stop_after, self.start_at, self.giver = stop_after, start_at, giver
        self.used: set = set()
        self.stage = "start"
        self.res = dict(calls=sess.calls, recoveries=sess.recoveries)

    # ------------------------------------------------------------------ helpers
    def _steps(self):
        s = self.s
        return f"step {s.step_id}" + ("" if getattr(s, "unlimited", False) else f"/{s.limit}")

    def _budget(self, key):
        v = self.g.get(key)
        return None if v is None else int(v)

    def skip_a25(self):
        """T032: this giver's student goes from the grasp straight into the handover (no A2.5 script)."""
        return self.s.side is not None and F.NM[self.s.side] in (self.g.get("a25_skip") or ())

    def call(self, name, fn, **kw):
        s = self.s
        r = fn(s, **kw)
        rr = {k: v for k, v in r.items() if k not in ("plan",)}
        s.calls.append(dict(tool=name, stage=self.stage, step=s.step_id, **rr))
        s.event("tool", tool=name, stage=self.stage, **rr)
        print(f"  [{name}] {r.get('status')}" + (f": {r.get('why')}" if r.get("why") else "") + f"  ({self._steps()})", flush=True)
        return r

    def mark(self, stage, info=""):
        """Enter a stage without a gate (T032: the student stages run back to back)."""
        self.stage = stage
        self.s.event("stage", stage=stage)
        title = (STAGE_TITLES_SF.get(stage) if self.cfg["run"].get("flow") == "student_first" else None) or STAGE_TITLES.get(stage, stage)
        print(f"===== [{stage}] {title}  {self._steps()}" + (f"  {info}" if info else ""), flush=True)

    def enter(self, stage, info=""):
        self.mark(stage, info)
        k = self.gate(stage, info)
        if k == "q":
            raise OperatorStop(f"operator ended before {stage}")
        if k == "h":
            raise HomeRequest(f"operator chose h (home) before {stage}")

    def leave(self, stage):
        if self.stop_after == stage:
            raise StopAfter(stage)

    def a2_recover_ok(self):
        if self.cfg["run"].get("flow") == "student_first":
            return True                      # T032: no step budget; whether to regrasp is the referee's call
        rec = self.g["a2_retreat"] or self.g["a2_g1"]
        ok = (not rec) or self.s.step_id <= int(self.g["a2_recover_max_step"])
        if not ok:
            self.s.recoveries.append(dict(at="a2_recover_skipped", step=self.s.step_id, why="step budget guard"))
        return ok

    # ------------------------------------------------------------------ A2 (+ A2.5)
    def do_a2(self, last=False):
        s, g = self.s, self.g
        LC = last and g["it5_lastchance"]
        r = self.call("grasp_lift", T.grasp_lift, budget=self._budget("a2_budget"))
        if r.get("unsure"):
            name = ("左", "右")[s.side]
            k = s.confirm(f"  A2：{name}手已闭合并抬起 ≥ {s.LIFT_MIN * 100:.0f} cm，但夹爪读数 {r['grip_raw']:.3f} 按刻度是空夹。"
                          f"{name}手里夹着钥匙吗？ y 有（按在握继续 A2.5）/ n 没有（回撤重抓）/ h 结束本局并两臂归零 / q 结束本局", "ynhq",
                          kind="a2_holding", options=[("y", "有钥匙：按在握继续 A2.5"), ("n", "没有：回撤重抓"), ("q", "结束本局")],
                          operator_only=[("h", "结束本局并两臂归零（张爪、抬起、回开始位姿）")],
                          moves="yn", safe="q", facts=dict(grip_raw=r["grip_raw"], lifted_cm=s.LIFT_MIN * 100),
                          note=f"Look at the {('left', 'right')[s.side]} wrist camera (and cam_high): is the key held between "
                               "that gripper's fingers and lifted off the table? y = yes; n = the fingers are closed on "
                               "nothing (the key is still on the table); q if you cannot tell.")
            if k == "q":
                raise OperatorStop("operator ended at the A2 grasp check")
            if k == "h":
                raise HomeRequest("operator chose h at the A2 grasp check")
            if k == "y":
                s.hold_ref[s.side] = float(r["grip_raw"])
                s.recoveries.append(dict(at="a2_operator_holding", step=s.step_id, grip_raw=r["grip_raw"]))
                r = dict(r, status="ok", holding=True, operator="holding")
            else:
                s.said_empty.add(s.side)
                s.recoveries.append(dict(at="a2_operator_empty", step=s.step_id, grip_raw=r["grip_raw"]))
                r = dict(r, status="failed", why="operator: the giver holds nothing after A2")
        if r["status"] == "budget" and g["a2_holdok"] and r.get("holding"):
            r = dict(r, status="ok", holdok=True)
            s.recoveries.append(dict(at="a2_holdok", step=s.step_id))
        if r["status"] == "ok" and g["a2_g1"] and s.gm(s.side) > float(g["a2_g1_max"]):
            if LC:
                s.recoveries.append(dict(at="lastchance_g1", step=s.step_id, gm=s.gm(s.side)))
            else:
                r = dict(r, status="failed", why="G1 giver opening %.2f > %.2f after A2" % (s.gm(s.side), float(g["a2_g1_max"])))
        if r["status"] == "ok" and g["a2_r1vis"]:
            try:
                if T.key_still_on_table(s):
                    if LC:
                        s.recoveries.append(dict(at="lastchance_r1", step=s.step_id))
                    else:
                        r = dict(r, status="failed", why="R1 vision: key still on the table")
            except Exception:  # noqa: BLE001  (simulator: a vision error never vetoes)
                pass
        if r["status"] != "ok":
            return r
        if s.holding(s.side) and (g["a3_ktfix"] or s.kt_att is None):
            s.kt_att = "giver"
        if self.skip_a25():
            s.event("a25_skipped", giver=F.NM[s.side], why="gstkc.a25_skip: the student goes on into the handover")
            return r
        r2 = self.call("exchange_pose", T.exchange_pose, budget=40, fast=bool(g["fast_a25"]))
        if r2["status"] == "budget" and g["a25_b1"] and s.holding(s.side):
            r2 = self.call("exchange_pose", T.exchange_pose, budget=40, fast=False)
        return r2

    def regrasp(self):
        s = self.s
        if self.g["a2_retreat"] or self.g["a2_g1"]:
            T.retreat(s, self.hold)
        self.call("perceive_scene", T.perceive_scene, again=True)
        s.G_nom = T.nominal_giver_grasp(s)
        return self.do_a2(last=True)

    # ------------------------------------------------------------------ the fixed order
    def run(self) -> dict:
        s, g = self.s, self.g
        t0 = time.time()
        outcome = "completed"
        try:
            if self.cfg["run"].get("flow") == "student_first":
                self.res["flow"] = "student_first"
                self._student_first()
                raise _Done()
            if self.judged():
                self.res["flow"] = "gstkc_astra"
                self._gstkc_judged()
                raise _Done()
            self.enter("perceive")
            r = self.call("perceive_scene", T.perceive_scene)
            if self.start_at == "carry":
                if self.giver is None:
                    raise StageFail("perceive", "--start-at carry 需要 --giver left|right")
                s.side = self.giver
                if s.lock is None:
                    raise StageFail("perceive", r.get("why") or "no lock estimate")
            elif r["status"] != "ok":
                raise StageFail("perceive", r.get("why"))
            self.res["giver"] = F.NM[s.side]
            self.leave("perceive")

            self.enter("plan", f"giver {F.NM[s.side]} -> receiver {F.NM[s.receiver]}")
            r = self.call("plan_reach", T.plan_reach)
            if not r.get("feasible"):
                print("  注意：可达检查没通过（仿真里只记日志、不中止）", flush=True)
            self.leave("plan")

            self.enter("settle")
            r, self.hold = T.settle(s, int(self.cfg["run"]["settle_steps"]))
            self.leave("settle")

            if self.start_at == "carry":
                self.enter("a3", "start-at carry：操作员把钥匙放进接收手两指之间")
                self.place_key_in_receiver()
                self.leave("a3")
            else:
                s.G_nom = T.nominal_giver_grasp(s)
                self.enter("a2")
                r = self.do_a2()
                if r["status"] != "ok" and self.cfg["run"]["recover"] and "a2_retry" not in self.used and self.a2_recover_ok():
                    self.used.add("a2_retry")
                    s.recoveries.append(dict(at="a2", step=s.step_id, why=r.get("why"), action="perceive_scene + grasp_lift"))
                    r = self.regrasp()
                if r["status"] != "ok":
                    raise StageFail("a2", r.get("why", r["status"]))
                self.leave("a2")

                self.enter("a3")
                r = self.call("handover", T.handover, budget=self._budget("a3_budget"))
                if r["status"] != "ok" and self.cfg["run"]["recover"] and "a3_retry" not in self.used:
                    self.used.add("a3_retry")
                    if r.get("giver_holding"):
                        s.recoveries.append(dict(at="a3", step=s.step_id, action="exchange_pose + handover"))
                        r2 = self.call("exchange_pose", T.exchange_pose, budget=40, fast=bool(g["fast_a25"]))
                        if r2["status"] == "ok":
                            r = self.call("handover", T.handover, budget=self._budget("a3_budget"))
                    elif not r.get("receiver_holding") and self.a2_recover_ok():
                        s.recoveries.append(dict(at="a3", step=s.step_id, action="regrasp + exchange + handover"))
                        if self.regrasp()["status"] == "ok":
                            r = self.call("handover", T.handover, budget=self._budget("a3_budget"))
                if r["status"] != "ok":
                    raise StageFail("a3", r.get("why", r["status"]))
                self.leave("a3")

            rate = float(g["fast_carry_rate"])
            if g.get("it5_late_carry") and s.step_id > int(g["it5_late_carry_step"]):
                rate = float(g["it5_late_carry"])
                self.res["late_carry"] = dict(step=s.step_id, rate=rate)
            self.enter("carry")
            r = self.call("carry_to_lock", T.carry_to_lock, budget=int(g["carry_budget"]), rate=rate)
            if r["status"] != "ok":
                raise StageFail("carry", r.get("why", r["status"]))
            self.leave("carry")

            self.enter("a4")
            r = self.call("insert_and_turn", T.insert_and_turn, budget=int(g["a4_budget"]))
            self.res["a4"] = {k: v for k, v in r.items() if k not in ("log",)}
            if r["status"] != "ok":
                raise StageFail("a4", r.get("why", r["status"]))
            self.leave("a4")
        except _Done:
            pass
        except StopAfter as e:
            outcome = f"stopped_after_{e.args[0]}"
        except StageFail as e:
            outcome = "failed"
            self.res["why"] = str(e.why)
        except HomeRequest as e:
            outcome = "operator_home"          # T033: finish() homes without asking again
            self.res["why"] = str(e)
            self.res["home_requested"] = True
        except OperatorStop as e:
            outcome = "operator_stop"
            self.res["why"] = str(e)
        except (HardwareFault, SafetyStop) as e:
            outcome = "fault"
            self.res["why"] = f"{type(e).__name__}: {e}"
        except Exception as e:  # noqa: BLE001  (a bug or a lost service must not leave the run undocumented)
            outcome = "fault"
            self.res["why"] = f"{type(e).__name__}: {e}"
            self.res["error"] = traceback.format_exc()[-2500:]
        try:
            s.world.hold()
        except Exception:  # noqa: BLE001
            pass
        self.res.update(outcome=outcome, fail_stage=None if outcome in ("completed",) or outcome.startswith("stopped_after") else self.stage,
                        steps=s.step_id, seconds=round(time.time() - t0, 1), key_flip=s.key_flip,
                        lock=None if s.lock is None else dict(xy=list(map(float, s.lock["xy"])), yaw=float(s.lock["yaw"]), src=s.lock_src))
        return self.res

    # ------------------------------------------------------------------ T040 zs: gstkc order, Astra judges every stage
    def judged(self) -> bool:
        if getattr(self.s, "judge", None) is not None and getattr(self.s.judge, "active", False) \
                and self.cfg["run"].get("flow") == "gstkc":
            self.s.judged = True        # tools._run_student: gripper-scale "key dropped" no longer ends a chunk
            return True
        return False

    def _judged_unused(self) -> bool:
        j = getattr(self.s, "judge", None)
        return j is not None and getattr(j, "active", False) and self.cfg["run"].get("flow") == "gstkc"

    def jask(self, kind, question, opts, facts=None, note="", safe="h", moves=""):
        """One Astra decision with the three cameras and the script's facts. The arms hold while it thinks; that wait
        does not count against the trial time cap (world.judge_wait). Falls back to the operator only if Astra fails."""
        s = self.s
        J = s.judge
        t0 = time.monotonic()
        prompt = question + "  " + " / ".join(f"{k} {t}" for k, t in opts)
        note = (note + " " if note else "") + ("If you are only unsure what happened (e.g. where the key is), choose h (the "
                                                 "run ends and both arms go home), not q: q leaves the arms standing where they are.")
        k = J.ask(kind, question, opts, facts=dict(s.judge_facts(), stage=self.stage, **(facts or {})),
                  keys=getattr(s.world, "keys", None), human=lambda: s.world.ask(prompt, "".join(k_ for k_, _ in opts)),
                  safe=safe, moves=moves, note=note)
        dt = time.monotonic() - t0
        w = s.world
        if hasattr(w, "judge_wait"):
            w.judge_wait(dt)
        s.event("astra", decision=kind, choice=k, wait_s=round(dt, 1))
        if k == "q":
            raise OperatorStop(f"{kind}: Astra / operator chose q (stop, arms hold)")
        if k == "h":
            raise HomeRequest(f"{kind}: Astra / operator chose h (end and home)")
        return k

    def _a2_facts(self, r):
        s = self.s
        zc = getattr(s, "_z_close", None)
        return dict(script_status=r.get("status"), script_why=r.get("why"), student_steps=r.get("steps"),
                    giver=F.NM[s.side], giver_gripper_raw=r.get("grip_raw"), giver_closed=bool(s.gm(s.side) < 0.5),
                    giver_lift_mm=None if zc is None else round((float(s.tcp(s.side)[2, 3]) - zc) * 1e3, 1),
                    giver_tip_height_mm=round((float(s.tcp(s.side)[2, 3]) - s.table_z) * 1e3, 1))

    def _gstkc_judged(self):
        """perceive -> plan (log only) -> settle -> A2 -> A2.5 -> A3 -> carry -> A4, as the simulator's gstkc route; the
        scripts and students execute, Astra decides at the end of every stage (no step budget / gripper-scale verdicts).
        T040 (user 11-15, "解除这个限制让 astra 做判断"): NO step limit decides anything on the real robot. The students run in
        chunks of run.judge_check_steps simulator steps only so that Astra can look; continue / retry / re-insert are
        never capped by a count. What still ends a run: Astra (or the operator) choosing h / q / f, the safety gate, and
        safety.yaml max_trial_s on the moving time (Astra's thinking time excluded)."""
        s, g = self.s, self.g
        g["student_ask_every"] = None      # the chunks below ARE the checkpoints; no second "student stuck?" question
        chk = int(self.cfg["run"].get("judge_check_steps") or 50)          # a checkpoint for Astra, not a limit
        chk_motion = int(self.cfg["run"].get("judge_check_motion") or 150)  # same for the scripted carry / A4 loops
        s.unlimited, s.limit = True, 10 ** 9                               # no episode step budget either
        # T040 (11-16 00:35: after Astra said "holds the key" the reading drifted 0.0115 -> 0.005 and the A2.5 script
        # declared the key lost): a hold Astra confirmed stays a hold while the reading is within 0.02 of it
        s.hold_ref_tol = max(float(getattr(s, "hold_ref_tol", 0.006)), 0.02)
        self.enter("perceive")
        r = self.call("perceive_scene", T.perceive_scene)
        if self.start_at == "carry":
            if self.giver is None:
                raise StageFail("perceive", "--start-at carry 需要 --giver left|right")
            s.side = self.giver
        elif r["status"] != "ok":
            raise StageFail("perceive", r.get("why"))
        self.res["giver"] = F.NM[s.side]
        self.leave("perceive")
        self.enter("plan", f"giver {F.NM[s.side]} -> receiver {F.NM[s.receiver]}")
        r = self.call("plan_reach", T.plan_reach)
        if not r.get("feasible"):
            print("  注意：可达检查没通过（只记日志，不中止）", flush=True)
        self.leave("plan")
        self.enter("settle")
        r, self.hold = T.settle(s, int(self.cfg["run"]["settle_steps"]))
        self.leave("settle")
        hand = lambda a: ("left", "right")[a]   # noqa: E731

        if self.start_at == "carry":
            self.enter("a3", "start-at carry：操作员把钥匙放进接收手两指之间")
            self.place_key_in_receiver()
            self.leave("a3")
        else:
            # ---------------- A2
            s.G_nom = T.nominal_giver_grasp(s)
            self.enter("a2")
            ext = regrasps = 0
            while True:
                r = self.call("grasp_lift", T.grasp_lift, budget=chk)
                opts = [("y", f"{hand(s.side)} hand holds the key and has lifted it off the table: go on to the handover"),
                        ("c", "not yet: the hand is approaching / descending / closing on the key: let the student continue"),
                        ("r", "the grasp failed or is stuck (key not between the fingers, pushed away, hand hovering "
                              "or wandering): open, retreat and regrasp")]
                opts.append(("h", "give up: end the run and bring the arms home"))
                opts.append(("q", Q_TEXT))
                k = self.jask("a2_result", f"A2 检查点（这一段学生走了 {r.get('steps')} 步，第 {ext + 1} 段）：{hand(s.side)}手抓起钥匙了吗？",
                              opts, facts=dict(self._a2_facts(r), chunk=ext + 1, regrasps=regrasps), moves="ycrh",
                              note=f"Look mainly at the {hand(s.side)} wrist camera and cam_high. There is no step limit: "
                                   "the student only paused so that you can look; the script's own check (gripper "
                                   "reading) is often wrong on the real arm: judge from the images. c when the fingers "
                                   "are still open but near the key or moving toward it; r only when it is clearly not "
                                   "making progress (same place as at the previous checkpoint, or the key moved away).")
                if k == "y":
                    if s.gm(s.side) < 0.5:
                        s.hold_ref[s.side] = float(s.obs.q[F.GRIPS[s.side]])
                    s.kt_att = "giver"
                    break
                if k == "c":
                    ext += 1
                    continue
                regrasps += 1
                s._grip_latched = False                  # Astra chose retreat + regrasp: the giver may open again
                T.retreat(s, self.hold)
                self.call("perceive_scene", T.perceive_scene, again=True)
                s.G_nom = T.nominal_giver_grasp(s)
                ext = 0
            self.leave("a2")
            # ---------------- A2.5 (script)
            if not self.skip_a25():
                ext = 0
                while True:
                    r = self.call("exchange_pose", T.exchange_pose, budget=40, fast=bool(g["fast_a25"]) and ext == 0)
                    if r["status"] == "ok":
                        break
                    opts = [("y", "the key is held up near the middle between the arms: start the handover anyway"),
                            ("c", "keep moving the giver to the handover pose")]
                    opts += [("h", "end the run and bring the arms home"), ("q", Q_TEXT)]
                    k = self.jask("a25_result", f"A2.5 交接位没走完（{r.get('why') or r['status']}），怎么办？", opts,
                                  facts=dict(script_status=r["status"], script_why=r.get("why")), moves="ych")
                    if k == "y":
                        break
                    ext += 1
            # ---------------- A3
            self.enter("a3")
            ext = 0
            while True:
                r = self.call("handover", T.handover, budget=chk)
                rc = s.receiver
                opts = [("y", f"the {hand(rc)} (receiving) hand holds the key and the {hand(s.side)} hand has let go: go on "
                              "to carry it to the lock"),
                        ("c", "the handover is still in progress: let the student continue"),
                        ("o", f"the {hand(rc)} hand holds the key firmly but the {hand(s.side)} hand is still closed on it: "
                              f"open the {hand(s.side)} hand now"),
                        ("r", "the key fell on the table: regrasp from the start")]
                opts += [("h", "end the run and bring the arms home"), ("q", Q_TEXT)]
                k = self.jask("a3_result", f"A3 检查点（这一段学生走了 {r.get('steps')} 步，第 {ext + 1} 段；没有步数上限）：钥匙交到{hand(rc)}手了吗？", opts,
                              facts=dict(script_status=r.get("status"), script_why=r.get("why"), receiver=hand(rc),
                                         receiver_holding_by_scale=r.get("receiver_holding"),
                                         giver_holding_by_scale=r.get("giver_holding"),
                                         receiver_gripper_raw=round(float(s.obs.q[F.GRIPS[rc]]), 4),
                                         giver_gripper_raw=round(float(s.obs.q[F.GRIPS[s.side]]), 4)),
                              moves="ycorh",
                              note="Look at both wrist cameras and cam_high. The key is held when it sits between the "
                                   "closed fingers of that hand and does not hang from the other hand.")
                if k == "c":
                    ext += 1
                    continue
                if k == "o":
                    c = s.hold_cmd()
                    c[7 * rc + 6] = 0.0
                    c[7 * s.side + 6] = 1.0
                    for _ in range(10):
                        s.replay(c)
                    continue
                if k == "r":
                    regrasps += 1
                    s._grip_latched = False
                    T.retreat(s, self.hold)
                    self.call("perceive_scene", T.perceive_scene, again=True)
                    s.G_nom = T.nominal_giver_grasp(s)
                    self.stage = "a2"
                    while True:                       # regrasp: same checkpoints, no step limit
                        rr = self.call("grasp_lift", T.grasp_lift, budget=chk)
                        k2 = self.jask("a2_result", "重抓检查点：抓起钥匙了吗？",
                                       [("y", "holds the key lifted: go on to the handover"),
                                        ("c", "still approaching / closing: let the student continue"),
                                        ("h", "end the run and home"), ("q", Q_TEXT)],
                                       facts=self._a2_facts(rr), moves="ych")
                        if k2 == "y":
                            break
                    s.kt_att = "giver"
                    if not self.skip_a25():
                        self.call("exchange_pose", T.exchange_pose, budget=40, fast=bool(g["fast_a25"]))
                    self.stage = "a3"
                    ext = 0
                    continue
                # y
                if s.gm(rc) < 0.5:
                    s.hold_ref[rc] = float(s.obs.q[F.GRIPS[rc]])
                s.kt_att = "receiver"
                s.world.hold_arms = set()
                break
            self.leave("a3")

        # ---------------- carry
        rate = float(g["fast_carry_rate"])
        self.enter("carry")
        ext = 0
        while True:
            r = self.call("carry_to_lock", T.carry_to_lock, budget=chk_motion, rate=rate)
            opts = [("y", "the key hangs blade-down above or right next to the keyhole: start inserting"),
                    ("c", "the hand is still on its way to the lock: keep carrying")]
            opts += [("h", "end the run and bring the arms home"), ("q", Q_TEXT)]
            k = self.jask("carry_result", f"搬运结束（{r.get('status')}）：钥匙到锁孔上方了吗？", opts,
                          facts=dict(script_status=r.get("status"), script_why=r.get("why"), lock_source=s.lock_src,
                                     joint_err_max_deg=r.get("joint_err_max_deg"), tip_err_xy_mm=r.get("tip_err_xy_mm")),
                          moves="ych", note="A few mm to ~2 cm off the keyhole is fine: A4 aligns it with KPNet.")
            if k == "y":
                break
            ext += 1
        self.leave("carry")

        # ---------------- A4
        self.enter("a4")
        tries = 0
        while True:
            r = self.call("insert_and_turn", T.insert_and_turn, budget=chk_motion)
            self.res["a4"] = {k_: v for k_, v in r.items() if k_ not in ("log",)}
            opts = [("g", "success: the blade is inside the keyhole and the key was turned clockwise about 30 deg or more"),
                    ("c", "not done yet but the key is still in the hand near / in the keyhole: keep inserting / turning")]
            opts += [("f", "failed: end the run (the arms then go home)"), ("q", Q_TEXT)]
            k = self.jask("a4_result", f"A4 结束（{r.get('status')}）：钥匙插进去并顺时针转了吗？", opts,
                          facts=dict(script_status=r.get("status"), script_why=r.get("why"), turned_deg=r.get("turned_deg"),
                                     depth_mm=r.get("depth_mm")), moves="cf", safe="f",
                          note="Success = the blade is in the keyhole and the key was turned clockwise ~30 deg. A key "
                               "resting on the lock top or at the keyhole entrance is not a success.")
            if k == "g":
                self.res["judge_verdict"] = True
                break
            if k == "f":
                self.res["judge_verdict"] = False
                raise StageFail("a4", "Astra: failed after A4 (" + str(r.get("why") or r.get("status")) + ")")
            tries += 1
        self.leave("a4")

    # ------------------------------------------------------------------ T032 student_first
    def _student_first(self):
        """start gate -> perceive (no motion) -> settle -> A2 + A3 students back to back -> kpnet_solve -> carry gate ->
        carry -> a4 gate -> a4. Stage failures raise StageFail (caught in run())."""
        s, g = self.s, self.g
        self.enter("start", "Astra 放行后：感知（不动臂）→ 接收手先去锁上方勘察锁孔再回 HOME → 学生抓取 → 学生交接（中间不停）→ KPNet 解算 → 搬运 → 插入")
        self.stage = "perceive"
        r = self.call("perceive_scene", T.perceive_scene)
        if self.start_at == "carry":
            if self.giver is None:
                raise StageFail("perceive", "--start-at carry 需要 --giver left|right")
            s.side = self.giver
            if s.lock is None:
                raise StageFail("perceive", r.get("why") or "no lock estimate")
        elif r["status"] != "ok":
            raise StageFail("perceive", r.get("why"))
        self.res["giver"] = F.NM[s.side]
        self.leave("perceive")
        if self.cfg["components"]["insert"].get("survey", True):
            # T032: keyhole measured by the receiver's wrist KPNet while that arm is still empty (at the insertion hover
            # the hole is at the edge of the narrow real wrist view); back to HOME before the students start
            self.stage = "survey"
            sv = self.call("survey_lock", T.survey_lock)
            self.res["survey"] = {k: v for k, v in sv.items() if k not in ("status",)}
            if sv["status"] != "ok":
                print("  勘察锁孔没成功：搬运和 A4 仍按摆放表的锁位置，A4 悬停时再试着找锁孔", flush=True)
        self.leave("plan")                 # no plan stage here (reach is part of kpnet_solve); --stop-after plan stops here
        self.stage = "settle"
        r, self.hold = T.settle(s, int(self.cfg["run"]["settle_steps"]))
        self.leave("settle")

        if self.start_at == "carry":
            self.enter("a3", "start-at carry：操作员把钥匙放进接收手两指之间")
            self.place_key_in_receiver()
            self.leave("a3")
        else:
            s.G_nom = T.nominal_giver_grasp(s)
            self.mark("a2", f"giver {F.NM[s.side]}；学生不设步数上限，每 {g.get('student_ask_every')} 步没进展问 Astra")
            r = self.do_a2()
            if r["status"] != "ok" and self.cfg["run"]["recover"] and "a2_retry" not in self.used:
                self.used.add("a2_retry")
                s.recoveries.append(dict(at="a2", step=s.step_id, why=r.get("why"), action="retreat + perceive_scene + grasp_lift"))
                r = self.regrasp()
            if r["status"] != "ok":
                raise StageFail("a2", r.get("why", r["status"]))
            self.leave("a2")

            self.mark("a3", "学生接着做交接" + ("（不跑 A2.5 脚本）" if self.skip_a25() else "（A2.5 脚本已把钥匙送到交接位）"))
            r = self.call("handover", T.handover, budget=self._budget("a3_budget"))
            if r["status"] != "ok" and self.cfg["run"]["recover"] and "a3_retry" not in self.used:
                self.used.add("a3_retry")
                if r.get("giver_holding"):
                    s.recoveries.append(dict(at="a3", step=s.step_id, action="handover again" if self.skip_a25() else "exchange_pose + handover"))
                    ok = True
                    if not self.skip_a25():
                        ok = self.call("exchange_pose", T.exchange_pose, budget=40, fast=bool(g["fast_a25"]))["status"] == "ok"
                    if ok:
                        r = self.call("handover", T.handover, budget=self._budget("a3_budget"))
                elif not r.get("receiver_holding"):
                    s.recoveries.append(dict(at="a3", step=s.step_id, action="regrasp + handover"))
                    if self.regrasp()["status"] == "ok":
                        r = self.call("handover", T.handover, budget=self._budget("a3_budget"))
            if r["status"] != "ok":
                raise StageFail("a3", r.get("why", r["status"]))
            self.leave("a3")

        self.mark("kpnet")
        kr = self.call("kpnet_solve", T.kpnet_solve)
        rate = float(g["fast_carry_rate"])
        rs = kr.get("reach") or {}
        self.enter("carry", f"KPNet 解算：接收手在握 {kr.get('receiver_holding')}，锁点可见 {kr.get('lock_points_visible')}/3，"
                            f"钥匙点可见 {kr.get('key_points_visible')}/5，锁孔 KPNet 拟合 {'有' if kr.get('lock_kpnet') else '无'}；"
                            f"预插入 / 落座位姿可达 {rs.get('pre_insert_and_seat_reachable')}（顺时针余量 {rs.get('clockwise_turn_room_deg')}°，"
                            f"{'A4 要分几次换握转' if rs.get('ratchet_needed') else '一次转到位'}）")
        r = self.call("carry_to_lock", T.carry_to_lock, budget=int(g["carry_budget"]), rate=rate)
        T.carry_facts(s, r)
        if r["status"] == "budget" and s.holding(s.receiver):
            # T032 (11-14 19:12): carry ended right above the lock but outside its joint tolerance; the run used to end
            # here without A4. Now the a4 gate decides from the cameras + the residual (kpnet_solution.carry).
            s.recoveries.append(dict(at="carry_budget_to_a4_gate", step=s.step_id, joint_err_max_deg=r.get("joint_err_max_deg"),
                                     tip_err_xy_mm=r.get("tip_err_xy_mm")))
        elif r["status"] != "ok":
            raise StageFail("carry", r.get("why", r["status"]))
        self.leave("carry")

        self.enter("a4", f"搬运 {r['status']}（关节残差 {r.get('joint_err_max_deg')}°，钥匙尖离目标水平 {r.get('tip_err_xy_mm')} mm）；"
                         f"锁位来源 {s.lock_src}，钥匙在手方向 {r.get('teeth_sign')}，G 来源 {r.get('g_src')}")
        r = self.call("insert_and_turn", T.insert_and_turn, budget=int(g["a4_budget"]))
        self.res["a4"] = {k: v for k, v in r.items() if k not in ("log",)}
        if r["status"] != "ok":
            raise StageFail("a4", r.get("why", r["status"]))
        self.leave("a4")

    # ------------------------------------------------------------------ --start-at carry
    def place_key_in_receiver(self, n_close=15):
        """Operator puts the key between the receiver's open fingers (blade down, as after a handover); the receiver
        closes, the giver stays open. Then the run continues with carry (deploy_real.md §5.1 S4/S5)."""
        s = self.s
        k = s.world.ask("把钥匙放进接收手两指之间（钥匙尖朝下、和交接后一样），放好按 c 夹紧 / h 结束本局并两臂归零 / q 结束", "chq")
        if k == "q":
            raise OperatorStop("operator ended before closing the receiver")
        if k == "h":
            raise HomeRequest("operator chose h before closing the receiver")
        c = s.hold_cmd()
        c[7 * s.side + 6] = 1.0
        c[7 * s.receiver + 6] = 0.0
        for _ in range(n_close):
            s.replay(c)
        if not s.holding(s.receiver):
            raise StageFail("a3", "receiver not holding after closing (gripper model: %.3f)" % s.gm(s.receiver))
        s.kt_att = "receiver"


def finish(sess, res: dict, ask, judge=None) -> dict:
    """Always runs: operator verdict, then optionally release + lift + joint lines back to the start pose.
    T029: with an Astra referee the verdict and the homing question go to Astra first (the person can answer instead;
    the homing answer is shown with a countdown). Releasing a key the receiver still holds without a success verdict
    stays with the person (judge.home_drop: ask); so does homing after an operator stop / fault."""
    out = {}
    if ask is None:
        return out
    if getattr(judge, "zs_consent", False):
        # T040 zs: the operator consented once to the whole run (incl. homing at the end); the verdict is Astra's A4
        # decision (no second grading); homing asks only after the operator's own q / a safety stop / a fault
        out["verdict"] = res.get("judge_verdict", False if res.get("outcome") == "failed" else None)
        out["verdict_by"] = "astra" if "judge_verdict" in res else "outcome"
        try:
            stopped = res.get("outcome") in ("operator_stop", "fault")
            k = "h"
            if stopped and not res.get("home_requested"):
                k = ask("本局因你按 q / 安全停止而结束，两臂现在保持。h 张爪、抬起、两臂回开始位姿 / n 保持不动（之后用 EVA 回 HOME）", "hn")
            if k == "h":
                print("  收尾：张爪、抬起、两臂回开始位姿", flush=True)
                out["home"] = go_start(sess)
        except (OperatorStop, HardwareFault, SafetyStop) as e:
            out["finish_error"] = f"{type(e).__name__}: {e}"
        return out
    try:
        gq = "本局判定：g 成功（插入且顺时针转过约 30°）/ f 失败 / s 不判"
        hq = "收尾：h 松开接收手、抬起、两臂关节直线回到开始位姿 / n 两臂保持不动（之后用 EVA 回 HOME）"
        if judge is None or not judge.active:
            k = ask(gq, "gfs")
        else:
            facts = dict(sess.judge_facts(), outcome=res.get("outcome"), fail_stage=res.get("fail_stage"), why=res.get("why"),
                         turned_deg=res.get("turned_deg"))
            k = judge.ask("grade", "本局判定：成功了吗？", [("g", "成功（插入且顺时针转过约 30°）"), ("f", "失败")],
                          operator_only=[("s", "不判")], facts=facts, safe="f", keys=getattr(sess.world, "keys", None),
                          human=lambda: ask(gq, "gfs"),
                          note="Success = the key's blade is inside the lock's keyhole and the key was turned clockwise "
                               "about 30 degrees. A key lying on the table, held above the lock, or only resting at the "
                               "keyhole entrance is a failure.")
        out["verdict"] = {"g": True, "f": False}.get(k)
        if res.get("home_requested"):
            k = "h"                            # T033: the operator already chose h (home) where the arms stopped
            print("  收尾：按你选的 h，张爪、抬起、两臂回开始位姿", flush=True)
        elif judge is None or not judge.active:
            k = ask(hq, "hn")
        else:
            stopped = str(res.get("outcome", "")).startswith(("operator", "safety", "hardware", "fault"))
            held = any(sess.closed_on_something(a) for a in (0, 1))
            drop = held and out["verdict"] is not True and judge.cfg.get("home_drop", "ask") == "ask"
            k = judge.ask("home", "收尾：松开接收手、抬起、回开始位姿？",
                          [("h", "松开接收手、抬起、两臂关节直线回到开始位姿"), ("n", "两臂保持不动（之后用 EVA 回 HOME）")],
                          facts=dict(sess.judge_facts(), verdict=out["verdict"], outcome=res.get("outcome")),
                          moves="h", safe="n", need_operator="h" if (drop or stopped) else "",
                          keys=getattr(sess.world, "keys", None), human=lambda: ask(hq, "hn"),
                          note="h is the normal end of a run when nobody is near the arms and nothing would fall in a "
                               "harmful way. Choose n if a person is near the arms or a hand looks stuck on the lock.")
        if k == "h":
            out["home"] = go_start(sess)
    except (OperatorStop, HardwareFault, SafetyStop) as e:
        out["finish_error"] = f"{type(e).__name__}: {e}"
    return out


def go_start(sess, dq=0.04, lift=0.06):
    """Open both grippers, move each arm's TCP away (IK), then joint lines (<= dq rad / step) to the start pose.
    T033: the arms may stop anywhere (e.g. still in the handover, 11-14 23:39 / 11-15 00:00), where a plain 6 cm lift
    can be refused by the station clearance check: per arm (the giver first) the first of up / back along its fingers /
    up + back that the clearance check accepts from where the arms are; then the arms go home one after the other."""
    s = sess
    w = s.world
    prev_home, w.going_home = getattr(w, "going_home", False), True
    w.hold_arms = set()
    out = dict(steps=0, lifts={})
    try:
        c = s.hold_cmd()
        c[list(F.GRIPS)] = 1.0
        for _ in range(8):
            s.replay(c)
        order = (s.side, 1 - s.side) if s.side in (0, 1) else (0, 1)
        for arm in order:
            T6 = s.link6(arm)
            back = -T6[:3, 0]                       # link6 x = along the fingers: back out of the other hand / the lock
            moves = (("up", np.array([0.0, 0.0, lift])), ("back", back * lift),
                     ("up_back", np.array([0.0, 0.0, lift * 0.7]) + back * lift * 0.7))
            done = None
            for name, dp in moves:
                T6t = T6.copy()
                T6t[:3, 3] += dp
                q, ep, er = s.fk.solve_link6(s.obs.q, arm, T6t, margin_rad=s.ik_margin, iters=60, lam=0.02)
                if ep >= 0.005:
                    continue
                tgt = F.to_sim(q)
                tgt[list(F.GRIPS)] = 1.0
                full = s.hold_cmd()
                full[F.ARM_JOINTS[arm]] = tgt[F.ARM_JOINTS[arm]]
                full[list(F.GRIPS)] = 1.0
                ok = getattr(w, "clear_ok", None)
                if ok is not None and not ok(full):
                    continue
                out["steps"] += _joint_line(s, tgt, dq, arms=(arm,))
                done = name
                break
            out["lifts"][F.NM[arm]] = done
        # T040: zs sets sess.home_q_raw = the station HOME, so every run ends AT HOME (was: back to this run's start
        # pose, which let a few degrees of offset carry over and pile up from run to run until the start check refused)
        tgt = F.to_sim(getattr(s, "home_q_raw", None) if getattr(s, "home_q_raw", None) is not None else s.start_q_raw)
        tgt[list(F.GRIPS)] = 1.0
        # HOME lies inside the normal filter's limit margin: these last joint lines run with the return filter of
        # student_rollout (margin 0, return speed), the way its retrace / direct_home go back to HOME
        prev = w.homing(True)
        try:
            for arm in order:
                out["steps"] += _joint_line(s, tgt, dq, arms=(arm,))
        finally:
            w.homing(prev)
    finally:
        w.going_home = prev_home
    out["err_deg"] = round(float(np.degrees(np.abs(F.to_sim(s.obs.q) - tgt)[np.r_[F.ARM_JOINTS[0], F.ARM_JOINTS[1]]].max())), 2)
    return out


def _joint_line(s, tgt_sim, dq, arms=(0, 1), n_max=400, settle_steps=10):
    """T040: once the command has reached the target, wait at most settle_steps for the arm (the real wrists keep a
    steady 0.5-1 deg offset from their command: 11-15 22:54 the loop waited the full 400 steps = 48 s at HOME)."""
    n = 0
    at_target = 0
    for _ in range(n_max):
        st = s.q_sim()
        # T040: arms not in `arms` keep their LAST COMMAND (was: hold_cmd = measured joints, re-commanded every step, so
        # the steady gravity sag of the idle arm ratcheted it down ~0.15 deg per step: 3.4 deg over one homing line)
        cmd = np.asarray(s.last_cmd, np.float64).copy()
        d_all = 0.0
        for a in arms:
            idx = F.ARM_JOINTS[a]
            d = tgt_sim[idx] - st[idx]
            d_all = max(d_all, float(np.abs(d).max()))
            cmd[idx] = st[idx] + d * min(1.0, dq / max(np.abs(d).max(), 1e-9))
        cmd[list(F.GRIPS)] = tgt_sim[list(F.GRIPS)]
        if d_all < 0.01:
            break
        if d_all <= dq:                      # the command is now the target itself: the rest is the arm's own offset
            at_target += 1
            if at_target > settle_steps:
                s.event("joint_line_settled", arms=[F.NM[a] for a in arms], err_deg=round(float(np.degrees(d_all)), 2))
                break
        s.limit = max(s.limit, s.step_id + 2)       # going home is not part of the episode budget
        s.replay(cmd)
        n += 1
    return n
