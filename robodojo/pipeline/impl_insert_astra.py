"""S4-S6 by one gpt-6-astra turn (user 2026-11-12: one Astra turn covers S4-S6; it gets measure_plug_offset and
robodojo_act only, no student tools; the stage machine does the rest).

Built from astra_run.py (T018) without changing it: the same CodexAgent / ToolHost, robodojo_act (bounded DLS on the
calibrated FK, safety envelope, 30 Hz through TickFilter + EVA clearance), the same measure_plug_offset reply
(simulator fields), the same keys and wall-clock watcher. Differences:
  * the tool list is the Context tools + measure_plug_offset (the simulator's original description);
  * the stage note (pipeline/prompts/s456_*.txt) says stages 1-3 are done and which hand holds the charger, gives the
    arms' initial pose (before S1: HOME of this world) and, unless the stage machine already sent the giving arm
    home, the giving arm's carry pose saved after S2 (the simulator's ARM RESET advice needs it);
  * the measurement uses the KPNet component (components.kpnet) and the world's target correction;
  * it runs in the world of the insertion (real, or mirror for the right-hand insertions).
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pipeline.components import InsertExecutor
from pipeline.config import robodojo_path
from pipeline.core import ABORTED, FAILED, FAULT, OK, StageResult

PROMPTS = Path(__file__).resolve().parent / "prompts"
MEASURE = "measure_plug_offset"


def _measure_tools_class():
    import astra_run as A
    import student_rollout as sr

    class MeasureOnly(A.PlugTools):
        """astra_run.PlugTools with only measure_plug_offset; the measurement goes through the KPNet component."""

        def __init__(self, ctx, episode, run_dir, kp, world, arm: int):
            super().__init__(ctx, episode, None, run_dir)
            self.kp, self.world, self.arm = kp, world, arm
            self.arm_name = A.ARMS[arm]
            self._calib = None          # T031: (T_station_base, dq) of the inserting arm from the kp server
            self._sym_ref = None        # T031: orientation error of the previous reply (two-pin seat continuity)

        def call(self, name, args):
            if name != MEASURE:
                raise A.ActionRejected(f"{name} is not available in this episode")
            return super().call(name, args)

        def measure(self, args):
            ctx = self.ctx
            held, _ = self._holding()
            arm = args.get("arm")
            if arm is None:
                hs = [n for n, h in zip(A.ARMS, held) if h]
                if len(hs) != 1:
                    return dict(status="refused", measured=dict(steps_used=0), derived=dict(valid=False, note=(
                        "pass arm = the hand holding the charger (%s)" % ("no gripper is closed on an object" if not hs
                                                                          else "both grippers are closed on something"))))
                arm = hs[0]
            if arm not in A.ARMS:
                raise A.ActionRejected("arm must be left or right")
            if arm != self.arm_name:
                other = A.ARMS[1 - self.arm]
                return dict(status="failed", measured=dict(steps_used=0, arm=arm), derived=dict(valid=False, note=(
                    f"in this episode the measurement is set up for the {self.arm_name} wrist camera only; it cannot "
                    f"measure a charger held by the {other} hand")))
            frames = []
            for _ in range(int(getattr(self.kp, "frames", A.MEASURE_FRAMES))):
                qm, fault, images = ctx.node.wait_fresh(time.monotonic(), 0.5)
                frames.append((images[f"cam_{self.arm_name}_wrist"], qm[sr.ARM_JOINTS[self.arm]]))
            r = dict(self.kp.measure(frames))
            ctx.log("kpnet", frames=r.pop("_frames", None), world=self.world.name)
            nc, ns = int(r.get("n_charger", 0)), int(r.get("n_strip", 0))
            meas = dict(steps_used=0, arm=arm, charger_keypoints_seen=nc, strip_keypoints_seen=ns)
            if not r.get("ok"):
                return dict(status="failed", measured=meas, derived=dict(valid=False, note=(
                    "not enough keypoints in the %s wrist camera (charger %d seen): bring the held charger above the power "
                    "strip so both are in that wrist view, then call again" % (arm, nc))))
            shift = np.asarray(self.world.target_shift_mm(self.arm), float)
            if shift.any():   # the same target correction kp_insert applies in this world
                r = dict(r, offset_station_mm=(np.asarray(r["offset_station_mm"], float) - shift).tolist())
                ctx.log("target_shift", mm=shift, world=self.world.name)
            # T031 (2026-11-14, user): KPNet's own solution + the reachability of the targets go to Astra; Astra judges
            # reachable / unreachable itself. The two-pin charger has two equivalent seats (180 deg about the strip
            # normal); KPNet's yaw is in (-90, 90], so near +-90 its sign jumps between frames. The reply uses the seat
            # with the least joint motion on the first call and the one closest to the previous reply afterwards, so
            # dyaw stays continuous. Nothing here turns the charger in the hand.
            q6 = frames[-1][1]
            raw_yaw = r.get("yaw_err_deg")
            rcs, err = {}, None
            try:
                rcs = self.reach_models(r, q6, shift)
            except Exception as e:  # noqa: BLE001  (never lose the measurement because of the extra block)
                err = f"{type(e).__name__}: {e}"
            r, alt = self.resolve_seat(r, self.first_seat(rcs) if self._sym_ref is None else None)
            sol = self.solution(r, raw_yaw, alt, rcs, q6, shift)
            if err:
                sol["reach"] = f"not computed: {err}"
            ctx.log("kpnet_solution", world=self.world.name, **sol)
            derived = A.sim_derived(r)
            derived = dict(derived, note=derived["note"] + " " + SOLUTION_NOTE)
            return dict(status="ok", measured={**meas, **A.sim_fields(r), "kpnet_solution": sol}, derived=derived)

        def reach_models(self, r, q6, shift_mm) -> dict:
            """kp_insert_arm.reach_check (both equivalent seats) for the KPNet tilt and for 'prongs parallel to the
            fingers' (kp_insert's straight model); {} when the kp server has no calibration for this arm."""
            import kp_insert_arm as K
            from examples.hardware.arx_x5.robot import ARX_X5_ARM_JOINT_LIMITS
            if self._calib is None:
                info = self.kp.ready() or {}
                cal = info.get(f"{self.arm_name}_arm") or {}
                self._calib = (np.array(cal["T_station_base"], float), np.array(cal["dq_rad"], float)) if cal else ()
            if not self._calib:
                return {}
            T_SB, DQ = self._calib
            q6 = np.asarray(q6, float)
            r2 = dict(r, seat_station_m=(np.asarray(r["seat_station_m"], float) + shift_mm / 1000.0).tolist())
            lo, hi = K.joint_bounds(ARX_X5_ARM_JOINT_LIMITS, self.ctx.tick.margin, q6)
            kc = _kp_cfg()
            heights = {"hover": kc["hover_hi_mm"] / 1000, "align": kc["hover_lo_mm"] / 1000,
                       "seated": -kc["insert_depth_mm"] / 1000}
            out = {}
            for model, rr_ in (("parallel_to_fingers", K.straighten(r2, q6, T_SB, DQ, kc["straight_pivot"])), ("kpnet_tilt", r2)):
                out[model] = dict(rc=K.reach_check(T_SB, DQ, q6, rr_, heights, lo, hi), heights=heights, lo=lo, hi=hi)
            return out

        @staticmethod
        def first_seat(rcs) -> str | None:
            """The equivalent seat whose targets are all reachable with the least joint motion (parallel model first)."""
            for model in ("parallel_to_fingers", "kpnet_tilt"):
                if model not in rcs:
                    continue
                opts = rcs[model]["rc"]["options"]
                cand = [(max(v["jump_deg"] for v in o.values()), name) for name, o in opts.items()
                        if all(v["q"] is not None for v in o.values())]
                if cand:
                    return min(cand)[1]
            return None

        def resolve_seat(self, r, first: str | None):
            import kp_insert_arm as K
            rv = np.asarray(r["rot_err_station_rotvec"], float)
            n = np.asarray(r["strip_normal_station"], float)
            if self._sym_ref is None:
                alt = first == "symmetric"
            else:
                _, alt = K.sym_pick(rv, n, self._sym_ref)
            used = K.sym_alt(rv, n) if alt else rv
            self._sym_ref = used
            if alt:
                y = r.get("yaw_err_deg")
                r = dict(r, rot_err_station_rotvec=np.asarray(used).tolist(),
                         yaw_err_deg=None if y is None else ((float(y) + 360.0) % 360.0) - 180.0)
            return r, alt

        def solution(self, r, raw_yaw, alt, rcs, q6, shift_mm) -> dict:
            def arr(k, add=0.0):
                return np.round(np.asarray(r[k], float) + add, 4).tolist() if k in r else None
            out = dict(
                charger_station_m=arr("charger_station_m"),
                prong_tips_station_m=arr("tips_station_m"),
                seat_station_m=arr("seat_station_m", shift_mm / 1000.0),
                strip_normal_station=arr("strip_normal_station"),
                rot_err_deg=round(math.degrees(float(np.linalg.norm(np.asarray(r["rot_err_station_rotvec"], float)))), 2),
                yaw_err_deg=r.get("yaw_err_deg"), kpnet_raw_yaw_err_deg=raw_yaw,
                two_pin_seat=("the same seat turned 180 deg about the strip normal as KPNet's raw yaw (continuity / least "
                              "joint motion); dyaw above already uses it") if alt else "KPNet's raw yaw",
                charger_keypoints=r.get("n_charger"), strip_keypoints=r.get("n_strip"), strip_fit_rms_px=r.get("strip_live_rms_px"))
            if not rcs:
                out["reach"] = f"not computed: kp server reports no {self.arm_name}_arm calibration in this world"
                return out
            seat = "symmetric" if alt else "measured"
            reach = {}
            for model, d in rcs.items():
                rc, heights, lo, hi = d["rc"], d["heights"], d["lo"], d["hi"]
                lim = np.degrees(np.c_[lo, hi])
                tg = {}
                for name, v in rc["options"][seat].items():
                    need = v["unbounded_q_deg"]
                    over = None if need is None else [f"J{j + 1} needs {need[j]:.1f} (allowed {lim[j, 0]:.0f}..{lim[j, 1]:.0f})"
                                                      for j in range(6) if not lim[j, 0] - 0.05 <= need[j] <= lim[j, 1] + 0.05]
                    tg[name] = dict(height_above_seat_mm=round(heights[name] * 1000, 1), reachable=v["q"] is not None,
                                    joint_jump_deg=v["jump_deg"], over_limits=over if need is not None else "no IK solution even without limits")
                reach[model] = dict(prong_tilt_vs_fingers_deg=rc["tilt_deg"], all_reachable=all(t["reachable"] for t in tg.values()),
                                    targets=tg)
            lo, hi = next(iter(rcs.values()))["lo"], next(iter(rcs.values()))["hi"]
            out.update(current_joints_deg=np.degrees(np.asarray(q6, float)).round(1).tolist(),
                       joint_bounds_deg=np.degrees(np.c_[lo, hi]).round(1).tolist(), reach=reach)
            return out

    return MeasureOnly


SOLUTION_NOTE = (
    "measured.kpnet_solution = KPNet's own solve for this measurement (charger, prong tips, seat in the station frame, "
    "orientation error, keypoints seen) and reach = joint-limited IK for the hover (35 mm above the seat), align (10 mm) and "
    "seated targets with the holding arm, for two models of the charger in the hand: kpnet_tilt (KPNet's tilt) and "
    "parallel_to_fingers (prongs parallel to the gripper fingers). After the handover the charger is almost always flush "
    "with the fingers, so parallel_to_fingers is usually the better model and the targets are normally reachable. You "
    "decide from these numbers and the images whether the insertion is reachable. The two prongs are symmetric, so a seat "
    "and the same seat turned 180 degrees about the strip normal are equivalent; KPNet's raw yaw can jump sign near +-90 "
    "degrees, and dyaw_deg / kpnet_solution already use the equivalent that is continuous with the previous measurement "
    "(see two_pin_seat), so follow dyaw as given and never add a 180-degree turn of your own. Never twist the charger "
    "in the hand.")


def _kp_cfg() -> dict:
    """hover / align heights, insertion depth and the straight pivot from configs/real_run.yaml kp_insert (kp_insert's values)."""
    out = dict(hover_hi_mm=35.0, hover_lo_mm=10.0, insert_depth_mm=17.0, straight_pivot="charger")
    try:
        import yaml
        kp = (yaml.safe_load(robodojo_path("configs/real_run.yaml").read_text(encoding="utf-8")) or {}).get("kp_insert") or {}
        out.update({k: kp[k] for k in out if k in kp})
    except Exception:  # noqa: BLE001
        pass
    return out


class AstraInsert(InsertExecutor):
    """components.insert: impl astra, system (Codex system json), codex_binary (null = newest app-server release),
    stage_note (template), wall_s (physical wall-clock budget of the S4-S6 turn)."""

    def __init__(self, spec):
        self.system_file = robodojo_path(spec.take("system", "~/Robodojo/ref/repo/PhysRSI-Eval-code/configs/systems/gpt-6-astra.json"))
        self.codex_binary = spec.take("codex_binary")
        self.note_file = robodojo_path(spec.take("stage_note", "pipeline/prompts/s456_stage_note.txt"))
        w = spec.take("wall_s", 1500.0)                  # T030: null = no wall-clock cap on the S4-S6 turn
        self.wall_s = float(w) if w else None
        spec.done()

    # ---- checks and texts
    def preflight(self) -> list[str]:
        import astra_run as A
        out = [f"缺文件: {f}" for f in (self.system_file, self.note_file, PROMPTS / "s456_giver_astra.txt",
                                       PROMPTS / "s456_giver_done.txt", A.TASK_FILE, A.ASTRA_DIR / "plug_tool_specs.json")
               if not Path(f).is_file()]
        if Path(self.system_file).is_file():
            auth = Path(os.path.expanduser(json.loads(Path(self.system_file).read_text()).get("codex_auth", "~/.codex/auth.json")))
            if not auth.is_file():
                out.append(f"Codex 登录文件不存在: {auth}")
        return out

    def tools(self, P):
        import astra_run as A
        prompt, ctx_tools = P.tool_specs("Context")
        plug = json.loads((A.ASTRA_DIR / "plug_tool_specs.json").read_text())
        measure = [t for t in plug if t["name"] == MEASURE]
        if len(measure) != 1:
            raise RuntimeError(f"{A.ASTRA_DIR / 'plug_tool_specs.json'}: no {MEASURE}")
        return prompt, ctx_tools + measure

    def stage_note(self, rc, ck) -> str:
        import astra_run as A
        import student_rollout as sr
        home = sr.home_pose()
        init = {}
        for a, name in enumerate(A.ARMS):
            p, quat, _ = ck.eef(a, home[sr.ARM_JOINTS[a]])
            init[name] = dict(position=np.round(p, 4).tolist(), quaternion_wxyz=np.round(quat, 5).tolist(),
                              joints_rad=np.round(home[sr.ARM_JOINTS[a]], 4).tolist())
        giver = rc.handoff.get("giver")
        giver = 1 if giver is None else int(giver)
        g, r = A.ARMS[giver], A.ARMS[1 - giver]
        if rc.cfg["pipeline"]["giver_away"]:
            gtxt = (PROMPTS / "s456_giver_done.txt").read_text().strip().format(giver=g)
        else:
            cp = rc.handoff.get("carry_pose") or {}
            pose = {k: cp[k] for k in ("position", "quaternion_wxyz") if k in cp} or "not recorded"
            gtxt = (PROMPTS / "s456_giver_astra.txt").read_text().strip().format(
                giver=g, carry_pose=json.dumps(pose))
        note = self.note_file.read_text().strip().format(receiver=r, giver=g, initial_pose=json.dumps(init),
                                                         giver_reset=gtxt)
        n = int(getattr(rc, "insert_attempt", 1) or 1)
        if n > 1:   # T031: a new attempt after the referee judged the previous turn "not seated, insert again"
            note += ("\n=== INSERTION ATTEMPT %d (from the experimenters) ===\nThe previous stage 4-6 turn ended without "
                     "a seated charger and the referee chose to try the insertion again from the current state. Look at "
                     "the images first: the charger may be at a socket's edge or above the strip; check how it sits in "
                     "the hand, measure, and insert it.\n=== END ===" % n)
        return note

    # ---- the turn
    def run(self, rc, world, arm: int = 0) -> StageResult:
        import astra_run as A
        AstraHost, P = A.make_host_class()
        from physrsi_eval.agent import CodexAgent, ReasoningMeter
        system = A.codex_system(Path(self.system_file), self.codex_binary)
        prompt, tools = self.tools(P)
        s = rc.session(world)
        kp = rc.kpnet(world, arm)
        adir = rc.run_dir / "astra" / f"{rc.next_id():02d}_{world.name}"
        adir.mkdir(parents=True, exist_ok=True)
        task = json.loads(A.TASK_FILE.read_text())
        ctx = SimpleNamespace(flags=rc.flags, log=rc.log, lock=threading.Lock(), limits=rc.limits, ck=s.ck, vis=None,
                              kin=rc.kin, node=s.node, tick=s.tick, mover=s.mover, keys=None, student=None)
        episode = A.NodeEpisode(task, ctx, adir / "client")
        tools_obj = _measure_tools_class()(ctx, episode, adir, kp, world, arm)
        note = self.stage_note(rc, s.ck)
        (adir / "stage_note.txt").write_text(note)
        host = AstraHost(task, episode, A.real_contract(task, s.ck, P), tools_obj, note, ctx)
        info = dict(dir=str(adir), world=world.name, insert_arm=A.ARMS[arm], model=system.get("model"), effort=system.get("effort"),
                    codex=system.get("codex_version"), tools=[t["name"] for t in tools], kpnet=getattr(kp, "url", None))
        rc.log("astra_config", **info)
        meter = ReasoningMeter(P.REASONING_LIMIT_S)
        stop_watch = threading.Event()
        flags = rc.flags

        def watcher():
            while not stop_watch.wait(0.2):
                if self.wall_s and episode.t_start is not None and not flags.wall.is_set() and time.monotonic() - episode.t_start > self.wall_s:
                    flags.wall.set()
                    flags.request("estop")
                    print(f"\n  S4-S6 时长到 {self.wall_s:.0f} s，停止", flush=True)
                why = flags.reason()
                if why and episode.started and not host.closed and ctx.lock.acquire(blocking=False):
                    try:
                        if not host.closed:
                            host.close(why)
                    finally:
                        ctx.lock.release()

        agent = None
        status = "not_started"
        print(f"  Astra: {info['model']} / {info['effort']} / {info['codex']} | 工具 {info['tools']} | {adir}", flush=True)
        try:
            with A.AstraKeys(flags) as keys:
                ctx.keys = keys
                threading.Thread(target=watcher, daemon=True).start()
                print("  （space/q 急停，h 急停并回零，g 判成功，Ctrl-C 中止）", flush=True)
                agent = CodexAgent(system, adir / "agent")
                try:
                    agent.start_thread(tools)
                except Exception as e:  # noqa: BLE001  (login / app-server: nothing has moved)
                    return StageResult(FAILED, info, f"Astra 没起来: {type(e).__name__}: {e}")
                rc.log("astra_thread", thread_id=agent.thread_id)
                try:
                    status = agent.run_turn(prompt, host, meter, 0.0)
                except KeyboardInterrupt:
                    flags.request("estop")
                    ctx.mover.hold()
                    with ctx.lock:
                        if not host.closed:
                            host.close("operator_abort")
                    status = "interrupted"
                stop_watch.set()
                with ctx.lock:
                    if not host.closed:
                        host.close("hardware_fault" if flags.fault else "actor_completed")
        finally:
            stop_watch.set()
            if agent is not None:
                agent.close()
            (adir / "reasoning-budget.json").write_text(json.dumps(meter.snapshot(), default=str))
        receipt = host.receipt or {}
        reason = receipt.get("termination_reason")
        rc.success = bool(receipt.get("native_success")) if receipt else None
        info.update(status=status, receipt=receipt, decisions=len(episode.history),
                    calls=[h.get("tool", "act") for h in episode.history])
        if reason == "hardware_fault":
            return StageResult(FAULT, info, "hardware fault")
        if reason in ("operator_stop", "operator_abort"):
            return StageResult(ABORTED, info, reason)
        return StageResult(OK, info, f"{reason}，判分 {'成功' if rc.success else '失败'}，{len(episode.history)} 次决策")
