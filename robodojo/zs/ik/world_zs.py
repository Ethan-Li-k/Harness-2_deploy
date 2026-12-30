"""T039: the InsertKey World interface (robodojo/insertkey/world.py RealWorld, md5 in SOURCES_MD5.txt) on the zs execution
chain. Differences to RealWorld, all on purpose:
  * every 30 Hz command goes through zs.safety.Gate (limits + margin, speed, lead, gripper range, table / arm-gap / tip box
    clearance, stale observation, fault) and is recorded by the zs Trial (ticks_NNN.npz) - not student_rollout.TickFilter /
    Kin; the human-approved zs/safety.yaml is the only source of the safety numbers;
  * FK / IK / wrist cameras = zs.ik.hg_fk.IkFK (zs.fk chain), images224 = zs.common.letterbox224;
  * student_state / anchor_joints / scale_block copied from robodojo/student_rollout.py (md5 a4b3278d...);
  * the skill pack hook (T2) is applied by tools._run_student, not here.
One step = one simulator control step (0.04 s x slow, 30 Hz linear interpolation), as RealWorld."""
from __future__ import annotations

import time

import numpy as np

from zs import common as ZC
from zs.ik import frames as F
from zs.ik.hg_fk import IkFK
from zs.ik.session import ClearanceRefused, HardwareFault, HomeRequest, Obs, OperatorStop, SafetyStop

CAMS = ZC.CAMS
WRIST = ZC.WRISTS
GRIP_STATE_BAND = 0.2          # student_rollout.GRIP_STATE_BAND


def student_state(meas_sim, last_cmd):
    s = np.asarray(meas_sim, np.float64).copy()
    for g in F.GRIPS:
        s[g] = np.clip(last_cmd[g], meas_sim[g] - GRIP_STATE_BAND, meas_sim[g] + GRIP_STATE_BAND)
    return s


def anchor_joints(meas, last_cmd, mode, tol_rad):
    out = np.asarray(meas, np.float64).copy()
    if mode == "command":
        for idx in F.ARM_JOINTS:
            if np.abs(last_cmd[idx] - meas[idx]).max() <= tol_rad:
                out[idx] = last_cmd[idx]
    return out


def scale_block(start, rows, tip_disp, rot, max_tip, max_rot):
    out = rows.copy()
    fracs = []
    for a, idx in enumerate(F.ARM_JOINTS):
        f = min(1.0, max_tip / max(tip_disp[a], 1e-9), max_rot / max(rot[a], 1e-9))
        fracs.append(f)
        if f < 1.0:
            out[:, idx] = start[idx] + f * (rows[:, idx] - start[idx])
    return out, fracs


class ZsIkWorld:
    """World for zs.ik tools. link = zs NodeLink / FakeLink, gate = zs Gate, trial = zs Trial, keys = zs Keys."""

    def __init__(self, cfg: dict, keys, link, gate, trial, calib, dry: bool = False, max_trial_s: float | None = None):
        self.cfg, self.keys, self.link, self.gate, self.trial, self.dry = cfg, keys, link, gate, trial, dry
        self.max_trial_s = max_trial_s
        self.t_start = time.monotonic()
        rb = cfg["robot"]
        self.slow = float(cfg["run"]["slow"])
        self.limits = np.radians(ZC.LIMITS_DEG)
        self.fk = IkFK(calib, limits_rad=self.limits)
        self.block_tip, self.block_rot = float(rb["block_tip_m"]), float(rb["block_rot_rad"])
        self.anchor, self.anchor_tol = rb["anchor"], np.radians(rb["anchor_tol_deg"])
        q, _, fault, _, _ = link.snapshot()
        if q is None:
            raise HardwareFault("没有关节观测")
        if fault:
            raise HardwareFault(f"硬件节点报故障: {fault}")
        self.last = q.copy()
        self.last[list(F.GRIPS)] = np.clip(q[list(F.GRIPS)], 0, 1)
        self.n = 0
        self.hold_arms = set()
        self.refuse_raises = False
        self.going_home = False

    # ------------------------------------------------------------------ observation
    def _fresh(self, after: float, timeout: float = 0.3):
        end = time.monotonic() + timeout
        while True:
            q, t, fault, images, image_t = self.link.snapshot()
            if t >= after and all(image_t.get(c, -1) >= after for c in CAMS):
                return q, fault, images
            if time.monotonic() > end:
                return q, fault, images
            time.sleep(0.01)

    def _obs(self, after: float | None = None) -> Obs:
        q, fault, images = self._fresh(time.monotonic() - 0.005 if after is None else after)
        if fault:
            raise HardwareFault(f"硬件节点报故障: {fault}")
        iq = {c: self.link.image_obs(c)[2] for c in CAMS}
        return Obs(step=self.n, q=q.copy(), t=time.monotonic(), images=dict(images), image_q=iq)

    def observe(self) -> Obs:
        return self._obs()

    def wrist_frame(self, arm: int):
        self._fresh(time.monotonic() - 0.005, 0.2)
        rgb, _, q = self.link.image_obs(WRIST[arm])
        return rgb, q

    def head_frame(self):
        self._fresh(time.monotonic() - 0.005, 0.2)
        return self.link.image_obs("cam_high")[0]

    # ---- T040 (11-15 23:13-23:26 runs: the giver closed 2-4 cm above the key, the receiver closed beside it):
    # robot.student_images: sim_cam = the student sees the real images mapped into the official simulator cameras
    #   (zs.camadapt; the real wrist view is narrower -> objects look closer -> early close); raw = as published.
    # robot.student_frame: sim = the student's joints live in ITS frame: the uncorrected simulator chain (no v3.1 zero
    #   offsets: the right j4 4.2 deg alone moves the right fingertip 9 mm and the two hands' relative pose ~17 mm) with
    #   its table at the bases' height (the real table is table_dz_m lower). State: real pose raised by table_dz_m, solved
    #   on the sim chain; commands: the other way. Only system calibration (zero offsets, table height) is used.
    def _adapters(self):
        if not hasattr(self, "_ad"):
            from zs.camadapt import build_all
            self._ad = build_all(self.fk.calib_path)
        return self._ad

    def images224(self, obs: Obs):
        if self.cfg["robot"].get("student_images", "raw") == "sim_cam":
            ad = self._adapters()
            return np.stack([ZC.letterbox224(ad[c].adapt(obs.images[c])) for c in CAMS])
        return np.stack([ZC.letterbox224(obs.images[c]) for c in CAMS])

    def _fk_sim(self):
        if not hasattr(self, "_fk0"):
            from zs.fk import ArmFK
            self._fk0 = ArmFK(self.fk.urdf, zero_offsets={n: [0.0] * 6 for n in ZC.ARM_NAMES})
        return self._fk0

    def _frame_on(self) -> bool:
        return self.cfg["robot"].get("student_frame", "real") == "sim"

    def to_student_raw(self, q_raw):
        """real raw joints -> the student's raw joints (same hand pose relative to the student's table, sim chain)."""
        if not self._frame_on():
            return np.asarray(q_raw, np.float64)
        dz = float(self.cfg["robot"].get("table_dz_m", 0.010))
        fk0 = self._fk_sim()
        out = np.asarray(q_raw, np.float64).copy()
        for a in (0, 1):
            T = self.fk.link6(q_raw, a).copy()
            T[2, 3] += dz
            sol, ep, er = fk0.solve_link6(out, a, T, margin_rad=0.0, iters=30)
            if ep < 0.002 and er < np.radians(1.0):
                out[F.ARM_JOINTS[a]] = sol[F.ARM_JOINTS[a]]
        return out

    def from_student_rows(self, rows_sim):
        """the student's commanded rows (sim zero, its frame) -> real rows (sim zero). Rows whose IK misses by > 2 mm / 1 deg
        are kept as the student gave them (logged)."""
        rows_sim = np.asarray(rows_sim, np.float64)
        if not self._frame_on():
            return rows_sim
        dz = float(self.cfg["robot"].get("table_dz_m", 0.010))
        fk0 = self._fk_sim()
        out = rows_sim.copy()
        miss = 0
        for k in range(len(rows_sim)):
            q = F.to_raw(rows_sim[k])
            res = q.copy()
            for a in (0, 1):
                T = fk0.link6(q, a).copy()
                T[2, 3] -= dz
                sol, ep, er = self.fk.solve_link6(q, a, T, margin_rad=0.0, iters=30)
                if ep < 0.002 and er < np.radians(1.0):
                    res[F.ARM_JOINTS[a]] = sol[F.ARM_JOINTS[a]]
                else:
                    miss += 1
            o = F.to_sim(res)
            o[list(F.GRIPS)] = rows_sim[k][list(F.GRIPS)]
            out[k] = o
        if miss:
            self.trial.event("student_frame_ik_miss", rows=len(rows_sim), misses=miss)
        return out

    def student_state(self, obs: Obs, last_cmd_sim, anchor=None):
        a = anchor_joints(obs.q, F.to_raw(last_cmd_sim), anchor or self.anchor, self.anchor_tol)
        st = student_state(F.to_sim(self.to_student_raw(a)), np.asarray(last_cmd_sim, np.float64))
        # T040 (11-16 00:31-00:35: the giver closed on the key, read 0.007-0.012, and ~1.6 s later the student itself
        # opened again, several times): the simulator students read a closed-on-key gripper as ~0.21-0.30 and a gripper
        # closed on nothing as 0.19; the real gripper on this thin key closes almost fully (0.00-0.02 raw), i.e. "empty"
        # by the sim scale, and the student re-grasps. A commanded-closed gripper that has closed is given to the student
        # as robot.student_grip_closed (sim closed-on-key); whether it really holds the key is Astra's call (cameras).
        gc = self.cfg["robot"].get("student_grip_closed", 0.24)
        if gc is not None:
            for g in F.GRIPS:
                if float(last_cmd_sim[g]) < 0.5 and float(obs.q[g]) < 0.5:
                    st[g] = max(float(st[g]), float(gc))
        return st

    def limit_block(self, rows_sim, start_sim):
        rows = F.to_raw(rows_sim)
        rows[:, list(F.GRIPS)] = np.asarray(rows_sim)[:, list(F.GRIPS)]
        start = F.to_raw(start_sim)
        q = self.link.snapshot()[0]
        disp = np.array([np.linalg.norm(self.fk.tip(rows[-1], a) - self.fk.tip(q, a)) for a in (0, 1)])
        rot = np.array([np.arccos(np.clip((np.trace(self.fk.link6(q, a)[:3, :3].T @ self.fk.link6(rows[-1], a)[:3, :3]) - 1) / 2, -1, 1))
                        for a in (0, 1)])
        out, fracs = scale_block(start, rows, disp, rot, self.block_tip, self.block_rot)
        o = F.to_sim(out)
        o[:, list(F.GRIPS)] = out[:, list(F.GRIPS)]
        return o, fracs

    # ------------------------------------------------------------------ motion
    def _keys(self):
        if (self.max_trial_s and not self.going_home and time.monotonic() - self.t_start > self.max_trial_s
                and not getattr(self, "_timed_out", False)):
            self._timed_out = True                 # once: the homing in finish() must still be able to run
            self.hold()
            self.trial.event("trial_time_limit", max_trial_s=self.max_trial_s)
            raise SafetyStop(f"超过单局时长上限 {self.max_trial_s:.0f} s（zs/safety.yaml max_trial_s 或 T2 本轮剩余时间）")
        if self.keys is None:
            return
        if self.keys.quit.is_set():
            self.hold()
            self.trial.event("operator", key="q")
            raise OperatorStop("q")
        if self.keys.pause.is_set():
            self.hold()
            self.trial.event("operator", key="space")
            if self.going_home:
                k = self.keys.ask("已暂停（正在归零）：c 或 h = 继续归零 / q 停在这里（之后 bash robodojo/zs/ik_real.sh home）", "chq")
                k = "c" if k == "h" else k
            else:
                k = self.keys.ask("已暂停：c 继续 / h 结束本局并两臂归零（张爪、抬起、回 HOME，夹着的钥匙会掉）/ q 结束本局（两臂保持）", "chq")
            self.trial.event("operator", key=k)
            self.keys.pause.clear()
            if k != "q":
                self.keys.quit.clear()
            if k == "q":
                raise OperatorStop("q")
            if k == "h":
                raise HomeRequest("operator chose h at the pause")

    def clear_ok(self, cmd_sim) -> bool:
        """Would the gate accept a direct command to cmd_sim from here (clearance only; nothing is sent)."""
        target = F.to_raw(cmd_sim)
        target[list(F.GRIPS)] = np.clip(np.asarray(cmd_sim)[list(F.GRIPS)], 0, 1)
        qm = self.link.snapshot()[0]
        mc, mm = self.gate.clearance(target), self.gate.clearance(qm)
        eps = 1e-4
        for a in (0, 1):
            if mc["floor"][a] < 0 and mc["floor"][a] < mm["floor"][a] - eps:
                return False
            if mc["box"][a] > 0 and mc["box"][a] > mm["box"][a] + eps:
                return False
        return not (mc["gap"] < 0 and mc["gap"] < mm["gap"] - eps)

    def step(self, cmd_sim) -> Obs:
        if self.dry:
            raise RuntimeError("dry run: 不发指令")
        target = F.to_raw(cmd_sim)
        target[list(F.GRIPS)] = np.clip(np.asarray(cmd_sim)[list(F.GRIPS)], 0, 1)
        n = max(1, int(round(ZC.SIM_DT * self.slow * ZC.PUBLISH_HZ)))
        start = self.last.copy()
        t0 = time.monotonic()
        i = 1
        while i <= n:
            self._keys()
            tgt = start + (target - start) * (i / n)
            qm, tq, fault, _, _ = self.link.snapshot()
            r = self.gate.check(tgt, qm, self.last, time.monotonic() - tq, fault)
            self.trial.tick(time.monotonic(), qm, tgt, r.cmd, r.verdict)
            if r.verdict == "stop":
                self.hold()
                self.trial.event("gate_stop", reasons=r.reasons)
                if fault:
                    raise HardwareFault("; ".join(r.reasons))
                raise SafetyStop("; ".join(r.reasons))
            if r.verdict == "refused":
                self.hold()
                why = "; ".join(r.reasons)
                self.trial.event("gate_refused", reasons=r.reasons, metrics=r.metrics, refuse_raises=self.refuse_raises)
                if any("stale" in x for x in r.reasons):            # observation hiccup: wait a tick and retry
                    time.sleep(1 / ZC.PUBLISH_HZ)
                    if self.gate.refusals_in_a_row < 15:
                        continue
                if self.refuse_raises:
                    self.gate.refusals_in_a_row = 0
                    raise ClearanceRefused(why)
                if self.going_home:
                    k = self.ask(f"归零途中安全闸门拒绝了指令（{why}），两臂保持。c 重试 / q 停在这里（之后用 EVA 回 HOME）", "cq")
                else:
                    k = self.ask(f"安全闸门拒绝了指令（{why}），两臂保持。c 重试这一步 / h 结束本局并两臂归零"
                                 "（张爪、抬起、回开始位姿，夹着的钥匙会掉）/ q 结束本局（两臂保持）", "chq")
                self.trial.event("operator", key=k, after="gate_refused")
                self.gate.refusals_in_a_row = 0
                if k == "q":
                    raise SafetyStop(why)
                if k == "h":
                    raise HomeRequest(f"operator chose h after a gate refusal: {why}")
                start, t0, i = self.last.copy(), time.monotonic(), 1
                continue
            self.link.publish(r.cmd)
            self.last = r.cmd
            time.sleep(max(0.0, t0 + i / ZC.PUBLISH_HZ - time.monotonic()))
            i += 1
        self.n += 1
        return self._obs()

    def homing(self, on: bool) -> bool:
        """Home mode: the gate's home speed and NO limit margin for these last joint lines (HOME has j2 0.2 / j3 0.5 deg,
        inside the 5 deg margin band above the 0 deg limit: with the margin the arms stop 5 deg short of HOME; the
        original RealWorld used student_rollout's return filter, margin 0, for the same reason). Limits still apply."""
        prev = self.gate.mode == "home"
        if not hasattr(self, "_run_margin"):
            self._run_margin = self.gate.margin.copy()
        self.gate.mode = "home" if on else "run"
        self.gate.margin = np.zeros_like(self._run_margin) if on else self._run_margin.copy()
        self.trial.event("gate_mode", mode=self.gate.mode, margin_deg=np.degrees(self.gate.margin).round(2).tolist())
        return prev

    def hold(self):
        if self.dry or self.link.read_only:
            return
        q = self.link.snapshot()[0]
        cmd = q.copy()
        cmd[list(F.GRIPS)] = self.last[list(F.GRIPS)]
        for _ in range(3):
            self.link.publish(cmd)
            time.sleep(1 / ZC.PUBLISH_HZ)
        self.last = cmd

    def judge_wait(self, seconds: float):
        """T040: the arms held still while Astra decided; that time does not count against max_trial_s (a cap on the
        moving part of a trial, not on the referee's thinking)."""
        self.t_start += max(0.0, float(seconds))

    def ask(self, prompt: str, choices: str) -> str:
        """T040 (11-15 22:56): an answered question supersedes keys pressed before it: a q / space pressed while the arms
        were already held (e.g. while reading the question) left keys.quit set, and the h (home) that followed was
        stopped at its first step as 'operator q'. q pressed AFTER the answer still stops (that is the E-stop key)."""
        if self.keys is None:
            raise RuntimeError("no keyboard")
        k = self.keys.ask(prompt, choices)
        self.keys.quit.clear()
        self.keys.pause.clear()
        self.trial.event("operator", key=k, prompt=prompt[:80])
        return k

    def close(self):
        pass                                   # the link belongs to go.py
