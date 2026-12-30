"""The world the tools act on. RealWorld = the running ARX X5 hardware node (franka), reusing student_rollout's
NodeLink (ZMQ), TickFilter (limits / speed / lead per 30 Hz command), Kin (EVA FK + teleop station clearance), Keys
(space pause, q quit) and handover_guard.ArmFK (calibrated station FK / IK / wrist cameras). Nothing in those files is
changed. FakeWorld (insertkey/fake.py) has the same methods, for --fake and the offline tests.

One World.step = one simulator control step: the 14-D sim-zero command is reached by linear interpolation at 30 Hz
over SIM_DT x slow seconds (0.12 s at slow 3), every 30 Hz command checked, then a fresh observation is read.
This is the simulator's replay op (40 ms: interpolate, hold) stretched in time, so the step budgets keep their meaning."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

from insertkey import frames as F
from insertkey.session import ClearanceRefused, HardwareFault, HomeRequest, Obs, OperatorStop, SafetyStop

HERE = Path(__file__).resolve().parent.parent          # robodojo/
ROOT = HERE.parent                                      # arx-x5-teleop/
CAMS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
WRIST = ("cam_left_wrist", "cam_right_wrist")


def _paths():
    for p in (str(ROOT), str(ROOT / "src"), str(HERE)):
        if p not in sys.path:
            sys.path.insert(0, p)


class World:
    fk = None
    dry = False

    def observe(self) -> Obs: ...
    def step(self, cmd_sim) -> Obs: ...
    def hold(self): ...
    def wrist_frame(self, arm: int): ...
    def head_frame(self): ...
    def images224(self, obs: Obs): ...
    def student_state(self, obs: Obs, last_cmd_sim, anchor=None): ...
    def limit_block(self, rows_sim, start_sim): return rows_sim, [1.0, 1.0]
    def homing(self, on: bool) -> bool: return False   # True: return filter (no limit margin, return speed); returns previous
    def ask(self, prompt: str, choices: str) -> str: ...
    def close(self): ...


class RealWorld(World):
    def __init__(self, cfg: dict, keys, dry: bool = False):
        _paths()
        import student_rollout as sr
        from examples.hardware.arx_x5.robot import ARX_X5_ARM_JOINT_LIMITS
        from handover_guard import ArmFK
        self.sr, self.cfg, self.keys, self.dry = sr, cfg, keys, dry
        rb = cfg["robot"]
        self.slow = float(cfg["run"]["slow"])
        self.limits = np.asarray(ARX_X5_ARM_JOINT_LIMITS, np.float64)
        calib = ROOT / rb["calib"]
        if not calib.is_file():
            raise FileNotFoundError(f"标定文件不存在: {calib}")
        self.fk = ArmFK.from_station(ROOT, self.limits, calib)
        print("加载 EVA FK / 工位间隙检查（第一次约 10 s）...", flush=True)
        self.kin = sr.Kin(str(ROOT / rb["eva_config"]))
        self.node = sr.NodeLink(rb["obs_endpoint"], None if dry else rb["action_endpoint"])
        self.node.wait_ready()
        q, _, fault, _, _ = self.node.snapshot()
        if fault:
            raise HardwareFault(f"硬件节点报故障: {fault}")
        self.kin.violations(q, q, q)       # compile the clearance FK before anything moves
        margin = np.radians(np.broadcast_to(np.asarray(rb["margin_deg"], float), (6,)).copy())   # scalar or per joint
        self.tick = self.tick_run = sr.TickFilter(self.limits, margin, rb["max_vel"] / sr.PUBLISH_HZ)
        self.tick_home = sr.TickFilter(self.limits, 0.0, 0.3 / sr.PUBLISH_HZ)   # student_rollout's return filter ("back")
        self.block_tip, self.block_rot = float(rb["block_tip_m"]), float(rb["block_rot_rad"])
        self.anchor, self.anchor_tol = rb["anchor"], np.radians(rb["anchor_tol_deg"])
        self.last = q.copy()               # raw command the node holds now (= measured at start)
        self.last[list(F.GRIPS)] = np.clip(q[list(F.GRIPS)], 0, 1)
        self.n = 0
        fk_err = max(float(np.linalg.norm(self.fk.tip(q, a) - self.kin.tips(q)[a])) for a in (0, 1))
        if fk_err > 0.001:
            raise RuntimeError(f"ArmFK 与 EVA FK 指尖相差 {fk_err * 1000:.1f} mm (> 1 mm)，检查 URDF / 标定")

    # ------------------------------------------------------------------ observation
    def _obs(self, after: float | None = None) -> Obs:
        q, fault, images = self.node.wait_fresh(time.monotonic() - 0.005 if after is None else after, 0.3)
        if fault:
            raise HardwareFault(f"硬件节点报故障: {fault}")
        iq = {}
        for c in CAMS:
            _, _, qq = self.node.image_obs(c)
            iq[c] = qq
        return Obs(step=self.n, q=q.copy(), t=time.monotonic(), images=dict(images), image_q=iq)

    def observe(self) -> Obs:
        return self._obs()

    def wrist_frame(self, arm: int):
        self.node.wait_fresh(time.monotonic() - 0.005, 0.2)
        rgb, _, q = self.node.image_obs(WRIST[arm])
        return rgb, q

    def head_frame(self):
        self.node.wait_fresh(time.monotonic() - 0.005, 0.2)
        return self.node.image_obs("cam_high")[0]

    def images224(self, obs: Obs):
        return self.sr.letterbox_all(obs.images)

    def student_state(self, obs: Obs, last_cmd_sim, anchor=None):
        """As student_rollout.run_sync: joints anchored (measured / last command), gripper = last command kept within
        +-0.2 of the measured opening. anchor: per-student override of robot.anchor (T030: the real-data student is
        trained on measured states), None = robot.anchor."""
        anchor = self.sr.anchor_joints(obs.q, F.to_raw(last_cmd_sim), anchor or self.anchor, self.anchor_tol)
        return self.sr.student_state(F.to_sim(anchor), np.asarray(last_cmd_sim, np.float64))

    def limit_block(self, rows_sim, start_sim):
        """Each arm's fingertip moves <= block_tip_m and link6 turns <= block_rot_rad over a student block."""
        rows = F.to_raw(rows_sim)
        rows[:, list(F.GRIPS)] = np.asarray(rows_sim)[:, list(F.GRIPS)]
        start = F.to_raw(start_sim)
        q = self.node.snapshot()[0]
        disp = np.linalg.norm(self.kin.tips(rows[-1]) - self.kin.tips(q), axis=1)
        rot = np.array([np.arccos(np.clip((np.trace(self.kin.link6_rot(q, i).T @ self.kin.link6_rot(rows[-1], i)) - 1) / 2, -1, 1))
                        for i in (0, 1)])
        out, fracs = self.sr.scale_block(start, rows, disp, rot, self.block_tip, self.block_rot)
        o = F.to_sim(out)
        o[:, list(F.GRIPS)] = out[:, list(F.GRIPS)]
        return o, fracs

    # ------------------------------------------------------------------ motion
    def _keys(self):
        if self.keys is None:
            return
        if self.keys.quit.is_set():
            self.hold()
            raise OperatorStop("q")
        if self.keys.pause.is_set():
            self.hold()
            if getattr(self, "going_home", False):
                k = self.keys.ask("已暂停（正在归零）：c 继续归零 / q 停在这里（之后用 EVA 回 HOME）", "cq")
            else:
                k = self.keys.ask("已暂停：c 继续 / h 结束本局并两臂归零（张爪、抬起、回开始位姿，夹着的钥匙会掉）/ q 结束本局（两臂保持）", "chq")
            if k == "q":
                raise OperatorStop("q")
            if k == "h":
                raise HomeRequest("operator chose h at the pause")
            self.keys.pause.clear()

    def violations(self, cmd, qm):
        """T033: the station clearance check; arms in hold_arms keep their last command (A3: the receiver after it
        closed on the key) and are judged as 'holding' (worst depth + 3 mm slack: a sag back up is not 'closer'),
        exactly the clearance handler's holding rule; without hold_arms = student_rollout.Kin.violations."""
        ha = tuple(sorted(getattr(self, "hold_arms", ()) or ()))
        if not ha:
            return self.kin.violations(cmd, qm, self.last)
        return self.kin.clearance.violations(self.kin.solver, cmd, qm, self.sr.ARM_JOINTS, holding=ha, previous=self.last)

    def clear_ok(self, cmd_sim) -> bool:
        """T033: would the clearance check accept a direct command to cmd_sim from where the arms are now (no motion)."""
        target = F.to_raw(cmd_sim)
        target[list(F.GRIPS)] = np.clip(np.asarray(cmd_sim)[list(F.GRIPS)], 0, 1)
        qm = self.node.snapshot()[0]
        return not self.violations(target, qm)

    def step(self, cmd_sim) -> Obs:
        if self.dry:
            raise RuntimeError("dry run: 不发指令")
        sr = self.sr
        target = F.to_raw(cmd_sim)
        target[list(F.GRIPS)] = np.clip(np.asarray(cmd_sim)[list(F.GRIPS)], 0, 1)
        n = max(1, int(round(sr.SIM_DT * self.slow * sr.PUBLISH_HZ)))
        start = self.last.copy()
        t0 = time.monotonic()
        i = 1
        while i <= n:
            self._keys()
            tgt = start + (target - start) * (i / n)
            qm, _, fault, _, _ = self.node.snapshot()
            if fault:
                raise HardwareFault(f"硬件节点报故障: {fault}")
            cmd, _notes = self.tick.apply(tgt, qm, self.last)
            viol = self.violations(cmd, qm)
            if viol:
                self.hold()
                why = "; ".join(f"{('left', 'right')[j]} {w}" for j, w in viol)
                if getattr(self, "refuse_raises", False):     # T032: student stages re-plan instead of asking
                    raise ClearanceRefused(why)
                if getattr(self, "going_home", False):
                    k = self.ask(f"归零途中工位间隙检查拒绝了指令（{why}），两臂保持。c 重试 / q 停在这里（之后用 EVA 回 HOME）", "cq")
                else:
                    k = self.ask(f"工位间隙检查拒绝了指令（{why}），两臂保持。c 重试这一步 / h 结束本局并两臂归零"
                                 "（张爪、抬起、回开始位姿，夹着的钥匙会掉）/ q 结束本局（两臂保持）", "chq")
                if k == "q":
                    raise SafetyStop(why)
                if k == "h":
                    raise HomeRequest(f"operator chose h after a clearance refusal: {why}")
                start, t0, i = self.last.copy(), time.monotonic(), 1
                continue
            self.node.publish(cmd)
            self.last = cmd
            time.sleep(max(0.0, t0 + i / sr.PUBLISH_HZ - time.monotonic()))
            i += 1
        self.n += 1
        return self._obs()

    def homing(self, on: bool) -> bool:
        prev = self.tick is self.tick_home
        self.tick = self.tick_home if on else self.tick_run
        return prev

    def hold(self):
        if not self.dry:
            self.last = self.sr.hold(self.node, self.last)

    def ask(self, prompt: str, choices: str) -> str:
        if self.keys is None:
            raise RuntimeError("no keyboard")
        return self.keys.ask(prompt, choices)

    def close(self):
        self.node.close()
