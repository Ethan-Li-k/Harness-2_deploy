"""zs/plug homing (T045, user 11-16: "参照 robodojo/zs/ik_real.sh home 修改归零"). Port of zs/ik/router.go_start +
_joint_line (T033 / T040, used by ik_real.sh home and at the end of every InsertKey run), on the plug World.

Why (trials 310 / 311, 11-16 21:57 / 22:00, both stopped in the handover, operator chose o = open + HOME):
  World.go_home lifted each fingertip to 12 cm and then SENT HOME AS THE TARGET: the gate clips every joint to the same
  per-tick step, so the joints with less to go arrive first and the path is not a joint line; offline replay of both
  trials: the left arm's lowest key point (finger edge) went 16 mm / 6 mm below the gate's table floor on the way
  (310: gate_refused "left_arm 离桌面不足"; 311 also ended in move_timeout: move_raw waits for |meas - HOME| < 1 deg and
  the real wrists keep a steady 0.5-1 deg offset). The go_start way on the same start poses stays >= 86 mm above it.
Method (same as go_start):
  1. grippers: opened (8 steps) when asked, else kept;
  2. per arm (the given order; the giver first), the first of up / back along its fingers / up + back (6 cm) whose IK
     is exact (< 5 mm) and whose direct command the gate's clearance check accepts from where the arms are;
     a straight joint line there (<= dq rad per sim step, the other arm keeps its LAST COMMAND: re-commanding the
     measured joints let the idle arm sag ~0.15 deg per step);
  3. home mode (gate home speed, limit margin 0: HOME sits inside the 5 deg run margin), per arm a straight joint
     line to HOME; done when the command is at HOME and the arm has had settle_steps to follow (no 1 deg wait).
Every command still goes through World._send (gate, keys, record).
"""
from __future__ import annotations

import numpy as np

from .. import common as C


def _q(world):
    return world.link.snapshot()[0]


def _step(world, cmd_raw):
    cs = C.to_sim(cmd_raw)
    cs[list(C.GRIPS)] = np.clip(np.asarray(cmd_raw, np.float64)[list(C.GRIPS)], 0, 1)
    world.step_sim(cs)


def clear_ok(world, cmd_raw) -> bool:
    """Would the gate's clearance check accept a direct command to cmd_raw from here (nothing is sent)."""
    g = world.gate
    mc, mm = g.clearance(np.asarray(cmd_raw, np.float64)), g.clearance(_q(world))
    eps = 1e-4
    for a in (0, 1):
        if mc["floor"][a] < 0 and mc["floor"][a] < mm["floor"][a] - eps:
            return False
        if mc["box"][a] > 0 and mc["box"][a] > mm["box"][a] + eps:
            return False
    return not (mc["gap"] < 0 and mc["gap"] < mm["gap"] - eps)


def joint_line(world, tgt_raw, arms, grips, dq=0.04, n_max=400, settle_steps=10) -> int:
    """Straight joint line of `arms` to tgt_raw (<= dq rad per sim step from the measured joints); other arm = last
    command; grippers = `grips` (2 values). Ends when within 0.01 rad, or settle_steps after the command reached it."""
    n, at_target = 0, 0
    for _ in range(n_max):
        st = _q(world)
        cmd = world.last.copy()
        d_all = 0.0
        for a in arms:
            idx = C.ARM_JOINTS[a]
            d = tgt_raw[idx] - st[idx]
            d_all = max(d_all, float(np.abs(d).max()))
            cmd[idx] = st[idx] + d * min(1.0, dq / max(float(np.abs(d).max()), 1e-9))
        cmd[list(C.GRIPS)] = grips
        if d_all < 0.01:
            break
        if d_all <= dq:
            at_target += 1
            if at_target > settle_steps:
                world.trial.event("joint_line_settled", arms=[C.ARM_NAMES[a] for a in arms],
                                  err_deg=round(float(np.degrees(d_all)), 2))
                break
        _step(world, cmd)
        n += 1
    return n


def go_home(world, open_grippers: bool = False, order=(1, 0), arms=(0, 1), lift: float = 0.06, dq: float = 0.04,
            tol_deg: float = 5.0, moves=("up", "back", "up_back"), to_home: bool = True) -> bool:
    """Lift / back out each arm in `arms` (in `order`), then joint lines to HOME (home mode). True when every arm in
    `arms` ends within tol_deg of HOME (ik_real.sh home's criterion). Raises the World's ZsStop on a refusal / stop."""
    fk, g = world.gate.fk, world.gate
    order = [a for a in order if a in arms] + [a for a in arms if a not in order]
    grips = np.array([1.0, 1.0]) if open_grippers else world.last[list(C.GRIPS)].copy()
    out = {"lifts": {}, "steps": 0}
    if open_grippers:
        c = world.last.copy()
        c[list(C.GRIPS)] = 1.0
        for _ in range(8):
            _step(world, c)
    margin = np.asarray(g.margin, np.float64) + np.radians(1.0)
    for arm in order:
        q = _q(world)
        T6 = fk.link6(q, arm)
        back = -T6[:3, 0]                         # link6 x = along the fingers: back out of the other hand / the strip
        done = None
        cand = {"up": np.array([0.0, 0.0, lift]), "back": back * lift,
                "up_back": np.array([0.0, 0.0, lift * 0.7]) + back * lift * 0.7}
        for name, dp in ((m, cand[m]) for m in moves):
            T = T6.copy()
            T[:3, 3] += dp
            qs, ep, _ = fk.solve_link6(q, arm, T, margin_rad=margin, iters=60, lam=0.02)
            if ep >= 0.005:
                continue
            full = world.last.copy()
            full[C.ARM_JOINTS[arm]] = qs[C.ARM_JOINTS[arm]]
            full[list(C.GRIPS)] = grips
            if not clear_ok(world, full):
                continue
            out["steps"] += joint_line(world, full, (arm,), grips, dq)
            done = name
            break
        out["lifts"][C.ARM_NAMES[arm]] = done
    if not to_home:                               # win/claude 11-17: lift / back out only (BgHome does the rest)
        world.trial.event("lift_done", **out)
        print(f"  退出（不等回 HOME）：{out['lifts']}", flush=True)
        return all(out["lifts"].get(C.ARM_NAMES[a]) for a in arms)
    home = C.home_raw()
    run_mode, run_margin = g.mode, g.margin.copy()
    g.mode, g.margin = "home", np.zeros_like(run_margin)
    world.trial.event("gate_mode", mode="home", margin_deg=[0.0] * 6)
    try:
        for arm in order:
            out["steps"] += joint_line(world, home, (arm,), grips, dq)
    finally:
        g.mode, g.margin = run_mode, run_margin
        world.trial.event("gate_mode", mode=run_mode, margin_deg=np.degrees(run_margin).round(2).tolist())
    q = _q(world)
    err = max(float(np.degrees(np.abs(q[C.ARM_JOINTS[a]] - home[C.ARM_JOINTS[a]]).max())) for a in arms)
    out["err_deg"] = round(err, 2)
    ok = err <= tol_deg
    world.trial.event("home_done" if ok else "home_failed", how="ik_go_start", **out)
    print(f"  回 HOME（IK 方式）：抬起 {out['lifts']}，离 HOME {err:.1f}°", flush=True)
    return ok


class BgHome:
    """win/claude 11-17 (user: "交接完成后左臂不用等右臂完全 home 后再进行插入，可以直接移动"): after the giver has
    backed out of the receiver's hand (go_home(..., to_home=False)), its joint line to HOME rides along every command the
    receiver sends in S4-S6: while attached, each World._send gets the giver's joints moved from its LAST command toward
    HOME by <= vel / 30 rad per tick (the receiver's part of the command untouched). Every command still goes through
    the gate (run mode: joints clipped into the run margin, so the giver may stop a little short of HOME; the final
    go_home of the trial brings both arms exactly home). Done when within 0.3 deg or no progress for 15 ticks. The giver
    only moves while the receiver is commanded (it waits during KPNet measurements)."""

    def __init__(self, world, arm: int, vel: float = 0.5):
        self.w, self.arm, self.idx = world, arm, C.ARM_JOINTS[arm]
        self.home = C.home_raw()
        self.step = vel / C.PUBLISH_HZ
        self.done, self.n, self.stall = False, 0, 0
        self._attached = False

    def attach(self):
        orig = self.w._send
        w = self.w

        def send(target_raw):
            t = np.asarray(target_raw, np.float64).copy()
            cur = w.last[self.idx].copy()
            if not self.done:
                d = self.home[self.idx] - cur
                m = float(np.abs(d).max())
                if m < np.radians(0.3) or self.stall >= 15:
                    self.done = True
                    w.trial.event("bg_home_done", arm=C.ARM_NAMES[self.arm], ticks=self.n,
                                  err_deg=round(float(np.degrees(m)), 2), stalled=self.stall >= 15)
                    print(f"  {C.ARM_NAMES[self.arm]} 伴随回 HOME 完成（{self.n} 拍，离 HOME {np.degrees(m):.1f}°）", flush=True)
                else:
                    t[self.idx] = cur + d * min(1.0, self.step / m)
                    v = orig(t)
                    self.n += 1
                    self.stall = self.stall + 1 if float(np.abs(w.last[self.idx] - cur).max()) < 1e-4 else 0
                    return v
            t[self.idx] = cur                       # done: hold the giver at its last command
            return orig(t)

        w._send = send
        self._attached = True
        w.trial.event("bg_home_start", arm=C.ARM_NAMES[self.arm], vel=self.step * C.PUBLISH_HZ)
        return self

    def detach(self):
        if self._attached and "_send" in self.w.__dict__:
            del self.w._send
        self._attached = False
        if not self.done:
            q = self.w.last[self.idx]
            self.w.trial.event("bg_home_end", arm=C.ARM_NAMES[self.arm], ticks=self.n, done=False,
                               err_deg=round(float(np.degrees(np.abs(self.home[self.idx] - q).max())), 2))
