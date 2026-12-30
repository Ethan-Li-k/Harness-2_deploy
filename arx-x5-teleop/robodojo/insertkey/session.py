"""Episode state shared by the tools: the world (real or fake), the last observation, the step budget, the perceived
scene, the in-hand key bookkeeping and the run log. Real counterpart of the simulator's harness_tools.Session / _Rec.

Units / frames: station frame (frames.py), raw joints for FK (ArmFK), sim joints for students and commands.
Every command goes through Session.replay(cmd_sim14) = one simulator control step (world.step)."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from insertkey import frames as F


class OperatorStop(Exception):
    """Operator pressed q / Ctrl-C: arms hold, the run ends (finish still runs)."""


class HardwareFault(Exception):
    """The node reported a hardware fault: no more commands."""


class SafetyStop(Exception):
    """A safety check refused a command and the operator chose to end the run."""


class HomeRequest(OperatorStop):
    """T033 (11-15 user: every place the arms stop gets a 'go home' option): the operator / referee chose h = end the
    run and bring both arms back to the start pose (open, lift, joint lines). finish() then homes without asking again."""


class ClearanceRefused(Exception):
    """T032: the station clearance check refused a command (arms held). Raised instead of the c / q question while
    world.refuse_raises is on (student stages: the student re-plans from where the arms are; tools.run_student)."""


@dataclass
class Obs:
    step: int                    # simulator control steps executed so far in this run
    q: np.ndarray                # (14,) measured RAW joints + measured gripper openings
    t: float = 0.0
    images: dict = field(default_factory=dict)      # cam -> RGB uint8 (480, 640, 3), as published
    image_q: dict = field(default_factory=dict)     # cam -> measured q (raw) of the message that carried the image


class Session:
    def __init__(self, world, cfg: dict, comps: dict, ctx, run, limit: int | None = None):
        self.world, self.cfg, self.c, self.ctx, self.run = world, cfg, comps, ctx, run
        self.fk, self.ss = ctx.fk, ctx.ss
        lim = limit if limit is not None else cfg["run"]["limit"]
        self.unlimited = lim is None                    # T032: run.limit null = no episode step budget
        self.limit = 10 ** 9 if lim is None else int(lim)
        self.kp_facts = None                            # T032: KPNet solution / carry result for the Astra referee
        th = cfg["gripper_thresholds"]
        self.GMIN, self.HOLD_MAX, self.LIFT_MIN = float(th["gmin"]), float(th["hold_max"]), float(th["lift_min"])
        self.tcp_off = float(cfg["robot"]["tcp_offset_m"])
        self.table_z = float(cfg["robot"]["table_z_m"])
        # What the real execution layer lets through (student_rollout.TickFilter): joints >= margin_deg inside the limits
        # and <= max_vel rad/s, i.e. <= step_cap rad per simulator step at this slow factor. Scripted targets / rates are
        # planned inside these so the filter never silently changes a plan.
        rb = cfg["robot"]
        n_ticks = max(1, int(round(0.04 * float(cfg["run"]["slow"]) * 30.0)))
        self.step_cap = n_ticks * float(rb["max_vel"]) / 30.0
        self.exec_margin = np.radians(np.broadcast_to(np.asarray(rb["margin_deg"], float), (6,)).copy())   # per joint
        self.ik_margin = self.exec_margin + np.radians(1.0)
        self.obs: Obs = world.observe()
        self.prev: Obs | None = None
        self.step0 = self.obs.step
        q = self.obs.q
        self.last_cmd = F.to_sim(q)                      # sim-zero command the arms hold now
        self.last_cmd[list(F.GRIPS)] = 1.0 if q is None else np.clip(q[list(F.GRIPS)], 0, 1)
        self.start_q_raw = q.copy()
        # scene / key bookkeeping
        self.side: int | None = None                    # giver arm (0 left, 1 right)
        self.key_T0 = None                              # key root on the table (station)
        self.lock = None                                # dict(xy, yaw, T) slot frame (station)
        self.lock_src = None
        self.G_nom = None                               # key root in the giver TCP (nominal two-finger grasp)
        self.kt_att = None                              # None / giver / receiver: who holds the key (bookkeeping)
        self.inhand_G = None                            # key root in the receiver TCP (carry fit or nominal)
        self.key_flip = False                           # keyway alignment branch chosen by plan_reach (key x vs lock x)
        self.calls: list = []
        self.recoveries: list = []
        self.hold_ref: dict = {}                        # arm -> raw gripper reading the operator confirmed as 'holding'
        self.hold_ref_tol = 0.006
        self.said_empty: set = set()                    # arms the operator said hold nothing (retreat may open them)
        self._z_close = None

    # ------------------------------------------------------------------ bookkeeping
    @property
    def step_id(self) -> int:
        return self.obs.step - self.step0

    def rate(self, r: float) -> float:
        """A simulator per-step joint rate limited to what the real filter executes (95 % of step_cap)."""
        return float(min(float(r), 0.95 * self.step_cap))

    def scaled(self, budget: int, r: float) -> int:
        """A step budget planned for rate r, stretched for the rate the real arm can do (same joint travel)."""
        import math as _m
        return int(_m.ceil(int(budget) * float(r) / self.rate(r)))

    def parking(self, q_raw):
        """q_raw (14) with each arm's joints moved just inside the execution margin. HOME's J2 / J3 sit 0.2-0.5 deg
        from their limits, inside the filter's 5 deg band, which the filter never lets a command enter: joint lines
        back to HOME stop ~5 deg short. Retreat / giver-home aim here instead (a few degrees from HOME)."""
        q = np.asarray(q_raw, np.float64).copy()
        lim = self.fk.limits
        for idx in F.ARM_JOINTS:
            q[idx] = np.clip(q[idx], lim[:, 0] + self.ik_margin, lim[:, 1] - self.ik_margin)
        return q

    def remaining(self) -> int:
        return self.limit - self.step_id

    @property
    def receiver(self) -> int:
        return 1 - self.side

    def event(self, kind: str, **f):
        if self.run is not None:
            self.run.event(kind, step=self.step_id, **f)

    # ------------------------------------------------------------------ motion
    def replay(self, cmd_sim) -> Obs:
        """One simulator control step: command (14,) sim-zero joints + grippers 0..1."""
        cmd = np.asarray(cmd_sim, np.float64).copy()
        if cmd.shape != (14,) or not np.all(np.isfinite(cmd)):
            raise ValueError(f"bad command {cmd}")
        cmd[list(F.GRIPS)] = np.clip(cmd[list(F.GRIPS)], 0.0, 1.0)
        new = self.world.step(cmd)
        self.prev, self.obs, self.last_cmd = self.obs, new, cmd
        return new

    def hold_cmd(self, grip_g=None, grip_r=None):
        """Measured joints (sim zero), grippers = last command unless given (giver / receiver)."""
        c = F.to_sim(self.obs.q)
        c[list(F.GRIPS)] = self.last_cmd[list(F.GRIPS)]
        if grip_g is not None:
            c[7 * self.side + 6] = grip_g
        if grip_r is not None:
            c[7 * (1 - self.side) + 6] = grip_r
        return c

    # ------------------------------------------------------------------ proprio
    def q_sim(self):
        return F.to_sim(self.obs.q)

    def gm(self, arm: int, obs: Obs | None = None) -> float:
        """Gripper opening on the simulator telemetry scale (components.gripper)."""
        o = obs or self.obs
        g = F.GRIPS[arm]
        return float(self.c["gripper"].opening(float(o.q[g]), float(self.last_cmd[g]), arm))

    def holding(self, arm: int) -> bool:
        """Gripper scale says 'closed on a key-sized object', or the operator confirmed this grasp and the reading stays
        within hold_ref_tol of what it was then (a thin key reads only ~1-2 mm of travel above a fully closed gripper,
        so the scale alone can call a real grasp empty: 11-13 01:44, A2 then released the lifted key)."""
        ref = self.hold_ref.get(arm)
        if ref is not None and abs(float(self.obs.q[F.GRIPS[arm]]) - ref) <= self.hold_ref_tol:
            return True
        return self.GMIN <= self.gm(arm) < self.HOLD_MAX

    def closed_on_something(self, arm: int) -> bool:
        """Commanded closed and the reading is not 'open' (the scale may still call it empty)."""
        return float(self.last_cmd[F.GRIPS[arm]]) < 0.5 and self.gm(arm) < 0.5

    def confirm(self, prompt: str, choices: str, kind: str | None = None, options=None, **jkw):
        """Operator question when run.confirm_release is on and the world has a keyboard; None = no question asked.
        T029: with an Astra referee (self.judge) and a ``kind``, Astra answers first from the cameras; the person can
        answer instead while it thinks, and cancels a moving answer during the countdown (astra_judge.Judge.ask)."""
        if not self.cfg["run"].get("confirm_release", False):
            return None
        judge = getattr(self, "judge", None)
        try:
            if judge is not None and kind and options:
                return judge.ask(kind, prompt.strip(), options, keys=getattr(self.world, "keys", None),
                                 facts=dict(self.judge_facts(), **jkw.pop("facts", {})),
                                 human=lambda: self.world.ask(prompt, choices), **jkw)
            return self.world.ask(prompt, choices)
        except Exception:  # noqa: BLE001  (no keyboard: behave like the simulator)
            return None

    def judge_facts(self) -> dict:
        """What the script knows, for the referee (T029)."""
        known = self.side is not None                 # None before A1 has found the key (the perceive gate asks too)
        f = dict(step=self.step_id, step_budget=None if self.unlimited else self.limit,
                 giver=("left", "right")[self.side] if known else "unknown (before A1)",
                 receiver=("left", "right")[self.receiver] if known else "unknown (before A1)",
                 gripper_scale="opening 1.0 = open; closed on the key reads about 0.21-0.3; fully closed empty about 0.19")
        try:
            for a in (0, 1):
                n = ("left", "right")[a]
                f[f"{n}_gripper_opening"] = round(self.gm(a), 3)
                f[f"{n}_gripper_raw"] = round(float(self.obs.q[F.GRIPS[a]]), 3)
                f[f"{n}_holding_by_scale"] = bool(self.holding(a))
        except Exception:  # noqa: BLE001
            pass
        if self.kp_facts:
            f["kpnet_solution"] = self.kp_facts         # T032: what KPNet + the kinematics say (after the handover)
        return f

    def link6(self, arm: int, q_raw=None):
        return self.fk.link6(self.obs.q if q_raw is None else q_raw, arm)

    def tcp(self, arm: int, q_raw=None):
        return F.tcp_of_link6(self.link6(arm, q_raw), self.tcp_off)

    # ------------------------------------------------------------------ vision
    def images224(self):
        return self.world.images224(self.obs)

    def wrist(self, arm: int):
        """(RGB, raw q of that image) of ``arm``'s wrist camera, fresh."""
        return self.world.wrist_frame(arm)

    def head(self):
        return self.world.head_frame()

    def T_station_wristcam(self, arm: int, q_raw):
        return self.fk.T_station_cam(q_raw, arm)


class RunLog:
    """robodojo/data/insertkey/<time>/: events.jsonl, RESULT.json, frames/ (jpg of what the models saw)."""

    def __init__(self, root, tag: str = ""):
        self.dir = Path(root) / (time.strftime("%Y%m%d_%H%M%S") + (f"_{tag}" if tag else ""))
        (self.dir / "frames").mkdir(parents=True, exist_ok=True)
        self._f = open(self.dir / "events.jsonl", "a", encoding="utf-8")

    def event(self, kind: str, **f):
        def conv(v):
            if isinstance(v, np.ndarray):
                return v.tolist()
            if isinstance(v, (np.floating, np.integer)):
                return v.item()
            if isinstance(v, dict):
                return {k: conv(x) for k, x in v.items()}
            if isinstance(v, (list, tuple)):
                return [conv(x) for x in v]
            return v
        self._f.write(json.dumps(dict(t=round(time.time(), 3), kind=kind, **conv(f)), ensure_ascii=False, default=str) + "\n")
        self._f.flush()

    def save_jpg(self, name: str, rgb):
        if rgb is None:
            return
        try:
            import cv2
            cv2.imwrite(str(self.dir / "frames" / f"{name}.jpg"), np.ascontiguousarray(rgb[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 90])
        except Exception:  # noqa: BLE001  (logging must never stop the arms)
            pass

    def write_json(self, name: str, obj):
        (self.dir / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)),
                                     encoding="utf-8")

    def close(self):
        self._f.close()
