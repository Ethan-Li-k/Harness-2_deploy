"""FakeWorld: the World interface without a robot, for --fake runs and the offline tests (sh2).

Kinematics: perfect tracking (q = command each step), same ArmFK as the real run. A key object:
  * on the table at a pose, or attached to an arm (fixed pose in its TCP) after that gripper closes within 3 cm of it;
  * opening the holding gripper hands it to the other arm if that one is closed within 3 cm, else it drops (lost);
  * the measured gripper opening is the command, except closed on the key -> hold_reading (a real-like value);
  * inside the lock: the key tip may go below the lock top only within entry_tol of the keyhole axis, else the arm's
    joints keep their previous value (blocked, what the jam / lift logic must handle); turning is free.
Images are black 640x480; tests attach a fake KPNet that projects the true key / lock points with geom.project_px."""
from __future__ import annotations

import math

import numpy as np

from insertkey import frames as F
from insertkey.session import Obs
from insertkey.world import World

BLACK = np.zeros((480, 640, 3), np.uint8)


class FakeWorld(World):
    def __init__(self, fk, q0_raw, key_T=None, lock_T=None, tcp_off=0.14, hold_reading=0.1, entry_tol=0.0015, answers=None,
                 grab_r=0.06, on_ask=None, margin_rad=0.0, step_cap=None, turn_stop_deg=None):
        """margin_rad / step_cap: emulate the real execution filter (student_rollout.TickFilter): joints kept margin_rad
        inside fk.limits (a joint already in the band may stay), at most step_cap rad per simulator step; every clip is
        counted in self.clips. turn_stop_deg: the lock cylinder stops turning there (key seated)."""
        self.fk, self.tcp_off, self.hold_reading, self.entry_tol = fk, tcp_off, hold_reading, entry_tol
        self.grab_r, self.on_ask = grab_r, on_ask
        self.margin, self.step_cap, self.turn_stop = margin_rad, step_cap, turn_stop_deg
        self.clips = dict(margin=0, speed=0)
        self.clip_log = []
        self.turn_ref = None
        self.q = np.asarray(q0_raw, float).copy()
        self.key_T = None if key_T is None else np.asarray(key_T, float).copy()
        self.lock_T = None if lock_T is None else np.asarray(lock_T, float)
        self.att, self.G = None, None          # arm holding the key, key root in its TCP
        self.lost = False
        self.n = 0
        self.answers = list(answers or [])
        self.asked = []
        self.blocked = 0
        self.log = []

    # ------------------------------------------------------------------ helpers
    def tcp(self, arm, q=None):
        return F.tcp_of_link6(self.fk.link6(self.q if q is None else q, arm), self.tcp_off)

    def key_pose(self):
        if self.att is not None:
            return self.tcp(self.att) @ self.G
        return self.key_T

    def _obs(self):
        im = {c: BLACK for c in ("cam_high", "cam_left_wrist", "cam_right_wrist")}
        return Obs(step=self.n, q=self.q.copy(), t=float(self.n), images=im, image_q={c: self.q.copy() for c in im})

    # ------------------------------------------------------------------ World
    def observe(self):
        return self._obs()

    def step(self, cmd_sim):
        cmd = np.asarray(cmd_sim, float)
        new = F.to_raw(cmd)
        new[list(F.GRIPS)] = np.clip(cmd[list(F.GRIPS)], 0, 1)
        for a in (0, 1):                                    # the real execution filter
            idx = F.ARM_JOINTS[a]
            cur = self.q[idx]
            lo = np.minimum(self.fk.limits[:, 0] + self.margin, cur)
            hi = np.maximum(self.fk.limits[:, 1] - self.margin, cur)
            q1 = np.clip(new[idx], lo, hi)
            if np.abs(q1 - new[idx]).max() > 1e-6:
                self.clips["margin"] += 1
                j = int(np.argmax(np.abs(q1 - new[idx])))
                self.clip_log.append(dict(n=self.n, arm=a, joint=j + 1, cmd=round(float(new[idx][j]), 3), lim=np.round(self.fk.limits[j], 3).tolist()))
            if self.step_cap is not None:
                q2 = np.clip(q1, cur - self.step_cap, cur + self.step_cap)
                if np.abs(q2 - q1).max() > 1e-6:
                    self.clips["speed"] += 1
                q1 = q2
            new[idx] = q1
        if self.att is not None and self.lock_T is not None and self.turn_stop is not None and not self._turn_ok(new):
            new[F.ARM_JOINTS[self.att]] = self.q[F.ARM_JOINTS[self.att]]
            self.blocked += 1
        if self.att is not None and self.lock_T is not None and not self._entry_ok(new):
            new[F.ARM_JOINTS[self.att]] = self.q[F.ARM_JOINTS[self.att]]
            self.blocked += 1
        old_key = self.key_pose()
        self.q[np.r_[F.ARM_JOINTS[0], F.ARM_JOINTS[1]]] = new[np.r_[F.ARM_JOINTS[0], F.ARM_JOINTS[1]]]
        self._bottom()
        for a in (0, 1):
            g = F.GRIPS[a]
            c = float(new[g])
            if self.att == a:
                if c > 0.5:                         # release: hand-over or drop
                    other = 1 - a
                    Tk = self.key_pose()
                    if self.q[F.GRIPS[other]] < 0.5 and np.linalg.norm(self.tcp(other)[:3, 3] - Tk[:3, 3]) < self.grab_r:
                        self.att, self.G = other, np.linalg.inv(self.tcp(other)) @ Tk
                    elif self._in_lock(Tk):
                        self.att, self.key_T = None, Tk
                    else:
                        self.att, self.key_T, self.lost = None, Tk, True
                    self.q[g] = c
                else:
                    self.q[g] = self.hold_reading
            elif self.att is None and c < 0.5 and self.key_T is not None and not self.lost \
                    and np.linalg.norm(self.tcp(a)[:3, 3] - self.key_T[:3, 3]) < self.grab_r:
                self.att, self.G = a, np.linalg.inv(self.tcp(a)) @ self.key_T
                self.q[g] = self.hold_reading
            elif self.att is not None and self.att != a and c < 0.5 and np.linalg.norm(self.tcp(a)[:3, 3] - self.key_pose()[:3, 3]) < self.grab_r:
                self.q[g] = self.hold_reading       # the other hand closed on the held key too (hand-over)
            else:
                self.q[g] = c
        self.n += 1
        self.log.append(dict(n=self.n, att=self.att, key=None if old_key is None else old_key[:3, 3].round(4).tolist()))
        return self._obs()

    def _tip(self, Tk):
        return Tk[:3, :3] @ F.KEY_PTS[F.TIP] + Tk[:3, 3]

    def _in_lock(self, Tk):
        if self.lock_T is None:
            return False
        tip = self._tip(Tk)
        return tip[2] < self.lock_T[2, 3] + F.SLOT_TOP - 0.003

    def _entry_ok(self, q_new):
        """The key tip may be below the lock top only near the keyhole axis (else the hand is blocked)."""
        a = self.att
        Tk = F.tcp_of_link6(self.fk.link6(q_new, a), self.tcp_off) @ self.G
        tip = self._tip(Tk)
        top = self.lock_T[2, 3] + F.SLOT_TOP
        hole = F.lock_hole(self.lock_T)
        near = np.linalg.norm(tip[:2] - hole[:2]) < 0.06
        if not near or tip[2] >= top:
            return True
        return np.linalg.norm(tip[:2] - hole[:2]) < self.entry_tol or self._in_lock(self.key_pose())

    def _turn_ok(self, q_new):
        """lock cylinder stop: once the key is deep in the lock, its clockwise turn from the seat heading is capped."""
        Tk_now = self.key_pose()
        if not self._in_lock(Tk_now) or self._tip(Tk_now)[2] > self.lock_T[2, 3] + F.SLOT_TOP - 0.020:
            self.turn_ref = None
            return True
        if self.turn_ref is None:
            self.turn_ref = Tk_now[:3, :3].copy()
        Tk = F.tcp_of_link6(self.fk.link6(q_new, self.att), self.tcp_off) @ self.G
        turned = -float(F.rotvec(Tk[:3, :3] @ self.turn_ref.T)[2])
        return np.degrees(turned) <= self.turn_stop

    def _bottom(self):
        """The key cannot go deeper than the seat (a4native SEAT 30.7 mm): a stiff floor. The commanded pose is raised back
        to the floor height (IK), rotation and lateral motion still track -- a position-controlled arm pressing on a hard
        stop."""
        if self.att is None or self.lock_T is None:
            return
        tip = self._tip(self.key_pose())
        floor = self.lock_T[2, 3] + F.SLOT_TOP - 0.0307
        if tip[2] < floor and np.linalg.norm(tip[:2] - F.lock_hole(self.lock_T)[:2]) < 0.01:
            T6 = self.fk.link6(self.q, self.att)
            T6[2, 3] += floor - tip[2]
            q, _ep, _er = self.fk.solve_link6(self.q, self.att, T6, margin_rad=0.0, iters=30, lam=0.01)
            self.q[F.ARM_JOINTS[self.att]] = q[F.ARM_JOINTS[self.att]]
            self.pressed = getattr(self, "pressed", 0) + 1

    def hold(self):
        pass

    def homing(self, on):
        prev = getattr(self, "_homing", None)
        if on and prev is None:
            self._homing = (self.margin, self.step_cap)
            self.margin = 0.0
        elif not on and prev is not None:
            self.margin, self.step_cap = prev
            self._homing = None
        return prev is not None

    def wrist_frame(self, arm):
        return BLACK, self.q.copy()

    def head_frame(self):
        return BLACK

    def images224(self, obs):
        return np.zeros((3, 224, 224, 3), np.uint8)

    def student_state(self, obs, last_cmd_sim, anchor=None):
        s = F.to_sim(obs.q)
        for g in F.GRIPS:
            s[g] = np.clip(last_cmd_sim[g], obs.q[g] - 0.2, obs.q[g] + 0.2)
        return s

    def ask(self, prompt, choices):
        self.asked.append(prompt)
        a = self.answers.pop(0) if self.answers else choices[0]
        if self.on_ask is not None:
            self.on_ask(self, prompt, a)
        return a

    def close(self):
        pass
