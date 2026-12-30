"""zs/plug student pieces (T039): the sim pi05 S1-S3 student client and the execution helpers around it.

Copied (not imported, T037 rule) from franka robodojo/student_rollout.py md5 a4b3278d2c5fb9cd1fe867da58a3e43a:
StudentClient, student_state, anchor_joints, holding, interpolate, Milestones, GripLock, scale_block.
Behaviour is unchanged; only the module constants come from zs.common.

T1: the student weights are the sim ones (s13s-1600, lzk5090 real-student-26520, through the franka ssh tunnel
127.0.0.1:26520). Nothing here commands the arm: zs/plug/stages.py sends every row through World (gate).
"""
from __future__ import annotations

import io
import json
import urllib.request
from dataclasses import dataclass, field

import numpy as np

from .. import common as C

GRIPS = C.GRIPS
ARM_JOINTS = C.ARM_JOINTS
ARM_NAMES = C.ARM_NAMES
GRIP_STATE_BAND = 0.2      # sim gripper_eps: state gripper = command clamped to measured +- 0.2
HOLD_RANGE = (0.12, 0.7)   # measured opening while holding the real charger (real_to_s13)
OPEN_MEAS = 0.9


class StudentClient:
    """The harness student server (student_server.py): POST npz {images, state} -> npy (50, 14)."""

    def __init__(self, url: str = "http://127.0.0.1:26520", timeout: float = 30.0):
        self.url, self.timeout = url, timeout

    def ready(self) -> dict:
        with urllib.request.urlopen(self.url, timeout=self.timeout) as r:
            return json.loads(r.read())

    def infer(self, images224, state) -> np.ndarray:
        """images224: (3, 224, 224, 3) uint8 [cam_high, cam_left_wrist, cam_right_wrist] or a dict cam -> image."""
        if isinstance(images224, dict):
            images224 = np.stack([images224[c] for c in C.CAMS])
        buf = io.BytesIO()
        np.savez(buf, images=np.asarray(images224, np.uint8), state=np.asarray(state, np.float32))
        req = urllib.request.Request(self.url, data=buf.getvalue(), method="POST",
                                     headers={"Content-Type": "application/octet-stream"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            chunk = np.load(io.BytesIO(r.read()), allow_pickle=False)
        chunk = np.asarray(chunk, np.float64)
        if chunk.ndim != 2 or chunk.shape[1] != 14 or not np.all(np.isfinite(chunk)):
            raise ValueError(f"bad student chunk {chunk.shape}")
        return chunk


def student_state(meas_sim: np.ndarray, last_cmd: np.ndarray) -> np.ndarray:
    """14-D student state: measured joints; gripper = last command within +-0.2 of the measured opening."""
    s = np.asarray(meas_sim, np.float64).copy()
    for g in GRIPS:
        s[g] = np.clip(last_cmd[g], meas_sim[g] - GRIP_STATE_BAND, meas_sim[g] + GRIP_STATE_BAND)
    return s


def anchor_joints(meas: np.ndarray, last_cmd: np.ndarray, mode: str, tol_rad: float) -> np.ndarray:
    """'measured': the measured joints. 'command': per arm, the last command when the arm is within tol_rad of it
    (the steady gravity sag of the real arms is not re-anchored block after block). Grippers stay measured."""
    out = np.asarray(meas, np.float64).copy()
    if mode == "command":
        for idx in ARM_JOINTS:
            if np.abs(last_cmd[idx] - meas[idx]).max() <= tol_rad:
                out[idx] = last_cmd[idx]
    return out


def holding(cmd: np.ndarray, meas: np.ndarray, arm: int) -> bool:
    g = GRIPS[arm]
    return bool(cmd[g] < 0.5 and HOLD_RANGE[0] < meas[g] < HOLD_RANGE[1])


def interpolate(start: np.ndarray, rows: np.ndarray, step_s: float, t: float) -> np.ndarray:
    """Command at time t of a block: linear from start (t = 0) through rows[k] at (k + 1) * step_s."""
    k = t / step_s
    if k >= len(rows):
        return rows[-1].copy()
    i = int(np.floor(k))
    a = start if i == 0 else rows[i - 1]
    return a + (k - i) * (rows[i] - a)


@dataclass
class Milestones:
    """S1/S2/S3 completion from the executed commands and measured states, one call per sim step."""
    s1_steps: int = 5
    s2_still_steps: int = 5
    s3_steps: int = 10
    reached: dict = field(default_factory=dict)   # milestone -> step index
    giver: int | None = None
    _z_ref: list = field(default_factory=lambda: [None, None])
    _lift: list = field(default_factory=lambda: [0, 0])
    _s2_free0: np.ndarray | None = None
    _still: int = 0
    _prev_tip: np.ndarray | None = None
    _s3: int = 0
    step: int = 0

    def update(self, cmd: np.ndarray, meas: np.ndarray, tips: np.ndarray) -> str | None:
        """tips: (2, 3) fingertips in the station frame. Returns 'drop' when the run must end, else None."""
        self.step += 1
        hold = [holding(cmd, meas, a) for a in (0, 1)]
        if "S1" not in self.reached:
            for a in (0, 1):
                if not hold[a]:
                    self._z_ref[a], self._lift[a] = None, 0
                    continue
                if self._z_ref[a] is None:
                    self._z_ref[a] = tips[a, 2]
                self._lift[a] = self._lift[a] + 1 if tips[a, 2] - self._z_ref[a] >= 0.03 else 0
                if self._lift[a] >= self.s1_steps:
                    self.reached["S1"], self.giver = self.step, a
                    self._s2_free0, self._prev_tip = tips[1 - a].copy(), tips[a].copy()
                    break
            return None
        g, r = self.giver, 1 - self.giver
        if "S3" not in self.reached and not hold[g] and not hold[r] and cmd[GRIPS[g]] >= 0.5 \
                and cmd[GRIPS[r]] >= 0.5 and meas[GRIPS[g]] > OPEN_MEAS:
            return "drop"
        if "S2" not in self.reached:
            speed = np.linalg.norm(tips[g] - self._prev_tip)
            self._prev_tip = tips[g].copy()
            self._still = self._still + 1 if speed < 0.003 else 0
            free_moved = np.linalg.norm(tips[r] - self._s2_free0) > 0.02
            if hold[g] and (self._still >= self.s2_still_steps or free_moved):
                self.reached["S2"] = self.step
            return None
        if "S3" not in self.reached:
            ok = hold[r] and meas[GRIPS[g]] > OPEN_MEAS and np.linalg.norm(tips[g] - tips[r]) > 0.10
            self._s3 = self._s3 + 1 if ok else 0
            if self._s3 >= self.s3_steps:
                self.reached["S3"] = self.step
        return None


class GripLock:
    """Gripper commands made binary and steady, per gripper (see student_rollout.GripLock for the full story:
    real gripper flicker in the handover, the release interlock with hold_band 0.3-0.5, T001)."""

    def __init__(self, close_thr=0.5, open_thr=0.8, min_closed=15, min_open=5, open_confirm=3,
                 zone_m=0.15, interlock=True, hold_band=(0.3, 0.5), settle=8):
        self.close_thr, self.open_thr = close_thr, open_thr
        self.min_closed, self.min_open, self.open_confirm = min_closed, min_open, open_confirm
        self.zone_m, self.interlock = zone_m, interlock
        self.hold_band, self.settle = hold_band, settle
        self.stable = 2
        self.seen: list[np.ndarray] = []
        self.state: dict[int, float] = {}
        self.age = {g: 0 for g in GRIPS}
        self.ask_open = {g: 0 for g in GRIPS}

    def observe(self, meas: np.ndarray):
        self.seen = (self.seen + [np.asarray(meas, np.float64).copy()])[-self.stable:]

    def start(self, meas: np.ndarray):
        for g in GRIPS:
            self.state[g] = 1.0 if meas[g] >= 0.5 else 0.0
            self.age[g] = max(self.min_closed, self.min_open)
            self.ask_open[g] = 0

    def holds(self, g: int, meas: np.ndarray) -> bool:
        seen = self.seen if len(self.seen) >= self.stable else [meas] * self.stable
        return (self.state.get(g) == 0.0 and self.age[g] >= self.settle
                and all(self.hold_band[0] <= m[g] <= self.hold_band[1] for m in seen[-self.stable:] + [meas]))

    def step(self, req: np.ndarray, meas: np.ndarray, tips: np.ndarray, defer_close=(), force_open=()
             ) -> tuple[np.ndarray, list[str]]:
        if not self.state:
            self.start(meas)
        out = np.asarray(req, np.float64).copy()
        notes = []
        near = float(np.linalg.norm(tips[0] - tips[1])) < self.zone_m
        for arm, g in enumerate(GRIPS):
            other = GRIPS[1 - arm]
            self.age[g] += 1
            r = float(req[g])
            if g in force_open and self.state[g] == 0.0:
                self.state[g], self.age[g], self.ask_open[g] = 1.0, 0, 0
                notes.append(f"{ARM_NAMES[arm]} grip re-grasp open")
                out[g] = self.state[g]
                continue
            if self.state[g] == 1.0:
                self.ask_open[g] = 0
                if r < self.close_thr and g in defer_close:
                    notes.append(f"{ARM_NAMES[arm]} grip close deferred (handover keep-out)")
                elif r < self.close_thr:
                    if self.age[g] >= self.min_open:
                        self.state[g], self.age[g] = 0.0, 0
                    else:
                        notes.append(f"{ARM_NAMES[arm]} grip lock open")
            else:
                self.ask_open[g] = self.ask_open[g] + 1 if r > self.open_thr else 0
                if self.ask_open[g] >= self.open_confirm and self.age[g] >= self.min_closed:
                    if (self.interlock and near and HOLD_RANGE[0] < meas[g] < HOLD_RANGE[1]
                            and not self.holds(other, meas)):
                        notes.append(f"{ARM_NAMES[arm]} grip interlock (other gripper does not hold)")
                    else:
                        self.state[g], self.age[g], self.ask_open[g] = 1.0, 0, 0
                elif r > self.close_thr:
                    notes.append(f"{ARM_NAMES[arm]} grip lock closed")
            out[g] = self.state[g]
        return out, notes


def scale_block(start: np.ndarray, rows: np.ndarray, tip_disp: np.ndarray, rot: np.ndarray,
                max_tip: float, max_rot: float) -> tuple[np.ndarray, list[float]]:
    """Shrink each arm's joint motion of a block toward start so its fingertip moves <= max_tip and link6 turns
    <= max_rot (tip_disp / rot: per arm, at the block end). Grippers are left alone."""
    out = rows.copy()
    fracs = []
    for a, idx in enumerate(ARM_JOINTS):
        f = min(1.0, max_tip / max(tip_disp[a], 1e-9), max_rot / max(rot[a], 1e-9))
        fracs.append(f)
        if f < 1.0:
            out[:, idx] = start[idx] + f * (rows[:, idx] - start[idx])
    return out, fracs
