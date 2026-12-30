"""EXACT P-REAL B0-EE real-robot rollout client = ~/exact_deploy/exact_b0_rollout.py (sha256 30c1c1b6fa97, the B0 client incl. the
11-13 direct-HOME fix) with ONLY these changes (marked "EXACT-EE:"): EEStudentClient (state28 by the teleop FK -> B0-EE server ->
absolute EE chunk -> teleop DualArmChunkSolver IK seeded with the anchor joints -> raw joint chunk; residual / jump guards end the
run as a result "ik_guard: ..." so the verdict + return prompt still follow), --ik-* options, run records runs/b0ee_rollout.
Loop, state anchor, chunk handling of the joint rows, safety layer, keys, return: unchanged from the B0 client.
--- B0 client docstring follows ---
EXACT P-REAL B0 real-robot rollout client -- a COPY of arx-x5-teleop robodojo/student_rollout.py (sha256 399ce66a03421dc0,
copied 2026-11-12) with ONLY the observation / action conventions changed for our B0 policy server (tools/p1/real/b0_real_server.py,
reached through an ssh -L tunnel on 127.0.0.1:26560). Their loop, safety layer (joint margin, max-vel, lead cap, table / inter-arm
clearance, per-block tip / rotation cap, gripper lock + release interlock, handover / S1 midline guards), keys, run records, retrace
and EVA interlock are unchanged and are imported / run from their repo (ARX_ROBODOJO, default ~/arx-x5-teleop/robodojo), read-only.
Changes (every one marked "EXACT:" below):
  * observation: the node's three images (BGR -> RGB as theirs) at FULL 480x640, each sent as cv2.imencode(".jpg", rgb, q95) bytes
    (the sample-store builder's call), no letterbox; the server decodes them as the training cache was built
  * state: measured joints in the RAW zero (no J1 offset); gripper = the MEASURED opening (= the p2 observation.state)
  * chunk: (50, 14) absolute RAW-zero commands, used as is (no to_raw); one row = 40 ms (25 Hz data): --slow 1
  * defaults: --url http://127.0.0.1:26560/, --exec 16, --slow 1, --max-steps 4500 (180 s), --max-vel 0.4 (first runs),
    --stop-after end (single task S1..S6 as one rollout; S1..S3 stay milestones; the run ends on drop / max-steps / q)
  * run records under ~/exact_deploy/runs/b0_rollout (not in their repo); --rtc is refused (the B0 server has no RTC)
The operator alone runs this (their CLAUDE.md); never together with the EVA client.
--- original docstring follows ---
Real-robot test of the sim pi05 S1-S3 plug student (s13s) through the running ARX X5 hardware node.

The operator runs this; the agent never does (CLAUDE.md). Stop the EVA client first (its console publishes
to the same node), keep the hardware node running, both arms at HOME, charger and power strip in place:

    ssh -N -L 26520:127.0.0.1:26520 lzk5090 &          # student server (lzk5090 deploy/run_student.sh)
    python robodojo/student_rollout.py --dry-run       # no motion: live cameras -> student -> printed plan
    python robodojo/student_rollout.py --stop-after S1 # first motion test: grasp + lift only

What it does, matching the sim harness tools (plug_tools.py StudentStage, release v9):
* observation: the node's measured joints and its three BGR images -> RGB -> letterbox 224 (PIL bilinear,
  black bars), order [cam_high, cam_left_wrist, cam_right_wrist]; joints in the sim zero (left J1 - pi/2,
  right J1 + pi/2, export_plug.apply_zero); the state gripper is the last gripper command kept within
  +-0.2 of the measured opening (the sim state carries the clamped command, not the measured opening).
* one inference -> (50, 14) absolute sim-zero targets; the first --exec (5) rows run, then re-infer. One
  sim step is 40 ms; here it lasts 40 ms x --slow (3: the real teleop data moves ~3x slower than the sim
  teacher), sent to the node at 30 Hz by linear interpolation between the rows.
* stop rules (the student has no stage input, so S1..S3 run as one continuous rollout and the stages are
  milestones): S1 = an arm holds and its fingertip rose >= 3 cm, 5 steps; S2 = the giver holds and either
  slows below 3 mm/step for 5 steps or the free fingertip moved > 2 cm; S3 = the receiver holds, the giver
  is open (> 0.9) and the fingertips are > 10 cm apart, 10 steps. Holding = command < 0.5 and the measured
  opening in 0.12..0.7 (the real charger reads ~0.42). A drop (nobody holds after a grasp, both commanded
  open) ends the run; so does --max-steps.

Safety (none of this exists in EVA's policy mode, which only clips to the official limits):
* every 30 Hz command: joints kept >= --margin-deg inside the official limits (a joint already in the band
  may stay or move out), at most --max-vel rad/s from the previous command, at most the teleop lead cap
  ahead of the measured joint, grippers in [0, 1];
* the teleop station clearance (robodojo/configs/x5_vr.py: key points >= table + 1 cm, links >= 8 cm from
  the other arm) on the path from the measured pose to every command; a violation holds that arm and
  pauses the run;
* each block's fingertip motion is scaled down to <= --block-tip-m and <= --block-rot-rad (the harness
  guard, 4.5 cm / 0.33 rad);
* S3 handover keep-out (handover_guard.py, bus T001, 2026-11-11): while the giver holds and the receiver is
  open, a row that puts the receiver's fingertip closer than --handover-z-min-m (2 cm) to the giver's jaw
  plane is moved out along the giver's z axis (link6 orientation kept); the receiver does not close while it
  is measured closer than --handover-close-min-m (1.7 cm); a receiver that closed on the giver's fingers
  (opening 0.5-0.8) is opened to re-grasp (--max-regrasp); the release interlock counts a hold only in
  --hold-band 0.3-0.5, so a mis-grasp never lets the giver open. --no-handover-guard turns 1-2 off;
* --upright-grasp (bus T002, opt-in until tested on the arms): before the left hand closes, KPNet (--kp-url, the
  kp_server tunnel of sim2real_run.sh up) measures the charger's tilt in it from the left wrist camera; the
  giver's rows are turned about the receiver's jaw axis through its grasp centre until the charger is upright
  (<= --upright-tol-deg), and the left hand does not close before that (fail-open after a few seconds);
* a hardware fault reported by the node stops the run. Space pauses (the node holds the last command).

Keys: space pause, c continue, q quit (arms hold where they are), g / f operator verdict at the end.
After the run (charger taken out of the grippers by hand) 'o' opens both grippers and retraces the commands
just sent, in reverse, back to the start pose at --return-vel (0.3 rad/s) with the same checks; 's' leaves
the arms holding where they are (then HOME with EVA). Refuses to command while an EVA client runs.
Each run writes robodojo/data/student_rollout/<time>/: events.jsonl, blocks/NNNN.npz (student input,
chunk, executed commands, measured samples) and blocks/NNNN_<cam>.jpg.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import queue
import select
import sys
import termios
import threading
import time
import tty
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(os.environ.get("ARX_ROBODOJO", "~/arx-x5-teleop/robodojo")).expanduser().resolve()  # EXACT: their repo (read-only)
EXACT_OUT = Path("~/exact_deploy/runs/b0ee_rollout").expanduser()  # EXACT-EE: our B0-EE run records
JPEG_Q = 95  # EXACT: the sample store's JPEG quality
FRAME = (480, 640, 3)  # EXACT: full-resolution frames, as in the p2 delivery
ROOT = HERE.parent
for p in (str(ROOT), str(ROOT / "src"), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

CAMS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
SIM_DT = 0.04
PUBLISH_HZ = 30.0
GRIPS = (6, 13)
ARM_JOINTS = (np.arange(0, 6), np.arange(7, 13))
ARM_NAMES = ("left_arm", "right_arm")
# sim = raw + J1_OFFSET (export_plug.apply_zero "sim"; HOME -> ~0, checked with sim FK to 0.1 mm)
J1_OFFSET = np.zeros(14)
J1_OFFSET[0], J1_OFFSET[7] = -np.pi / 2, np.pi / 2
GRIP_STATE_BAND = 0.2      # sim gripper_eps: state gripper = command clamped to measured +- 0.2
HOLD_RANGE = (0.12, 0.7)   # measured opening while holding the real charger (real_to_s13)
OPEN_MEAS = 0.9
TIP_INDEX = 5              # StationClearance key points: link2..link6, fingertip, two finger edges
LEAD_CAP = np.array([0.16, 0.16, 0.16, 0.30, 0.30, 0.30])  # x5_vr.py max_command_lead_rad
MILESTONES = ("S1", "S2", "S3")
GRIP_SAFE_M = 0.15         # EXACT: direct-HOME plans may bring the grippers closer only while they stay >= this
RETURN_STALL_S = 3.0       # EXACT 11-14: a retrace whose command stops approaching its waypoint for this long is stopped
STOP_CHOICES = MILESTONES + ("end",)  # EXACT: "end" = never stop on a milestone (single-task S1..S6 rollout)


# ----------------------------------------------------------------------------- pure helpers

def to_sim(q: np.ndarray) -> np.ndarray:
    return np.asarray(q, np.float64) + J1_OFFSET


def to_raw(q: np.ndarray) -> np.ndarray:
    return np.asarray(q, np.float64) - J1_OFFSET


def student_state(meas_sim: np.ndarray, last_cmd: np.ndarray) -> np.ndarray:
    """14-D student state: measured joints; gripper = last command within +-0.2 of the measured opening."""
    s = np.asarray(meas_sim, np.float64).copy()
    for g in GRIPS:
        s[g] = np.clip(last_cmd[g], meas_sim[g] - GRIP_STATE_BAND, meas_sim[g] + GRIP_STATE_BAND)
    return s


def exact_state(meas_raw: np.ndarray) -> np.ndarray:
    """EXACT: 14-D B0 state = the measured joints in the RAW zero with the MEASURED gripper openings (p2 observation.state)."""
    return np.asarray(meas_raw, np.float64).copy()


def anchor_joints(meas: np.ndarray, last_cmd: np.ndarray, mode: str, tol_rad: float) -> np.ndarray:
    """Joints the student's deltas are added to. 'measured': the measured joints (sim-like when the arm
    tracks perfectly). 'command': per arm, the last command when the arm is within ``tol_rad`` of it, so
    the steady gravity sag of the real arms (measured 2-7 mm below the command after every block,
    2026-11-10 S3 runs) is not re-anchored and summed block after block. Grippers stay measured."""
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
    """Command at time t of a block: linear from ``start`` (t = 0) through rows[k] at (k + 1) * step_s."""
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


@dataclass
class TickFilter:
    """Per-command joint checks (pure; the clearance check is separate because it needs FK)."""
    limits: np.ndarray        # (6, 2) official arm joint limits, rad
    margin: float             # rad
    max_step: float           # rad per command (max_vel / PUBLISH_HZ)

    def apply(self, target: np.ndarray, meas: np.ndarray, last: np.ndarray) -> tuple[np.ndarray, list[str]]:
        cmd = np.asarray(target, np.float64).copy()
        notes = []
        if not np.all(np.isfinite(cmd)):
            raise ValueError(f"non-finite command {cmd}")
        for a, idx in enumerate(ARM_JOINTS):
            lo = np.minimum(self.limits[:, 0] + self.margin, meas[idx])
            hi = np.maximum(self.limits[:, 1] - self.margin, meas[idx])
            q = np.clip(cmd[idx], lo, hi)
            if not np.allclose(q, cmd[idx]):
                notes.append(f"{ARM_NAMES[a]} margin")
            q2 = np.clip(q, last[idx] - self.max_step, last[idx] + self.max_step)
            if not np.allclose(q2, q):
                notes.append(f"{ARM_NAMES[a]} speed")
            q3 = np.clip(q2, meas[idx] - LEAD_CAP, meas[idx] + LEAD_CAP)
            if not np.allclose(q3, q2):
                notes.append(f"{ARM_NAMES[a]} lead")
            cmd[idx] = q3
        for g in GRIPS:
            cmd[g] = float(np.clip(cmd[g], 0.0, 1.0))
        return cmd, notes


class GripLock:
    """Gripper commands made binary and steady, per gripper, both arms, one call per sim step (2026-11-10:
    on the real arms the student's commands flicker 0.1 <-> 0.9 during the handover; the slower real
    gripper then half closes, misses or lets go).

    * closed (0) as soon as the student asks < close_thr, after the gripper was open >= min_open steps;
    * open (1) once the student asks > open_thr for open_confirm steps in a row, after it was closed
      >= min_closed steps (requests in between keep the current state);
    * handover interlock: a gripper that holds (measured in HOLD_RANGE) while the two fingertips are
      closer than zone_m opens only when the other gripper holds for sure: locked closed >= settle steps
      and measured in hold_band at the last ``stable`` block starts (``observe``, once per block) (the real charger reads 0.39-0.46; a miss closes to ~0.05 and passes
      0.15 on the way, which HOLD_RANGE would take for a grasp; a receiver closed on the giver's fingers too
      reads 0.52-0.67, hence hold_band 0.3-0.5 since 2026-11-11, T001).
    * step(): ``defer_close`` = grippers that may not close at this step (they stay open), ``force_open`` =
      grippers opened now whatever the student asks (a re-grasp); both from handover_guard.HandoverGuard.gate.
    """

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
        """The measured pose at a block start (the arms settled after the last block)."""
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
        """req: the student's 14-D row (grippers 0..1); returns the row with locked grippers, notes."""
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
    """Shrink each arm's joint motion of a block toward ``start`` so its fingertip moves <= max_tip and
    link6 turns <= max_rot (tip_disp / rot: per arm, at the block end). Grippers are left alone."""
    out = rows.copy()
    fracs = []
    for a, idx in enumerate(ARM_JOINTS):
        f = min(1.0, max_tip / max(tip_disp[a], 1e-9), max_rot / max(rot[a], 1e-9))
        fracs.append(f)
        if f < 1.0:
            out[:, idx] = start[idx] + f * (rows[:, idx] - start[idx])
    return out, fracs


# ----------------------------------------------------------------------------- IO

class NodeLink:
    """ZMQ link to the hardware node: latest joints / images / fault in a background thread; commands out."""

    def __init__(self, obs_endpoint: str, action_endpoint: str | None):
        """action_endpoint None: read-only (dry run), no command socket at all."""
        import zmq
        from transport.zmq import WireAction, pack_action, unpack_observation
        self._unpack, self._pack, self._wire = unpack_observation, pack_action, WireAction
        self._ctx = zmq.Context.instance()
        self._sub = self._ctx.socket(zmq.SUB)
        self._sub.setsockopt(zmq.SUBSCRIBE, b"")
        self._sub.setsockopt(zmq.RCVHWM, 8)
        self._sub.connect(obs_endpoint)
        self._pub = None
        if action_endpoint is not None:
            self._pub = self._ctx.socket(zmq.PUB)
            self._pub.connect(action_endpoint)
        self._lock = threading.Lock()
        self.q = None
        self.t = 0.0
        self.fault = ""
        self.images: dict[str, np.ndarray] = {}
        self.image_t: dict[str, float] = {}
        self.image_q: dict[str, np.ndarray] = {}   # measured joints of the message that carried each image
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        import zmq
        poller = zmq.Poller()
        poller.register(self._sub, zmq.POLLIN)
        while not self._stop.is_set():
            if not poller.poll(100):
                continue
            obs = self._unpack(self._sub.recv())
            q = np.concatenate([np.asarray(obs.state[n], np.float64).reshape(-1)[:7] for n in ARM_NAMES])
            with self._lock:
                self.q, self.t, self.fault = q, obs.t, obs.hardware_fault
                for key, img in obs.images.items():
                    name = key.split(".")[-1]
                    if name in CAMS:
                        self.images[name] = np.ascontiguousarray(np.asarray(img)[..., ::-1])  # BGR -> RGB
                        self.image_t[name] = obs.t
                        self.image_q[name] = q

    def snapshot(self):
        with self._lock:
            return (None if self.q is None else self.q.copy(), self.t, self.fault,
                    dict(self.images), dict(self.image_t))

    def image_obs(self, cam: str):
        """(RGB image, node time, measured q14 of that observation) of the latest frame of ``cam``, or Nones.
        For row filters that look at a camera (T016 S1 midline: right wrist + the FK at the image time)."""
        with self._lock:
            if cam not in self.images:
                return None, None, None
            return self.images[cam], self.image_t[cam], self.image_q[cam].copy()

    def wait_ready(self, timeout: float = 5.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            q, _, _, images, _ = self.snapshot()
            if q is not None and all(c in images for c in CAMS):
                return
            time.sleep(0.05)
        q, _, _, images, _ = self.snapshot()
        raise RuntimeError(f"no observation from the hardware node (joints: {q is not None}, cameras: {sorted(images)})")

    def wait_fresh(self, after: float, timeout: float = 0.5):
        """Joints and all three images captured after ``after`` (node monotonic clock = ours)."""
        end = time.monotonic() + timeout
        while True:
            q, t, fault, images, image_t = self.snapshot()
            if t >= after and all(image_t.get(c, -1) >= after for c in CAMS):
                return q, fault, images
            if time.monotonic() > end:
                return q, fault, images
            time.sleep(0.01)

    def publish(self, q14: np.ndarray):
        if self._pub is None:
            raise RuntimeError("read-only node link (dry run) cannot publish")
        self._pub.send(self._pack(self._wire(t=time.monotonic(), action=np.asarray(q14, np.float32), target="real")))

    def close(self):
        self._stop.set()
        self._thread.join(timeout=1)
        self._sub.close(0)
        if self._pub is not None:
            self._pub.close(0)


class StudentClient:
    """The harness student server (student_server.py): POST npz {images, state} -> npy (50, 14)."""

    def __init__(self, url: str, timeout: float = 30.0):
        self.url, self.timeout = url, timeout

    def ready(self) -> dict:
        with urllib.request.urlopen(self.url, timeout=self.timeout) as r:
            return json.loads(r.read())

    def infer(self, jpegs: dict, state: np.ndarray) -> np.ndarray:
        buf = io.BytesIO()
        np.savez(buf, state=np.asarray(state, np.float32), **jpegs)  # EXACT: JPEG bytes per camera, raw-zero state
        req = urllib.request.Request(self.url, data=buf.getvalue(), method="POST",
                                     headers={"Content-Type": "application/octet-stream"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            chunk = np.load(io.BytesIO(r.read()), allow_pickle=False)
        chunk = np.asarray(chunk, np.float64)
        if chunk.ndim != 2 or chunk.shape[1] != 14 or not np.all(np.isfinite(chunk)):
            raise ValueError(f"bad student chunk {chunk.shape}")
        return chunk

    def infer_rtc(self, images224: np.ndarray, state: np.ndarray, prev: np.ndarray, d: int, s: int,
                  beta: float = 5.0) -> np.ndarray:
        """RTC request (rtc_server.py): prev = the previous chunk aligned to this one, d frozen steps,
        s steps of the previous chunk already executed."""
        buf = io.BytesIO()
        np.savez(buf, images=np.asarray(images224, np.uint8), state=np.asarray(state, np.float32),
                 prev=np.asarray(prev, np.float32), d=np.int64(d), s=np.int64(s), beta=np.float32(beta))
        req = urllib.request.Request(self.url, data=buf.getvalue(), method="POST",
                                     headers={"Content-Type": "application/octet-stream"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            chunk = np.asarray(np.load(io.BytesIO(r.read()), allow_pickle=False), np.float64)
        if chunk.ndim != 2 or chunk.shape[1] != 14 or not np.all(np.isfinite(chunk)):
            raise ValueError(f"bad student chunk {chunk.shape}")
        return chunk


# ----------------------------------------------------------------------------- EXACT-EE: B0-EE action path

class EEGuardError(RuntimeError):
    """IK failed or its solution does not track the policy's EE targets / jumps: the run ends (arms hold), as a result."""


class EEStudentClient(StudentClient):
    """EXACT-EE: the B0-EE server (tools/p1/real/b0ee_real_server.py) behind the B0 client's infer(jpegs, state14) -> [H, 14] call.
    state14 (raw zero, measured grippers; the anchor) -> teleop FK -> state28 [L xyz|quat wxyz (w >= 0)|meas grip, R ..., L j0..j5,
    R j0..j5] (build_samples_real_p2_ee.py layout; held-out data has no w < 0) -> server -> absolute EE chunk [H, 16] (link6, each
    arm's base frame) -> teleop DualArmChunkSolver.solve_chunk(seed = state14: frame 0 anchored to the anchor joints) -> raw joint
    chunk [H, 14] (gripper = the EE chunk's absolute command). Guards on the first --exec rows: IK exception, FK(IK) position
    residual > --ik-pos-tol m or rotation residual > --ik-rot-tol-deg, any joint step (incl. anchor -> row 0) > --ik-jump-rad.
    The solver is a dedicated instance (robot.build_kinematics as Kin, dt = --ik-dt = the 40 ms row spacing). Every call is saved
    to <run>/ee/NNNN.npz (state14, state28, ee, joints, residuals, timings)."""

    def __init__(self, a, run):
        super().__init__(a.url)
        self.a, self.run, self.solver, self.n = a, run, None, 0
        (run.dir / "ee").mkdir(exist_ok=True)

    def ready(self) -> dict:
        info = super().ready()
        if info.get("action") != "eef":
            raise RuntimeError(f"{self.url} is not the B0-EE server ({info.get('policy')}); start b0ee_server_up.sh")
        return info

    def build(self):
        import robots  # noqa: F401
        from core.registry import ROBOT_REGISTRY
        from robots.zoo.arx_x5 import station
        if getattr(self.a, "no_joint_zero_correction", False):
            station.JOINT_ZERO_CORRECTION = False  # this process's EE solver only (Kin was built before)
        self.solver = ROBOT_REGISTRY.build("arx_x5").build_kinematics(
            dt=self.a.ik_dt, initial_qpos_groups=[[*station.home_qpos(g), 0.0] for g in ARM_NAMES])
        return self.solver

    def state28(self, q14: np.ndarray) -> np.ndarray:
        fk = np.asarray(self.solver.fk_chunk(np.asarray(q14, np.float64)[None]), np.float64)[0]
        s = np.zeros(28)
        for arm, o in ((0, 0), (1, 8)):
            s[o:o + 3] = fk[o:o + 3]
            qq = fk[o + 3:o + 7] / np.linalg.norm(fk[o + 3:o + 7])
            s[o + 3:o + 7] = qq if qq[0] >= 0 else -qq
            s[o + 7] = q14[GRIPS[arm]]
        s[16:22], s[22:28] = q14[0:6], q14[7:13]
        return s

    def post_ee(self, jpegs: dict, s28: np.ndarray) -> np.ndarray:
        buf = io.BytesIO()
        np.savez(buf, state=np.asarray(s28, np.float32), **jpegs)
        req = urllib.request.Request(self.url, data=buf.getvalue(), method="POST", headers={"Content-Type": "application/octet-stream"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            ee = np.asarray(np.load(io.BytesIO(r.read()), allow_pickle=False), np.float64)
        if ee.ndim != 2 or ee.shape[1] != 16 or not np.all(np.isfinite(ee)):
            raise ValueError(f"bad B0-EE chunk {ee.shape}")
        return ee

    def residuals(self, joints: np.ndarray, ee: np.ndarray, q14: np.ndarray):
        fk = np.asarray(self.solver.fk_chunk(joints), np.float64)
        pos = np.stack([np.linalg.norm(fk[:, o:o + 3] - ee[:, o:o + 3], axis=1) for o in (0, 8)], 1)            # [H, 2] m
        rot = np.stack([2 * np.arccos(np.clip(np.abs((fk[:, o + 3:o + 7] / np.linalg.norm(fk[:, o + 3:o + 7], axis=1, keepdims=True)
                                                      * ee[:, o + 3:o + 7] / np.linalg.norm(ee[:, o + 3:o + 7], axis=1, keepdims=True)).sum(1)), 0, 1))
                        for o in (0, 8)], 1)                                                                     # [H, 2] rad
        arm = np.r_[ARM_JOINTS[0], ARM_JOINTS[1]]
        jump = np.abs(np.diff(np.r_[np.asarray(q14, np.float64)[None], joints], axis=0))[:, arm].max(1)       # [H] rad
        return pos, rot, jump

    def solve(self, ee: np.ndarray, q14: np.ndarray):
        try:
            joints = np.asarray(self.solver.solve_chunk(ee, seed_qpos=np.asarray(q14, np.float64)), np.float64)
        except Exception as e:  # IkError or a solver failure
            raise EEGuardError(f"IK failed: {type(e).__name__}: {e}") from e
        if joints.shape != (len(ee), 14) or not np.all(np.isfinite(joints)):
            raise EEGuardError(f"IK returned {joints.shape} / non-finite")
        return joints

    def infer(self, jpegs: dict, state: np.ndarray) -> np.ndarray:
        if self.solver is None:
            self.build()
        q14 = np.asarray(state, np.float64)
        t0 = time.monotonic()
        s28 = self.state28(q14)
        t1 = time.monotonic()
        ee = self.post_ee(jpegs, s28)
        t2 = time.monotonic()
        why, joints = None, None
        try:
            joints = self.solve(ee, q14)
        except EEGuardError as e:
            why = str(e)
        t3 = time.monotonic()
        rec = dict(state14=q14, state28=s28, ee=ee, ms=np.array([t1 - t0, t2 - t1, t3 - t2]) * 1e3)
        if joints is not None:
            pos, rot, jump = self.residuals(joints, ee, q14)
            rec.update(joints=joints, pos_res=pos, rot_res=rot, jump=jump)
            k = max(1, int(self.a.exec))
            bad = []
            if pos[:k].max() > self.a.ik_pos_tol:
                bad.append(f"pos residual {pos[:k].max() * 1000:.1f} mm > {self.a.ik_pos_tol * 1000:.0f}")
            if np.degrees(rot[:k].max()) > self.a.ik_rot_tol_deg:
                bad.append(f"rot residual {np.degrees(rot[:k].max()):.1f} deg > {self.a.ik_rot_tol_deg:g}")
            if jump[:k].max() > self.a.ik_jump_rad:
                bad.append(f"joint step {jump[:k].max():.3f} rad > {self.a.ik_jump_rad:g}")
            why = "; ".join(bad) or None
        np.savez(self.run.dir / "ee" / f"{self.n:04d}.npz", **rec, guard=np.array(why or ""))
        self.run.event("ee_call", n=self.n, ms=rec["ms"], guard=why,
                       pos_res_max_mm=None if joints is None else float(rec["pos_res"][:self.a.exec].max() * 1000),
                       rot_res_max_deg=None if joints is None else float(np.degrees(rec["rot_res"][:self.a.exec].max())),
                       jump_max_rad=None if joints is None else float(rec["jump"][:self.a.exec].max()))
        self.n += 1
        if why:
            raise EEGuardError(why)
        return joints

    def prepare(self, q: np.ndarray) -> None:
        """Build + JIT-compile FK / IK before anything moves; IK of the FK of the current pose must return it."""
        t0 = time.monotonic()
        self.build()
        q14 = np.asarray(q, np.float64)
        fk = np.asarray(self.solver.fk_chunk(np.tile(q14, (50, 1))), np.float64)
        j = self.solve(fk, q14)
        t1 = time.monotonic()
        j = self.solve(fk, q14)
        t2 = time.monotonic()
        pos, rot, jump = self.residuals(j, fk, q14)
        print(f"EE solver ready (dt {self.a.ik_dt}, compile {t1 - t0:.1f} s, one 50-row IK {1e3 * (t2 - t1):.0f} ms):"
              f" FK->IK of the current pose: pos {pos.max() * 1000:.2f} mm, rot {np.degrees(rot.max()):.2f} deg,"
              f" max joint change {jump.max():.4f} rad", flush=True)
        self.run.event("ee_prepare", compile_s=t1 - t0, ik_ms=1e3 * (t2 - t1), pos_mm=float(pos.max() * 1000),
                       rot_deg=float(np.degrees(rot.max())), jump=float(jump.max()))
        if pos.max() > 0.002 or jump.max() > 0.02:
            raise RuntimeError("EE solver self-check failed (FK->IK of the current pose does not return it): not moving")


class Kin:
    """Station-frame fingertips and link6 rotations from the EVA ARX X5 FK + the teleop clearance check."""

    def __init__(self, eva_config: str):
        import robots  # noqa: F401  (registers arx_x5)
        from core.app.handlers.clearance import StationClearance
        from core.config import load_config
        from core.registry import ROBOT_REGISTRY
        from robots.zoo.arx_x5 import station
        cfg = load_config(eva_config)
        self.clearance = StationClearance.from_config(cfg.collection.teleop.safety.clearance, ARM_NAMES)
        robot = ROBOT_REGISTRY.build("arx_x5")
        self.solver = robot.build_kinematics(
            dt=1 / PUBLISH_HZ, initial_qpos_groups=[[*station.home_qpos(g), 0.0] for g in ARM_NAMES])

    def tips(self, q14: np.ndarray) -> np.ndarray:
        return np.stack([self.clearance.arm_points(self.solver, a, q14)[TIP_INDEX] for a in (0, 1)])

    def link6_rot(self, q14: np.ndarray, arm: int) -> np.ndarray:
        batch = np.repeat(np.asarray(q14, np.float64)[None], 32, axis=0)
        m = np.asarray(self.solver.arm_link_matrices(arm, batch, ("link6",)))[0, 0]
        return m[:3, :3]

    def violations(self, cmd: np.ndarray, meas: np.ndarray, previous: np.ndarray):
        return self.clearance.violations(self.solver, cmd, meas, ARM_JOINTS, previous=previous)


class Keys:
    """cbreak key reader: space pause, c continue, q quit; other keys queued for prompts."""

    def __init__(self):
        self.pause, self.quit = threading.Event(), threading.Event()
        self.keys: queue.Queue = queue.Queue()
        self._stop = threading.Event()

    def __enter__(self):
        self.fd = sys.stdin.fileno()
        self.old = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self.th.join(timeout=1)
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)

    def _loop(self):
        while not self._stop.is_set():
            if not select.select([self.fd], [], [], 0.1)[0]:
                continue
            k = os.read(self.fd, 1).decode(errors="ignore")
            if k == " ":
                if not self.pause.is_set():
                    print("\n  [space] paused: arms hold the last command. c = continue, q = quit", flush=True)
                self.pause.set()
            elif k == "q":
                self.quit.set()
                self.pause.set()
            else:
                self.keys.put(k)

    def ask(self, prompt: str, choices: str) -> str:
        while not self.keys.empty():
            self.keys.get_nowait()
        print(prompt, flush=True)
        while True:
            if self.quit.is_set():
                return "q"
            try:
                k = self.keys.get(timeout=0.1)
            except queue.Empty:
                continue
            if k in choices:
                return k


# ----------------------------------------------------------------------------- run

class Run:
    def __init__(self, args):
        self.args = args
        self.dir = Path(args.out) / time.strftime("%Y%m%d_%H%M%S")
        (self.dir / "blocks").mkdir(parents=True, exist_ok=True)
        self._events = open(self.dir / "events.jsonl", "a")

    def event(self, kind: str, **f):
        f = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in f.items()}
        self._events.write(json.dumps(dict(t=time.time(), kind=kind, **f)) + "\n")
        self._events.flush()

    def save_block(self, n: int, raw_images: dict, **arrays):
        np.savez_compressed(self.dir / "blocks" / f"{n:04d}.npz", **arrays)
        from PIL import Image
        for c in CAMS:
            Image.fromarray(raw_images[c]).save(self.dir / "blocks" / f"{n:04d}_{c}.jpg", quality=85)


def home_error_deg(q_raw: np.ndarray) -> float:
    from robots.zoo.arx_x5 import station
    home = np.concatenate([np.r_[station.home_qpos(n), 0.0] for n in ARM_NAMES])
    joints = np.r_[ARM_JOINTS[0], ARM_JOINTS[1]]
    return float(np.degrees(np.abs(q_raw[joints] - home[joints]).max()))


def letterbox_all(images: dict) -> np.ndarray:
    from real_to_s13 import letterbox224
    return np.stack([letterbox224(images[c]) for c in CAMS])


def jpeg_all(images: dict) -> dict:
    """EXACT: {jpeg_<cam>: uint8 bytes} of the full RGB frames, cv2.imencode(".jpg", rgb, q95) as the sample-store builder."""
    import cv2
    out = {}
    for c in CAMS:
        im = np.ascontiguousarray(images[c])
        if im.shape != FRAME or im.dtype != np.uint8:
            raise ValueError(f"{c}: frame {im.shape} {im.dtype}, the B0 policy needs uint8 {FRAME}")
        ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])
        if not ok:
            raise RuntimeError(f"{c}: JPEG encode failed")
        out[f"jpeg_{c}"] = buf.reshape(-1)
    return out


def build_filters(a, run, kin, q: np.ndarray, limits, node=None):
    """Row filters after GripLock (handover_guard.RowFilters), in order: the T016 S1 midline guard (s1_midline.py)
    unless --no-s1-midline, the T002 upright grasp with --upright-grasp (needs the KPNet server and ``node``), the
    T001 handover guard unless --no-handover-guard. Their numpy FK must agree with EVA's (Kin.tips) within 1 mm at
    the start pose and a bent pose, else all are off."""
    from handover_guard import ArmFK, HandoverGuard, KPClient, RowFilters, TiltMonitor, UprightGrasp
    want_s1 = not getattr(a, "no_s1_midline", False)
    want_ho = not getattr(a, "no_handover_guard", False)
    want_up = bool(getattr(a, "upright_grasp", False))
    if not want_s1:
        run.event("s1_midline", on=False, why="--no-s1-midline")
    if not want_ho:
        run.event("handover_guard", on=False, why="--no-handover-guard")
    if not (want_s1 or want_ho or want_up):
        return RowFilters([])
    calib = Path(getattr(a, "calib", "") or "")
    fk = ArmFK.from_station(ROOT, np.asarray(limits, np.float64), calib if calib.is_file() else None)
    bent = np.asarray(q, np.float64).copy()
    for idx in ARM_JOINTS:
        bent[idx] += np.radians([10.0, 40.0, 35.0, -30.0, 15.0, 20.0])
    err = max(float(np.linalg.norm(fk.tip(p, i) - kin.tips(p)[i])) for p in (q, bent) for i in (0, 1))
    if err > 0.001:
        print(f"handover guard OFF, S1 midline guard OFF: their FK differs from EVA's by {err * 1000:.1f} mm (> 1 mm)",
              flush=True)
        for kind in ("handover_guard", "s1_midline") + (("upright_grasp",) if want_up else ()):
            run.event(kind, on=False, why="fk mismatch", err_m=err, urdfs=[str(u) for u in fk.urdfs.values()])
        return RowFilters([])
    filters = []
    if want_s1:
        why = None
        if fk.calib is None:
            why = f"no calibration file ({calib})"
        else:
            try:
                from s1_midline import S1MidlineFilter
                s1 = S1MidlineFilter(fk, margin=a.s1_midline_margin_m, depth_max=a.s1_midline_depth_max_m,
                                     max_shift=a.s1_midline_max_shift_m, margin_rad=np.radians(a.margin_deg))
            except Exception as e:   # e.g. no cv2 in this environment: run without it, say so
                why = f"{type(e).__name__}: {e}"
        if why is None:
            filters.append(s1)
            print(f"S1 midline guard on: right finger ends kept {a.s1_midline_margin_m * 1000:.0f} mm behind the"
                  f" charger's mid plane (close-range far-edge measurement <= {a.s1_midline_depth_max_m * 1000:.0f} mm,"
                  f" shift <= {a.s1_midline_max_shift_m * 1000:.0f} mm)", flush=True)
            run.event("s1_midline", on=True, margin_m=a.s1_midline_margin_m, depth_max_m=a.s1_midline_depth_max_m,
                      max_shift_m=a.s1_midline_max_shift_m, calib=str(calib))
        else:
            print(f"S1 midline guard OFF: {why}", flush=True)
            run.event("s1_midline", on=False, why=why)
    if want_up:
        kp = KPClient(a.kp_url, fk) if fk.calib is not None else None
        if kp is None:
            print(f"upright grasp OFF: no calibration file ({calib})", flush=True)
            run.event("upright_grasp", on=False, why="no calib")
        elif node is None or not kp.ready():
            print(f"upright grasp OFF: KPNet server not reachable at {a.kp_url} (bash robodojo/sim2real_run.sh up"
                  " starts it and its tunnel)", flush=True)
            run.event("upright_grasp", on=False, why="kp server not reachable", url=a.kp_url)
        else:
            filters.append(UprightGrasp(fk, TiltMonitor(node, kp, fk), tol_deg=a.upright_tol_deg,
                                        max_deg=a.upright_max_deg, margin_rad=np.radians(a.margin_deg)))
            print(f"upright grasp on: KPNet {a.kp_url}, the left hand closes at a charger tilt <= {a.upright_tol_deg:.0f}"
                  f" deg, corrections <= {a.upright_max_deg:.0f} deg (by turning the giver)", flush=True)
            run.event("upright_grasp", on=True, url=a.kp_url, tol_deg=a.upright_tol_deg, max_deg=a.upright_max_deg)
    if want_ho:
        guard = HandoverGuard(fk, z_min=a.handover_z_min_m, close_min=a.handover_close_min_m,
                              max_regrasp=a.max_regrasp, margin_rad=np.radians(a.margin_deg))
        print(f"handover guard on: keep-out {a.handover_z_min_m * 100:.1f} cm, close >= {a.handover_close_min_m * 100:.1f} cm,"
              f" re-grasp <= {a.max_regrasp}, hold band {a.hold_band[0]:.2f}-{a.hold_band[1]:.2f}"
              f" (FK vs EVA {err * 1000:.2f} mm)", flush=True)
        run.event("handover_guard", on=True, fk_err_m=err, z_min=a.handover_z_min_m, close_min=a.handover_close_min_m,
                  max_regrasp=a.max_regrasp, urdfs=[str(u) for u in fk.urdfs.values()])
        filters.append(guard)
    return RowFilters(filters, fk)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:26560/")  # EXACT
    ap.add_argument("--ik-dt", type=float, default=0.04, help="EXACT-EE: IK velocity-cost dt (s) = the 40 ms chunk row spacing")
    ap.add_argument("--ik-pos-tol", type=float, default=0.01, help="EXACT-EE: max FK(IK) position residual (m), exec rows")
    ap.add_argument("--ik-rot-tol-deg", type=float, default=5.0, help="EXACT-EE: max FK(IK) rotation residual (deg), exec rows")
    ap.add_argument("--ik-jump-rad", type=float, default=0.2, help="EXACT-EE: max joint change between IK rows (rad), exec rows")
    ap.add_argument("--no-joint-zero-correction", action="store_true",
                    help="EXACT-EE: EE solver without station.JOINT_ZERO_CORRECTION (only if the offline FK check says so)")
    ap.add_argument("--obs-endpoint", default="tcp://127.0.0.1:5555")
    ap.add_argument("--action-endpoint", default="tcp://127.0.0.1:5556")
    ap.add_argument("--eva-config", default=str(HERE / "configs" / "x5_vr.py"))
    ap.add_argument("--out", default=str(EXACT_OUT))  # EXACT
    ap.add_argument("--dry-run", action="store_true", help="never publish: infer on the live view and print")
    ap.add_argument("--probe", action="store_true", help="read-only status of the node (joints, HOME, cameras), no student")
    ap.add_argument("--dry-inferences", type=int, default=5)
    ap.add_argument("--stop-after", choices=STOP_CHOICES, default="end")  # EXACT
    ap.add_argument("--exec", type=int, default=16, help="chunk rows executed per inference (EXACT: 16; try 8 if block boundaries jump)")
    ap.add_argument("--slow", type=float, default=1.0, help="real seconds per chunk row / 0.04 (EXACT: 1 = the 25 Hz data rate)")
    ap.add_argument("--max-steps", type=int, default=4500, help="chunk rows (EXACT: 4500 = 180 s at 40 ms)")
    ap.add_argument("--max-vel", type=float, default=0.4, help="rad/s per joint between commands (EXACT: 0.4 for the first runs)")
    ap.add_argument("--margin-deg", type=float, default=5.0)
    ap.add_argument("--block-tip-m", type=float, default=0.045)
    ap.add_argument("--block-rot-rad", type=float, default=0.33)
    ap.add_argument("--home-tol-deg", type=float, default=5.0)
    ap.add_argument("--no-open-first", action="store_true", help="skip opening both grippers before the run")
    ap.add_argument("--anchor", choices=("measured", "command"), default="measured",
                    help="joints the student's deltas are added to: measured (default) or the last command"
                         " (an arm within --anchor-tol-deg of it), against the real arms' gravity sag")
    ap.add_argument("--anchor-tol-deg", type=float, default=3.0)
    ap.add_argument("--rtc", action="store_true",
                    help="real-time chunking: the next chunk is computed while the arms move (needs rtc_server.py,"
                         " student_test.sh rtc-server; --url http://127.0.0.1:26521/)")
    ap.add_argument("--rtc-beta", type=float, default=20.0,
                    help="RTC guidance cap (paper 5; offline on real S3 blocks the frozen part follows best at 10-20)")
    ap.add_argument("--rtc-blend", type=int, default=3, help="RTC: sim steps after a switch blended old -> new chunk")
    ap.add_argument("--no-grip-lock", action="store_true",
                    help="pass the student's gripper commands through (default: binary, hysteresis, dwell)")
    ap.add_argument("--grip-min-closed", type=int, default=15, help="sim steps a gripper stays closed at least")
    ap.add_argument("--grip-open-confirm", type=int, default=3, help="sim steps of 'open' (> 0.8) before opening")
    ap.add_argument("--no-release-interlock", action="store_true",
                    help="let a holding gripper open in the handover zone although the other does not hold")
    ap.add_argument("--handover-zone-m", type=float, default=0.15, help="fingertip distance of the interlock")
    ap.add_argument("--hold-band", type=float, nargs=2, default=(0.3, 0.5),
                    help="measured opening of a gripper that holds the charger, for the interlock (a receiver closed"
                         " on the giver's fingers reads 0.52-0.67: keep the upper edge below that)")
    ap.add_argument("--no-handover-guard", action="store_true",
                    help="no S3 keep-out / close gate / re-grasp (handover_guard.py, T001)")
    ap.add_argument("--handover-z-min-m", type=float, default=0.020,
                    help="receiver fingertip kept >= this from the giver's jaw plane in the handover (commanded rows)")
    ap.add_argument("--handover-close-min-m", type=float, default=0.017,
                    help="the receiver closes only when measured >= this from the giver's jaw plane")
    ap.add_argument("--max-regrasp", type=int, default=3,
                    help="re-grasps per run of a receiver that closed on the giver's fingers")
    ap.add_argument("--no-s1-midline", action="store_true",
                    help="no S1 midline guard (s1_midline.py, T016): the right finger ends may pass the charger's mid plane")
    ap.add_argument("--s1-midline-margin-m", type=float, default=0.003,
                    help="S1: right finger ends kept this far behind the charger's mid plane (commanded rows)")
    ap.add_argument("--s1-midline-depth-max-m", type=float, default=0.12,
                    help="S1: use right-wrist measurements whose charger far edge is at most this far from the camera")
    ap.add_argument("--s1-midline-max-shift-m", type=float, default=0.020,
                    help="S1: a row is moved back by at most this (an outlier measurement must not drag the hand off)")
    ap.add_argument("--calib", default=str(HERE / "calib" / "calibration_v3.1.json"),
                    help="calibration for row filters that use the wrist cameras (ArmFK.T_link6_cam); optional")
    ap.add_argument("--upright-grasp", action="store_true",
                    help="T002: turn the giver so the charger is upright in the left gripper before it closes (KPNet)")
    ap.add_argument("--kp-url", default="http://127.0.0.1:26530", help="KPNet server for --upright-grasp")
    ap.add_argument("--upright-tol-deg", type=float, default=6.0,
                    help="--upright-grasp: the left hand closes when the charger is tilted <= this in it")
    ap.add_argument("--upright-max-deg", type=float, default=30.0,
                    help="--upright-grasp: largest tilt corrected by turning the giver")
    ap.add_argument("--return-vel", type=float, default=0.3, help="rad/s when retracing back to the start pose")
    ap.add_argument("--return-from", metavar="RUN_DIR|last",
                    help="no student: retrace an earlier run's sent commands back to its start pose (after 's' = stay)")
    ap.add_argument("--return-tol-deg", type=float, default=5.0,
                    help="--return-from: the arms must be this close to where that run left them")
    ap.add_argument("--hold-at-end", action="store_true",
                    help="sim2real pipeline: no verdict / no return after the run; exit 0 if --stop-after was reached")
    ap.add_argument("--direct-home", action="store_true",
                    help="no student: straight joint lines to HOME, one arm at a time, checked offline first"
                         " (after a handover, where retracing keeps the grippers close for long)")
    a = ap.parse_args(argv)
    if a.rtc:  # EXACT
        print("--rtc: the EXACT B0 server has no RTC endpoint")
        return 2
    if not a.dry_run and eva_running():
        print("EVA client is running: it commands the same hardware node. Stop it first: bash robodojo/stop_stack.sh")
        return 2

    if a.probe:
        return probe(a)
    if a.direct_home:
        return direct_home_main(a)
    if a.return_from:
        return return_from(a)
    from examples.hardware.arx_x5.robot import ARX_X5_ARM_JOINT_LIMITS
    run = Run(a)
    run.event("start", args=vars(a))
    print(f"run dir: {run.dir}")
    student = EEStudentClient(a, run)  # EXACT-EE
    info = student.ready()
    print(f"student: {info.get('trained')}" + (" (RTC)" if info.get("rtc") else ""))
    if a.rtc and not info.get("rtc"):
        raise RuntimeError(f"--rtc: the server at {a.url} has no RTC (start it: bash robodojo/student_test.sh rtc-server)")
    run.event("student", info=info)
    print("loading FK / clearance (first call compiles, ~10 s) ...", flush=True)
    kin = Kin(a.eva_config)
    node = NodeLink(a.obs_endpoint, None if a.dry_run else a.action_endpoint)
    filters = None
    try:
        node.wait_ready()
        q, _, fault, _, _ = node.snapshot()
        if fault:
            raise RuntimeError(f"hardware node reports a fault: {fault}")
        err = home_error_deg(q)
        print(f"start pose: {err:.1f} deg from HOME, grippers {q[6]:.2f} / {q[13]:.2f}")
        if err > a.home_tol_deg and a.dry_run:
            print(f"  note: not at HOME ({err:.1f} deg); a real run starts only from HOME")
        elif err > a.home_tol_deg:
            raise RuntimeError(f"arms are {err:.1f} deg from HOME (> {a.home_tol_deg}); HOME them with EVA first")
        kin.violations(q, q, q)  # compile the clearance FK before anything moves
        student.prepare(q)  # EXACT-EE: build + compile the EE solver, self-check, before anything moves
        tick = TickFilter(ARX_X5_ARM_JOINT_LIMITS, np.radians(a.margin_deg), a.max_vel / PUBLISH_HZ)
        filters = build_filters(a, run, kin, q, ARX_X5_ARM_JOINT_LIMITS, node)
        if a.dry_run:
            return dry_run(a, run, node, student, kin)
        with Keys() as keys:
            back = TickFilter(ARX_X5_ARM_JOINT_LIMITS, 0.0, a.return_vel / PUBLISH_HZ)
            return rollout(a, run, node, student, kin, tick, keys, back, filters)
    finally:
        if filters is not None:
            filters.close()
        node.close()
        run.event("end")


def probe(a) -> int:
    """Read-only: is the node publishing, healthy, at HOME, all three cameras fresh; is an EVA client running."""
    node = NodeLink(a.obs_endpoint, None)
    try:
        try:
            node.wait_ready(5.0)
        except RuntimeError as error:
            print(f"FAIL {error}")
            return 1
        t_end = time.monotonic() + 1.0
        counts = {c: 0 for c in CAMS}
        seen = {}
        while time.monotonic() < t_end:
            _, _, _, _, image_t = node.snapshot()
            for c in CAMS:
                if image_t.get(c) != seen.get(c):
                    counts[c] += 1
                    seen[c] = image_t.get(c)
            time.sleep(0.005)
        q, t, fault, images, image_t = node.snapshot()
        err = home_error_deg(q)
        ok = not fault and err <= a.home_tol_deg and all(counts[c] >= 10 for c in CAMS)
        print(f"node: joints L {np.round(np.degrees(q[:6]), 1)} R {np.round(np.degrees(q[7:13]), 1)} deg,"
              f" grippers {q[6]:.2f} / {q[13]:.2f} (1 = open)")
        print(f"HOME error {err:.1f} deg (limit {a.home_tol_deg}) | fault: {fault or 'none'}")
        print("cameras (frames/s): " + ", ".join(f"{c} {counts[c]}" for c in CAMS))
        print(f"EVA client running: {eva_running()}")
        print("OK" if ok else "NOT READY")
        return 0 if ok else 1
    finally:
        node.close()


def dry_run(a, run, node, student, kin) -> int:
    """No commands: infer on the live view, print what the first block would do (sim steps, fingertips)."""
    q, _, _, images, _ = node.snapshot()
    last = q.copy()
    for n in range(a.dry_inferences):
        q, fault, images = node.wait_fresh(time.monotonic(), 1.0)
        imgs = jpeg_all(images)  # EXACT
        state = exact_state(q)  # EXACT
        t0 = time.monotonic()
        try:
            chunk = student.infer(imgs, state)
        except EEGuardError as e:  # EXACT-EE
            print(f"[{n}] IK guard: {e}", flush=True)
            time.sleep(0.5)
            continue
        lat = time.monotonic() - t0
        rows = chunk.copy()  # EXACT: raw-zero already
        rows[:, list(GRIPS)] = np.clip(chunk[:, list(GRIPS)], 0, 1)
        tips0, tips5, tips50 = kin.tips(q), kin.tips(rows[a.exec - 1]), kin.tips(rows[-1])
        viol = kin.violations(rows[a.exec - 1], q, q)
        run.save_block(n, images, **imgs, state=state, chunk=chunk, meas=q)  # EXACT: JPEG bytes as sent
        run.event("dry", n=n, latency_s=lat, chunk_first=chunk[0], tips0=tips0, tips5=tips5, tips50=tips50,
                  violations=[list(v) for v in viol])
        print(f"[{n}] latency {lat * 1000:.0f} ms | grippers cmd {chunk[a.exec - 1, 6]:.2f}/{chunk[a.exec - 1, 13]:.2f}"
              f" | tip move after {a.exec} steps L {np.linalg.norm(tips5[0] - tips0[0]) * 100:.1f} cm,"
              f" R {np.linalg.norm(tips5[1] - tips0[1]) * 100:.1f} cm | after 50: L {np.round(tips50[0] - tips0[0], 3)}"
              f" R {np.round(tips50[1] - tips0[1], 3)} m (x fwd, y left, z up)"
              + (f" | clearance: {viol}" if viol else ""), flush=True)
        time.sleep(0.5)
    print(f"dry run done, nothing was sent; inputs saved in {run.dir}")
    return 0


def hold(node, last: np.ndarray) -> np.ndarray:
    """Joint targets = the measured joints (grippers keep their command), like physrsi_real DualArm.hold."""
    q, _, _, _, _ = node.snapshot()
    cmd = q.copy()
    cmd[list(GRIPS)] = last[list(GRIPS)]
    for _ in range(3):
        node.publish(cmd)
        time.sleep(1 / PUBLISH_HZ)
    return cmd


def eva_running() -> bool:
    """An EVA client process on this machine: argv is ``[python] .../bin/eva --config ...``.

    Matches argv, not a substring of the command line: a shell whose command merely contains the text
    'bin/eva --config' (e.g. ``ps | grep -c 'bin/eva --config'`` over ssh, 2026-11-11) is not EVA.
    """
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            argv = open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0")
        except OSError:
            continue
        if is_eva_argv([a.decode(errors="ignore") for a in argv]):
            return True
    return False


def is_eva_argv(argv: list[str]) -> bool:
    """argv[0] (or argv[1] after a python interpreter) is a .../bin/eva script followed by --config."""
    for i in (0, 1):
        if i + 1 < len(argv) and (argv[i] == "eva" or argv[i].endswith("/bin/eva")) and argv[i + 1] == "--config":
            return i == 0 or "python" in os.path.basename(argv[0])
    return False


def return_to_start(node, kin, back: TickFilter, keys, path: list, start: np.ndarray, run) -> bool:
    """Grippers open, then the joints go back along the commands just sent, in reverse, to ``start`` at
    back.max_step per command (the same lead / limit / clearance checks; no 5 deg band: HOME sits in it)."""
    k = keys.ask("return to the start pose? FIRST take the charger out of the gripper(s) by hand."
                 " o = open both grippers and retrace the path just driven, d = open both grippers and go"
                 " straight to HOME one arm at a time (after a handover), s = stay here", "odsq")
    if k == "d":
        q, _, _, _, _ = node.snapshot()   # EXACT 11-13: no direct plan -> offer the retrace instead of giving up
        if plan_direct_home(kin, q, home_pose(), back.max_step) is not None:
            return direct_home(node, kin, back, keys, home_pose(), run, confirm=False)
        run.event("direct_home_end", status="no_plan")
        k = keys.ask("no safe straight-line HOME plan from here. o = open both grippers and retrace the path"
                     " just driven, s = stay here", "osq")
    if k != "o":
        return False
    q, _, _, _, _ = node.snapshot()
    joints = np.r_[ARM_JOINTS[0], ARM_JOINTS[1]]
    if path:   # resume from the path point nearest to the arms (a retrace stopped half way)
        near = int(np.argmin([np.abs(p[joints] - q[joints]).max() for p in path]))
        path = path[:near + 1]
    last = q.copy()
    last[list(GRIPS)] = 1.0
    for _ in range(int(1.5 * PUBLISH_HZ)):
        node.publish(last)
        time.sleep(1 / PUBLISH_HZ)
    waypoints, ref = [], last
    for p in list(reversed(path)) + [start]:
        if np.abs(p[joints] - ref[joints]).max() > 0.01:
            waypoints.append(p)
            ref = p
    waypoints.append(start)
    # EXACT 11-14 (decision_log 01:5x): every goal inside the official joint limits. A command sent beyond a limit (left J4 1.571488 >
    # 1.570796, p22_b0) is clipped by the node, and TickFilter caps the command at max(limit, measured), so that goal was never
    # reached and the loop below waited forever (no motion, no fault, no prompt).
    lim = back.limits
    clipped = 0
    for i, w in enumerate(waypoints):
        w = np.asarray(w, np.float64).copy()
        for idx in ARM_JOINTS:
            c = np.clip(w[idx], lim[:, 0], lim[:, 1])
            clipped += int(np.any(c != w[idx]))
            w[idx] = c
        waypoints[i] = w
    start = waypoints[-1]
    run.event("return_start", waypoints=len(waypoints), clipped_to_limits=clipped)
    print(f"returning along {len(waypoints)} waypoints at {back.max_step * PUBLISH_HZ:.2f} rad/s; space = pause", flush=True)
    for wi, w in enumerate(waypoints):
        goal = np.asarray(w, np.float64).copy()
        goal[list(GRIPS)] = 1.0
        best, t_best = np.inf, time.monotonic()  # EXACT 11-14: no-progress watchdog
        while np.abs(goal[joints] - last[joints]).max() > 1e-4:
            if keys.pause.is_set():
                last = hold(node, last)
                if keys.ask("paused: c = continue returning, q = stop here", "cq") == "q":
                    run.event("return_end", status="operator_stop")
                    return False
                keys.pause.clear()
                best, t_best = np.inf, time.monotonic()  # EXACT 11-14
            qm, _, fault, _, _ = node.snapshot()
            if fault:
                print(f"hardware fault: {fault}")
                run.event("return_end", status="fault", fault=fault)
                return False
            cmd, notes = back.apply(goal, qm, last)  # EXACT 11-14: notes kept for the no-progress report
            viol = kin.violations(cmd, qm, last)
            if viol:
                last = hold(node, last)
                print("return stopped by the clearance check: " + "; ".join(f"{ARM_NAMES[j]} {why}" for j, why in viol))
                run.event("return_end", status="clearance", why=[list(v) for v in viol])
                return False
            node.publish(cmd)
            last = cmd
            # EXACT 11-14: the command must keep approaching the waypoint; RETURN_STALL_S without progress -> stop (never loop forever)
            d = float(np.abs(goal[joints] - last[joints]).max())
            if d < best - 1e-5:
                best, t_best = d, time.monotonic()
            elif time.monotonic() - t_best > RETURN_STALL_S:
                last = hold(node, last)
                j = int(joints[np.argmax(np.abs(goal[joints] - cmd[joints]))])
                arm, jn = (0, j) if j < 7 else (1, j - 7)
                print(f"retrace made no progress for {RETURN_STALL_S:g} s at waypoint {wi + 1}/{len(waypoints)}: {ARM_NAMES[arm]} J{jn + 1}"
                      f" goal {goal[j]:.4f} command {cmd[j]:.4f} measured {qm[j]:.4f} rad ({', '.join(notes) or 'no filter note'})."
                      " Stopped, the arms hold. HOME with EVA: bash robodojo/student_test.sh home", flush=True)
                run.event("return_end", status="no_progress", waypoint=wi, of=len(waypoints), joint=j, goal=goal, cmd=cmd, meas=qm,
                          notes=notes, stall_s=RETURN_STALL_S)
                return False
            time.sleep(1 / PUBLISH_HZ)
    end = time.monotonic() + 5.0
    while time.monotonic() < end:
        qm, _, _, _, _ = node.snapshot()
        if np.degrees(np.abs(qm[joints] - start[joints]).max()) < 2.0:
            break
        time.sleep(0.05)
    err = float(np.degrees(np.abs(qm[joints] - start[joints]).max()))
    run.event("return_end", status="done", error_deg=err)
    print(f"back at the start pose ({err:.1f} deg off).", flush=True)
    return True


def pose_metrics(kin, poses: np.ndarray) -> np.ndarray:
    """Per pose [n, 14]: (closest link pair between the arms, closest gripper point pair, lowest key point
    z), station frame, from the teleop clearance key points."""
    C = kin.clearance
    poses = np.atleast_2d(np.asarray(poses, np.float64))
    pts = [C._arm_points(kin.solver, a, poses) for a in (0, 1)]          # [n, k, 3] each
    gap = np.linalg.norm(pts[0][:, :, None] - pts[1][:, None], axis=-1)   # [n, k, k]
    lim = C.pair_limits()
    link = np.where(lim > 0, gap, np.inf).reshape(len(poses), -1).min(axis=1)
    grip = gap[:, -3:, -3:].reshape(len(poses), -1).min(axis=1)
    low = np.minimum(pts[0][..., 2].min(axis=1), pts[1][..., 2].min(axis=1))
    return np.stack([link, grip, low], axis=1)


DIRECT_PLANS = {"left arm, then right arm": [(0,), (1,)], "right arm, then left arm": [(1,), (0,)],
                "both arms together": [(0, 1)]}


def plan_direct_home(kin, q: np.ndarray, home: np.ndarray, max_step: float, slack: float = 0.005):
    """Straight joint-space lines to ``home`` (grippers open), one arm at a time or both, sampled at
    ``max_step`` rad per command. A plan is safe when no sampled pose has a link pair closer, a gripper
    pair closer or a key point lower than now (within ``slack``; the link pair only matters below its
    0.08 m limit). Of the safe plans the one that moves the grippers apart fastest wins.
    Returns (name, poses [n, 14], metrics now, worst metrics along the plan) or None."""
    now = pose_metrics(kin, q)[0]
    link_limit = float(np.max(kin.clearance.pair_limits()))
    best = None
    for name, stages in DIRECT_PLANS.items():
        x = np.asarray(q, np.float64).copy()
        x[list(GRIPS)] = 1.0
        poses = []
        for arms in stages:
            idx = np.concatenate([ARM_JOINTS[a] for a in arms])
            a0, b = x.copy(), x.copy()
            b[idx] = home[idx]
            n = max(1, int(np.ceil(np.abs(b - a0)[idx].max() / max_step)))
            poses += [a0 + (b - a0) * i / n for i in range(1, n + 1)]
            x = b
        poses = np.array(poses)
        m = pose_metrics(kin, poses)
        worst = m.min(axis=0)
        # EXACT 11-13: the gripper gap only has to stay >= now while it is below GRIP_SAFE_M (like the link
        # rule). Uncapped, arms that ended farther apart than at HOME (54 cm vs ~44 cm, run 20261112_230033)
        # made every plan fail by construction -> direct_home_end no_plan.
        ok = (worst[0] >= min(now[0], link_limit) - slack and worst[1] >= min(now[1], GRIP_SAFE_M) - slack
              and worst[2] >= min(now[2], kin.clearance.min_z_m) - slack)
        score = float(m[: max(1, len(m) // 4), 1].mean())
        if ok and (best is None or score > best[0]):
            best = (score, name, poses, now, worst)
    return None if best is None else best[1:]


def direct_home(node, kin, back: TickFilter, keys, home: np.ndarray, run, confirm: bool = True) -> bool:
    """Grippers open, then straight joint-space lines to HOME, one arm at a time (plan checked offline
    first: the arms never come closer, nor lower, than they are now), with the per-command clearance check."""
    q, _, _, _, _ = node.snapshot()
    plan = plan_direct_home(kin, q, home, back.max_step)
    if plan is None:
        print("no straight-line HOME plan keeps the arms as far apart / as high as now: not moving."
              " Move them apart by hand-guided teleop (EVA) first.")
        run.event("direct_home_end", status="no_plan")
        return False
    name, poses, now, worst = plan
    print(f"direct HOME plan: {name}, {len(poses)} commands ({len(poses) / PUBLISH_HZ:.0f} s) at"
          f" {back.max_step * PUBLISH_HZ:.2f} rad/s. Now: links {now[0] * 100:.1f} cm apart, grippers"
          f" {now[1] * 100:.1f} cm, lowest point z {now[2] * 100:.1f} cm; along the plan never below"
          f" {worst[0] * 100:.1f} / {worst[1] * 100:.1f} / {worst[2] * 100:.1f} cm.")
    if confirm and keys.ask("go HOME along this plan? FIRST take the charger out of the gripper(s) by hand."
                            " o = open both grippers and go, s = stay here", "osq") != "o":
        return False
    last = q.copy()
    last[list(GRIPS)] = 1.0
    for _ in range(int(1.5 * PUBLISH_HZ)):
        node.publish(last)
        time.sleep(1 / PUBLISH_HZ)
    run.event("direct_home_start", plan=name, commands=len(poses), now=now, worst=worst)
    joints = np.r_[ARM_JOINTS[0], ARM_JOINTS[1]]
    t0 = time.monotonic()
    for i, goal in enumerate(poses):
        goal = goal.copy()
        goal[list(GRIPS)] = 1.0
        if keys.pause.is_set():
            last = hold(node, last)
            if keys.ask("paused: c = continue, q = stop here", "cq") == "q":
                run.event("direct_home_end", status="operator_stop", at=i)
                return False
            keys.pause.clear()
            # resume from where the arms are: re-plan instead of jumping back onto the old line
            return direct_home(node, kin, back, keys, home, run)
        qm, _, fault, _, _ = node.snapshot()
        if fault:
            print(f"hardware fault: {fault}")
            run.event("direct_home_end", status="fault", fault=fault)
            return False
        cmd, _ = back.apply(goal, qm, last)
        viol = kin.violations(cmd, qm, last)
        if viol:
            last = hold(node, last)
            print("stopped by the clearance check: " + "; ".join(f"{ARM_NAMES[j]} {why}" for j, why in viol))
            run.event("direct_home_end", status="clearance", why=[list(v) for v in viol], at=i)
            return False
        node.publish(cmd)
        last = cmd
        time.sleep(max(0.0, t0 + (i + 1) / PUBLISH_HZ - time.monotonic()))
    end = time.monotonic() + 5.0
    while time.monotonic() < end:
        qm, _, _, _, _ = node.snapshot()
        if np.degrees(np.abs(qm[joints] - home[joints]).max()) < 2.0:
            break
        time.sleep(0.05)
    err = float(np.degrees(np.abs(qm[joints] - home[joints]).max()))
    run.event("direct_home_end", status="done", error_deg=err)
    print(f"at HOME ({err:.1f} deg off).", flush=True)
    return True


def home_pose() -> np.ndarray:
    from robots.zoo.arx_x5 import station
    return np.concatenate([np.r_[station.home_qpos(n), 1.0] for n in ARM_NAMES])


def direct_home_main(a) -> int:
    from examples.hardware.arx_x5.robot import ARX_X5_ARM_JOINT_LIMITS
    run = Run(a)
    run.event("start", args=vars(a))
    print("loading FK / clearance (~10 s) ...", flush=True)
    kin = Kin(a.eva_config)
    node = NodeLink(a.obs_endpoint, a.action_endpoint)
    try:
        node.wait_ready()
        q, _, fault, _, _ = node.snapshot()
        if fault:
            print(f"hardware node reports a fault: {fault}. Not moving.")
            return 1
        print(f"arms {home_error_deg(q):.1f} deg from HOME, grippers {q[6]:.2f} / {q[13]:.2f}")
        back = TickFilter(ARX_X5_ARM_JOINT_LIMITS, 0.0, a.return_vel / PUBLISH_HZ)
        with Keys() as keys:
            ok = direct_home(node, kin, back, keys, home_pose(), run)
        print(f"saved {run.dir}." + ("" if ok else " Not at HOME."))
        return 0 if ok else 1
    finally:
        node.close()
        run.event("end")


def latest_real_run(out: Path) -> Path | None:
    """Newest run dir under ``out`` whose blocks hold sent commands (a real run, not a dry run)."""
    for d in sorted((p for p in Path(out).iterdir() if p.is_dir()), reverse=True):
        f = d / "blocks" / "0000.npz"
        if f.exists() and "sent" in np.load(f).files:
            return d
    return None


def load_path(run_dir: Path) -> tuple[list[np.ndarray], np.ndarray]:
    """The commands a run sent, in order, and its start pose (measured at its first inference)."""
    files = sorted(Path(run_dir, "blocks").glob("[0-9][0-9][0-9][0-9].npz"))
    if not files:
        raise RuntimeError(f"{run_dir}: no blocks")
    blocks = [np.load(f) for f in files]
    if "sent" not in blocks[0].files:
        raise RuntimeError(f"{run_dir}: a dry run, nothing was sent")
    path = [np.asarray(r, np.float64) for b in blocks for r in b["sent"].reshape(-1, 14)]
    if not path:
        raise RuntimeError(f"{run_dir}: no commands were sent")
    return path, np.asarray(blocks[0]["meas"], np.float64)


def return_from(a) -> int:
    """After a run ended with 's' (stay): retrace that run's commands back to its start pose."""
    from examples.hardware.arx_x5.robot import ARX_X5_ARM_JOINT_LIMITS
    src = latest_real_run(Path(a.out)) if a.return_from == "last" else Path(a.return_from)
    if src is None:
        print(f"no real run under {a.out}")
        return 1
    path, start = load_path(src)
    joints = np.r_[ARM_JOINTS[0], ARM_JOINTS[1]]
    print(f"retrace source: {src} ({len(path)} commands); its start pose is {home_error_deg(start):.1f} deg from HOME")
    if home_error_deg(start) > a.home_tol_deg:
        print("that run did not start at HOME: not retracing")
        return 1
    run = Run(a)
    run.event("start", args=vars(a), source=str(src))
    kin = Kin(a.eva_config)
    node = NodeLink(a.obs_endpoint, a.action_endpoint)
    try:
        node.wait_ready()
        q, _, fault, _, _ = node.snapshot()
        if fault:
            print(f"hardware node reports a fault: {fault}. Not moving.")
            return 1
        off = float(np.degrees(min(np.abs(p[joints] - q[joints]).max() for p in path)))
        print(f"arms are {off:.1f} deg from the nearest point of that run's path (limit {a.return_tol_deg}),"
              f" grippers {q[6]:.2f} / {q[13]:.2f}")
        if off > a.return_tol_deg:
            print("the arms are off that run's path (or it is not the last run): not retracing."
                  " Try: bash robodojo/student_test.sh direct-home")
            run.event("return_end", status="pose_mismatch", off_deg=off)
            return 1
        kin.violations(q, q, q)
        back = TickFilter(ARX_X5_ARM_JOINT_LIMITS, 0.0, a.return_vel / PUBLISH_HZ)
        with Keys() as keys:
            ok = return_to_start(node, kin, back, keys, path, start, run)
        print(f"saved {run.dir}." + ("" if ok else " Not at the start pose: HOME with EVA (bash robodojo/student_test.sh home)."))
        return 0 if ok else 1
    finally:
        node.close()
        run.event("end")


def run_sync(a, run, node, student, kin, tick, keys, ms, grip_lock, last, path, filters=None):
    """Synchronous chunks (the sim harness): infer with the arms still, execute ``a.exec`` rows, repeat.
    ``filters`` (handover_guard.RowFilters): gate once per block (GripLock defer / re-grasp), then every row."""
    step_s = SIM_DT * a.slow
    ctx = dict(ms=ms, grip_lock=grip_lock, fk=getattr(filters, "fk", None), node=node)
    n = 0
    result = "max_steps"
    while ms.step < a.max_steps:
        if keys.quit.is_set():
            result = "operator_quit"
            break
        if keys.pause.is_set():
            k = keys.ask("paused: c = continue, q = quit", "cq")
            if k == "q":
                result = "operator_quit"
                break
            keys.pause.clear()
        q, fault, images = node.wait_fresh(time.monotonic() - 0.02, 0.3)
        if fault:
            result = f"hardware_fault: {fault}"
            break
        imgs = jpeg_all(images)  # EXACT
        anchor = anchor_joints(q, last, getattr(a, "anchor", "measured"), np.radians(getattr(a, "anchor_tol_deg", 3.0)))
        state = exact_state(anchor)  # EXACT: raw zero, measured grippers (anchor keeps the measured grippers)
        t0 = time.monotonic()
        try:
            chunk = student.infer(imgs, state)
        except EEGuardError as e:  # EXACT-EE: end the run as a result (arms hold), verdict + return prompt follow
            result = f"ik_guard: {e}"
            print(f"IK guard: {e}. The arms hold where they are.", flush=True)
            break
        latency = time.monotonic() - t0
        rows = chunk[:a.exec].copy()  # EXACT: raw-zero already
        rows[:, list(GRIPS)] = np.clip(chunk[:a.exec, list(GRIPS)], 0, 1)
        tips_now = kin.tips(q)
        tips_end = kin.tips(rows[-1])
        disp = np.linalg.norm(tips_end - tips_now, axis=1)
        rot = np.array([np.arccos(np.clip((np.trace(kin.link6_rot(q, i).T @ kin.link6_rot(rows[-1], i)) - 1) / 2, -1, 1))
                        for i in (0, 1)])
        rows, fracs = scale_block(last, rows, disp, rot, a.block_tip_m, a.block_rot_rad)
        sent, measured, notes_all = [], [], []
        defer, force = set(), set()
        if grip_lock is not None:
            grip_lock.observe(q)
        if filters:
            defer, force, fnotes = filters.gate(q, ctx)
            notes_all += fnotes
        for k in range(len(rows)):
            if grip_lock is not None:
                rows[k], gnotes = grip_lock.step(rows[k], q, tips_now, defer, force if k == 0 else ())
                notes_all += gnotes
            if filters:
                rows[k], fnotes = filters.apply(rows[k], q, ctx)
                notes_all += fnotes
        if filters:
            guard_log = filters.drain_log()
            if guard_log:
                run.event("guard", n=n, step=ms.step, entries=guard_log)
        stop = None
        block_start = last.copy()
        t_start = time.monotonic()
        k_next = 1
        for i in range(1, int(round(len(rows) * step_s * PUBLISH_HZ)) + 1):
            if keys.pause.is_set():
                stop = "paused"
                break
            target = interpolate(block_start, rows, step_s, i / PUBLISH_HZ)
            qm, _, fault, _, _ = node.snapshot()
            if fault:
                stop = f"hardware_fault: {fault}"
                break
            cmd, notes = tick.apply(target, qm, last)
            viol = kin.violations(cmd, qm, last)
            if viol:
                stop = "clearance: " + "; ".join(f"{ARM_NAMES[j]} {why}" for j, why in viol)
                break
            node.publish(cmd)
            sent.append(cmd)
            path.append(cmd)
            last = cmd
            notes_all += notes
            # milestones once per sim step, on the command of that step and the pose measured now
            while i / PUBLISH_HZ >= k_next * step_s - 1e-9 and k_next <= len(rows) and not stop:
                measured.append(qm)
                r = ms.update(to_sim(cmd), to_sim(qm), kin.tips(qm))
                k_next += 1
                if r == "drop":
                    stop = "drop"
                elif a.stop_after in ms.reached:
                    stop = f"reached {a.stop_after}"
            if stop:
                break
            time.sleep(max(0.0, t_start + i / PUBLISH_HZ - time.monotonic()))
        run.save_block(n, images, **imgs, state=state, anchor=anchor, chunk=chunk, rows=rows, sent=np.array(sent),  # EXACT
                       measured=np.array(measured), meas=q)
        run.event("block", n=n, step=ms.step, latency_s=latency, scale=fracs, notes=sorted(set(notes_all)),
                  reached=ms.reached, giver=ms.giver, stop=stop)
        print(f"[{n}] step {ms.step} | {latency * 1000:.0f} ms | grip cmd {rows[-1, 6]:.2f}/{rows[-1, 13]:.2f}"
              f" meas {q[6]:.2f}/{q[13]:.2f} | milestones {ms.reached}"
              + (f" | scaled {np.round(fracs, 2)}" if min(fracs) < 1 else "")
              + (f" | {sorted(set(notes_all))}" if notes_all else "") + (f" | {stop}" if stop else ""), flush=True)
        n += 1
        if stop and not stop.startswith("reached") and not stop.startswith("hardware_fault"):
            last = hold(node, last)  # pause / clearance / drop: target back to the measured joints
            path.append(last)
        if stop and stop != "paused":
            if stop.startswith("clearance"):
                print(f"  {stop}: arms hold. Paused.", flush=True)
                keys.pause.set()
                continue
            result = stop
            break
    return result, last


def link6_angle(kin, q_a: np.ndarray, q_b: np.ndarray, arm: int) -> float:
    Ra, Rb = kin.link6_rot(q_a, arm), kin.link6_rot(q_b, arm)
    return float(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1)))


def run_rtc(a, run, node, student, kin, tick, keys, ms, grip_lock, last, path, filters=None):
    """Real-time chunking (rtc_server.py): the arms keep moving while the next chunk is computed.

    Every ``a.exec`` sim steps the next inference starts on the current view and state, with the rest of
    the running chunk aligned to it (new index 0 = the old step about to run, s = that old index) and
    d = the steps expected to run while it is in flight (recent latencies + 30 ms). The running chunk
    goes on; when the new one arrives after d_act steps the plan switches to new[d_act]. The server
    freezes new[:d] to the old chunk and blends the rest, so the switch does not jump and a decision
    (a gripper closing) carries over from chunk to chunk. Per sim step: the fingertip / link6 cap
    (a.block_tip_m, a.block_rot_rad per a.exec steps) and the gripper lock; per 30 Hz command: the
    TickFilter and the clearance check, as in run_sync. Pause / clearance / drop: hold, drop the chunk
    in flight, restart with a synchronous inference. ``filters``: gate + row filter every sim step."""
    from concurrent.futures import ThreadPoolExecutor
    step_s = SIM_DT * a.slow
    ctx = dict(ms=ms, grip_lock=grip_lock, fk=getattr(filters, "fk", None), node=node)
    tol = np.radians(getattr(a, "anchor_tol_deg", 3.0))
    pool, saver = ThreadPoolExecutor(1), ThreadPoolExecutor(1)
    lat_hist: list[float] = []
    result = "max_steps"
    n = 0

    def request(q, images, last_cmd, old=None, k0=0):
        imgs = letterbox_all(images)
        anchor = anchor_joints(q, last_cmd, getattr(a, "anchor", "measured"), tol)
        state = student_state(to_sim(anchor), to_sim(last_cmd))
        info = dict(images=images, imgs=imgs, anchor=anchor, state=state, q=q, t0=time.monotonic(), d=0, s=0,
                    prev=np.zeros((0, 14)))
        if old is None:
            return pool.submit(student.infer, imgs, state), info
        info["d"] = int(min(a.exec, max(1, np.ceil((max(lat_hist[-5:]) + 0.03) / step_s))))
        info["s"] = int(k0)
        info["prev"] = np.concatenate([old[k0:], np.repeat(old[-1:], k0, axis=0)])
        return pool.submit(student.infer_rtc, imgs, state, info["prev"], info["d"], info["s"],
                           getattr(a, "rtc_beta", 20.0)), info

    def record(info, chunk, latency, d_act):
        return dict(info=info, chunk=chunk, latency=latency, d_act=d_act, rows=[], sent=[], measured=[], notes=[],
                    scale=[1.0, 1.0])

    def flush(rec, stop=None):
        nonlocal n
        if rec is None:
            return
        info = rec["info"]
        arrays = dict(images224=info["imgs"], state=info["state"], anchor=info["anchor"], chunk=rec["chunk"],
                      prev=info["prev"], rows=np.array(rec["rows"]).reshape(-1, 14),
                      sent=np.array(rec["sent"]).reshape(-1, 14), measured=np.array(rec["measured"]).reshape(-1, 14),
                      meas=info["q"], rtc=np.array([info["d"], info["s"], rec["d_act"]]))
        saver.submit(run.save_block, n, info["images"], **arrays)
        notes = sorted(set(rec["notes"]))
        run.event("block", n=n, step=ms.step, latency_s=rec["latency"], rtc_d=info["d"], rtc_s=info["s"],
                  rtc_d_act=rec["d_act"], scale=rec["scale"], notes=notes, reached=ms.reached, giver=ms.giver, stop=stop)
        g = rec["rows"][-1] if rec["rows"] else info["q"]
        print(f"[{n}] step {ms.step} | {rec['latency'] * 1000:.0f} ms, d {info['d']} ran {rec['d_act']}"
              f" | grip cmd {g[6]:.2f}/{g[13]:.2f} meas {info['q'][6]:.2f}/{info['q'][13]:.2f} | milestones {ms.reached}"
              + (f" | scaled {np.round(rec['scale'], 2)}" if min(rec["scale"]) < 1 else "")
              + (f" | {notes}" if notes else "") + (f" | {stop}" if stop else ""), flush=True)
        n += 1

    cur, pending, chunk = None, None, None
    k = since = tick_i = 0
    step_clock = t_plan = 0.0
    prev_row, prev_tips = last.copy(), None
    restart = True
    try:
        while ms.step < a.max_steps:
            if keys.quit.is_set():
                result = "operator_quit"
                break
            if keys.pause.is_set():
                if keys.ask("paused: c = continue, q = quit", "cq") == "q":
                    result = "operator_quit"
                    break
                keys.pause.clear()
                restart = True
            if restart:   # a synchronous chunk; the arms hold still meanwhile
                pending = None
                q, fault, images = node.wait_fresh(time.monotonic() - 0.02, 0.3)
                if fault:
                    result = f"hardware_fault: {fault}"
                    break
                fut, info = request(q, images, last)
                chunk = fut.result()
                lat_hist.append(time.monotonic() - info["t0"])
                cur = record(info, chunk, lat_hist[-1], 0)
                if grip_lock is not None:
                    grip_lock.observe(q)
                k = since = tick_i = 0
                step_clock, t_plan = 0.0, time.monotonic()
                prev_row = last.copy()
                prev_tips = kin.tips(prev_row)
                restart = False
            # ---- before the next sim step: launch the next inference / switch to a finished one
            if pending is None and since >= a.exec and k <= len(chunk) - a.exec:
                q, _, _, images, _ = node.snapshot()
                pending = request(q, images, last, chunk, k)
                since = 0
            if pending is not None and pending[0].done():
                fut, info = pending
                pending = None
                new = fut.result()
                lat_hist.append(time.monotonic() - info["t0"])
                d_act = k - info["s"]
                flush(cur)
                cur = record(info, new, lat_hist[-1], d_act)
                chunk, k = new, d_act
                if grip_lock is not None:
                    grip_lock.observe(info["q"])
            if k >= len(chunk):   # ran out before the next chunk came: hold, restart synchronously
                flush(cur, "chunk ran out")
                cur = None
                last = hold(node, last)
                path.append(last)
                restart = True
                continue
            # ---- the row of this sim step; just after a switch, blended from the old chunk into the new one
            src = np.asarray(chunk[k], np.float64).copy()
            i_sw, prev_al = k - cur["d_act"], cur["info"]["prev"]
            blend = getattr(a, "rtc_blend", 3)
            if len(prev_al) and 0 <= i_sw < blend:
                w = 1.0 - (i_sw + 1) / (blend + 1)
                for idx in ARM_JOINTS:
                    src[idx] = w * prev_al[k][idx] + (1 - w) * src[idx]
            row = to_raw(src)
            row[list(GRIPS)] = np.clip(chunk[k, list(GRIPS)], 0, 1)
            tips_row = kin.tips(row)
            disp = np.linalg.norm(tips_row - prev_tips, axis=1)
            rot = np.array([link6_angle(kin, prev_row, row, i) for i in (0, 1)])
            scaled, fracs = scale_block(prev_row, row[None], disp, rot, a.block_tip_m / a.exec, a.block_rot_rad / a.exec)
            row = scaled[0]
            if min(fracs) < 1:
                tips_row = kin.tips(row)
            cur["scale"] = [min(x, y) for x, y in zip(cur["scale"], fracs)]
            if grip_lock is not None or filters:
                qm, _, _, _, _ = node.snapshot()
                defer, force = set(), set()
                if filters:
                    defer, force, fnotes = filters.gate(qm, ctx)
                    cur["notes"] += fnotes
                if grip_lock is not None:
                    row, gnotes = grip_lock.step(row, qm, kin.tips(qm), defer, force)
                    cur["notes"] += gnotes
                if filters:
                    row, fnotes = filters.apply(row, qm, ctx)
                    if fnotes:
                        cur["notes"] += fnotes
                        tips_row = kin.tips(row)
                    guard_log = filters.drain_log()
                    if guard_log:
                        run.event("guard", n=n, step=ms.step, entries=guard_log)
            cur["rows"].append(row)
            # ---- its 30 Hz commands: plan times in (step_clock, step_clock + step_s]
            stop = None
            while (tick_i + 1) / PUBLISH_HZ <= step_clock + step_s + 1e-9:
                tick_i += 1
                if keys.pause.is_set():
                    stop = "paused"
                    break
                frac = (tick_i / PUBLISH_HZ - step_clock) / step_s
                target = prev_row + frac * (row - prev_row)
                qm, _, fault, _, _ = node.snapshot()
                if fault:
                    stop = f"hardware_fault: {fault}"
                    break
                cmd, notes = tick.apply(target, qm, last)
                viol = kin.violations(cmd, qm, last)
                if viol:
                    stop = "clearance: " + "; ".join(f"{ARM_NAMES[j]} {why}" for j, why in viol)
                    break
                node.publish(cmd)
                cur["sent"].append(cmd)
                path.append(cmd)
                last = cmd
                cur["notes"] += notes
                time.sleep(max(0.0, t_plan + tick_i / PUBLISH_HZ - time.monotonic()))
            if not stop:
                step_clock += step_s
                qm, _, _, _, _ = node.snapshot()
                cur["measured"].append(qm)
                r = ms.update(to_sim(row), to_sim(qm), kin.tips(qm))
                if r == "drop":
                    stop = "drop"
                elif a.stop_after in ms.reached:
                    stop = f"reached {a.stop_after}"
                prev_row, prev_tips = row, tips_row
                k += 1
                since += 1
            if stop:
                flush(cur, stop)
                cur = None
                if not stop.startswith("reached") and not stop.startswith("hardware_fault"):
                    last = hold(node, last)   # pause / clearance / drop: target back to the measured joints
                    path.append(last)
                if stop.startswith("clearance"):
                    print(f"  {stop}: arms hold. Paused.", flush=True)
                    keys.pause.set()
                    continue
                if stop == "paused":
                    continue
                result = stop
                break
        flush(cur)
        if result == "operator_quit":
            last = hold(node, last)   # q mid-motion: stop where the arms are
            path.append(last)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        saver.shutdown(wait=True)
    return result, last


def rollout(a, run, node, student, kin, tick, keys, back: TickFilter | None = None, filters=None) -> int:
    q, _, _, _, _ = node.snapshot()
    start = q.copy()
    last = q.copy()   # last command sent (raw); before the first one: the measured pose
    path: list[np.ndarray] = []
    if not a.no_open_first and (q[6] < 0.9 or q[13] < 0.9):
        if keys.ask("open both grippers (joints hold where they are)? y = yes, q = quit", "yq") == "q":
            return 1
        target = q.copy()
        target[list(GRIPS)] = 1.0
        for _ in range(int(1.5 * PUBLISH_HZ)):
            node.publish(target)
            time.sleep(1 / PUBLISH_HZ)
        last = target
        run.event("open_grippers", q=q)
    if keys.ask(f"start the student (stop after {a.stop_after}, {a.slow:g}x slower than sim)? "
                "y = go, q = quit. During the run: space = pause.", "yq") == "q":
        return 1
    ms = Milestones()
    grip_lock = None if getattr(a, "no_grip_lock", True) else GripLock(
        min_closed=a.grip_min_closed, open_confirm=a.grip_open_confirm, zone_m=a.handover_zone_m,
        interlock=not a.no_release_interlock, hold_band=tuple(a.hold_band))
    if grip_lock is not None:
        grip_lock.start(last)
    if getattr(a, "rtc", False):
        result, last = run_rtc(a, run, node, student, kin, tick, keys, ms, grip_lock, last, path, filters)
    else:
        result, last = run_sync(a, run, node, student, kin, tick, keys, ms, grip_lock, last, path, filters)
    print(f"run ended: {result}; milestones {ms.reached}. The arms hold where they are.")
    if getattr(a, "hold_at_end", False):
        # sim2real pipeline: the receiver keeps the charger, the arms stay; KPNet S4-S6 (kp_insert.py) takes over
        run.event("result", result=result, reached=ms.reached, giver=ms.giver, steps=ms.step, verdict="hold_at_end")
        print(f"saved {run.dir}. --hold-at-end: arms hold here (no return).")
        return 0 if a.stop_after in ms.reached else 3
    keys.quit.clear()
    keys.pause.clear()
    verdict = keys.ask("operator verdict for the attempted stages: g = success, f = fail, s = skip", "gfsq")
    run.event("result", result=result, reached=ms.reached, giver=ms.giver, steps=ms.step, verdict=verdict)
    back = back or TickFilter(tick.limits, 0.0, 0.3 / PUBLISH_HZ)
    if verdict != "q" and return_to_start(node, kin, back, keys, path, start, run):
        print(f"saved {run.dir}. Arms at the start pose: reset the charger for the next try.")
    else:
        print(f"saved {run.dir}. The arms hold where they are: HOME them with EVA (bash robodojo/start_stack.sh real,"
              " console HOME) or retry the return.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
