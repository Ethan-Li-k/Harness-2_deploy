"""T018 (bus, 2026-11-12, win/claude/bcde66e2): gpt-6-astra runs plug_in_charger on the real arms through the running
hardware node, aligned with the simulator harness (plug-opposite-harness-handoff-20261109, release v7 16e9c806):

  Astra (Codex app-server, physrsi_eval.agent.CodexAgent, model / effort from ~/Robodojo/.../systems/gpt-6-astra.json)
  tools = robodojo_contract / robodojo_start / robodojo_act / r1_notes (the physrsi_real Context protocol)
        + grasp_charger / carry_to_handover / handover_charger (pi05 student s13s-1600, one stage each, the sim stop
          rules; executed by student_rollout.run_sync with today's constraints: S1 midline T016 and handover guard T001
          on, upright grasp T002 off, GripLock, joint / speed / lead / station clearance checks)
        + measure_plug_offset (KPNet v3A + PnP on the left wrist camera, kp_server on lzk5090, reply fields as in sim).
  Tool descriptions and the stage note are the simulator's originals (robodojo/astra/), nothing about the real robot
  is added to the prompt (user 2026-11-11 23:4x). Astra decides everything after robodojo_start; the operator only
  starts the run, grades it, and keeps the keys:

    space / q  emergency stop: the arms hold where they are, the episode ends as a failure
    h          stop + go home afterwards (asks once, then opens both grippers and runs force_home.py)
    g          the operator confirms full success now (episode ends as a success)
    Ctrl-C     the arms hold, the episode is aborted (failure)
  A physical E-stop / power switch is unchanged.

Why not `python -m physrsi_real k0`: it drives the arms through the ARX SDK (CAN + cameras), which cannot run next to
the EVA hardware node that the student and KPNet code use. This file reuses its protocol semantics instead
(robodojo_act = from the measured joints, `steps` bounded DLS iterations, 2 cm / 0.1 rad task error and 0.05 rad per
joint per iteration; envelope: 5 deg joint band, points >= table + 1 cm, arms >= 10 cm; duration from 0.25 rad/s and
5 cm/s, >= 1 s) on the calibrated FK (calibration_v3.1: base poses + joint zero offsets, the same FK kp_insert uses,
so the robodojo_act frame and the measure_plug_offset frame are one station frame).

    bash robodojo/astra_run.sh --check      # Codex handshake only (no arm, no turn), prints model / effort / version
    bash robodojo/astra_run.sh --preflight  # read-only: node, HOME, services, strip lock file; no Astra, no motion
    bash robodojo/astra_run.sh              # MOVES (operator at the E-stop): one Astra episode

Output: robodojo/data/astra_run/<time>/ (client/ requests, responses, observation PNGs; agent/ Codex events + home;
tools.jsonl every tool call with timing; student/ the student blocks; receipt.json, summary.json) and one line per
run in robodojo/logs/astra_runs.jsonl.
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import os
import select
import subprocess
import sys
import threading
import time
import types
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
EVAL_REPO = Path.home() / "Robodojo" / "ref" / "repo" / "PhysRSI-Eval-code"
for _p in (str(REPO), str(REPO / "src"), str(HERE), str(EVAL_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
try:   # physrsi_eval.tools imports physrsi_eval.sim -> .rpc (the simulator RPC, msgpack); none of it is used here
    import msgpack  # noqa: F401
except ImportError:
    sys.modules["msgpack"] = types.ModuleType("msgpack")

import student_rollout as sr  # noqa: E402
from kp_insert import _CHAIN, STRIP_FILE, Vision, expr  # noqa: E402

TASK_FILE = Path.home() / "Robodojo" / "physrsi_real" / "tasks" / "plug_in_charger.json"
SYSTEM_FILE = EVAL_REPO / "configs" / "systems" / "gpt-6-astra.json"
ASTRA_DIR = HERE / "astra"                      # plug_tool_specs.json, stage_note.txt: simulator originals
CALIB = HERE / "calib" / "calibration_v3.1.json"
OUT = HERE / "data" / "astra_run"
RUNS = HERE / "logs" / "astra_runs.jsonl"
CAMS = sr.CAMS
ARMS = ("left", "right")
GRIPS = sr.GRIPS
PUBLISH_HZ = sr.PUBLISH_HZ

# physrsi_real protocol constants (physrsi_real/episode.py, kinematics.py, hardware.py, config.json)
MAX_TRANSLATION_M, MAX_ROTATION_RAD = 0.05, 0.35
MAX_JOINT_VEL, MAX_EE_VEL, MIN_STEP_S, GRIPPER_S = 0.25, 0.05, 1.0, 1.0
JOINT_MARGIN_DEG, TABLE_CLEARANCE_M, MIN_ARM_DISTANCE_M, TIP_OFFSET_M = 5.0, 0.010, 0.10, 0.13
# simulator tool constants (release v7 rsi/plug_vendor/plug_tools.py)
STAGE = dict(grasp_charger=("S1", 75), carry_to_handover=("S2", 75), handover_charger=("S3", 130))
PLUG_TOOLS = ("grasp_charger", "carry_to_handover", "handover_charger", "measure_plug_offset")
NO_JUDGEMENT = ("Control is back with you. This tool does not check the result: it does not tell you whether the stage "
                "worked, whether the charger is still held, or which hand holds it. Look at the camera images returned with "
                "this reply (and at later images) to judge that yourself.")
MEASURE_FRAMES = 6          # measure_plug_offset: fresh left-wrist frames per call (the server medians the charger pose)


# ----------------------------------------------------------------------------- rotations (physrsi_real.kinematics)

def axis_angle(axis, angle):
    axis = np.asarray(axis, float)
    n = np.linalg.norm(axis)
    if n < 1e-12:
        return np.eye(3)
    x, y, z = axis / n
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def quat_to_mat(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat_to_quat(m):
    tr = np.trace(m)
    if tr > 0:
        s = 2 * np.sqrt(tr + 1)
        q = [s / 4, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2 * np.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [(m[2, 1] - m[1, 2]) / s, s / 4, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2 * np.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, s / 4, (m[1, 2] + m[2, 1]) / s]
    else:
        s = 2 * np.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, s / 4]
    q = np.asarray(q) / np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def mat_to_rotvec(m):
    q = mat_to_quat(m)
    n = np.linalg.norm(q[1:])
    return np.zeros(3) if n < 1e-12 else 2 * np.arctan2(n, q[0]) * q[1:] / n


def mat_to_rpy(m):
    return np.array([np.arctan2(m[2, 1], m[2, 2]), np.arcsin(np.clip(-m[2, 0], -1, 1)), np.arctan2(m[1, 0], m[0, 0])])


def transform(position, quaternion_wxyz):
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = quat_to_mat(quaternion_wxyz), position
    return t


def _has_cjk(s):
    return any("㐀" <= c <= "鿿" or "\U00020000" <= c <= "\U000323af" for c in s)


# ----------------------------------------------------------------------------- calibrated kinematics, station frame

class CalibKin:
    """Both arms on the calibration_v3.1 FK: T_station_link6 = bases[arm] @ X5A(q_encoder + dq[arm]) (kp_insert.fk with
    the KPNet server's T_station_base / dq for the left arm; same numbers). Station: origin midway between the bases at
    base height, x forward, y left, z up. Joint vectors are the node's raw encoder values."""

    def __init__(self, calib_path: Path, limits_rad: np.ndarray):
        c = json.loads(Path(calib_path).read_text())
        self.calib_version = c.get("version")
        self.base = {0: np.asarray(c["bases"]["left"], float), 1: np.asarray(c["bases"]["right"], float)}
        self.dq = {0: np.asarray(c["joint_zero_offsets"]["left_arm"], float),
                   1: np.asarray(c["joint_zero_offsets"]["right_arm"], float)}
        self.table_z = float(c.get("table_z_station_m", -0.010))
        self.tip = float(c.get("tip_offset_m", TIP_OFFSET_M))
        lim = np.asarray(limits_rad, float)
        m = math.radians(JOINT_MARGIN_DEG)
        self.lo, self.hi = lim[:, 0] + m, lim[:, 1] - m
        self.z_min = self.table_z + TABLE_CLEARANCE_M

    def frames(self, arm: int, q6) -> list:
        T, out = self.base[arm].copy(), []
        for k, (A, ax) in enumerate(_CHAIN):
            B = np.eye(4)
            B[:3, :3] = expr(ax * (float(q6[k]) + self.dq[arm][k]))
            T = T @ A @ B
            out.append(T.copy())
        return out

    def link6(self, arm: int, q6) -> np.ndarray:
        return self.frames(arm, q6)[-1]

    def eef(self, arm: int, q6):
        T = self.link6(arm, q6)
        return T[:3, 3], mat_to_quat(T[:3, :3]), np.degrees(mat_to_rpy(T[:3, :3]))

    def points(self, arm: int, q6) -> np.ndarray:
        """J2..J6 child frame origins + link6 + fingertip (physrsi_real ArmFK.points)."""
        fr = self.frames(arm, q6)
        tip = fr[-1][:3, 3] + fr[-1][:3, 0] * self.tip
        return np.array([f[:3, 3] for f in fr[1:]] + [tip])

    def bounded_step(self, arm: int, q6, goal: np.ndarray) -> np.ndarray:
        """One DLS step toward a fixed link6 goal: task error capped 2 cm / 0.1 rad, each joint <= 0.05 rad; a joint
        in the margin band may stay or move out, not deeper (physrsi_real ArmFK.bounded_step)."""
        q = np.asarray(q6, float)
        now = self.link6(arm, q)
        bounded = lambda x, cap: x * min(1.0, cap / max(np.linalg.norm(x), 1e-12))  # noqa: E731
        err = np.r_[bounded(goal[:3, 3] - now[:3, 3], 0.02), bounded(mat_to_rotvec(goal[:3, :3] @ now[:3, :3].T), 0.1)]
        J = np.zeros((6, 6))
        for i in range(6):
            s = q.copy()
            s[i] += 1e-5
            nxt = self.link6(arm, s)
            J[:3, i] = (nxt[:3, 3] - now[:3, 3]) / 1e-5
            J[3:, i] = mat_to_rotvec(nxt[:3, :3] @ now[:3, :3].T) / 1e-5
        delta = J.T @ np.linalg.solve(J @ J.T + 0.05 ** 2 * np.eye(6), err)
        low = np.maximum(np.minimum(self.lo, q), q - 0.05)
        high = np.minimum(np.maximum(self.hi, q), q + 0.05)
        return np.clip(q + delta, low, high)

    def plan(self, q14: np.ndarray, target: dict, steps: int) -> np.ndarray:
        out = np.asarray(q14, float).copy()
        for arm, name in enumerate(ARMS):
            goal = transform(target[name]["position"], target[name]["quaternion_wxyz"])
            q = out[sr.ARM_JOINTS[arm]].copy()
            for _ in range(steps):
                q = self.bounded_step(arm, q, goal)
            out[sr.ARM_JOINTS[arm]] = q
        return out

    def _violations(self, q14):
        q = {a: np.asarray(q14, float)[sr.ARM_JOINTS[a]] for a in (0, 1)}
        joints = np.concatenate([np.maximum(0, np.maximum(self.lo - q[a], q[a] - self.hi)) for a in (0, 1)])
        pts = {a: self.points(a, q[a]) for a in (0, 1)}
        low = np.maximum(0, self.z_min - np.concatenate([pts[a][:, 2] for a in (0, 1)]))
        gap = np.linalg.norm(pts[0][:, None, :] - pts[1][None, :, :], axis=-1)
        close = np.maximum(0, MIN_ARM_DISTANCE_M - gap).ravel()
        return joints, low, close

    def check(self, q_now14, q_tgt14):
        """Rejection reason or None: no violation may grow (one already present may shrink)."""
        names = ("a joint would move deeper into its limit band",
                 f"an arm point or fingertip would go below z={self.z_min:.3f} m",
                 f"the two arms would come closer than {MIN_ARM_DISTANCE_M:.2f} m")
        for name, old, new in zip(names, self._violations(q_now14), self._violations(q_tgt14)):
            if np.any(new > old + 1e-6):
                return name
        return None

    def duration(self, q_now14, q_tgt14, gripper_changes: bool) -> float:
        dq = float(np.abs((np.asarray(q_tgt14) - np.asarray(q_now14))[np.r_[0:6, 7:13]]).max())
        disp = max(float(np.linalg.norm(self.link6(a, np.asarray(q_tgt14)[sr.ARM_JOINTS[a]])[:3, 3]
                                        - self.link6(a, np.asarray(q_now14)[sr.ARM_JOINTS[a]])[:3, 3])) for a in (0, 1))
        return max(MIN_STEP_S, dq / MAX_JOINT_VEL, disp / MAX_EE_VEL, GRIPPER_S if gripper_changes else 0.0)


# ----------------------------------------------------------------------------- operator keys / stop flags

class Flags:
    """Operator requests and run-ending conditions, set from the key thread or the watcher, read everywhere."""

    def __init__(self):
        self.estop, self.success, self.home, self.wall = (threading.Event() for _ in range(4))
        self.fault: str | None = None
        self.keys = None

    def request(self, what: str):
        if what in ("estop", "home"):
            if not self.estop.is_set():
                print("\n\033[1;31m  [急停] 臂保持当前位置，本轮判失败"
                      + ("；结束后会问你是否张开夹爪回零" if what == "home" else "") + "\033[0m", flush=True)
            self.estop.set()
            if what == "home":
                self.home.set()
            if self.keys is not None:      # student_rollout loops stop on these
                self.keys.pause.set()
                self.keys.quit.set()
        elif what == "success" and not self.success.is_set():
            self.success.set()
            print("\n\033[1;32m  [g] 操作员判定任务成功，本轮在下一个工具调用（或模型空闲）时结束\033[0m", flush=True)

    def reason(self) -> str | None:
        if self.fault:
            return "hardware_fault"
        if self.wall.is_set():
            return "wall_time_limit"
        if self.estop.is_set():
            return "operator_stop"
        if self.success.is_set():
            return "native_terminal"
        return None


class AstraKeys(sr.Keys):
    """cbreak reader: space / q = emergency stop, h = stop and home afterwards, g = success; other keys are queued."""

    def __init__(self, flags: Flags):
        super().__init__()
        self.flags = flags
        flags.keys = self

    def _loop(self):
        while not self._stop.is_set():
            if not select.select([self.fd], [], [], 0.1)[0]:
                continue
            k = os.read(self.fd, 1).decode(errors="ignore")
            if k in (" ", "q"):
                self.flags.request("estop")
            elif k == "h":
                self.flags.request("home")
            elif k == "g":
                self.flags.request("success")
            else:
                self.keys.put(k)

    def ask_key(self, prompt: str, choices: str) -> str:
        """Like Keys.ask, but answered even after an emergency stop (Keys.ask returns 'q' once quit is set)."""
        while not self.keys.empty():
            self.keys.get_nowait()
        print(prompt, flush=True)
        while True:
            try:
                k = self.keys.get(timeout=0.1)
            except Exception:  # noqa: BLE001  (queue.Empty)
                continue
            if k in choices:
                return k


# ----------------------------------------------------------------------------- the arms through the node

class Mover:
    """Streams joint goals to the node at 30 Hz through the student_rollout checks (joint margin, speed, lead cap,
    station clearance). ``last`` = the last command sent (raw joints, grippers 0 closed .. 1 open)."""

    def __init__(self, node, kin, tick, flags: Flags, log):
        self.node, self.kin, self.tick, self.flags, self.log = node, kin, tick, flags, log
        q, _, _, _, _ = node.snapshot()
        self.last = q.copy()
        for g in GRIPS:
            self.last[g] = 1.0 if q[g] >= 0.5 else 0.0

    def hold(self):
        self.last = sr.hold(self.node, self.last)

    def stream(self, goal14: np.ndarray, duration: float) -> str:
        """'done' | 'estop' | 'clearance: ...' | 'hardware_fault: ...'"""
        goal14 = np.asarray(goal14, float)
        start = self.last.copy()
        steps = max(1, int(round(duration * PUBLISH_HZ)))
        t0 = time.monotonic()
        i = 0
        while True:
            i += 1
            if self.flags.estop.is_set():
                self.hold()
                return "estop"
            qm, _, fault, _, _ = self.node.snapshot()
            if fault:
                self.flags.fault = str(fault)
                return f"hardware_fault: {fault}"
            tgt = start + (goal14 - start) * min(1.0, i / steps)
            cmd, _ = self.tick.apply(tgt, qm, self.last)
            viol = self.kin.violations(cmd, qm, self.last)
            if viol:
                self.hold()
                why = "; ".join(f"{sr.ARM_NAMES[j]} {w}" for j, w in viol)
                self.log("clearance", why=why)
                return f"clearance: {why}"
            self.node.publish(cmd)
            self.last = cmd
            if i >= steps and (np.abs(cmd - goal14).max() < 1e-4 or i >= steps + int(2 * PUBLISH_HZ)):
                return "done"
            time.sleep(max(0.0, t0 + i / PUBLISH_HZ - time.monotonic()))


# ----------------------------------------------------------------------------- the episode (physrsi_real.RealEpisode interface)

class ActionRejected(ValueError):
    pass


def text(value):
    return dict(type="inputText", text=value if isinstance(value, str) else json.dumps(value, ensure_ascii=False))


class NodeEpisode:
    def __init__(self, task, ctx, client_dir: Path):
        self.task, self.ctx, self.client = task, ctx, client_dir
        self.client.mkdir(parents=True, exist_ok=True)
        self.history, self.request, self.outcome, self.started, self.episode_id = [], None, None, False, None
        self.reset, self.current_eef, self.t_start = {}, None, None

    @property
    def closed(self):
        return self.outcome is not None

    def start(self):
        if self.started:
            raise ActionRejected("assigned episode already started")
        self.started = True
        self.t_start = time.monotonic()
        self.episode_id = uuid.uuid4().hex
        q, _, _, _, _ = self.ctx.node.snapshot()
        self.reset = dict(episode_id=self.episode_id, q=q.tolist(), real_safety=self.task.get("real_safety"))
        _write(self.client / "reset.json", self.reset)
        self.ctx.log("episode_start", episode_id=self.episode_id, q=q)
        return self.observation()

    def _eef(self, q14):
        out = {}
        for a, name in enumerate(ARMS):
            p, quat, rpy = self.ctx.ck.eef(a, q14[sr.ARM_JOINTS[a]])
            out[name] = dict(position=p.tolist(), quaternion_wxyz=quat.tolist(), rpy_deg=rpy.tolist(),
                             frame="environment_origin", link="link6",
                             gripper_opening_command=float(self.ctx.mover.last[GRIPS[a]]))
        return out

    def observation(self, result=None):
        """Fields as the simulator / physrsi_real packet; step_id = decisions so far (no step budget on the real arms)."""
        q, fault, images = self.ctx.node.wait_fresh(time.monotonic(), 0.5)
        if fault:
            self.ctx.flags.fault = str(fault)
        last = self.ctx.mover.last
        decision = len(self.history)
        self.current_eef = self._eef(q)
        finished = result is not None
        state = np.r_[q[0:6], last[GRIPS[0]], q[7:13], last[GRIPS[1]]].tolist()
        packet = dict(episode_id=self.episode_id, step_id=decision, task=self.task["task_id"], max_episode_steps=None,
                      instruction=self.task["public_instruction"], remaining_steps=None, current_state=state,
                      current_eef=self.current_eef, task_context=dict(task_definition=self.task["public_task"]),
                      robot_profile="arx_x5_real", request_id=None if finished else uuid.uuid4().hex,
                      rollout_finished=finished, result=result,
                      previous_result=self.history[-1] if self.history else None)
        self.request = packet
        _write(self.client / f"request_{decision:03d}.json", packet)
        folder = self.client / "observations" / f"{decision:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        from PIL import Image
        from physrsi_eval.sim import jpeg_url
        content = [text(packet)]
        for c in CAMS:
            Image.fromarray(images[c]).save(folder / f"{c}.png")
            content += [text("camera_id=" + c), dict(type="inputImage", imageUrl=jpeg_url(images[c]))]
        self._images = images
        return content

    def last_observation(self):
        if not self.started:
            return []
        from physrsi_eval.sim import jpeg_url
        content = [text(self.request)]
        for c in CAMS:
            content += [text("camera_id=" + c), dict(type="inputImage", imageUrl=jpeg_url(self._images[c]))]
        return content

    def _end(self, reason):
        return self.observation(result=self.finish(reason))

    def validate(self, args):
        """physrsi_real.episode.validate_action, rule for rule."""
        if not isinstance(args, dict) or args.get("request_id") != self.request["request_id"]:
            raise ActionRejected("Response must match the current observation request_id")
        if not isinstance(args.get("reason"), str) or not args["reason"].strip():
            raise ActionRejected("Brief visible evidence and action purpose are required")
        if _has_cjk(args["reason"]):
            raise ActionRejected("Public decision text must be written in English")
        if args.get("mode") != "eef":
            raise ActionRejected("Only bounded EEF actions are available")
        if type(args.get("steps")) is not int or not 1 <= args["steps"] <= 5:
            raise ActionRejected("Expected 1..5 execution steps")
        target = args.get("target")
        if not isinstance(target, dict) or set(target) != set(ARMS):
            raise ActionRejected("EEF action requires explicit left and right targets")
        for arm in ARMS:
            t = target[arm]
            if not isinstance(t, dict) or set(t) != {"position", "quaternion_wxyz", "gripper_closed"}:
                raise ActionRejected("unexpected arm target fields")
            p, q = np.asarray(t["position"], float), np.asarray(t["quaternion_wxyz"], float)
            if p.shape != (3,) or q.shape != (4,) or not np.isfinite(np.r_[p, q]).all():
                raise ActionRejected("Finite EEF position/quaternion required")
            if abs(np.linalg.norm(q) - 1) > 1e-4 or type(t["gripper_closed"]) is not bool:
                raise ActionRejected("Unit quaternion and explicit boolean gripper required")
            if np.linalg.norm(p - np.asarray(self.current_eef[arm]["position"])) > MAX_TRANSLATION_M + 1e-9:
                raise ActionRejected("EEF target exceeds 5 cm")
            old = quat_to_mat(self.current_eef[arm]["quaternion_wxyz"])
            if np.linalg.norm(mat_to_rotvec(quat_to_mat(q) @ old.T)) > MAX_ROTATION_RAD + 1e-9:
                raise ActionRejected("EEF target exceeds 0.35 rad")

    def act(self, args):
        if not self.started:
            raise ActionRejected("native action before robodojo_start")
        if self.closed:
            raise ActionRejected("native episode is closed")
        pending = self.ctx.flags.reason()
        if pending:
            return self._end(pending)
        self.validate(args)
        ctx = self.ctx
        q_now, _, fault, _, _ = ctx.node.snapshot()
        if fault:
            ctx.flags.fault = str(fault)
            return self._end("hardware_fault")
        q_tgt = ctx.ck.plan(q_now, args["target"], args["steps"])
        why = ctx.ck.check(q_now, q_tgt)
        if why:
            ctx.log("rejected", error=why, action=args)
            raise ActionRejected("Safety envelope: " + why + "; nothing was executed")
        for a, name in enumerate(ARMS):
            q_tgt[GRIPS[a]] = 0.0 if args["target"][name]["gripper_closed"] else 1.0
        changes = any(q_tgt[g] != ctx.mover.last[g] for g in GRIPS)
        duration = ctx.ck.duration(q_now, q_tgt, changes)
        decision = len(self.history)
        _write(self.client / f"response_{decision:03d}.json", args)
        print(f"  #{decision:03d} act {duration:.1f}s  {args['reason'][:100]}", flush=True)
        status = "aborted"
        try:
            status = ctx.mover.stream(q_tgt, duration)
            time.sleep(0.3)   # settle before the next image
        finally:
            self.history.append(dict(decision=decision, response=args, q_command=q_tgt.tolist(), duration_s=duration,
                                     status=status))
            _write(self.client / "history.json", self.history)
        pending = ctx.flags.reason()
        if pending:
            return self._end(pending)
        return self.observation()

    def tool_step(self, name, reply, extra=None):
        """A plug tool ran: one history entry (no response file), then a fresh observation."""
        self.history.append(dict(decision=len(self.history), tool=name, reply=reply, **(extra or {})))
        _write(self.client / "history.json", self.history)
        pending = self.ctx.flags.reason()
        if pending:
            return self._end(pending)
        return self.observation()

    def finish(self, reason):
        if self.outcome is None:
            if reason == "native_terminal":
                success = True
            elif reason in ("operator_stop", "operator_abort", "wall_time_limit", "hardware_fault"):
                success = False
            else:
                criterion = self.task["operator"]["success"]
                k = self.ctx.keys.ask_key(f"\n[{reason}] 判分：是否满足全部成功标准：{criterion}？ y = 成功 / n = 失败", "yn")
                success = k == "y"
            self.outcome = dict(reason=reason, valid=True, native_success=success, native_score=1.0 if success else 0.0,
                                native_control_steps=len(self.history), judge="human", decisions=len(self.history))
            _write(self.client / "result.json", self.outcome)
            self.ctx.log("episode_end", reason=reason, success=success)
        return self.outcome


# ----------------------------------------------------------------------------- the four plug_in_charger tools

class PlugTools:
    def __init__(self, ctx, episode: NodeEpisode, student_args, run_dir: Path):
        self.ctx, self.ep, self.base_args, self.run_dir = ctx, episode, student_args, run_dir
        self.k = 0

    def call(self, name: str, args: dict):
        allowed = {"reason", "arm"} if name == "measure_plug_offset" else {"reason"}
        if not isinstance(args, dict) or set(args) - allowed:
            raise ActionRejected(f"{name}: unexpected arguments {sorted(set(args or {}) - allowed)}")
        if "reason" in args and not isinstance(args["reason"], str):
            raise ActionRejected(f"{name}: reason must be a string")
        if not self.ep.started:
            raise ActionRejected("call robodojo_start first")
        if self.ep.closed:
            raise ActionRejected("native episode is closed")
        self.k += 1
        if name == "measure_plug_offset":
            reply = self.measure(args)
            self.ctx.log("tool_reply", tool=name, reply=reply)
            return [text(reply)]
        reply, extra = self.stage(name, args)
        self.ctx.log("tool_reply", tool=name, reply=reply, **extra)
        return [text(reply)] + self.ep.tool_step(name, reply, extra)

    def _holding(self):
        q, _, _, _, _ = self.ctx.node.snapshot()
        return [sr.holding(self.ctx.mover.last, q, a) for a in (0, 1)], q

    # ---- pi05 student, one stage
    def stage(self, name: str, args: dict):
        ctx = self.ctx
        stage, cap = STAGE[name]
        held, q = self._holding()
        holding = {a: h for a, h in zip(ARMS, held)}
        if stage == "S1" and any(held):
            return dict(status="refused", measured=dict(steps_used=0, holding=holding), derived=dict(done=False, note=(
                "a gripper is already closed on an object; grasp_charger starts only with both grippers empty. "
                "Use carry_to_handover / handover_charger, or act yourself."))), {}
        giver = None
        if stage in ("S2", "S3"):
            hs = [i for i in (0, 1) if held[i]]
            if len(hs) != 1:
                return dict(status="refused", measured=dict(steps_used=0, holding=holding), derived=dict(done=False, note=(
                    "no gripper is closed on the charger; call grasp_charger or grasp it yourself first" if not hs else
                    "both grippers are closed on something; the tool cannot tell which hand gives"))), {}
            giver = hs[0]
        a = copy.copy(self.base_args)
        a.stop_after, a.max_steps = stage, cap
        ms = sr.Milestones()
        tips = ctx.kin.tips(q)
        if stage == "S2":
            ms.reached, ms.giver = {"S1": 0}, giver
            ms._s2_free0, ms._prev_tip = tips[1 - giver].copy(), tips[giver].copy()
        elif stage == "S3":
            ms.reached, ms.giver = {"S1": 0, "S2": 0}, giver
        run = sr.Run(SimpleNamespace(out=str(self.run_dir / "student" / f"{self.k:02d}_{name}")))
        run.event("start", tool=name, stage=stage, cap=cap, giver=giver, args=vars(a))
        lock = None if a.no_grip_lock else sr.GripLock(
            min_closed=a.grip_min_closed, open_confirm=a.grip_open_confirm, zone_m=a.handover_zone_m,
            interlock=not a.no_release_interlock, hold_band=tuple(a.hold_band))
        last = ctx.mover.last.copy()
        if lock is not None:
            lock.start(last)
        filters = sr.build_filters(a, run, ctx.kin, q, ctx.limits, ctx.node)
        tick = sr.TickFilter(ctx.limits, math.radians(a.margin_deg), a.max_vel / PUBLISH_HZ)
        path: list = []
        print(f"  [{name}] student {stage}, cap {cap} steps", flush=True)
        t0 = time.monotonic()
        try:
            fn = sr.run_rtc if getattr(a, "rtc", False) else sr.run_sync
            result, last = fn(a, run, ctx.node, ctx.student, ctx.kin, tick, ctx.keys, ms, lock, last, path, filters)
        finally:
            filters.close()
            ctx.mover.last = np.asarray(last, float).copy()
            run.event("end")
        if result.startswith("hardware_fault"):
            ctx.flags.fault = result
        n_inf = len(list((run.dir / "blocks").glob("*.npz")))
        extra = dict(result=result, reached=ms.reached, steps=ms.step, giver=ms.giver, seconds=round(time.monotonic() - t0, 1),
                     student_dir=str(run.dir))
        print(f"  [{name}] {result}; {ms.step} steps, {n_inf} inferences", flush=True)
        if result == "operator_quit":
            ctx.flags.request("estop")
        reply = dict(status="returned", measured=dict(steps_used=ms.step, student_inferences=n_inf, step_cap=cap,
                                                       native_step=len(self.ep.history) + 1),
                     derived=dict(note=NO_JUDGEMENT))
        return reply, extra

    # ---- KPNet
    def measure(self, args: dict):
        ctx = self.ctx
        held, _ = self._holding()
        arm = args.get("arm")
        if arm is None:
            hs = [n for n, h in zip(ARMS, held) if h]
            if len(hs) != 1:
                return dict(status="refused", measured=dict(steps_used=0), derived=dict(valid=False, note=(
                    "pass arm = the hand holding the charger (%s)" % ("no gripper is closed on an object" if not hs
                                                                      else "both grippers are closed on something"))))
            arm = hs[0]
        if arm not in ARMS:
            raise ActionRejected("arm must be left or right")
        if arm != "left":
            return dict(status="failed", measured=dict(steps_used=0, arm=arm), derived=dict(valid=False, note=(
                "on this robot the measurement is set up for the left wrist camera only; it cannot measure a charger "
                "held by the right hand")))
        vis = ctx.vis
        vis.post("/reset_hold", b"")
        r, raw = {}, []
        for _ in range(MEASURE_FRAMES):
            qm, fault, images = ctx.node.wait_fresh(time.monotonic(), 0.5)
            r = vis.frame("/measure", images["cam_left_wrist"], qm[sr.ARM_JOINTS[0]])
            raw.append({k: v for k, v in r.items() if k not in ("uv", "vis")})
        ctx.log("kpnet", frames=raw)
        nc, ns = int(r.get("n_charger", 0)), int(r.get("n_strip", 0))
        meas = dict(steps_used=0, arm=arm, charger_keypoints_seen=nc, strip_keypoints_seen=ns)
        if not r.get("ok"):
            return dict(status="failed", measured=meas, derived=dict(valid=False, note=(
                "not enough keypoints in the %s wrist camera (charger %d seen): bring the held charger above the power "
                "strip so both are in that wrist view, then call again" % (arm, nc))))
        shift = target_shift_mm()
        if shift.any():    # the same target correction kp_insert applies (real_run.yaml kp_insert.target_shift_mm)
            r = dict(r, offset_station_mm=(np.asarray(r["offset_station_mm"], float) - shift).tolist())
            ctx.log("target_shift", mm=shift)
        return dict(status="ok", measured={**meas, **sim_fields(r)}, derived=sim_derived(r))


def target_shift_mm() -> np.ndarray:
    """kp_insert's target shift (station mm, x forward / y left / z up) from configs/real_run.yaml, re-read every call:
    kp_insert aims at seat + shift, so the offset of the charger from that target is offset - shift. One knob for both
    chains (11-12 00:19: y +4.5 mm, the prongs ended 4-5 mm right of the hole). Unreadable config -> no shift."""
    try:
        import run_config
        sec = run_config.load().get("kp_insert") or {}
        return np.asarray(run_config.xyz(sec.get("target_shift_mm", [0, 0, 0]), "kp_insert.target_shift_mm"), float)
    except Exception as e:  # noqa: BLE001
        print(f"  (target_shift_mm not read: {e}; no shift)", flush=True)
        return np.zeros(3)


def sim_fields(r: dict) -> dict:
    """kp_server /measure -> the simulator's measure_plug_offset fields (station frame = the robodojo_act frame).
    dx, dy, dz = charger prong-face centre minus its fully seated pose (dz 0 when seated); the prong axis follows from
    the orientation error to the seated pose (prongs point along -strip normal once seated, kp_insert.reach_check)."""
    d = np.asarray(r["offset_station_mm"], float)
    rv, n = np.asarray(r["rot_err_station_rotvec"], float), np.asarray(r["strip_normal_station"], float)
    pa = expr(-rv) @ (-n)
    pa = pa / np.linalg.norm(pa)
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, -float(pa[2])))))
    ax = np.cross(pa, [0.0, 0.0, -1.0])
    s = float(np.linalg.norm(ax))
    rvu = ax / s * math.radians(tilt) if s > 1e-9 else np.zeros(3)
    h = math.hypot(pa[0], pa[1])
    out = dict(dx_mm=round(float(d[0]), 2), dy_mm=round(float(d[1]), 2), dz_mm=round(float(d[2]), 2),
               dyaw_deg=round(float(r.get("yaw_err_deg", 0.0)), 2))
    if "strip_live_rms_px" in r:
        out["strip_fit_rms_px"] = round(float(r["strip_live_rms_px"]), 2)
    out.update(prong_tilt_deg=round(tilt, 2),
               prong_lean_dir_xy=[round(float(pa[0] / h), 3), round(float(pa[1] / h), 3)] if h > 1e-6 else [0.0, 0.0],
               upright_rotvec_world_deg=[round(float(math.degrees(x)), 2) for x in rvu])
    return out


def sim_derived(r: dict) -> dict:
    """The simulator tool's derived block and note text (release v7), on these numbers."""
    f = sim_fields(r)
    xy = math.hypot(f["dx_mm"], f["dy_mm"])
    tilt = f["prong_tilt_deg"]
    note = ("dx, dy, dz = charger origin minus its fully seated pose in the nearest outlet, world frame, mm: move the holding "
            "hand by (-dx, -dy) to centre it over that outlet; dz = height still to go down; dyaw = charger yaw minus that "
            "seat yaw (deg). ")
    note += ("prong_tilt_deg = angle between the prong axis and straight down (insertion needs <= 10 deg; a tilted charger "
             "jams on the strip surface even when dx, dy and dyaw are ~0). prong_lean_dir_xy = horizontal world direction the "
             "prong tips lean toward. upright_rotvec_world_deg = world-frame rotation vector that turns the prongs straight "
             "down (left-multiply it onto the holding hand orientation; the charger turns with the hand, so re-measure dx, dy "
             "afterwards). " + ("Tilt %.0f deg: straighten it in the air, at least 3 cm above the strip, before going down. "
                                % tilt if tilt > 5 else ""))
    note += ("" if xy < 20 else "Offset %.0f mm: beyond ~20 mm the reading is unreliable (20-50 mm about half the readings "
             "within 3 mm, beyond 50 mm unusable); move closer and measure again." % xy)
    return dict(valid=bool(xy < 50), reliable=bool(xy < 20), note=note)


# ----------------------------------------------------------------------------- tool host

def make_host_class():
    from physrsi_eval import protocol as P
    from physrsi_eval.sim import ActionRejected as EvalRejected
    from physrsi_eval.tools import ToolHost

    class AstraHost(ToolHost):
        """physrsi_eval ToolHost (Context) + the four plug tools; every call holds ctx.lock (the watcher closes the
        episode only between calls). The stage note goes into the first observation, as in the simulator."""

        def __init__(self, task, episode, contract, tools: PlugTools, stage_note: str, ctx):
            super().__init__("Context", task, episode, 0)
            self.real_contract, self.tools, self.stage_note, self.ctx = contract, tools, stage_note, ctx

        def call(self, name, args):
            with self.ctx.lock:
                t0 = time.monotonic()
                self.ctx.log("tool_call", tool=name, args=_strip_args(args))
                pending = self.ctx.flags.reason()
                if pending and not self.closed and self.episode.started:
                    self.close(pending)
                if name in PLUG_TOOLS and not self.closed:
                    try:
                        value = self.tools.call(name, args if isinstance(args, dict) else {})
                        result = dict(success=True, contentItems=value)
                    except (ActionRejected, EvalRejected, ValueError, KeyError, TypeError) as e:
                        result = dict(success=False, contentItems=[text(str(e))])
                    if self.episode.closed and not self.closed:
                        self.close(self.episode.outcome["reason"])
                else:
                    result = super().call(name, args)
                self.ctx.log("tool_done", tool=name, success=result.get("success"), seconds=round(time.monotonic() - t0, 2))
                return result

        def _safe(self, handler, args):
            try:
                return super()._safe(handler, args)
            except ActionRejected as e:
                return dict(success=False, contentItems=[text(str(e))])

        def contract(self, args):
            if args != {}:
                raise EvalRejected("contract takes no arguments")
            return [text(self.real_contract)]

        def start(self, args):
            if args != {}:
                raise EvalRejected("tool takes no actor reset/task/path override")
            try:
                content = self.episode.start()
            except ActionRejected as e:
                raise EvalRejected(str(e))
            return content[:1] + [text(self.stage_note)] + content[1:]

        def act(self, args):
            try:
                content = self.episode.act(args)
            except ActionRejected as e:
                raise EvalRejected(str(e))
            if self.episode.closed:
                self.close(self.episode.outcome["reason"])
            return content

    return AstraHost, P


def _strip_args(args):
    return args if not isinstance(args, dict) else {k: v for k, v in args.items()}


def real_contract(task, ck: CalibKin, P):
    """robodojo_contract on these arms: the physrsi_real keys, numbers of this station."""
    yaw = {n: round(math.degrees(math.atan2(ck.base[a][1, 0], ck.base[a][0, 0])), 2) for a, n in enumerate(ARMS)}
    return dict(robot="ARX X5 (2023 model) dual arms, real hardware, one parallel two-finger gripper per arm",
                frame="shared environment_origin: midpoint between the two arm bases at base height; x forward, "
                      "y left, z up; each base frame is yawed about z by arm_base_yaw_deg relative to this frame",
                arm_base_positions_m={n: ck.base[a][:3, 3].round(4).tolist() for a, n in enumerate(ARMS)},
                arm_base_yaw_deg=yaw, eef_link="link6", gripper_axis="link6 +x", position_unit="metre",
                orientation="unit quaternion wxyz", gripper_closed="boolean", mode="eef",
                proprioception="14D: left six measured joint radians and commanded opening, then right six measured "
                               "joint radians and commanded opening",
                opening="0 closed, 1 open; commanded opening is not a measured gap or grasp confirmation",
                action_steps=[1, 5],
                action_semantics="from the measured joints, `steps` bounded IK iterations toward the fixed EEF target "
                                 "(task error capped at 2 cm / 0.1 rad and each joint at 0.05 rad per iteration), "
                                 "then executed with a duration determined by speed limits (at least 1 s). "
                                 "There is no additional whole-action joint increment cap. "
                                 "The target may not be reached in one action.",
                max_translation_m=MAX_TRANSLATION_M, max_rotation_rad=MAX_ROTATION_RAD,
                safety_envelope=dict(
                    rule="an action is rejected with nothing executed if it would move further into any of these",
                    joint_limit_band_deg=JOINT_MARGIN_DEG, min_point_height_m=round(ck.z_min, 4), table_z_m=ck.table_z,
                    fingertip_offset_m=ck.tip, min_distance_between_arms_m=MIN_ARM_DISTANCE_M),
                cameras=dict(names=list(CAMS), image="RGB only, 640x480, no depth"),
                action_submissions=None, tool_calls=None,
                wall_timeout_s=(task.get("real_safety") or {}).get("round_wall_limit_s"), native_horizon=None,
                task_definition=task["public_task"], effective_reasoning_limit_seconds=P.REASONING_LIMIT_S,
                reset="one per assigned ticket; no retry",
                terminal="physical actions close when the human judge confirms success, at an operator emergency "
                         "stop, at the measured reasoning limit, or when you end your turn; the human judge grades "
                         "success", program_stdio=None)


# ----------------------------------------------------------------------------- setup helpers

def _write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    os.replace(tmp, path)


def student_args():
    """student_rollout.py's own argparse defaults + the real_run.yaml student section (as auto_run passes them)."""
    import argparse as ap_mod
    import real_run as rr
    rr.reload_cfg()
    cli = list(rr.STUDENT_OPTS) + list(rr.S13_OPTS)
    got = {}

    class _Got(Exception):
        pass

    orig = ap_mod.ArgumentParser.parse_args

    def grab(self, args=None, namespace=None):
        got["a"] = orig(self, args, namespace)
        raise _Got

    ap_mod.ArgumentParser.parse_args = grab
    try:
        sr.main(cli)
    except _Got:
        pass
    finally:
        ap_mod.ArgumentParser.parse_args = orig
    a = got["a"]
    a.upright_grasp = False          # T002 off (user 23:4x: keep the current constraints, T002 stays off)
    a.hold_at_end = True
    return a, cli


def codex_system(path: Path, binary: str | None):
    system = json.loads(Path(path).read_text())
    if binary:
        system["codex_binary"] = binary
    elif not os.path.isabs(system.get("codex_binary", "codex")):
        rel = sorted(glob.glob(str(Path.home() / ".codex/packages/app-server-daemon/releases/*/bin/codex")))
        if rel:
            system["codex_binary"] = rel[-1]   # non-interactive shells have no `codex` on PATH (T018)
    try:
        v = subprocess.run([system["codex_binary"], "--version"], capture_output=True, text=True, timeout=20)
        system["codex_version"] = (v.stdout or v.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        system["codex_version"] = f"unknown ({e})"
    return system


def preflight(a) -> tuple[bool, dict]:
    import real_run as rr
    info = {}
    ok = True
    if sr.eva_running():
        print("EVA 客户端在运行（它和本脚本向同一个硬件节点发指令）。先停: bash robodojo/stop_stack.sh")
        ok = False
    for port, what in ((26520, "学生服务"), (26530, "KPNet")):
        up = rr.service(port)
        info[what] = up
        if not up:
            print(f"{what} 没起来（127.0.0.1:{port}）：bash robodojo/sim2real_run.sh up")
            ok = False
    rb = rr.robot()
    if not rb or not rb.get("node"):
        print("读不到硬件节点")
        return False, info
    info.update(left_err=rb["left_err"], right_err=rb["right_err"], grip_l=rb["grip_l"], grip_r=rb["grip_r"], fault=rb["fault"])
    if rb["fault"]:
        print(f"硬件故障: {rb['fault']}")
        ok = False
    if max(rb["left_err"], rb["right_err"]) > rr.HOME_TOL:
        print(f"两臂不在 HOME（左 {rb['left_err']:.1f} / 右 {rb['right_err']:.1f} 度）：先回零（auto_run / real_run 菜单 6）")
        ok = False
    for f in (TASK_FILE, SYSTEM_FILE, CALIB, ASTRA_DIR / "plug_tool_specs.json", ASTRA_DIR / "stage_note.txt"):
        if not f.is_file():
            print(f"缺文件: {f}")
            ok = False
    auth = Path(os.path.expanduser(json.loads(SYSTEM_FILE.read_text()).get("codex_auth", "~/.codex/auth.json"))) \
        if SYSTEM_FILE.is_file() else None
    if auth is not None and not auth.is_file():
        print(f"Codex 登录文件不存在: {auth}（CodexAgent 需要它）")
        ok = False
    print(f"预检: {'通过' if ok else '没通过'} | {info}")
    return ok, info


def tool_specs(P):
    prompt, tools = P.tool_specs("Context")
    plug = json.loads((ASTRA_DIR / "plug_tool_specs.json").read_text())
    names = [t["name"] for t in plug]
    if tuple(names) != PLUG_TOOLS:
        raise RuntimeError(f"unexpected plug tool specs {names}")
    return prompt, tools + plug


# ----------------------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="Codex handshake only: thread/start with the tools, no turn, no arm")
    ap.add_argument("--preflight", action="store_true", help="read-only checks, no Astra, no motion")
    ap.add_argument("--system", default=str(SYSTEM_FILE))
    ap.add_argument("--codex-binary", default=None, help="default: newest ~/.codex/packages/app-server-daemon release")
    ap.add_argument("--no-relock", action="store_true", help="use the existing strip lock (default: lock again at HOME)")
    ap.add_argument("--record", choices=("ask", "yes", "no"), default="ask")
    a = ap.parse_args(argv)
    os.chdir(REPO)
    sys.path.insert(0, str(EVAL_REPO))
    from physrsi_eval.agent import CodexAgent, ReasoningMeter
    AstraHost, P = make_host_class()
    system = codex_system(Path(a.system), a.codex_binary)
    prompt, tools = tool_specs(P)
    print(f"Astra: model {system['model']} / effort {system['effort']} / codex {system.get('codex_version')} "
          f"({system['codex_binary']}) | tools: {[t['name'] for t in tools]}")

    if a.check:
        d = OUT / ("check_" + time.strftime("%Y%m%d_%H%M%S"))
        agent = CodexAgent(system, d / "agent")
        try:
            agent.start_thread(tools)
            r = json.loads((d / "agent" / "thread-start.json").read_text())
            print(f"握手成功: thread {agent.thread_id} | model {r.get('model')} | effort {r.get('reasoningEffort')}")
        finally:
            agent.close()
        return 0

    ok, info = preflight(a)
    if a.preflight or not ok:
        return 0 if ok else 2

    import auto_run
    import real_run as rr
    rr.LOGF = HERE / "logs" / f"astra_run_{time.strftime('%Y%m%d_%H%M%S')}.txt"   # (auto_run's import pointed it at its own)
    from examples.hardware.arx_x5.robot import ARX_X5_ARM_JOINT_LIMITS
    task = json.loads(TASK_FILE.read_text())
    stage_note = (ASTRA_DIR / "stage_note.txt").read_text().strip()
    s_args, s_cli = student_args()

    k = rr.ask("Astra 全程（S1-S3 学生工具 + KPNet 测量工具由 Astra 自己调用；运行中 space/q 急停、h 急停并回零、g 判成功）",
               [("r", "录制并开始"), ("s", "开始（不录制）"), ("q", "退出")], None) if a.record == "ask" else \
        {"yes": "r", "no": "s"}[a.record]
    if k == "q":
        return 0
    if not a.no_relock and not auto_run.relock():
        return 2
    strip = json.loads(STRIP_FILE.read_text())

    run_dir = OUT / time.strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    tl = open(run_dir / "tools.jsonl", "a")
    lock = threading.Lock()

    def log(kind, **f):
        f = {kk: (v.tolist() if isinstance(v, np.ndarray) else v) for kk, v in f.items()}
        with lock:
            tl.write(json.dumps(dict(t=time.time(), kind=kind, **f), ensure_ascii=False, default=str) + "\n")
            tl.flush()

    _write(run_dir / "config.json", dict(system=system, student_cli=s_cli, student_args=vars(s_args), strip=strip,
                                         calib=str(CALIB), task=str(TASK_FILE), preflight=info))
    flags = Flags()
    ctx = SimpleNamespace(flags=flags, log=log, lock=threading.Lock(), limits=ARX_X5_ARM_JOINT_LIMITS)
    ctx.ck = CalibKin(CALIB, ARX_X5_ARM_JOINT_LIMITS)
    ctx.vis = Vision("http://127.0.0.1:26530")
    ctx.vis.post("/reset", b"")
    ctx.vis.post("/set_strip", json.dumps(dict(T=strip["T"])).encode(), "application/json")
    ctx.student = sr.StudentClient(s_args.url)
    log("student", info=ctx.student.ready())
    print("loading FK / clearance (first call compiles, ~10 s) ...", flush=True)
    ctx.kin = sr.Kin(s_args.eva_config)
    ctx.node = sr.NodeLink(s_args.obs_endpoint, s_args.action_endpoint)
    rec = None
    summary = dict(t=time.strftime("%F %H:%M:%S"), dir=str(run_dir), model=system["model"], effort=system["effort"],
                   codex=system.get("codex_version"))
    agent = None
    try:
        ctx.node.wait_ready()
        q, _, fault, _, _ = ctx.node.snapshot()
        if fault:
            print(f"硬件故障: {fault}")
            return 1
        ctx.kin.violations(q, q, q)
        ctx.tick = sr.TickFilter(ARX_X5_ARM_JOINT_LIMITS, math.radians(JOINT_MARGIN_DEG), 0.4 / PUBLISH_HZ)
        ctx.mover = Mover(ctx.node, ctx.kin, ctx.tick, flags, log)
        if k == "r":
            rec = auto_run.start_recording(int(time.strftime("%H%M%S")))
        with AstraKeys(flags) as keys:
            ctx.keys = keys
            if q[GRIPS[0]] < 0.9 or q[GRIPS[1]] < 0.9:      # the episode starts with both grippers open, arms at HOME
                goal = ctx.mover.last.copy()
                goal[list(GRIPS)] = 1.0
                ctx.mover.stream(goal, 1.5)
            episode = NodeEpisode(task, ctx, run_dir / "client")
            ptools = PlugTools(ctx, episode, s_args, run_dir)
            host = AstraHost(task, episode, real_contract(task, ctx.ck, P), ptools, stage_note, ctx)
            meter = ReasoningMeter(P.REASONING_LIMIT_S)
            wall = float((task.get("real_safety") or {}).get("round_wall_limit_s") or 1500)
            stop_watch = threading.Event()

            def watcher():
                while not stop_watch.wait(0.2):
                    if episode.t_start is not None and not flags.wall.is_set() and time.monotonic() - episode.t_start > wall:
                        flags.wall.set()
                        flags.request("estop")
                        print(f"\n  单轮时长到 {wall:.0f} s，停止", flush=True)
                    why = flags.reason()
                    if why and episode.started and not host.closed and ctx.lock.acquire(blocking=False):
                        try:
                            if not host.closed:
                                host.close(why)
                        finally:
                            ctx.lock.release()

            threading.Thread(target=watcher, daemon=True).start()
            print(f"\n=== Astra 开始（space/q 急停，h 急停并回零，g 判成功，Ctrl-C 中止）| {run_dir} ===", flush=True)
            agent = CodexAgent(system, run_dir / "agent")
            agent.start_thread(tools)
            log("thread", thread_id=agent.thread_id, model=system["model"], effort=system["effort"],
                codex=system.get("codex_version"))
            status = "failed"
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
            _write(run_dir / "agent" / "reasoning-budget.json", meter.snapshot())
            summary.update(status=status, receipt=host.receipt, decisions=len(episode.history),
                           tools=[h.get("tool", "act") for h in episode.history], reasoning=meter.snapshot())
            print(f"\n本轮结束: {host.receipt['termination_reason']} | 成功 {host.receipt['native_success']} | "
                  f"{len(episode.history)} 次决策", flush=True)
            want_home = flags.home.is_set()
        if want_home or rr.ask("张开夹爪并归零？", [("y", "张开两个夹爪 -> 两臂回 HOME（手里的东西会掉，先托住）"),
                                                ("n", "不动（臂保持在原地）")], None) == "y":
            if want_home and rr.ask("（h）托住手里的东西，确认回零路径通畅后按 y 开始回零", [("y", "开始"), ("n", "不动")], None) != "y":
                pass
            else:
                summary["home"] = auto_run.go_home("open")
    finally:
        if agent is not None:
            agent.close()
        if rec:
            summary["video"] = auto_run.stop_recording(rec)
        ctx.node.close()
        _write(run_dir / "summary.json", summary)
        RUNS.parent.mkdir(exist_ok=True)
        with open(RUNS, "a") as f:
            f.write(json.dumps(summary, ensure_ascii=False, default=str) + "\n")
        tl.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
