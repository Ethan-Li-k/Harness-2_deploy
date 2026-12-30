"""T044: the real-robot RoboDojo TASK_ENV. A SOTA policy's own evaluation loop (zs.sota.loops) drives this object
exactly like RoboDojo's simulator env (src/eval_client/eval_env.py); the policy server (lzk5090) is unchanged except
for the table height.

Observation = what RoboDojo's ObsManager builds for env_cfg arx_x5 (collect_freq 25, joint_states + world_ee_state,
colour only, shape):
  vision.cam_head / cam_left_wrist / cam_right_wrist: {"color": (480, 640, 3) uint8 RGB, "shape": (480, 640, 3)}
      = the real image mapped into the official sim camera (zs.camadapt: sim intrinsics + sim orientation, real optical
        centre; pixels the real camera does not see are black)
  state.{left,right}_arm_joint_state (6, float32)  measured joints in the sim joint convention
  state.{left,right}_ee_joint_state  [g]           the last gripper command, normalised 0..1 (RoboDojo reports
                                                   prev_control, not the measured opening)
  state.{left,right}_ee_pose (7, float32)          link6 pose in the sim world frame [x y z qw qx qy qz]
  action.* (joint / gripper, as RoboDojo), instruction, data_format_version "v1.0", additional_info.frequency 25
Action = RoboDojo joint action: {left,right}_arm_joint_state (6) + {left,right}_ee_joint_state (1), one per 1/25 s sim
step; executed by zs.world.World.step_sim (linear interpolation over SIM_DT x slow at 30 Hz, every command through
the zs gate).

Frames. Sim world: bases at (-0.3 / +0.3, -0.45, 0.765), both turned +90 deg about z; table top 0.765. Station
(EVA / zs): bases at (0, +0.3 / -0.3, 0), yaw -90 / +90 deg; real table top -0.010. p_sim = Rz(90) p_station +
(0, -0.45, 0.765), so the real table top is 0.755 in the sim world -- the only method adaptation (table -10 mm) is
made on the policy side (TABLE_Z 0.765 -> 0.755), not here.
Joints. joint_zero_correction (default on): the reported joints are the calibrated true angles (raw + v3.1 zero
offsets, the same chain zs.fk / EVA use), and commands get the offsets taken off again -- robot calibration, so the
policy's sim kinematics matches the real arm; off = raw angles as the zs sim students use.

The sim ends an episode at its step limit or on success. Real: no success checker, and (user 11-14) the sim step
limit is not a hard end -- at step_lim (and every step_lim after) and when the policy has held still for idle_steps,
checkpoint() asks Astra / the operator whether to go on. Gate refusals, safety stops and the operator's q end the
episode (arms hold) instead of raising into the policy's loop.
"""
from __future__ import annotations

import time

import numpy as np

from .. import common as C
from ..world import OperatorStop, Refused, SafetyStop, ZsStop

ROBODOJO_CAMS = {"cam_high": "cam_head", "cam_left_wrist": "cam_left_wrist", "cam_right_wrist": "cam_right_wrist"}
ARMS = ("left", "right")


def rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


T_SIM_STATION = np.eye(4)
T_SIM_STATION[:3, :3] = rot_z(np.pi / 2)
T_SIM_STATION[:3, 3] = (0.0, -0.45, 0.765)


def mat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, np.float64)
    tr = np.trace(R)
    if tr > 0:
        s = 2.0 * np.sqrt(tr + 1.0)
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.asarray(q)
    q = q / np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def zero_offset14(enabled: bool) -> np.ndarray:
    off = np.zeros(14)
    if enabled:
        for a, n in enumerate(C.ARM_NAMES):
            off[C.ARM_JOINTS[a]] = C.JOINT_ZERO_OFFSET_RAD[n]
    return off


def ee_pose_sim(fk, q_raw14, arm: int) -> np.ndarray:
    T = T_SIM_STATION @ fk.link6(q_raw14, arm)
    return np.r_[T[:3, 3], mat_to_quat_wxyz(T[:3, :3])].astype(np.float32)


def validate_action(action) -> np.ndarray:
    """RoboDojo eval_env.validate_action_dict for dual_x5 (arm 6, ee 1) -> 14-D sim command (gripper clipped 0..1)."""
    if not isinstance(action, dict):
        raise TypeError(f"action must be a dict, got {type(action)}")
    want = {f"{a}_arm_joint_state": 6 for a in ARMS} | {f"{a}_ee_joint_state": 1 for a in ARMS}
    extra = [k for k in action if k not in want]
    if extra:
        raise ValueError(f"unexpected action keys {extra}")
    out = np.zeros(14)
    for a, arm in enumerate(ARMS):
        for key, dim in ((f"{arm}_arm_joint_state", 6), (f"{arm}_ee_joint_state", 1)):
            if key not in action:
                raise KeyError(f"action missing {key}")
            v = np.asarray(action[key], np.float64).reshape(-1)
            if v.shape != (dim,) or not np.all(np.isfinite(v)):
                raise ValueError(f"action[{key}] bad shape / value {v}")
        out[C.ARM_JOINTS[a]] = np.asarray(action[f"{arm}_arm_joint_state"], np.float64).reshape(-1)
        out[C.GRIPS[a]] = float(np.clip(np.asarray(action[f"{arm}_ee_joint_state"], np.float64).reshape(-1)[0], 0.0, 1.0))
    return out


class RealTaskEnv:
    num_envs = 1

    def __init__(self, world, link, adapters: dict, spec: dict, trial, keys=None, cfg: dict | None = None,
                 checkpoint=None):
        cfg = dict(cfg or {})
        self.world, self.link, self.adapters, self.trial, self.keys = world, link, adapters, trial, keys
        self.fk = world.gate.fk
        self.task_name = spec["task_name"]
        self.instruction = spec["instruction"]
        self.step_lim = int(spec["step_lim"])
        self.eval_seed = int(spec.get("eval_seed", 0))
        self.env_seeds = [int(spec.get("layout_index", 0))]
        self.take_action_cnt = [0]
        self.success = [False]
        self.end_flag = [False]
        self.end_reason = None
        self.program_finished = False
        self.off = zero_offset14(bool(cfg.get("joint_zero_correction", True)))
        self.idle_steps = int(cfg.get("idle_steps", 40))
        # "holding" = re-commanding the measured pose; under gravity sag that sinks a little every step on the real arms,
        # so a hold counts as idle when no joint moves more than idle_eps_rad per step (not only exact repeats)
        self.idle_eps = float(cfg.get("idle_eps_rad", 0.003))
        self.snap_every = int(cfg.get("snapshot_every", 50))
        self.checkpoint = checkpoint
        self._next_ckpt = self.step_lim
        self._idle = 0
        self._idle_asked = False
        self.moving_s = 0.0
        self.think_s = 0.0
        self._t_obs = None
        self.n_obs = 0
        q = world.observe().q
        self.last_cmd = self._q_true_sim(q)            # true sim command (grippers = measured, clipped)
        self.last_cmd[list(C.GRIPS)] = np.clip(q[list(C.GRIPS)], 0, 1)
        self.t_start = time.monotonic()

    # ------------------------------------------------------------------ conventions
    def _q_true_sim(self, q_raw) -> np.ndarray:
        q = C.to_sim(q_raw) + self.off
        q[list(C.GRIPS)] = np.asarray(q_raw, np.float64)[list(C.GRIPS)]
        return q

    def _cmd_for_world(self, cmd_true_sim) -> np.ndarray:
        """World.step_sim takes the sim-zero command and applies to_raw; take the zero offsets off first."""
        return np.asarray(cmd_true_sim, np.float64) - self.off

    # ------------------------------------------------------------------ RoboDojo TASK_ENV API
    def get_running_env_idx_list(self):
        return [] if self.end_flag[0] else [0]

    def is_episode_end(self):
        return bool(self.end_flag[0])

    def end(self, reason: str, **facts):
        if self.end_flag[0]:
            return
        self.end_flag[0] = True
        self.end_reason = reason
        rec = dict(steps=self.take_action_cnt[0], moving_s=round(self.moving_s, 1), think_s=round(self.think_s, 1))
        rec.update(facts)
        self.trial.event("sota_episode_end", reason=reason, **rec)
        print(f"\n■ 本局结束：{reason}（{self.take_action_cnt[0]} 步）", flush=True)

    def idle_poll(self):
        """Between actions (the policy is thinking; the arms hold the last command): operator keys."""
        if self.keys is None or self.end_flag[0]:
            return
        if self.keys.quit.is_set():
            self.world.hold()
            self.trial.event("operator", key="q")
            self.end("operator_q")
        elif self.keys.pause.is_set():
            self.world.hold()
            k = self.keys.ask("已暂停（两臂保持）：c 继续 / q 结束本局", "cq")
            self.trial.event("operator", key=k)
            self.keys.pause.clear()
            if k == "q":
                self.end("operator_q")

    def get_obs(self):
        return self.get_obs_batch([0])[0]

    def get_obs_batch(self, env_idx_list=None):
        self.idle_poll()
        q_raw, _, fault, images, _ = self.link.snapshot()
        if fault:
            self.end("hardware_fault", fault=str(fault))
        q = self._q_true_sim(q_raw)
        obs = {"vision": {}, "state": {}, "action": {}, "data_format_version": "v1.0",
               "additional_info": {"frequency": 25}, "instruction": self.instruction, "env_idx": 0}
        for zs_cam, rd_cam in ROBODOJO_CAMS.items():
            img = images.get(zs_cam)
            if img is None:
                raise RuntimeError(f"no image from {zs_cam}")
            col = self.adapters[zs_cam].adapt(img)
            obs["vision"][rd_cam] = {"color": col, "shape": col.shape}
        for a, arm in enumerate(ARMS):
            j = q[C.ARM_JOINTS[a]].astype(np.float32)
            g = [float(self.last_cmd[C.GRIPS[a]])]
            obs["state"][f"{arm}_arm_joint_state"] = j
            obs["action"][f"{arm}_arm_joint_state"] = j
            obs["state"][f"{arm}_ee_pose"] = ee_pose_sim(self.fk, q_raw, a)
            obs["state"][f"{arm}_ee_joint_state"] = g
            obs["action"][f"{arm}_ee_joint_state"] = g
        if self.n_obs == 0 or (self.snap_every and self.n_obs % self.snap_every == 0):
            step = self.take_action_cnt[0]
            for rd_cam in obs["vision"]:
                self.trial.image(f"obs_{step:04d}_{rd_cam}", obs["vision"][rd_cam]["color"], quality=85)
        self.n_obs += 1
        self._t_obs = time.monotonic()
        return [obs]

    def take_action(self, action):
        self.take_action_batch([action], [0])

    def take_action_batch(self, actions_list, env_idx_list=None):
        if self.end_flag[0]:
            return
        if self._t_obs is not None:
            self.think_s += max(0.0, time.monotonic() - self._t_obs)
        try:
            cmd = validate_action(actions_list[0])
        except Exception as e:  # noqa: BLE001
            self.end("bad_action", why=f"{type(e).__name__}: {e}")
            return
        # max_trial_s counts arm motion only (the policy may think for minutes while the arms hold)
        self.world.t_start = time.monotonic() - self.moving_s
        t0 = time.monotonic()
        try:
            self.world.step_sim(self._cmd_for_world(cmd))
        except OperatorStop as e:
            self.end("operator_q", why=str(e))
        except Refused as e:
            self.end("gate_refused", why=str(e))
        except SafetyStop as e:
            self.end("safety_stop", why=str(e))
        except ZsStop as e:
            self.end("stopped", why=f"{type(e).__name__}: {e}")
        finally:
            self.moving_s += time.monotonic() - t0
        moved = float(np.abs(cmd - self.last_cmd).max())
        self.last_cmd = cmd
        self.take_action_cnt[0] += 1
        n = self.take_action_cnt[0]
        self.trial.event("sota_action", step=n, cmd=np.round(cmd, 4), moved=round(moved, 5))
        if self.end_flag[0]:
            return
        self._idle = self._idle + 1 if moved < self.idle_eps else 0
        if self._idle == 0:
            self._idle_asked = False
        if n >= self._next_ckpt:
            self._next_ckpt += self.step_lim
            self._ask("step_lim", steps=n, step_lim=self.step_lim)
        elif self._idle >= self.idle_steps and not self._idle_asked:
            self._idle_asked = True
            self._ask("idle", steps=n, idle_steps=self._idle)

    def _ask(self, why: str, **facts):
        self.world.hold()
        go_on = True
        if self.checkpoint is not None:
            t0 = time.monotonic()
            go_on = bool(self.checkpoint(why, facts))
            self.think_s += time.monotonic() - t0
        self.trial.event("sota_checkpoint", why=why, go_on=go_on, **facts)
        if not go_on:
            self.end(f"checkpoint_{why}", **facts)

    def stats(self) -> dict:
        return dict(steps=self.take_action_cnt[0], step_lim=self.step_lim, end_reason=self.end_reason,
                    program_finished=self.program_finished, moving_s=round(self.moving_s, 1), think_s=round(self.think_s, 1),
                    wall_s=round(time.monotonic() - self.t_start, 1), n_obs=self.n_obs)
