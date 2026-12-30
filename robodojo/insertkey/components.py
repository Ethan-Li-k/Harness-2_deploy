"""Replaceable components of the InsertKey framework: the interfaces the tools call and the table of implementations.

Same pattern as robodojo/pipeline/components.py (plug task, T022):
  1. write a class with the methods of the interface (subclass it);
  2. add one line "<name>": "<module>:<Class>" to IMPLS[<kind>];
  3. select it in configs/insertkey.yaml: components.<slot>.impl: <name> (+ its own keys).
The class is built as Class(spec, ctx); spec = that config section without ``impl`` (read keys with spec.take,
finish with spec.done() so a misspelt key is an error); ctx = Ctx (calibration FK, frames, thresholds).
Modules are imported only when a run builds them (--plan imports none of them).

Swaps that need no code:
  * other pi05 weights: serve them with the same batch_server (ik_student.sh, CKPT_A2 / CKPT_A3) or change the url;
  * the trained real KPNet: serve it with the HTTP contract in impl_kpnet.py and set components.kpnet.impl: http.

Slots -> kinds (one slot per stage that needs a model or a script):
  student_a2, student_a3 -> student   A2 grasp_lift, A3 handover (pi0.5 RGB students)
  kpnet                  -> kpnet     A3RV release check, carry lock / in-hand refinement, A4 measurement
  scene                  -> scene     A1 perceive (key on the table, lock, giver side)
  gripper                -> gripper   measured opening -> the simulator's telemetry scale (all thresholds use it)
  exchange               -> exchange  A2.5 exchange pose
  carry                  -> carry     carry_to_lock
  insert                 -> insert    A4 insert + turn
"""
from __future__ import annotations

import importlib
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

IMPLS = {
    "student": {"pi05_batch_http": "insertkey.impl_student:Pi05BatchHttp",
                "pi05_by_giver": "insertkey.impl_student:Pi05ByGiver"},   # T030: real-data student for the left giver
    "kpnet": {"placeholder": "insertkey.impl_kpnet:KpPlaceholder",
              "http": "insertkey.impl_kpnet:KpHttp"},
    "scene": {"manual_layout": "insertkey.impl_scene:ManualLayout",
              "coarse_head": "insertkey.impl_scene:CoarseHeadPlaceholder"},
    "gripper": {"real_opening": "insertkey.impl_gripper:RealOpening",
                "sim_state_rule": "insertkey.impl_gripper:SimStateRule"},
    "exchange": {"joint_line": "insertkey.impl_exchange:JointLineA25",
                 "demo_median": "insertkey.impl_exchange:DemoMedianA25"},   # T028: real-demo handover pose
    "carry": {"geom_servo": "insertkey.impl_carry:GeomServoCarry"},
    "insert": {"funnel": "insertkey.impl_insert:FunnelInsert"},
}
SLOTS = {"student_a2": "student", "student_a3": "student", "kpnet": "kpnet", "scene": "scene", "gripper": "gripper",
         "exchange": "exchange", "carry": "carry", "insert": "insert"}


class ConfigError(ValueError):
    pass


class ComponentSpec(dict):
    """One component's config section. take(key, default) reads a key; done() fails on keys nobody read."""

    def __init__(self, slot: str, spec: dict):
        super().__init__({k: v for k, v in (spec or {}).items() if k != "impl"})
        self.slot, self.impl, self._used = slot, (spec or {}).get("impl"), set()

    def take(self, key: str, default=None):
        self._used.add(key)
        return self.get(key, default)

    def done(self):
        left = set(self) - self._used
        if left:
            raise ConfigError(f"components.{self.slot} (impl {self.impl}): 不认识的参数 {sorted(left)}")


@dataclass
class Ctx:
    """What a component may need besides its own config: the whole config, the calibrated FK (handover_guard.ArmFK,
    station frame, raw joints; None in --plan), the sim<->station transform, the run directory."""
    cfg: dict
    fk: object = None
    ss: object = None
    out: object = None


def check_impl(slot: str, spec: dict):
    kind = SLOTS.get(slot)
    if kind is None:
        raise ConfigError(f"未知组件槽 {slot!r}；可用: {sorted(SLOTS)}")
    name = (spec or {}).get("impl")
    if name not in IMPLS[kind]:
        raise ConfigError(f"components.{slot}.impl = {name!r} 不存在；可用: {sorted(IMPLS[kind])}")
    return kind, name


def build(slot: str, spec: dict, ctx: Ctx):
    kind, name = check_impl(slot, spec)
    mod, cls = IMPLS[kind][name].split(":")
    obj = getattr(importlib.import_module(mod), cls)(ComponentSpec(slot, spec), ctx)
    obj.impl_name, obj.slot = name, slot
    return obj


# ============================================================================ interfaces

class StudentPolicy(ABC):
    """A2 / A3 pi0.5 RGB student, the simulator student-server contract (batch_server.py):
      images224  uint8 (3, 224, 224, 3) RGB letterboxed, order [cam_high, cam_left_wrist, cam_right_wrist]
      state      (14,) [left j1..6, left gripper, right j1..6, right gripper], SIM joint zero
      returns    (H, 14) absolute sim-zero joint targets, grippers 0 closed .. 1 open
    ``exec`` rows are run per inference (simulator: 5)."""
    exec: int = 5

    @abstractmethod
    def ready(self) -> dict:
        """Server / checkpoint info for the log; raise if the expected checkpoint is not served."""

    @abstractmethod
    def infer(self, images224: np.ndarray, state: np.ndarray) -> np.ndarray:
        ...

    def new_episode(self, tag: str):
        """Called once per run (the simulator keys its noise by session / layout); optional."""


class KeyLockKeypoints(ABC):
    """KPNet: 8 keypoints in ONE wrist image of the receiving hand (kpgeom order: key tip, tooth1, tooth2,
    blade_root, bow; lock hole_centre, slot_end, far_rim). The geometry (PnP, keyhole on the lock-top plane, offsets)
    is done by insertkey.geom on the calibrated real camera, so a new network only has to return pixels."""

    @abstractmethod
    def ready(self, receiver: int | None = None) -> dict:
        """{'ready': bool, ...}; receiver 0 / 1 = ready for that receiving hand only (None = any). ready False = no
        network: the tools fall back (A3RV releases, carry uses the nominal grasp and the A1 lock) or refuse (A4)."""

    @abstractmethod
    def detect(self, rgb: np.ndarray, receiver: int) -> np.ndarray | None:
        """rgb: uint8 480x640x3 of the receiver's wrist camera (receiver 0 left / 1 right), as published by the node
        (distorted, the calibration K / dist describe it). Returns (8, 3) [u, v, visibility 0..1] in those pixels,
        or None when no model serves this receiver."""


class SceneDetector(ABC):
    """A1 perceive_scene from the head camera (or an operator table): key pose on the table, lock pose, giver."""

    @abstractmethod
    def perceive(self, rgb_head: np.ndarray, again: bool) -> dict:
        """Returns dict(status 'ok'|'failed', why, key=dict(xy [m], yaw [rad], T 4x4 key root, station frame) | None,
        lock=dict(xy, yaw, T 4x4 slot frame) | None, giver 0|1 (the arm on the key's side)). again=True: a
        re-measurement after a failed grasp (the lock is kept by the caller)."""

    def key_on_table(self, rgb_head: np.ndarray, xy) -> bool | None:
        """R1 vision check: the key is still seen within 2 cm of ``xy`` on the table. None = cannot tell."""
        return None


class GripperModel(ABC):
    """Measured gripper reading -> the simulator's telemetry opening scale (rgb_harness.gm), on which every
    threshold is written: open >= .5, holding the key in [GMIN .205, .5), closed empty .19."""

    @abstractmethod
    def opening(self, meas: float, last_cmd: float, arm: int | None = None) -> float:
        ...


class ExchangePose(ABC):
    """A2.5: joint lines of both arms to the canonical exchange pose. plan() once, then act() every sim step."""

    @abstractmethod
    def plan(self, sess, key_in_giver_tcp: np.ndarray, fast: bool, budget: int) -> dict:
        ...

    @abstractmethod
    def act(self, sess) -> tuple[np.ndarray, bool]:
        """(14-D sim-zero command, done)."""

    @abstractmethod
    def joint_err(self, sess) -> float:
        ...


class Carry(ABC):
    """carry_to_lock: from 'receiver holds the key, giver open' to the pre-insert pose above the keyhole."""

    @abstractmethod
    def run(self, sess, budget: int, rate: float) -> dict:
        """Tool result dict: status ok|failed|budget, steps, why; may set sess.inhand_G / sess.lock (refined)."""


class Insert(ABC):
    """A4: insert the key and turn it clockwise. Tool result dict (status, steps, seated_step, ...)."""

    @abstractmethod
    def run(self, sess, budget: int) -> dict:
        ...
