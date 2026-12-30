"""Replaceable components: the interfaces the stages call, and the table of implementations.

To swap a component (e.g. a fine-tuned pi05, a retrained KPNet, another S4-S6 executor):
  1. write a class with the methods of the interface below (a subclass is clearest, not required);
  2. add one line "<name>": "<module>:<Class>" to IMPLS;
  3. select it in configs/pipeline.yaml: components.<kind>.impl: <name> (plus its own keys).
The class is built as Class(spec) with spec = that config section without ``impl``; it should reject keys it does
not know (ComponentSpec.take helps). Modules are imported only when a run builds them (``--plan`` imports none).

Simpler swaps that need no code here:
  * new pi05 weights: serve them with the same HTTP student server and change components.student.url;
  * new KPNet weights: load them in kp_server (same HTTP API) and keep or change components.kpnet.url_*.
"""
from __future__ import annotations

import importlib
from abc import ABC, abstractmethod

import numpy as np

IMPLS = {
    "student": {"pi05_http": "pipeline.impl_student:Pi05Http"},
    "kpnet": {"kp_server_http": "pipeline.impl_kpnet:KpServerHttp"},
    "insert": {"astra": "pipeline.impl_insert_astra:AstraInsert",
               "kp_insert": "pipeline.impl_insert_kp:KpInsertScripted"},
    "relocate": {"relocate_script": "pipeline.impl_relocate:RelocateScript"},
}


class ComponentSpec(dict):
    """The config section of one component. ``take(key, default)`` reads a key; ``done()`` fails on leftovers."""

    def __init__(self, kind: str, spec: dict):
        super().__init__({k: v for k, v in spec.items() if k != "impl"})
        self.kind, self.impl, self._used = kind, spec.get("impl"), set()

    def take(self, key: str, default=None):
        self._used.add(key)
        return self.get(key, default)

    def done(self):
        left = set(self) - self._used
        if left:
            from pipeline.config import ConfigError
            raise ConfigError(f"components.{self.kind} (impl {self.impl}): 不认识的参数 {sorted(left)}")


def build(kind: str, spec: dict):
    impls = IMPLS.get(kind)
    if impls is None:
        raise KeyError(f"unknown component kind {kind!r}")
    name = spec.get("impl")
    if name not in impls:
        from pipeline.config import ConfigError
        raise ConfigError(f"components.{kind}.impl = {name!r} 不存在；可用: {sorted(impls)}")
    mod, cls = impls[name].split(":")
    obj = getattr(importlib.import_module(mod), cls)(ComponentSpec(kind, spec))
    obj.impl_name = name
    return obj


# ----------------------------------------------------------------------------- interfaces

class StudentPolicy(ABC):
    """S1-S3 policy (pi05 student). Same contract as the simulator student server, which student_rollout.run_sync
    calls once per block:
      images224  uint8 (3, 224, 224, 3), RGB, letterboxed, order [cam_high, cam_left_wrist, cam_right_wrist]
      state      (14,) float: [left 6 joints, left gripper, right 6 joints, right gripper] in the simulator zero
                 (student_rollout.to_sim / student_state)
      returns    (H, 14) absolute joint targets in the simulator zero, grippers 0 (closed) .. 1 (open); the first
                 rows (student.exec, default 5) are executed, then it is asked again.
    It has no stage input: the stage machine ends each stage with the simulator's stop rules (student_rollout.Milestones)."""

    @abstractmethod
    def ready(self) -> dict:
        """Server / model info for the log (e.g. {'trained': '<ckpt>'})."""

    @abstractmethod
    def infer(self, images224: np.ndarray, state: np.ndarray) -> np.ndarray:
        ...


class KeypointLocator(ABC):
    """KPNet: the held charger relative to the locked power strip, from the wrist camera of the arm that holds it
    (the inserting arm: left wrist instance 26530, right wrist instance 26532 / T023, or the mirror-world one).
    The strip pose is locked before the run by the world (World.lock_strip, today through the kp_server HTTP API) and
    handed over with set_strip()."""

    @abstractmethod
    def ready(self) -> dict:
        ...

    @abstractmethod
    def set_strip(self, T: list) -> None:
        """4x4 strip pose in the world's station frame (the lock file's "T")."""

    @abstractmethod
    def measure(self, frames: list) -> dict:
        """frames: [(rgb uint8 480x640x3 of the holding hand's wrist camera, q6 raw joints of that arm), ...] taken
        just now (several, the implementation may combine them). Returns the kp_server /measure dict; the fields the
        framework uses: ok (bool), n_charger, n_strip, offset_station_mm [3] (charger prong-face centre minus its fully
        seated pose, station frame), rot_err_station_rotvec [3], strip_normal_station [3], yaw_err_deg, optional
        strip_live_rms_px. astra_run.sim_fields / sim_derived turn these into the simulator tool's reply."""


class InsertExecutor(ABC):
    """S4-S6 in one go: from "the inserting hand holds the charger" (after S3) to 'charger seated, released,
    both arms back at the initial pose'. Returns a core.StageResult; info should carry
      success   True / False when known (operator grading), None when not
      home      'y' (go home now) / 'n' (leave the arms) / None (ask)."""

    @abstractmethod
    def run(self, rc, world, arm: int):
        """arm: the inserting arm of ``world`` (0 left, 1 right)."""
        ...

    def preflight(self) -> list[str]:
        """Problems that block a run (missing files, login, ...); [] = fine."""
        return []


class Relocator(ABC):
    """Same-side layouts, stage R: the hand that grasped the charger (S1 in its world) puts it down on the other
    side of the table and goes back to HOME. side: 'left' (charger and strip on the left: the left hand moves it to
    the right) or 'right'. s1_dir: the S1 student record (blocks/*.npz) of that grasp, or None."""

    @abstractmethod
    def run(self, rc, side: str, s1_dir, s1_mirrored: bool):
        ...
