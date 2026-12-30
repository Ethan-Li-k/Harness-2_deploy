"""A1 perceive_scene components.

ManualLayout (default until the head-camera detectors are re-calibrated, deploy_real.md §4.2): the operator places the key
and the lock by a placement id from configs/insertkey_placements.yaml (station frame) and types the id, or types the
poses. The head image is only logged.
CoarseHeadPlaceholder: slot for the simulator's keycoarse.detect2 + lockcoarse2.detect ported to the real head camera
(calibration cam_high K / dist / T_station_cam, white / saturation thresholds and the lock template re-fitted on real
reset frames). Not implemented yet: it raises with what is missing."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import yaml

from zs.ik import frames as F
from zs.ik.components import ConfigError, SceneDetector


class ManualLayout(SceneDetector):
    """components.scene: impl manual_layout, placements (yaml path, relative to arx-x5-teleop), placement (id; None =
    ask the operator at perceive time). Placement entries: {key: [x, y, yaw_deg], lock: [x, y, yaw_deg], note}; station
    frame (x forward, y left), key yaw = heading of the key's long axis root -> bow, lock yaw = heading hole -> slot end."""

    def __init__(self, spec, ctx):
        p = spec.take("placements", "robodojo/configs/insertkey_placements.yaml")
        self.placement = spec.take("placement", None)
        spec.done()
        root = Path(__file__).resolve().parents[3]                  # zs/ik -> arx-x5-teleop (T039 port)
        path = Path(p) if Path(p).is_absolute() else root / p
        if not path.is_file():
            raise ConfigError(f"摆放表不存在: {path}")
        self.table = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("placements", {})
        self.table_z = float(ctx.cfg["robot"]["table_z_m"])
        self.ask = None              # set by run.py (operator keyboard); tests set a function
        self.last = None

    def _entry(self):
        pid = self.placement
        if pid is None:
            if self.ask is None:
                raise RuntimeError("manual_layout 需要 --placement <编号>")
            pid = self.ask()
        if str(pid) not in self.table:
            raise RuntimeError(f"摆放表里没有 {pid!r}（共 {len(self.table)} 个）")
        self.placement = str(pid)
        return self.table[str(pid)]

    def perceive(self, rgb_head, again):
        e = self._entry()
        kx, ky, kyaw = (float(v) for v in e["key"])
        lx, ly, lyaw = (float(v) for v in e["lock"])
        key = dict(xy=[kx, ky], yaw=math.radians(kyaw), T=F.key_on_table((kx, ky), math.radians(kyaw), self.table_z))
        lock = dict(xy=[lx, ly], yaw=math.radians(lyaw), T=F.lock_pose((lx, ly), math.radians(lyaw), self.table_z))
        giver = 0 if ky > 0 else 1                 # station +y = left: the arm on the key's side gives
        if (ky > 0) == (ly > 0):
            return dict(status="failed", why=f"placement {self.placement}: key and lock on the same side", key=key, lock=lock, giver=giver)
        self.last = dict(placement=self.placement, again=again)
        return dict(status="ok", key=key, lock=lock, giver=giver, placement=self.placement)

    def key_on_table(self, rgb_head, xy):
        return None                                # no vision: R1 cannot tell (never vetoes)


class CoarseHeadPlaceholder(SceneDetector):
    def __init__(self, spec, ctx):
        spec.done()
        raise ConfigError("coarse_head 还没移植：需要把仿真 keycoarse / lockcoarse2 的头相机 K 和外参换成真机标定 cam_high，"
                          "用真机复位帧重拟白色 / 饱和度阈值和锁模板（deploy_real.md §4.2）。先用 manual_layout")

    def perceive(self, rgb_head, again):  # pragma: no cover
        raise NotImplementedError
