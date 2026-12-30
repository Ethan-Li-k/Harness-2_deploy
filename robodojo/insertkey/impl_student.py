"""pi0.5 student over the simulator's batch_server protocol (insertkey-hv2-20261110/src/batch_server.py):
  GET  /                                   {"ready": true, "trained": {name: ckpt path}, ...}
  POST /?ckpt=<name>&session=<id>&nk=<k>   body npz{images (3,224,224,3) uint8, state (14,) float32} -> npy (50, 14)
Served on lzk5090 by insertkey-real-20261112/code/run_student.sh, reached through the franka tunnel (ik_student.sh up)."""
from __future__ import annotations

import io
import json
import time
import urllib.parse
import urllib.request

import numpy as np

from insertkey.components import StudentPolicy


class Pi05BatchHttp(StudentPolicy):
    """components.student_a2 / student_a3: impl pi05_batch_http, url, ckpt (server-side name), expect (suffix of the
    served checkpoint path; ready() refuses another checkpoint), exec, timeout_s,
    zero_dq: none (default; simulator students) | v3.1 (T028: students fine-tuned on real data converted with the v3.1 joint
    zero offsets, q_true = q_raw + dq): the state sent gets +dq on the 12 arm joints, the returned chunk -dq."""

    # calibration_v3.1.json joint_zero_offsets (same numbers as real_to_s13.py / real_to_ik.py ZERO_DQ v3.1)
    ZERO_DQ = {"none": np.zeros(14),
               "v3.1": np.r_[[-0.00397961897894295, 0.02178748628752667, 0.002534607569324376, 0.0040836749378445735,
                              0.004841127636848226, 0.0], 0.0,
                             [-0.010382217440471502, 0.011961631590457466, -0.010708107362847984, 0.07360646056725731,
                              0.006642165001420748, 0.0], 0.0]}

    def __init__(self, spec, ctx):
        self.url = spec.take("url", "http://127.0.0.1:26540/")
        self.ckpt = spec.take("ckpt", "a2")
        self.expect = spec.take("expect", None)
        self.exec = int(spec.take("exec", 5))
        self.timeout = float(spec.take("timeout_s", 30.0))
        zd = str(spec.take("zero_dq", "none"))
        spec.done()
        if zd not in self.ZERO_DQ:
            raise ValueError(f"zero_dq 只能是 {sorted(self.ZERO_DQ)}，不是 {zd!r}")
        self.zero_dq, self.dq = zd, self.ZERO_DQ[zd]
        self.session = "real-" + time.strftime("%Y%m%d%H%M%S")

    def new_episode(self, tag: str):
        self.session = f"real-{tag}-{time.strftime('%H%M%S')}"

    def ready(self) -> dict:
        with urllib.request.urlopen(self.url, timeout=10) as r:
            info = json.loads(r.read())
        trained = (info.get("trained") or {}).get(self.ckpt)
        if trained is None:
            raise RuntimeError(f"学生服务 {self.url} 没有加载名为 {self.ckpt!r} 的 ckpt（有: {sorted(info.get('trained') or {})}）")
        if self.expect and not str(trained).endswith(self.expect):
            raise RuntimeError(f"学生服务 {self.ckpt} = {trained}，不是配置要求的 …{self.expect}")
        return dict(url=self.url, ckpt=self.ckpt, trained=trained, horizon=(info.get("horizon") or {}).get(self.ckpt),
                    zero_dq=self.zero_dq)

    def infer(self, images224, state):
        buf = io.BytesIO()
        np.savez(buf, images=np.asarray(images224, np.uint8), state=(np.asarray(state, np.float64) + self.dq).astype(np.float32))
        q = urllib.parse.urlencode(dict(ckpt=self.ckpt, session=self.session, nk=self.session))
        base = self.url if self.url.endswith("/") else self.url + "/"
        req = urllib.request.Request(base + "?" + q, data=buf.getvalue(), method="POST",
                                     headers={"Content-Type": "application/octet-stream"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            chunk = np.asarray(np.load(io.BytesIO(r.read()), allow_pickle=False), np.float64)
        if chunk.ndim != 2 or chunk.shape[1] != 14 or not np.all(np.isfinite(chunk)):
            raise ValueError(f"bad student chunk {chunk.shape}")
        return chunk - self.dq


class Pi05ByGiver(StudentPolicy):
    """T030 (11-14): components.student_a2 / student_a3: impl pi05_by_giver. One sub-student per giver arm:
        left:  {url, ckpt, expect, zero_dq, anchor}   # left giver = the real-data fine-tuned student (T028, all demos are left giver)
        right: {url, ckpt, expect, zero_dq, anchor}   # right giver = the simulator students (no real demos)
        exec: 5, timeout_s: 30 (shared)
    anchor: measured / command / null (= robot.anchor). The giver is taken from the session (tools.run_student binds it
    before every block); ready() checks both sub-students."""

    def __init__(self, spec, ctx):
        self.exec = int(spec.take("exec", 5))
        timeout = spec.take("timeout_s", 30.0)
        subs = {k: spec.take(k, None) for k in ("left", "right")}
        spec.done()
        from insertkey.components import ComponentSpec
        self.sub, self.anchors = {}, {}
        for k, s in subs.items():
            if not isinstance(s, dict):
                raise ValueError(f"components.{spec.slot}.{k} 要是一个字典（url / ckpt / expect / zero_dq / anchor）")
            s = dict(s)
            self.anchors[k] = s.pop("anchor", None)
            if self.anchors[k] not in (None, "measured", "command"):
                raise ValueError(f"components.{spec.slot}.{k}.anchor 只能是 measured / command / null")
            s.setdefault("exec", self.exec); s.setdefault("timeout_s", timeout)
            self.sub[k] = Pi05BatchHttp(ComponentSpec(spec.slot, s), ctx)
        self.side = None

    def bind(self, sess):
        self.side = sess.side

    def _k(self):
        if self.side not in (0, 1):
            raise RuntimeError("pi05_by_giver：还不知道给出手（session.side 未定）")
        return ("left", "right")[self.side]

    @property
    def anchor(self):
        return self.anchors[self._k()] if self.side in (0, 1) else None

    def new_episode(self, tag: str):
        for s in self.sub.values():
            s.new_episode(tag)

    def ready(self) -> dict:
        out = {k: dict(s.ready(), anchor=self.anchors[k]) for k, s in self.sub.items()}
        return dict(trained=" | ".join(f"{k}: {v['trained']} (zero_dq {v['zero_dq']}, anchor {v['anchor'] or 'robot'})"
                                       for k, v in out.items()), by_giver=out, horizon=out["left"]["horizon"])

    def infer(self, images224, state):
        return self.sub[self._k()].infer(images224, state)
