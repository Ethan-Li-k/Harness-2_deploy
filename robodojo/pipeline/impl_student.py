"""pi05 student over HTTP (the deployed s13s student server, lzk5090 through the 26520 tunnel)."""
from __future__ import annotations

import numpy as np

from pipeline.components import StudentPolicy

# calibration_v3.1.json joint_zero_offsets (= real_to_s13.py ZERO_DQ v3.1, T015): q_true = q_raw + dq
ZERO_DQ = {"none": np.zeros(14),
           "v3.1": np.r_[[-0.00397961897894295, 0.02178748628752667, 0.002534607569324376, 0.0040836749378445735,
                          0.004841127636848226, 0.0], 0.0,
                         [-0.010382217440471502, 0.011961631590457466, -0.010708107362847984, 0.07360646056725731,
                          0.006642165001420748, 0.0], 0.0]}


class Pi05Http(StudentPolicy):
    """components.student: impl pi05_http, url (default http://127.0.0.1:26520/), timeout_s, and (T030, 11-14):
      expect   suffix of the checkpoint the server reports (ready() refuses another one); null = no check
      zero_dq  none (simulator students, default) | v3.1 (T027 real-data students: trained on q_raw + dq): the state sent
               gets +dq on the 12 arm joints, the returned chunk -dq
      anchor   null (= configs/real_run.yaml student.anchor) | measured | command: overrides the student_rollout anchor for
               this student (the real-data student is trained on measured states, T015 point 2)
    Note: the RTC server (26521, student_rollout --rtc) is not used: the simulator tools run synchronous chunks."""

    def __init__(self, spec):
        import student_rollout as sr
        self.url = spec.take("url", "http://127.0.0.1:26520/")
        timeout = float(spec.take("timeout_s", 30.0))
        self.expect = spec.take("expect", None)
        zd = str(spec.take("zero_dq", "none"))
        self.anchor = spec.take("anchor", None)
        spec.done()
        if zd not in ZERO_DQ:
            raise ValueError(f"components.student.zero_dq 只能是 {sorted(ZERO_DQ)}，不是 {zd!r}")
        if self.anchor not in (None, "measured", "command"):
            raise ValueError(f"components.student.anchor 只能是 measured / command / null，不是 {self.anchor!r}")
        self.zero_dq, self.dq = zd, ZERO_DQ[zd]
        self._c = sr.StudentClient(self.url, timeout=timeout)

    def ready(self) -> dict:
        info = self._c.ready()
        if self.expect and not str(info.get("trained", "")).endswith(self.expect):
            raise RuntimeError(f"学生服务 {self.url} 加载的是 {info.get('trained')}，不是配置要求的 …{self.expect}")
        return dict(info, zero_dq=self.zero_dq, anchor=self.anchor or "real_run.yaml")

    def preflight(self) -> list:
        try:
            self.ready()
            return []
        except Exception as e:  # noqa: BLE001
            return [f"{type(e).__name__}: {e}"]

    def infer(self, images224, state):
        return self._c.infer(images224, np.asarray(state, np.float64) + self.dq) - self.dq
