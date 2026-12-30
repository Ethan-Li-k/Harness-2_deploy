"""Fake hardware node with the NodeLink interface (offline tests on sh2, `go.py --fake`).

Joints follow the last published command with a first-order lag (time constant tau) plus a small steady sag, like the
real arms; images are synthetic. Test hooks: fault (str), freeze (observations stop updating), log of published commands.
"""
from __future__ import annotations

import threading
import time

import numpy as np

from . import common as C


class FakeLink:
    def __init__(self, q0=None, tau: float = 0.08, sag_rad: float = 0.002, read_only: bool = False, image_hw=(480, 640)):
        self.q = np.asarray(C.home_raw() if q0 is None else q0, np.float64).copy()
        self.cmd = self.q.copy()
        self.tau, self.sag = tau, sag_rad
        self._read_only = read_only
        self.t = time.monotonic()
        self.fault = ""
        self.freeze = False
        self.published: list[tuple[float, np.ndarray]] = []
        self.h, self.w = image_hw
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    @property
    def read_only(self) -> bool:
        return self._read_only

    def _loop(self):
        last = time.monotonic()
        while not self._stop.is_set():
            time.sleep(0.005)
            now = time.monotonic()
            dt, last = now - last, now
            with self._lock:
                if self.freeze:
                    continue
                a = 1.0 - np.exp(-dt / self.tau)
                target = self.cmd.copy()
                for idx in C.ARM_JOINTS:
                    target[idx[1:3]] -= self.sag            # gravity sag on shoulder / elbow
                self.q += a * (target - self.q)
                self.t = now

    def snapshot(self):
        with self._lock:
            imgs = {c: self._image(c) for c in C.CAMS}
            return self.q.copy(), self.t, self.fault, imgs, {c: self.t for c in C.CAMS}

    def _image(self, cam):
        img = np.full((self.h, self.w, 3), 90, np.uint8)
        k = int(self.t * 10) % 40
        img[20 + k:60 + k, 20:60] = (200, 60, 60) if cam == "cam_high" else (60, 200, 60)
        return img

    def image_obs(self, cam: str):
        q, t, _, imgs, _ = self.snapshot()
        return imgs[cam], t, q

    def wait_ready(self, timeout: float = 5.0):
        return

    def publish(self, q14):
        if self._read_only:
            raise RuntimeError("只读连接不能发指令")
        with self._lock:
            self.cmd = np.asarray(q14, np.float64).copy()
            self.published.append((time.monotonic(), self.cmd.copy()))

    def close(self):
        self._stop.set()
        self._th.join(timeout=1)
