"""Hardware-node link (copy of robodojo/student_rollout.py NodeLink, T037) and the keyboard (copy of its Keys idea).

NodeLink: ZMQ SUB to the node's observation stream (latest joints / images / fault in a background thread) and, unless
read-only, a PUB to its action port. Only zs.world.World may call publish(), always after zs.safety.Gate.
"""
from __future__ import annotations

import select
import sys
import threading
import time

import numpy as np

from . import common as C


class NodeLink:
    def __init__(self, obs_endpoint: str, action_endpoint: str | None):
        import zmq
        from transport.zmq import WireAction, pack_action, unpack_observation   # EVA platform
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
        self.q, self.t, self.fault = None, 0.0, ""
        self.images, self.image_t, self.image_q = {}, {}, {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    @property
    def read_only(self) -> bool:
        return self._pub is None

    def _loop(self):
        import zmq
        poller = zmq.Poller()
        poller.register(self._sub, zmq.POLLIN)
        while not self._stop.is_set():
            if not poller.poll(100):
                continue
            obs = self._unpack(self._sub.recv())
            q = np.concatenate([np.asarray(obs.state[n], np.float64).reshape(-1)[:7] for n in C.ARM_NAMES])
            with self._lock:
                self.q, self.t, self.fault = q, obs.t, obs.hardware_fault
                for key, img in obs.images.items():
                    name = key.split(".")[-1]
                    if name in C.CAMS:
                        self.images[name] = np.ascontiguousarray(np.asarray(img)[..., ::-1])   # BGR -> RGB
                        self.image_t[name] = obs.t
                        self.image_q[name] = q

    def snapshot(self):
        with self._lock:
            return (None if self.q is None else self.q.copy(), self.t, self.fault, dict(self.images), dict(self.image_t))

    def image_obs(self, cam: str):
        with self._lock:
            if cam not in self.images:
                return None, None, None
            return self.images[cam], self.image_t[cam], self.image_q[cam].copy()

    def wait_ready(self, timeout: float = 5.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            q, _, _, images, _ = self.snapshot()
            if q is not None and all(c in images for c in C.CAMS):
                return
            time.sleep(0.05)
        q, _, _, images, _ = self.snapshot()
        raise RuntimeError(f"硬件节点没有观测（关节 {q is not None}，相机 {sorted(images)}）")

    def publish(self, q14):
        if self._pub is None:
            raise RuntimeError("只读连接不能发指令")
        self._pub.send(self._pack(self._wire(t=time.monotonic(), action=np.asarray(q14, np.float32), target="real")))

    def close(self):
        self._stop.set()
        self._thread.join(timeout=1)
        self._sub.close(0)
        if self._pub is not None:
            self._pub.close(0)


class Keys:
    """Non-blocking keyboard for the operator: space = pause, q = quit; ask() for prompts. cbreak on a tty only."""

    def __init__(self):
        self.pause, self.quit = threading.Event(), threading.Event()
        self._tty = sys.stdin.isatty()
        self._old = None
        self._q: list[str] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        if self._tty:
            import termios
            import tty
            self._old = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    def _loop(self):
        while not self._stop.is_set():
            r, _, _ = select.select([sys.stdin], [], [], 0.1)
            if not r:
                continue
            ch = sys.stdin.read(1)
            if not ch:
                time.sleep(0.1)
                continue
            if ch == " ":
                self.pause.set()
            elif ch in ("q", "Q"):
                self.quit.set()
            with self._lock:
                self._q.append(ch)

    def ask(self, prompt: str, choices: str) -> str:
        with self._lock:
            self._q.clear()
        print(f"\n>>> {prompt} [{'/'.join(choices)}] ", end="", flush=True)
        while True:
            with self._lock:
                while self._q:
                    ch = self._q.pop(0).lower()
                    if ch in choices:
                        print(ch, flush=True)
                        if ch == "q":
                            self.quit.clear()
                        return ch
            time.sleep(0.05)

    def close(self):
        self._stop.set()
        if self._tty and self._old is not None:
            import termios
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self._old)


class ScriptedKeys:
    """Tests: answers popped from a list; pause / quit can be set by the test."""

    def __init__(self, answers=()):
        self.pause, self.quit = threading.Event(), threading.Event()
        self.answers = list(answers)
        self.asked: list[str] = []

    def ask(self, prompt: str, choices: str) -> str:
        self.asked.append(prompt)
        if not self.answers:
            raise RuntimeError(f"ScriptedKeys: no answer left for: {prompt}")
        a = self.answers.pop(0)
        assert a in choices, (a, choices, prompt)
        return a

    def close(self):
        pass
