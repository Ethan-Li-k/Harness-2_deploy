"""T020 镜像中转（2026-11-12，win/claude/1fb48433）：让"右抓左插"的现有脚本在镜像世界里驱动"左抓右插"的真机。

    python robodojo/mirror_shim.py            # mirror_run.py 会在后台自动起停它，一般不用手动跑

  真实硬件节点  obs  tcp://127.0.0.1:5555  ->  镜像  ->  tcp://127.0.0.1:5565  ->  student_rollout / kp_insert（--obs-endpoint）
               act  tcp://127.0.0.1:5556  <-  镜像  <-  tcp://127.0.0.1:5566  <-  同上（--action-endpoint）
观测：关节按 mirror_geom.Mirror.joints 换臂取镜像，夹爪互换，三路图按 mirror_geom 重映射（腕部互换 + 左右翻转，头部平面镜像；
     虚拟左腕 = 真实右腕再做灰度世界白平衡，--gray-world），
     eef 不转发（这些脚本不用），extra_state 换臂。时间戳 t 原样保留（脚本拿它和本机 monotonic 比）。
指令：同一个映射换回真实关节（映射是线性的，脚本里的限速 / 领先量检查在真实关节上同样成立），再夹到官方关节限位内；
     非有限值、维度不对、target 不是 "real" 的指令一律丢弃；观测超过 0.5 s 没转发时也丢弃（--max-obs-age）。本程序自己不产生任何指令：没人发指令时节点保持最后一条。
状态每秒写到 robodojo/run/mirror_shim.json（转发帧数、处理耗时、丢弃数）。Ctrl-C / SIGTERM 退出。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (str(HERE.parent), str(HERE.parent / "src"), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
from mirror_geom import Mirror, remap_images  # noqa: E402

# 官方关节限位（examples/hardware/arx_x5/robot.py ARX_X5_ARM_JOINT_LIMITS，度）；启动时尽量从源码读
LIMITS_DEG = np.array([[-150, 180], [0, 210], [0, 180], [-90, 90], [-90, 90], [-120, 120]], float)


def joint_limits() -> np.ndarray:
    try:
        from examples.hardware.arx_x5.robot import ARX_X5_ARM_JOINT_LIMITS
        return np.asarray(ARX_X5_ARM_JOINT_LIMITS, np.float64)
    except Exception:  # noqa: BLE001
        return np.radians(LIMITS_DEG)


class Shim:
    def __init__(self, a):
        import cv2
        import zmq
        from transport.zmq import WireAction, WireObservation, pack_action, pack_observation, unpack_action, unpack_observation
        cv2.setNumThreads(2)
        self.a = a
        self.zmq = zmq
        self.WA, self.WO = WireAction, WireObservation
        self.pack_obs, self.unpack_obs, self.pack_act, self.unpack_act = pack_observation, unpack_observation, pack_action, unpack_action
        self.m = Mirror(a.calib)
        self.rm = self.m.remappers(a.plane_z)
        self.gw = tuple(c for c in a.gray_world.split(",") if c)
        self.lim = joint_limits()
        self.ctx = zmq.Context.instance()
        self.stop = threading.Event()
        self.st = dict(started=time.strftime("%F %H:%M:%S"), pid=os.getpid(), calib=str(a.calib), plane_z=a.plane_z, gray_world=a.gray_world,
                       obs_in=0, obs_out=0, obs_ms=0.0, act_in=0, act_out=0, act_drop=0, act_clipped=0, last_drop="",
                       last_obs_t=0.0, last_act_t=0.0, error="", act_stale=0)
        self.last_obs_mono = 0.0     # 本机 monotonic：最近一次转发观测的时间（指令通路用它判断观测是否还在更新）
        self.lock = threading.Lock()

    # ---------------------------------------------------------------- observations
    def obs_loop(self):
        zmq = self.zmq
        sub = self.ctx.socket(zmq.SUB); sub.setsockopt(zmq.SUBSCRIBE, b""); sub.setsockopt(zmq.RCVHWM, 4)
        sub.connect(self.a.real_obs)
        pub = self.ctx.socket(zmq.PUB); pub.setsockopt(zmq.SNDHWM, 4); pub.bind(self.a.obs_bind)
        poller = zmq.Poller(); poller.register(sub, zmq.POLLIN)
        try:
            while not self.stop.is_set():
                if not poller.poll(100):
                    continue
                raw = sub.recv()
                n_skip = 0
                while True:                      # 落后时只处理最新一帧
                    try:
                        raw = sub.recv(zmq.NOBLOCK); n_skip += 1
                    except zmq.Again:
                        break
                t0 = time.monotonic()
                o = self.unpack_obs(raw)
                imgs = remap_images(o.images, self.rm, self.gw)
                extra = None
                if o.extra_state:
                    extra = {}
                    for k, v in o.extra_state.items():
                        nk = k.replace("left_arm", "@R").replace("right_arm", "left_arm").replace("@R", "right_arm")
                        extra[nk] = (np.asarray(v) * S6(len(np.asarray(v).reshape(-1)))).astype(np.float32) \
                            if k.endswith("joint_current") else v
                vo = self.WO(t=o.t, images=imgs, state=self.m.arm_state(o.state), hil_supported=o.hil_supported,
                             hil_active=o.hil_active, hil_error=o.hil_error, operator_event=o.operator_event,
                             operator_event_id=o.operator_event_id, hardware_fault=o.hardware_fault, extra_state=extra)
                pub.send(self.pack_obs(vo))
                dt = (time.monotonic() - t0) * 1000
                with self.lock:
                    self.st["obs_in"] += 1 + n_skip; self.st["obs_out"] += 1
                    self.st["obs_ms"] = round(0.9 * self.st["obs_ms"] + 0.1 * dt, 2) if self.st["obs_out"] > 1 else round(dt, 2)
                    self.st["last_obs_t"] = o.t
                    self.last_obs_mono = time.monotonic()
        except Exception as e:  # noqa: BLE001
            with self.lock:
                self.st["error"] = f"obs: {type(e).__name__}: {e}"
            self.stop.set()
        finally:
            sub.close(0); pub.close(0)

    # ---------------------------------------------------------------- actions
    def act_loop(self):
        zmq = self.zmq
        sub = self.ctx.socket(zmq.SUB); sub.setsockopt(zmq.SUBSCRIBE, b""); sub.bind(self.a.act_bind)
        pub = self.ctx.socket(zmq.PUB); pub.connect(self.a.real_act)
        poller = zmq.Poller(); poller.register(sub, zmq.POLLIN)
        try:
            while not self.stop.is_set():
                if not poller.poll(100):
                    continue
                w = self.unpack_act(sub.recv())
                with self.lock:
                    self.st["act_in"] += 1
                q = np.asarray(w.action, np.float64).reshape(-1)
                why = ""
                if w.target != "real":
                    why = f"target {w.target!r}"
                elif q.shape != (14,):
                    why = f"shape {q.shape}"
                elif not np.all(np.isfinite(q)):
                    why = "non-finite"
                else:
                    with self.lock:
                        age = time.monotonic() - self.last_obs_mono
                    if age > self.a.max_obs_age:
                        # 观测转发停了（或卡住）：脚本拿的是旧状态，不放行它的指令；节点保持最后一条
                        why = f"stale observations ({age:.2f} s)"
                        with self.lock:
                            self.st["act_stale"] += 1
                if why:
                    with self.lock:
                        self.st["act_drop"] += 1; self.st["last_drop"] = why
                    continue
                r = self.m.joints(q)
                c = r.copy()
                for idx in (L6, R6):
                    c[idx] = np.clip(r[idx], self.lim[:, 0], self.lim[:, 1])
                for g in (6, 13):
                    c[g] = float(np.clip(r[g], 0.0, 1.0))
                if not np.allclose(c, r):
                    with self.lock:
                        self.st["act_clipped"] += 1
                pub.send(self.pack_act(self.WA(t=w.t, action=c.astype(np.float32), target="real", mode=w.mode)))
                with self.lock:
                    self.st["act_out"] += 1; self.st["last_act_t"] = w.t
        except Exception as e:  # noqa: BLE001
            with self.lock:
                self.st["error"] = f"act: {type(e).__name__}: {e}"
            self.stop.set()
        finally:
            sub.close(0); pub.close(0)

    def run(self):
        ths = [threading.Thread(target=self.obs_loop, daemon=True), threading.Thread(target=self.act_loop, daemon=True)]
        for t in ths:
            t.start()
        print(f"mirror_shim: {self.a.real_obs} -> {self.a.obs_bind} | {self.a.act_bind} -> {self.a.real_act} "
              f"(calib {self.a.calib}, plane z {self.a.plane_z} m)", flush=True)
        status = Path(self.a.status)
        status.parent.mkdir(parents=True, exist_ok=True)
        while not self.stop.is_set():
            with self.lock:
                s = dict(self.st, t=time.time())
            status.write_text(json.dumps(s))
            self.stop.wait(1.0)
        with self.lock:
            s = dict(self.st, t=time.time(), stopped=True)
        status.write_text(json.dumps(s))
        for t in ths:
            t.join(timeout=2)
        if s.get("error"):
            print(f"mirror_shim 出错退出: {s['error']}", flush=True)
            return 1
        return 0


L6, R6 = np.arange(0, 6), np.arange(7, 13)


def S6(n: int) -> np.ndarray:
    """joint_current 的镜像符号（6 维时用 S，其他维度不变号）。"""
    from mirror_geom import S
    return S if n == 6 else np.ones(n)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real-obs", default="tcp://127.0.0.1:5555")
    ap.add_argument("--real-act", default="tcp://127.0.0.1:5556")
    ap.add_argument("--obs-bind", default="tcp://127.0.0.1:5565")
    ap.add_argument("--act-bind", default="tcp://127.0.0.1:5566")
    ap.add_argument("--calib", default=str(HERE / "calib" / "calibration_v3.1.json"), help="真实标定（不是镜像标定）")
    ap.add_argument("--plane-z", type=float, default=0.03, help="头部图镜像用的平面高度（工位系 z，米；桌面 -0.01）")
    ap.add_argument("--gray-world", default="cam_left_wrist",
                    help="做灰度世界白平衡的虚拟相机（逗号分隔；空 = 不做）。默认虚拟左腕 = 真实右腕（D435i 自动白平衡偏青）")
    ap.add_argument("--max-obs-age", type=float, default=0.5, help="观测超过这么多秒没转发，就丢弃指令（节点保持最后一条）")
    ap.add_argument("--status", default=str(HERE / "run" / "mirror_shim.json"))
    a = ap.parse_args()
    sh = Shim(a)
    signal.signal(signal.SIGTERM, lambda *_: sh.stop.set())
    try:
        return sh.run()
    except KeyboardInterrupt:
        sh.stop.set()
        return 0


if __name__ == "__main__":
    sys.exit(main())
