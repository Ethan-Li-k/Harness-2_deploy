"""真机硬件: 双臂 (ARX SDK) + 三路 RGB 相机 + 键盘急停。全部由操作员现场运行, Agent 不得自行执行。

只开彩色流, 不开深度: 评测设定只允许 RGB, 也省 USB 带宽。
Fake* 是离线替身(关节瞬间到位、灰图), 给 --fake 演练和离线测试用, 不连任何硬件。
"""
import os
import queue
import select
import sys
import termios
import threading
import time
import tty

import numpy as np

from .kinematics import ARMS
from .recorder import NullRecorder

MAX_JOINT_VEL = 0.25        # rad/s, 与键盘点动一致
MAX_EE_VEL = 0.05           # m/s
MIN_STEP_S = 1.0            # 每个动作至少 1 s
GRIPPER_S = 1.0
STOP_S = 0.2                # 急停: 用 0.2 s 把目标拉回当前位置
SETTLE_S = 0.3              # 运动结束后等残余振动消退再拍照
POLL_S = 0.02
WARMUP_FRAMES = 30          # 丢掉前几十帧等自动曝光收敛
FRESH_FRAMES = 3            # 每次取图连取几帧用最后一帧, 避开 SDK 队列里的旧帧


class Keyboard:
    """后台线程逐键读取(cbreak, 保留 Ctrl+C)。空格 = 急停, g = 操作员判定任务完成; 其余按键给 ask() 用。"""

    def __init__(self):
        self.estop, self.goal = threading.Event(), threading.Event()
        self.keys = queue.Queue()
        self._stop = threading.Event()

    def __enter__(self):
        self.fd = sys.stdin.fileno()
        self.old = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self.thread.join(timeout=1)
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)

    def _loop(self):
        while not self._stop.is_set():
            if not select.select([self.fd], [], [], 0.1)[0]:
                continue
            k = os.read(self.fd, 1).decode(errors='ignore')
            if k == ' ':
                if not self.estop.is_set():
                    print('\n  [空格] 急停已触发', flush=True)
                self.estop.set()
            elif k == 'g':
                if not self.goal.is_set():
                    print('\n  [g] 操作员判定任务完成, 下一次工具调用时结束 episode', flush=True)
                self.goal.set()
            else:
                self.keys.put(k)

    def ask(self, prompt, choices):
        """阻塞等待 choices 里的一个按键并返回。"""
        while not self.keys.empty():
            self.keys.get_nowait()
        print(prompt, flush=True)
        while True:
            k = self.keys.get()
            if k in choices:
                return k

    def clear(self):
        self.estop.clear()
        self.goal.clear()


class DualArm:
    """两台 SingleArm。连接即进入阻尼(PROTECT), 所以连接前两臂必须停在零位(config.json home_q_deg)。"""

    def __init__(self, cfg, rec=None):
        self.rec = rec or NullRecorder()
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
        from arx_readonly_check import ARM_TYPE, SingleArm
        self.gripper_open = cfg['gripper']['open']
        self.gripper_closed = cfg['gripper']['closed']
        self.arms = {}
        try:
            for arm in ARMS:
                self.arms[arm] = SingleArm({'can_port': cfg['arms'][arm]['can_port'], 'type': ARM_TYPE})
        except BaseException:  # 含连接到一半按 Ctrl+C: 已连上的那台也要 damp + close
            self.close()
            raise
        self.opening = {arm: 0.0 for arm in ARMS}  # 零位夹爪是闭合的; 1 = 张开, 与协议的 commanded opening 一致

    def q(self):
        # get_joint_positions 返回 7 个值, 第 7 个是夹爪
        return {arm: np.asarray(a.get_joint_positions(), float)[:6] for arm, a in self.arms.items()}

    def _sample(self, kind='sample', **fields):
        """记一条实测状态(含夹爪实测值)。在主线程的轮询里做, 不开后台线程: SDK 线程安全性未知。
        这里失败不能打断急停轮询, 原因见 Recorder.event。"""
        try:
            raw = {arm: np.asarray(a.get_joint_positions(), float) for arm, a in self.arms.items()}
            self.rec.event(kind, q={arm: v[:6] for arm, v in raw.items()},
                           gripper={arm: v[6] for arm, v in raw.items()}, **fields)
        except Exception as error:
            self.rec.event('sample_failed', error=repr(error), **fields)

    def check_health(self):
        for arm, a in self.arms.items():
            st = a.get_status()
            if st.get('fault') or st.get('offline') or st.get('overlimit') or st.get('gripper_offline'):
                raise RuntimeError(f'{arm} 臂 SDK 报告异常: {st}')

    def move(self, q_tgt, opening, duration, kb, label=''):
        """两臂同时运动 duration 秒; 期间轮询急停和健康状态, 并记录实测轨迹。返回 'done' 或 'estop'。"""
        self.rec.event('move_start', label=label, q_target=q_tgt, opening=opening, duration_s=duration)
        for arm, a in self.arms.items():
            if not a.set_joint_positions(np.asarray(q_tgt[arm], float), duration=duration):
                self.hold()
                raise RuntimeError(f'{arm} 臂 SDK 拒绝了关节目标')
            if opening[arm] != self.opening[arm]:
                a.set_gripper_pos(self.gripper_open if opening[arm] else self.gripper_closed, duration=GRIPPER_S)
                self.opening[arm] = opening[arm]
        t_end = time.time() + duration
        while time.time() < t_end:
            if kb.estop.is_set():
                self.hold()
                self._sample('move_end', status='estop')
                return 'estop'
            self.check_health()
            self._sample()
            time.sleep(POLL_S)
        time.sleep(SETTLE_S)
        self.check_health()
        self._sample('move_end', status='done')
        return 'done'

    def hold(self):
        """把目标拉回当前位置并保持(位置模式, 不是阻尼, 臂不会下沉)。"""
        q = self.q()
        self.rec.event('hold', q=q)
        for arm, a in self.arms.items():
            a.set_joint_positions(q[arm], duration=STOP_S)
        time.sleep(STOP_S)

    def close(self):
        self.rec.event('damp')
        for a in self.arms.values():
            a.damp(2.0)
            a.close()


def step_duration(kin, q_now, q_tgt, gripper_changes):
    """按关节速度和末端速度上限算时长, 至少 MIN_STEP_S; 夹爪动作至少 GRIPPER_S。"""
    dq = max(np.abs(np.asarray(q_tgt[a]) - q_now[a]).max() for a in ARMS)
    disp = max(np.linalg.norm(kin.eef(a, q_tgt[a])[0] - kin.eef(a, q_now[a])[0]) for a in ARMS)
    return max(MIN_STEP_S, dq / MAX_JOINT_VEL, disp / MAX_EE_VEL, GRIPPER_S if gripper_changes else 0)


class Cameras:
    """cfg['cameras']: {cam_name: {kind: realsense|orbbec, serial, rotate_180(可选)}}。全部 640x480 RGB @30 fps。
    rotate_180: 相机倒装, grab() 输出前转 180° 转正。"""

    def __init__(self, cfg, width=640, height=480, fps=30):
        self.pipes = {}
        self.lock = threading.Lock()  # 评测取图和 Recorder 的后台线程共用 pipeline
        self.upside_down = {name for name, cam in cfg['cameras'].items() if cam.get('rotate_180')}
        try:
            for name, cam in cfg['cameras'].items():
                start = self._realsense if cam['kind'] == 'realsense' else self._orbbec
                self.pipes[name] = start(cam['serial'], width, height, fps)
                for _ in range(WARMUP_FRAMES):
                    self.pipes[name][1]()
        except Exception:
            self.close()
            raise

    @staticmethod
    def _realsense(serial, w, h, fps):
        import cv2
        import pyrealsense2 as rs
        # D405 的 640x480 彩色模式虽然在支持列表里, 实测(2026-10-30, 两台都是)一帧都不出, 只有 848x480 能出帧。
        # 所以按 848x480 取流, 再缩放回约定的 w x h (全视场压缩, 不裁剪)。
        native_w = 848
        cfg = rs.config()
        cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.color, native_w, h, rs.format.rgb8, fps)
        pipe = rs.pipeline()
        pipe.start(cfg)

        def grab():
            img = np.asanyarray(pipe.wait_for_frames().get_color_frame().get_data())
            return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA) if img.shape[1] != w else img.copy()
        return pipe, grab

    @staticmethod
    def _orbbec(serial, w, h, fps):
        from pyorbbecsdk import Config, Context, OBFormat, OBLogLevel, OBSensorType, Pipeline
        ctx = Context()
        ctx.set_logger_level(OBLogLevel.ERROR)
        devs = ctx.query_devices()
        dev = next((devs.get_device_by_index(i) for i in range(devs.get_count())
                    if devs.get_device_by_index(i).get_device_info().get_serial_number() == serial), None)
        if dev is None:
            raise RuntimeError(f'找不到 Orbbec 相机 {serial}')
        pipe, cfg = Pipeline(dev), Config()
        cfg.enable_stream(pipe.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
                          .get_video_stream_profile(w, h, OBFormat.RGB, fps))
        pipe.start(cfg)

        def grab():
            while True:
                fs = pipe.wait_for_frames(1000)
                c = fs.get_color_frame() if fs is not None else None
                if c is not None:
                    return np.frombuffer(c.get_data(), np.uint8).reshape(c.get_height(), c.get_width(), 3).copy()
        return pipe, grab

    def grab(self):
        out = {}
        with self.lock:
            for name, (_, grab) in self.pipes.items():
                for _ in range(FRESH_FRAMES):
                    img = grab()
                out[name] = np.rot90(img, 2).copy() if name in self.upside_down else img
        return out

    def close(self):
        for pipe, _ in self.pipes.values():
            pipe.stop()


class FakeArm:
    """离线替身: 关节瞬间到位, 不连硬件。"""

    def __init__(self, q0=None, rec=None):
        self._q = {arm: np.zeros(6) for arm in ARMS} if q0 is None else {a: np.array(v, float) for a, v in q0.items()}
        self.opening = {arm: 0.0 for arm in ARMS}
        self.log = []
        self.rec = rec or NullRecorder()

    def q(self):
        return {a: v.copy() for a, v in self._q.items()}

    def check_health(self):
        pass

    def move(self, q_tgt, opening, duration, kb, label=''):
        self.log.append(duration)
        self.rec.event('move_start', label=label, q_target=q_tgt, opening=opening, duration_s=duration)
        if kb.estop.is_set():
            self.rec.event('move_end', status='estop')
            return 'estop'
        self._q = {a: np.asarray(v, float).copy() for a, v in q_tgt.items()}
        self.opening = dict(opening)
        self.rec.event('move_end', status='done')
        return 'done'

    def hold(self):
        pass

    def close(self):
        pass


class FakeCameras:
    def __init__(self, cfg):
        self.names, self.n = list(cfg['cameras']), 0

    def grab(self):
        self.n += 1
        return {name: np.full((480, 640, 3), (self.n * 20) % 255, np.uint8) for name in self.names}

    def close(self):
        pass
