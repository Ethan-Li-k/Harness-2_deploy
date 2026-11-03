"""运行日志: 一次会话(相机打开到退出)全程记录机械臂动作和三路图像, 给事后复盘用。
按尝试分段: 每次尝试开始时 switch() 到该尝试目录(attempts.py)下的 recording/, 帧序号从 0 重新数;
续跑的尝试接着上次写, 帧序号也接着数。

    <尝试目录>/recording/
      arm.jsonl     一行一条, t 为 time.time()。事件: move_start / sample / move_end / hold / damp / rejected /
                    episode_start / episode_resume / episode_end / pause / abort;
                    sample 是运动中约 50 Hz 的实测关节角和夹爪
      frames.jsonl  每组图像的序号 n 和取图起止时间, 与 arm.jsonl 同一时钟(一组三张依次取, 不是同一瞬间)
      cam_*/<n>.jpg

每行、每帧写完就交给操作系统, 进程崩溃也不丢。
不放进尝试目录的 client/: m1_development 会把那里的文件交给 agent, 日志进去就改变了实验条件。
"""
import json
import threading
import time

import numpy as np
from PIL import Image

JPEG_QUALITY = 85
MIN_GAP_S = 0.05            # 两组取图之间至少留这么久, 否则评测取图可能一直抢不到相机锁
JOIN_S = 6.0                # 比 wait_for_frames 默认的 5 s 超时长


def _plain(value):
    return np.asarray(value).tolist()


class NullRecorder:
    """不写日志的替身, 省得调用处判空。"""

    def event(self, kind, **fields):
        pass


class Recorder:
    def __init__(self, folder, cams, fps):
        self.cams, self.period = cams, 1.0 / fps
        self.lock = threading.Lock()  # 后台取图线程 与 switch() 之间
        self.folder, self.arm_log, self.frame_log, self.n = self._open(folder)
        self.warned = set()
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    @staticmethod
    def _open(folder):
        folder.mkdir(parents=True, exist_ok=True)
        print(f'运行日志: {folder}', flush=True)
        frames = folder / 'frames.jsonl'
        n = len(frames.read_text().splitlines()) if frames.exists() else 0
        return folder, (folder / 'arm.jsonl').open('a', buffering=1), frames.open('a', buffering=1), n

    def switch(self, folder):
        """之后的日志写到 folder(下一次尝试), 后台取图不停。只在主线程调用(与 event 同线程, 所以 arm_log 不加锁)。"""
        opened = self._open(folder)
        with self.lock:
            old = self.arm_log, self.frame_log
            self.folder, self.arm_log, self.frame_log, self.n = opened
        for log in old:
            log.close()

    def _warn(self, what, error):
        if what not in self.warned:
            self.warned.add(what)
            print(f'\n  [警告] {what}写入失败, 后续同类失败不再提示: {error!r}', flush=True)

    def event(self, kind, **fields):
        """写一行 arm.jsonl, 只在主线程调用。绝不往外抛: 调用点在 DualArm.move 的急停轮询里,
        而 ToolHost._safe 会吞掉 ValueError / KeyError / TypeError, 抛出去等于轮询悄悄中断、臂还在走。"""
        try:
            self.arm_log.write(json.dumps(dict(t=time.time(), event=kind, **fields), ensure_ascii=False,
                                          default=_plain) + '\n')
        except Exception as error:
            self._warn('机械臂日志', error)

    def _loop(self):
        """只经 cams.grab() 取图, 与评测取图靠 Cameras 的锁互斥。这里不读机械臂: SDK 线程安全性未知。"""
        wait = 0
        while not self._stop.wait(wait):
            start = time.time()
            try:
                images = self.cams.grab()
                end = time.time()
                with self.lock:
                    for name, img in images.items():
                        (self.folder / name).mkdir(exist_ok=True)
                        Image.fromarray(img).save(self.folder / name / f'{self.n:06d}.jpg', quality=JPEG_QUALITY)
                    self.frame_log.write(json.dumps(dict(n=self.n, t_start=start, t_end=end)) + '\n')
                    self.n += 1
            except Exception as error:  # 相机真出问题时, 评测那边的 grab 会照常报错
                self._warn('图像日志', error)
            wait = max(MIN_GAP_S, start + self.period - time.time())

    def close(self):
        self._stop.set()
        self.thread.join(timeout=JOIN_S)
        self.arm_log.close()
        self.frame_log.close()
