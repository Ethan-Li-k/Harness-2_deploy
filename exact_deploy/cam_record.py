"""EXACT copy (decision_log 11-13 21:4x / 21:5x) of arx-x5-teleop robodojo/cam_record.py (sha256 f4f1383f2fcf3b59), changes marked
"EXACT:": imports from their repo via ARX_ROBODOJO; CAMS defined here (= student_rollout.CAMS) instead of importing their client;
status file in ~/exact_deploy/run (theirs is read by their cam_view.py); info.json adds node_t0 / wall_at_first_frame for alignment.
--- original docstring ---
三台相机录像（只读，T017，2026-11-11，omen/claude/fbbff244）。

只订阅硬件节点的观测流（没有动作端口，不会让机械臂动）。cam_high / cam_left_wrist / cam_right_wrist 按原分辨率
（现在 640x480、30 fps）每一帧都录，实时用 x264 编码成 mp4（yuv420p，常见播放器、PPT 都能放）：
    3cams.mp4            三路并排，和网页画面同样的排列（头部 | 左腕 | 右腕），不叠加任何文字
    cam_high.mp4 等      每台相机单独一个（--no-separate 不出）
    info.json            帧数、时长、补帧/丢帧统计
按节点时间戳排成恒定 30 fps：收不到的帧用上一帧补，时长和真实时间一致。
停止：Ctrl-C 或 SIGTERM（auto_run.py 用这个），收尾后打印文件路径。启动它的进程退出时也会自动收尾。

    ~/anaconda3/envs/eva-teleop/bin/python robodojo/cam_record.py --out robodojo/data/videos/test
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(os.environ.get("ARX_ROBODOJO", "~/arx-x5-teleop/robodojo")).expanduser().resolve()  # EXACT: their repo (read-only)
for _p in (str(HERE.parent), str(HERE.parent / "src"), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
CAMS = ("cam_high", "cam_left_wrist", "cam_right_wrist")  # EXACT: = student_rollout.CAMS / exact_b0_rollout.CAMS

STATUS = Path("~/exact_deploy/run/recording.json").expanduser()  # EXACT: ours     # cam_view.py 网页据此显示"录制中"


def ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


class Encoder:
    """一个 ffmpeg 进程：stdin 收 BGR 原始帧 -> H.264 mp4"""

    def __init__(self, path: Path, w: int, h: int, fps: float, crf: int, preset: str, threads: int, errlog):
        self.path = path
        cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:g}", "-i", "-",
               "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-g", str(int(2 * fps)),
               "-threads", str(threads), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errlog)

    def write(self, frame: np.ndarray):
        self.p.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self) -> int:
        try:
            self.p.stdin.close()
        except OSError:
            pass
        return self.p.wait()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="输出目录（不存在就建）")
    ap.add_argument("--obs-endpoint", default="tcp://127.0.0.1:5555")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--crf", type=int, default=14, help="画质：越小越清晰（0 无损，18 约肉眼无损）")
    ap.add_argument("--preset", default="faster", help="x264 速度档")
    ap.add_argument("--no-separate", action="store_true", help="只出三路并排的 3cams.mp4")
    ap.add_argument("--max-min", type=float, default=30.0, help="最长录多少分钟（保险）")
    a = ap.parse_args()

    import zmq
    from transport.zmq import unpack_observation
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    stop = {"why": None}
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda s, f: stop.update(why=signal.Signals(s).name))
    parent = os.getppid()

    sub = zmq.Context.instance().socket(zmq.SUB)
    sub.setsockopt(zmq.RCVHWM, 90)               # ~3 s of messages; the publisher never waits for us
    sub.setsockopt(zmq.SUBSCRIBE, b"")
    sub.connect(a.obs_endpoint)
    errlog = open(out / "ffmpeg.log", "ab")
    enc: dict[str, Encoder] = {}
    t0 = None; t0_wall = None; next_idx = 0;  # EXACT: t0_wall
    n_msg = n_dup = n_late = 0; last = None; t_first = time.time()
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    STATUS.write_text(json.dumps(dict(pid=os.getpid(), dir=str(out), t=time.time())))
    print(f"录像中 -> {out}", flush=True)
    try:
        while stop["why"] is None:
            if os.getppid() != parent:
                stop["why"] = "parent exited"; break
            if time.time() - t_first > a.max_min * 60:
                stop["why"] = f"max {a.max_min:g} min"; break
            if not sub.poll(200):
                continue
            obs = unpack_observation(sub.recv())
            imgs = {}
            for key, img in obs.images.items():
                name = key.split(".")[-1]
                if name in CAMS:
                    imgs[name] = np.asarray(img)
            if len(imgs) < len(CAMS):
                continue
            frames = [imgs[c] for c in CAMS]
            if not enc:                              # first full message: open the encoders at the native sizes
                shapes = [f.shape for f in frames]
                hmax = max(s[0] for s in shapes)
                wsum = sum(s[1] for s in shapes)
                enc["3cams"] = Encoder(out / "3cams.mp4", wsum, hmax, a.fps, a.crf, a.preset, 6, errlog)
                if not a.no_separate:
                    for c, f in zip(CAMS, frames):
                        enc[c] = Encoder(out / f"{c}.mp4", f.shape[1], f.shape[0], a.fps, a.crf, a.preset, 3, errlog)
                t0 = obs.t; t0_wall = time.time()  # EXACT
            if [f.shape for f in frames] != shapes:  # a camera changed size mid-run: skip (keeps the files valid)
                n_late += 1
                continue
            n_msg += 1
            idx = int(round((obs.t - t0) * a.fps))
            if idx < next_idx:                       # two messages in one frame slot: keep the first
                n_late += 1
                continue
            comp = np.hstack([f if f.shape[0] == hmax else _pad(f, hmax) for f in frames])
            reps = idx - next_idx + 1                # missed slots are filled with this frame
            n_dup += reps - 1
            for _ in range(reps):
                enc["3cams"].write(comp)
                for c, f in zip(CAMS, frames):
                    if c in enc:
                        enc[c].write(f)
            next_idx = idx + 1
            last = obs.t
    except BrokenPipeError:
        stop["why"] = "ffmpeg 退出（看 ffmpeg.log）"
    finally:
        rcs = {k: e.close() for k, e in enc.items()}
        sub.close(linger=0)
        try:
            if json.loads(STATUS.read_text()).get("pid") == os.getpid():
                STATUS.unlink()
        except (OSError, ValueError):
            pass
    dur = next_idx / a.fps
    files = {k: str(e.path) for k, e in enc.items()}
    info = dict(stopped_by=stop["why"], frames=next_idx, fps=a.fps, duration_s=round(dur, 2), messages=n_msg,
                filled_frames=n_dup, late_messages=n_late, crf=a.crf, preset=a.preset, ffmpeg_rc=rcs, files=files,
                sizes_mb={k: round(Path(p).stat().st_size / 1e6, 1) for k, p in files.items() if Path(p).exists()},
                node_span_s=None if t0 is None or last is None else round(last - t0, 2), node_t0=t0, wall_at_first_frame=t0_wall)  # EXACT
    (out / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    ok = enc and all(rc == 0 for rc in rcs.values())
    print(f"录像结束（{stop['why']}）: {dur:.1f} s, {next_idx} 帧, 补帧 {n_dup}" + ("" if ok else "，有编码错误，看 ffmpeg.log"))
    for k, p in files.items():
        print(f"  {p}")
    return 0 if ok else 1


def _pad(f: np.ndarray, h: int) -> np.ndarray:
    """不同高度的相机：下方补黑到同一高度再并排"""
    pad = np.zeros((h - f.shape[0],) + f.shape[1:], f.dtype)
    return np.vstack([f, pad])


if __name__ == "__main__":
    sys.exit(main())
