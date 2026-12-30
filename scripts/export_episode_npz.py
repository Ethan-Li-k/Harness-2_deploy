"""把 arx-x5-teleop 导出的 LeRobot v2.1 episode(parquet)转成回放用的 npz。纯离线, 不碰硬件。

需要带 pandas/pyarrow 的环境(如 lerobot044):
    PYTHONNOUSERSITE=1 ~/anaconda3/envs/lerobot044/bin/python scripts/export_episode_npz.py \
        <.../export/lerobot_v21/accepted> 7 data/replay/episode_7.npz

npz 内容: q (N,2,6) 弧度, [左臂, 右臂], 取自 action.qpos; grip (N,2) 夹爪归一化开度(0 闭合, 1 张开); fps。
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main(root, episode, out):
    root = Path(root)
    info = json.load(open(root / 'meta' / 'info.json'))
    d = pd.read_parquet(root / 'data' / 'chunk-000' / f'episode_{int(episode):06d}.parquet')
    a = np.stack(d['action.qpos'].values).astype(float)  # 14 = 左[j0..j5, 夹爪] + 右[j0..j5, 夹爪]
    q = np.stack([a[:, 0:6], a[:, 7:13]], axis=1)
    grip = np.stack([a[:, 6], a[:, 13]], axis=1)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, q=q, grip=grip, fps=float(info['fps']))
    print(f'{out}: {len(q)} 帧 @ {info["fps"]} fps, 夹爪范围 {grip.min():.2f}~{grip.max():.2f}')


if __name__ == '__main__':
    main(*sys.argv[1:4])
