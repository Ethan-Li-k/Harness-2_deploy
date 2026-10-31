"""只读: 用 OpenCV (V4L2) 读一台 D405 的彩色流, 存几张图, 看能不能取到图。不连机械臂。

    conda activate arx5
    python scripts/cv_read_d405.py                      # 默认右腕 230322277171
    python scripts/cv_read_d405.py --serial 218622274805 --frames 60

V4L2 的 ID_SERIAL_SHORT 是相机的 ASIC 序列号, 不是机身序列号, 所以先用 pyrealsense2 只做设备枚举换算,
再按 ASIC 序列号找 /dev/videoN, 逐个节点试彩色(YUYV)取流。取图本身只走 OpenCV。
"""
import argparse
import glob
import os
import subprocess
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def asic_serial(serial):
    """机身序列号 -> ASIC 序列号。设备不在线返回 None。"""
    import pyrealsense2 as rs
    for dev in rs.context().query_devices():
        if dev.get_info(rs.camera_info.serial_number) == serial:
            return dev.get_info(rs.camera_info.asic_serial_number)
    return None


def video_nodes(asic):
    nodes = []
    for path in sorted(glob.glob('/dev/video*'), key=lambda p: int(p[10:])):
        props = subprocess.run(['udevadm', 'info', '-q', 'property', '-n', path], capture_output=True, text=True).stdout
        if f'ID_SERIAL_SHORT={asic}' in props.splitlines():
            nodes.append(path)
    return nodes


def try_node(path, w, h, fps, frames):
    cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
    if not cap.isOpened():
        return None, 'open 失败'
    try:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'YUYV'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        cap.set(cv2.CAP_PROP_FPS, fps)
        cap.set(cv2.CAP_PROP_CONVERT_RGB, 1)
        got, last, t0 = 0, None, time.time()
        while got < frames and time.time() - t0 < 5.0:
            ok, img = cap.read()
            if ok and img is not None:
                got, last = got + 1, img
        if last is None:
            return None, '5 s 内没有帧'
        # 彩色节点是 3 通道且不是全黑/常数; 深度/红外节点会是单通道或近乎常数
        if last.ndim != 3 or last.std() < 3:
            return None, f'有帧但不像彩色图(shape={last.shape}, std={last.std():.1f})'
        return (last, got, time.time() - t0), None
    finally:
        cap.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--serial', default='230322277171', help='D405 机身序列号')
    ap.add_argument('--width', type=int, default=848)
    ap.add_argument('--height', type=int, default=480)
    ap.add_argument('--fps', type=int, default=30)
    ap.add_argument('--frames', type=int, default=30, help='每个节点最多读多少帧')
    args = ap.parse_args()

    asic = asic_serial(args.serial)
    if asic is None:
        raise SystemExit(f'✗ 系统里没有 D405 {args.serial}: 相机没枚举到。检查线/口, 运行 rs-enumerate-devices 和 dmesg | tail')
    print(f'D405 {args.serial}  ASIC {asic}')
    nodes = video_nodes(asic)
    if not nodes:
        raise SystemExit('✗ 枚举到了设备, 但没有对应的 /dev/video*')
    print('候选节点:', ' '.join(nodes))

    out = os.path.join(ROOT, 'data', 'camera_check', 'cv_d405_' + time.strftime('%Y%m%d_%H%M%S'))
    os.makedirs(out)
    n_ok = 0
    for path in nodes:
        res, why = try_node(path, args.width, args.height, args.fps, args.frames)
        if res is None:
            print(f'  {path}: 跳过 ({why})')
            continue
        img, got, dt = res
        n_ok += 1
        file = os.path.join(out, os.path.basename(path) + '.png')
        cv2.imwrite(file, img)
        print(f'  {path}: ✓ {img.shape[1]}x{img.shape[0]}, {got} 帧 / {dt:.1f} s ({got / dt:.1f} fps) -> {file}')
    print('✓ 取图成功' if n_ok else '✗ 所有节点都没取到彩色图')
    raise SystemExit(0 if n_ok else 1)


if __name__ == '__main__':
    main()
