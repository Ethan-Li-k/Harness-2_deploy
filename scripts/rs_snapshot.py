"""RealSense 快照: 逐台相机抓几帧彩色 + 深度(对齐到彩色)存盘, 并拼一张总览图, 用于检查画面效果。

逐台而不是同时开流: 3 台挂在同一路 USB 上, 只看效果时没必要冒带宽不够掉帧的风险。

用法:
    conda activate arx5
    python scripts/rs_snapshot.py               # 所有相机, 每台 3 帧
    python scripts/rs_snapshot.py -n 5 --serial 261922074923
"""
import argparse
import os
import time

import cv2
import numpy as np
import pyrealsense2 as rs

W, H, FPS = 640, 480, 30
WARMUP_FRAMES = 30          # 丢弃开流后的前 30 帧, 等自动曝光收敛
DEPTH_VIS_MAX_M = 1.0       # 深度伪彩色的显示上限, 桌面操作距离一般在 1 m 内


def depth_to_vis(depth: np.ndarray, scale: float) -> np.ndarray:
    """深度(原始单位) -> 伪彩色, 无效深度(0)显示为黑色。"""
    m = depth.astype(np.float32) * scale
    vis = cv2.applyColorMap((np.clip(m / DEPTH_VIS_MAX_M, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    vis[depth == 0] = 0
    return vis


def capture(serial: str, name: str, n: int, out_dir: str) -> np.ndarray:
    cfg = rs.config()
    cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color, W, H, rs.format.bgr8, FPS)
    cfg.enable_stream(rs.stream.depth, W, H, rs.format.z16, FPS)
    pipe = rs.pipeline()
    profile = pipe.start(cfg)
    try:
        scale = profile.get_device().first_depth_sensor().get_depth_scale()
        align = rs.align(rs.stream.color)
        for _ in range(WARMUP_FRAMES):
            pipe.wait_for_frames()
        for i in range(n):
            fs = align.process(pipe.wait_for_frames())
            color = np.asanyarray(fs.get_color_frame().get_data())
            depth = np.asanyarray(fs.get_depth_frame().get_data())
            vis = depth_to_vis(depth, scale)
            stem = os.path.join(out_dir, f"{name}_{serial}_{i}")
            cv2.imwrite(stem + "_color.png", color)
            cv2.imwrite(stem + "_depth.png", vis)
            np.save(stem + "_depth_raw.npy", depth)  # 原始深度, 单位为 depth_scale
            valid = depth > 0
            center = depth[H // 2 - 5:H // 2 + 5, W // 2 - 5:W // 2 + 5]
            center = center[center > 0]
            print(f"  {name} #{i}: 有效深度 {valid.mean() * 100:.0f}% | "
                  f"中心深度 {np.median(center) * scale:.3f} m" if center.size else
                  f"  {name} #{i}: 有效深度 {valid.mean() * 100:.0f}% | 中心无有效深度")
            time.sleep(0.3)
        return np.hstack([color, vis])
    finally:
        pipe.stop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=3, help="每台相机保存的帧数")
    ap.add_argument("--serial", nargs="*", help="只抓指定序列号")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data",
                                                  "camera_snapshots", time.strftime("%Y%m%d_%H%M%S")))
    args = ap.parse_args()
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    for dev in rs.context().query_devices():
        serial, name = dev.get_info(rs.camera_info.serial_number), dev.get_info(rs.camera_info.name).split()[-1]
        if args.serial and serial not in args.serial:
            continue
        print(f"{name} {serial}:")
        row = capture(serial, name, args.n, out_dir)
        cv2.putText(row, f"{name} {serial}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        rows.append(row)
    cv2.imwrite(os.path.join(out_dir, "overview.png"), np.vstack(rows))
    print(f"\n已保存到 {out_dir} (总览图 overview.png: 左彩色 / 右深度, 深度显示 0~{DEPTH_VIS_MAX_M} m)")


if __name__ == "__main__":
    main()
