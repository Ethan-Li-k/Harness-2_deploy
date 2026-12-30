"""依次从所有 RealSense / Orbbec 相机各取一帧彩色 + 深度并保存, 外加一张总览拼图, 用来查看成像效果。

每台相机保存:
    <型号>_<序列号>_color.png        彩色图
    <型号>_<序列号>_depth_color.png  深度伪彩色(近蓝远红, 黑色为无效深度)
    <型号>_<序列号>_depth_raw.png    16 位原始深度, 乘 depth_scale(米/单位, 终端里有打印)得到米
overview.png: 每行一台相机, 左彩色右深度

用法:
    conda activate arx5
    python scripts/capture_cameras.py [--out data/camera_check]
"""
import argparse
import os
import time

import cv2
import numpy as np
import pyrealsense2 as rs
from PIL import Image, ImageDraw
from pyorbbecsdk import Config, Context, OBFormat, OBLogLevel, OBSensorType, Pipeline

WARMUP_FRAMES = 30   # 丢掉前几十帧, 等自动曝光收敛, 否则首帧偏暗/偏色
TILE_W = 640         # 总览图里每张小图的宽度
FPS = 30
# 不指定分辨率时 SDK 自动挑的组合可能冲突(报 "Couldn't resolve requests"), 所以按型号显式指定。
# D405 的彩色和深度来自同一个传感器, 两路取相同分辨率; 848x480 是两款相机深度精度最好的档位
STREAMS = {  # 型号: (深度 w, h, 彩色 w, h)
    "D435": (848, 480, 1280, 720),
    "D435I": (848, 480, 1280, 720),  # SDK 报 "Intel RealSense D435I"
    "D405": (848, 480, 848, 480),
    "335L": (848, 480, 1280, 720),  # Orbbec Gemini 335L
}
DEPTH_VIS_RANGE = (0.1, 3.0)  # Orbbec 伪彩色映射的深度范围 (m), 超出的截断
EXPECTED = {  # 本工位应在线的相机: 序列号 -> 用途, 换相机时同步更新 CLAUDE.md
    "CP28563000VV": "第三视角 Gemini 335L",
    "261922074923": "左腕 D435",  # 2026-11-05 起; 换下 D405 218622274805
    "243522074886": "右腕 D435i",  # 2026-11-05 起; 换下 D405 230322277171
}


def capture_realsense(model: str, serial: str):
    dw, dh, cw, ch = STREAMS[model]
    cfg = rs.config()
    cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.depth, dw, dh, rs.format.z16, FPS)
    cfg.enable_stream(rs.stream.color, cw, ch, rs.format.rgb8, FPS)
    pipe = rs.pipeline()
    profile = pipe.start(cfg)
    try:
        for _ in range(WARMUP_FRAMES):
            pipe.wait_for_frames()
        frames = pipe.wait_for_frames()
        depth, color = frames.get_depth_frame(), frames.get_color_frame()
        scale = profile.get_device().first_depth_sensor().get_depth_scale()
        return (np.asanyarray(color.get_data()).copy(),
                np.asanyarray(depth.get_data()).copy(),
                np.asanyarray(rs.colorizer().colorize(depth).get_data()).copy(),
                scale)
    finally:
        pipe.stop()


def colorize(depth: np.ndarray, scale: float) -> np.ndarray:
    """深度(原始单位)转 jet 伪彩色: 近蓝远红, 无效深度置黑, 与 RealSense colorizer 观感一致。"""
    lo, hi = DEPTH_VIS_RANGE
    norm = ((depth * scale - lo) / (hi - lo)).clip(0, 1)
    vis = cv2.cvtColor(cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    vis[depth == 0] = 0
    return vis


def capture_orbbec(dev, model: str):
    dw, dh, cw, ch = STREAMS[model]
    pipe, cfg = Pipeline(dev), Config()
    cfg.enable_stream(pipe.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
                      .get_video_stream_profile(dw, dh, OBFormat.Y16, FPS))
    cfg.enable_stream(pipe.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
                      .get_video_stream_profile(cw, ch, OBFormat.RGB, FPS))
    pipe.start(cfg)
    try:
        n = 0
        while True:
            fs = pipe.wait_for_frames(1000)
            # 启动初期 frameset 可能缺彩色或深度, 两路都到齐才算一帧
            if fs is None or fs.get_depth_frame() is None or fs.get_color_frame() is None:
                continue
            n += 1
            if n > WARMUP_FRAMES:
                break
        d, c = fs.get_depth_frame(), fs.get_color_frame()
        depth = np.frombuffer(d.get_data(), np.uint16).reshape(d.get_height(), d.get_width()).copy()
        color = np.frombuffer(c.get_data(), np.uint8).reshape(c.get_height(), c.get_width(), 3).copy()
        scale = d.get_depth_scale() / 1000.0  # Orbbec 的 depth_scale 是毫米/单位
        return color, depth, colorize(depth, scale), scale
    finally:
        pipe.stop()


def list_cameras():
    """返回 [(型号, 序列号, USB 类型, 取图函数)]。"""
    cams = [(d.get_info(rs.camera_info.name).split()[-1], d.get_info(rs.camera_info.serial_number),
             d.get_info(rs.camera_info.usb_type_descriptor)) for d in rs.context().query_devices()]
    # 名称形如 "RealSense D435" / "Intel RealSense D405"(随 SDK 版本不同), 取最后一段作型号
    cams = [(m, s, u, lambda m=m, s=s: capture_realsense(m, s)) for m, s, u in cams]
    ctx = Context()
    ctx.set_logger_level(OBLogLevel.ERROR)
    devs = ctx.query_devices()
    for i in range(devs.get_count()):
        dev = devs.get_device_by_index(i)
        info = dev.get_device_info()
        model = info.get_name().split()[-1]  # "Orbbec Gemini 335L" -> "335L"
        usb = info.get_connection_type().replace("USB", "")  # "USB3.2" -> "3.2", 与 RealSense 格式一致
        cams.append((model, info.get_serial_number(), usb, lambda dev=dev, m=model: capture_orbbec(dev, m)))
    return cams


def tile(img: Image.Image, label: str) -> Image.Image:
    img = img.resize((TILE_W, round(img.height * TILE_W / img.width)))
    ImageDraw.Draw(img).text((8, 8), label, fill=(255, 255, 0))
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "camera_check"))
    out = os.path.join(os.path.abspath(ap.parse_args().out), time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out)

    cameras = list_cameras()
    if not cameras:
        raise SystemExit("没有检测到相机")

    rows, problems = [], []
    for model, serial, usb, grab in cameras:
        tag = f"{model}_{serial}"
        if not usb.startswith("3"):
            problems.append(f"{tag} 跑在 USB {usb}, 带宽不够(换 USB3 口/线)")
        try:
            color, depth, depth_vis, scale = grab()
        except RuntimeError as e:  # 一台失败不影响检查其余相机, 失败原因进汇总
            problems.append(f"{tag} 取图失败: {e}")
            continue
        Image.fromarray(color).save(os.path.join(out, f"{tag}_color.png"))
        Image.fromarray(depth_vis).save(os.path.join(out, f"{tag}_depth_color.png"))
        Image.fromarray(depth).save(os.path.join(out, f"{tag}_depth_raw.png"))  # uint16 -> 16 位 PNG

        valid = depth > 0
        h, w = depth.shape
        center = depth[h // 2 - 5:h // 2 + 5, w // 2 - 5:w // 2 + 5]
        center_m = np.median(center[center > 0]) * scale if (center > 0).any() else float("nan")
        print(f"{tag} [{EXPECTED.get(serial, '未登记')}, USB {usb}]: 彩色 {color.shape[1]}x{color.shape[0]}, 深度 {w}x{h}, "
              f"有效深度 {valid.mean() * 100:.0f}%, 画面中心距离 {center_m:.3f} m, depth_scale {scale:g} m")

        c, d = tile(Image.fromarray(color), f"{tag} color"), tile(Image.fromarray(depth_vis), f"{tag} depth")
        row = Image.new("RGB", (TILE_W * 2, max(c.height, d.height)))
        row.paste(c, (0, 0))
        row.paste(d, (TILE_W, 0))
        rows.append(row)

    if rows:
        overview = Image.new("RGB", (TILE_W * 2, sum(r.height for r in rows)))
        y = 0
        for r in rows:
            overview.paste(r, (0, y))
            y += r.height
        overview.save(os.path.join(out, "overview.png"))
        print(f"\n已保存到 {out}")

    found = {s for _, s, _, _ in cameras}
    problems += [f"缺少 {role} ({s})" for s, role in EXPECTED.items() if s not in found]
    problems += [f"未登记的相机 {m}_{s}" for m, s, _, _ in cameras if s not in EXPECTED]
    print("\n=== 连接检查 ===")
    if problems:
        print("\n".join(f"  ✗ {p}" for p in problems))
        raise SystemExit(1)
    print(f"  ✓ {len(EXPECTED)} 台相机全部在线、USB3、取图成功")


if __name__ == "__main__":
    main()
