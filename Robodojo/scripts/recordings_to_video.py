#!/usr/bin/env python3
"""将 runs_real 中的三相机图片按帧号横向拼接为视频。

用法（arx5 环境）:
    python scripts/recordings_to_video.py
    python scripts/recordings_to_video.py --fps 2 --overwrite
    python scripts/recordings_to_video.py --dry-run

输出示例: runs_real/<路径>/recording/cam_*/000001.jpg
       -> data/experiment/<路径>/recording/overview.mp4
按相同文件名（不含扩展名）配对，仅使用三路都存在的帧，数字帧号按数值排序。
固定帧率输出，默认 2 fps 对应当前录制配置；不使用时间戳还原暂停间隔。
OpenCV 拼接编码后调用 ffmpeg 转为 H.264/yuv420p，需安装带 libx264 的 ffmpeg。
"""
import argparse
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CAMERAS = ('cam_high', 'cam_left_wrist', 'cam_right_wrist')
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


def frame_key(stem):
    return tuple((0, int(part)) if part.isdigit() else (1, part)
                 for part in re.split(r'(\d+)', stem))


def collect_frames(folder):
    streams = []
    for camera in CAMERAS:
        frames = {}
        for path in sorted((folder / camera).iterdir()):
            if path.is_file() and path.suffix.lower() in EXTENSIONS:
                if path.stem in frames:
                    raise ValueError(f'同一帧有多个图片文件: {path}')
                frames[path.stem] = path
        streams.append(frames)
    shared = set(streams[0]).intersection(*streams[1:])
    omitted = [len(stream) - len(shared) for stream in streams]
    if any(omitted):
        print(f'  警告: 不完整帧不参与拼接，各路跳过图片数 {dict(zip(CAMERAS, omitted))}')
    return [tuple(stream[stem] for stream in streams) for stem in sorted(shared, key=frame_key)]


def write_video(frames, destination, fps):
    import cv2
    import numpy as np

    ffmpeg = shutil.which('ffmpeg')
    if ffmpeg is None:
        raise RuntimeError('未找到 ffmpeg，请安装带 libx264 编码器的 ffmpeg 并加入 PATH')
    def read(paths):
        images = [cv2.imread(str(path)) for path in paths]
        for path, image in zip(paths, images):
            if image is None:
                raise ValueError(f'无法读取图片: {path}')
        return images

    first = read(frames[0])
    shapes = [image.shape for image in first]
    if len({shape[0] for shape in shapes}) != 1:
        raise ValueError(f'三路图片高度不同，无法直接拼接: {shapes}')
    height, width = shapes[0][0], sum(shape[1] for shape in shapes)
    # mp4v 要求偶数宽高；奇数时在右侧/底部补一个黑像素，不裁切图像。
    size = (width + width % 2, height + height % 2)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.overview-', suffix='.mp4', dir=destination.parent)
    os.close(fd)
    temporary = Path(name)
    converted = None
    writer = None
    try:
        writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
        if not writer.isOpened():
            raise RuntimeError('无法打开 mp4v 视频编码器，请检查 OpenCV 安装')
        for index, paths in enumerate(frames):
            images = first if index == 0 else read(paths)
            if [image.shape for image in images] != shapes:
                raise ValueError(f'图片尺寸在第 {index + 1} 帧发生变化: {paths}')
            combined = np.concatenate(images, axis=1)
            if size != (width, height):
                combined = cv2.copyMakeBorder(combined, 0, height % 2, 0, width % 2,
                                              cv2.BORDER_CONSTANT, value=0)
            writer.write(combined)
        writer.release()
        writer = None
        if temporary.stat().st_size == 0:
            raise RuntimeError('视频编码结果为空')
        fd, name = tempfile.mkstemp(prefix='.overview-h264-', suffix='.mp4', dir=destination.parent)
        os.close(fd)
        converted = Path(name)
        result = subprocess.run(
            [ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin', '-y',
             '-i', str(temporary), '-map', '0:v:0', '-an',
             '-c:v', 'libx264', '-preset', 'medium', '-crf', '18',
             '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(converted)],
            capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f'ffmpeg H.264 转码失败: {result.stderr.strip()}')
        if converted.stat().st_size == 0:
            raise RuntimeError('ffmpeg H.264 转码结果为空')
        converted.replace(destination)
    finally:
        if writer is not None:
            writer.release()
        temporary.unlink(missing_ok=True)
        if converted is not None:
            converted.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', type=Path, default=ROOT / 'runs_real')
    parser.add_argument('--output', type=Path, default=ROOT / 'data/experiment')
    parser.add_argument('--fps', type=float, default=30.0, help='输出帧率，默认 2；调高会加速播放')
    parser.add_argument('--overwrite', action='store_true', help='重新生成已有视频')
    parser.add_argument('--dry-run', action='store_true', help='仅列出配对帧数和输出路径')
    args = parser.parse_args()
    if not math.isfinite(args.fps) or args.fps <= 0:
        parser.error('--fps 必须为正的有限数值')
    source, output = args.source.resolve(), args.output.resolve()
    if not source.is_dir():
        parser.error(f'源目录不存在: {source}')
    if output == source or source in output.parents:
        parser.error('输出目录不能位于源目录内')
    completed = skipped = failed = 0
    for folder, directories, _ in os.walk(source):
        if not all(camera in directories for camera in CAMERAS):
            continue
        folder = Path(folder)
        destination = output / folder.relative_to(source) / 'overview.mp4'
        if destination.exists() and not args.overwrite:
            print(f'跳过已有视频: {destination}')
            skipped += 1
            continue
        try:
            frames = collect_frames(folder)
            if not frames:
                print(f'跳过（无三路配对图片）: {folder}')
                skipped += 1
                continue
            print(f'{folder}\n  -> {destination} ({len(frames)} 帧, {args.fps:g} fps)', flush=True)
            if not args.dry_run:
                write_video(frames, destination, args.fps)
            completed += 1
        except Exception as error:
            print(f'失败: {folder}: {error}', file=sys.stderr)
            failed += 1
    print(f'{"计划" if args.dry_run else "完成"} {completed}，跳过 {skipped}，失败 {failed}')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
