#!/usr/bin/env python3
"""Export the plug_in_charger collection (raw, never modified) for two consumers.

    python robodojo/export_plug.py <raw_dataset_dir> <out_dir> --profile p1|p2 [options]

One builder, two profiles (``PROFILES``):

* ``p1`` = the existing deliver_plug.py delivery (plug spec v1): joints in the official
  arx_x5_sim zero (J1: left -pi/2, right +pi/2), only observation.state / action, LeRobot
  v3.0. Output is checked against the old tool's delivery (see tests/.../test_export_plug.py).
* ``p2`` = EXACT real-data spec v1 (~/Downloads/EXACT_realdata_spec/REALDATA_FORMAT.md):
  LeRobot v2.1, joints in the zero of the real controller (raw SDK angles, what EVA reads
  and sends), eef quaternions as xyzw, modality.json, README.md, success / quality /
  layout_id ... in episodes.jsonl, hardware stream, idle head / tail trimmed.

``--zero raw|sim`` overrides the profile's joint zero (eef poses are rotated consistently).
Only episodes annotated ``success`` are exported; p2 also needs quality ``green`` (camera
alignment <= 35 ms) unless ``--include-red`` (kept, but flagged red). Offline only. Run in the
conda env lerobot044 (lerobot==0.4.4, av, pyarrow, numpy, pillow); ffmpeg with libx264 is
needed when a video has to be cut.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deliver_plug as legacy  # noqa: E402  (reused: outcome, gripper, stats, v3.0 conversion)

FPS, PROMPT, CAMS, W, H = legacy.FPS, legacy.PROMPT, legacy.CAMS, legacy.W, legacy.H
ARM, GRIP, SRC_STATE, SRC_ACTION = legacy.ARM, legacy.GRIP, legacy.SRC_STATE, legacy.SRC_ACTION
NAMES = legacy.NAMES
EEF_NAMES_XYZW = [f"{arm}.{k}" for arm in ("left", "right") for k in ("x", "y", "z", "qx", "qy", "qz", "qw", "gripper")]
# arm index -> J1 offset (sim = raw + offset); the eef pose turns about the base z by the same angle
SIM_J1_OFFSET = {0: -np.pi / 2, 1: np.pi / 2}
# raw-zero software HOME (station.HOME_Q_DEG, degrees): an episode should end here (RoboDojo criterion)
HOME_Q_RAD = np.radians([[90.0, 0.2, 0.5, -3.2, 0.9, -1.1], [-90.0, 0.3, 0.3, -5.4, -1.5, -4.1]])
IDLE_TRIGGER_S, IDLE_KEEP_S = 2.0, 1.0     # spec: idle head / tail <= 2 s; longer ones are cut to 1 s
MOVE_EPS = 1e-3                            # same "moving" test as check_realdata.py (action, any dim)
MAX_SKEW_S = 0.035
# A red episode whose only problem is image_skew_exceeded inside its first / last RESCUE_EDGE_FRAMES frames
# is exported without those frames (the recorder trims contiguous bad edge frames itself, but a bad frame
# after a few good ones, e.g. frame 6 after frames 0-5, is not an edge and turns the whole episode red).
RESCUE_EDGE_FRAMES = 50
_SKEW_FRAMES = re.compile(r"on (\d+) frames \((\d+)-(\d+)\)")


@dataclasses.dataclass(frozen=True)
class Profile:
    name: str
    zero: str                 # "raw" | "sim"
    version: str              # "v21" | "v30"
    eef: bool                 # observation.eef / action.eef (xyzw) + capture_time columns
    hardware: bool            # meta/hardware/episode_XXXXXX.parquet
    require_green: bool       # quality must be green (else skipped unless --include-red)
    trim_idle: bool           # cut idle head / tail longer than IDLE_TRIGGER_S
    extras: bool              # operator / layout_id / quality ... in episodes.jsonl, modality.json, README.md


PROFILES = {
    "p1": Profile("p1", "sim", "v30", False, False, False, False, False),
    "p2": Profile("p2", "raw", "v21", True, True, True, True, True),
}


# ----------------------------------------------------------------------------- pure helpers
def apply_zero(values: np.ndarray, zero: str) -> np.ndarray:
    """Joint vectors (n, 14), raw zero in -> ``zero`` out."""
    out = np.array(values, dtype=np.float64, copy=True)
    if zero == "sim":
        out[:, 0] += SIM_J1_OFFSET[0]
        out[:, 7] += SIM_J1_OFFSET[1]
    elif zero != "raw":
        raise ValueError(f"zero must be raw or sim, got {zero!r}")
    return out


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of wxyz quaternions (n, 4)."""
    aw, ax, ay, az = a.T
    bw, bx, by, bz = b.T
    return np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], axis=1)


def eef_xyzw(eef_wxyz: np.ndarray, zero: str, gripper: np.ndarray | None = None) -> np.ndarray:
    """Raw eef (n, 16: per arm xyz, qw qx qy qz, gripper) -> (n, 16) with xyzw quaternions, poses expressed
    for ``zero`` (sim: the pose turns about the arm's base z by the J1 offset). ``gripper`` (n, 2) replaces
    the gripper entries (the measured / commanded value of the matching qpos column)."""
    out = np.empty_like(np.asarray(eef_wxyz, dtype=np.float64))
    for arm in (0, 1):
        s = np.asarray(eef_wxyz, dtype=np.float64)[:, arm * 8:arm * 8 + 8]
        pos, quat = s[:, :3].copy(), s[:, 3:7].copy()
        if zero == "sim":
            angle = SIM_J1_OFFSET[arm]
            c, sn = np.cos(angle), np.sin(angle)
            pos = np.stack([c * pos[:, 0] - sn * pos[:, 1], sn * pos[:, 0] + c * pos[:, 1], pos[:, 2]], axis=1)
            rz = np.tile([np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2)], (len(quat), 1))
            quat = quat_mul(rz, quat)
        out[:, arm * 8:arm * 8 + 3] = pos
        out[:, arm * 8 + 3:arm * 8 + 7] = quat[:, [1, 2, 3, 0]]
        out[:, arm * 8 + 7] = s[:, 7] if gripper is None else gripper[:, arm]
    return out


def idle_span(action: np.ndarray) -> tuple[int, int]:
    """(leading, trailing) frames without motion, by the EXACT checker's test (any action dim moves > 1e-3)."""
    moving = np.abs(np.diff(action, axis=0)).max(axis=1) > MOVE_EPS
    if not moving.any():
        return len(action), 0
    return int(np.argmax(moving)), int(np.argmax(moving[::-1]))


def idle_cut(action: np.ndarray) -> tuple[int, int]:
    """(first frame kept, one past the last kept): an idle head / tail longer than IDLE_TRIGGER_S is cut to IDLE_KEEP_S."""
    head, tail = idle_span(action)
    n, keep = len(action), int(IDLE_KEEP_S * FPS)
    start = max(0, head - keep) if head / FPS > IDLE_TRIGGER_S else 0
    end = n - max(0, tail - keep) if tail / FPS > IDLE_TRIGGER_S else n
    return start, end


def end_home_deviation(state_raw_zero: np.ndarray) -> float:
    """Largest joint distance (rad) of the last frame from the software HOME (raw zero)."""
    last = state_raw_zero[-1]
    return float(max(np.abs(last[:6] - HOME_Q_RAD[0]).max(), np.abs(last[7:13] - HOME_Q_RAD[1]).max()))


def skew_rescue(source: dict, n: int) -> tuple[int, int] | None:
    """(first frame kept, one past the last kept) that drops every camera-skew violation of a red episode,
    or None when the episode is not rescuable (other issue codes, no frame range, or violations in the middle)."""
    issues = source.get("quality_issues") or []
    if source.get("quality") != "red" or not issues:
        return None
    start, end = 0, n
    for issue in issues:
        if issue.get("code") != "image_skew_exceeded":
            return None
        match = _SKEW_FRAMES.search(str(issue.get("detail", "")))
        if match is None:
            return None
        first, last = int(match.group(2)), int(match.group(3))
        if last < RESCUE_EDGE_FRAMES:
            start = max(start, last + 1)
        elif first >= n - RESCUE_EDGE_FRAMES:
            end = min(end, first)
        else:
            return None
    return (start, end) if end - start > 0 else None


def annotation_extras(raw: Path, episode: int) -> dict:
    """labels / scores the operator typed in the console (kept in order, repeats included)."""
    path = raw / "meta" / "annotations" / f"episode_{episode:06d}.json"
    if not path.exists():
        return {}
    record = json.loads(path.read_text())
    return {key: record[key] for key in ("labels", "scores", "labels_text") if key in record}


def cut_video(ffmpeg: str, src: Path, dst: Path, start: int, end: int, source_frames: int) -> None:
    """Frames [start, end) of ``src`` as an h264 / yuv420p / 25 fps mp4 with constant 40 ms pts."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if start == 0 and end == source_frames:
        shutil.copyfile(src, dst)
        return
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(src),
                    "-vf", f"trim=start_frame={start}:end_frame={end},setpts=PTS-STARTPTS",
                    "-frames:v", str(end - start), "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-r", str(FPS), "-g", str(FPS), "-movflags", "+faststart", str(dst)], check=True)


def select(raw: Path, source: dict, profile: Profile, args) -> str | None:
    """None = export this episode, else the reason it is skipped."""
    i = int(source["episode_index"])
    if args.episodes is not None and i not in args.episodes:
        return "not in --episodes"
    verdict = legacy.outcome(raw, i)
    if verdict != "success":
        return verdict
    if profile.require_green and source.get("quality") != "green" and not args.include_red:
        rescue = None if getattr(args, "no_skew_rescue", False) else skew_rescue(source, int(source.get("length", 0)))
        if rescue is None:
            issues = ", ".join(sorted({q.get("code", "?") for q in source.get("quality_issues", [])})) or "quality not green"
            return f"quality {source.get('quality')} ({issues}); --include-red keeps it flagged"
    return None


# ----------------------------------------------------------------------------- builder
def build(raw: Path, out: Path, profile: Profile, args) -> list[dict]:
    zero = args.zero or profile.zero
    episodes = legacy.read_jsonl(raw / "meta" / "episodes.jsonl")
    layouts = dict(args.layouts or {})
    ffmpeg = args.ffmpeg or legacy.find_ffmpeg()
    delivered, total, report = [], 0, []
    for source in episodes:
        i = int(source["episode_index"])
        reason = select(raw, source, profile, args)
        if reason:
            report.append(f"skip episode {i}: {reason}")
            continue
        table = pq.read_table(raw / "data" / "chunk-000" / f"episode_{i:06d}.parquet")
        col = lambda name: np.asarray(table.column(name).to_pylist(), dtype=np.float64)  # noqa: E731
        state_raw, action_raw, capture = col(SRC_STATE), col(SRC_ACTION), col("capture_time")
        for column, values in legacy.measured_gripper(raw, i, capture, args.gripper_open, args.gripper_close).items():
            state_raw[:, column] = values
        n = len(state_raw)
        start, end = 0, n
        rescue = None
        if profile.require_green and source.get("quality") != "green" and not getattr(args, "no_skew_rescue", False):
            rescue = skew_rescue(source, n)
            if rescue is not None:
                start, end = rescue
        if profile.trim_idle:
            inner_start, inner_end = idle_cut(action_raw[start:end])
            start, end = start + inner_start, start + inner_end
        if args.trim_tail and not profile.trim_idle:
            end = legacy.still_end(apply_zero(state_raw, zero))
            if end < FPS:
                report.append(f"skip episode {i}: no still window to end on")
                continue
        keep = end - start
        if keep < 2 * FPS:
            report.append(f"skip episode {i}: only {keep / FPS:.1f} s left after trimming")
            continue
        k = len(delivered)
        sl = slice(start, end)
        state = apply_zero(state_raw[sl], zero).astype(np.float32)
        action = apply_zero(action_raw[sl], zero).astype(np.float32)
        frame = np.arange(keep, dtype=np.int64)
        columns = {
            "observation.state": pa.array(list(state), type=pa.list_(pa.float32())),
            "action": pa.array(list(action), type=pa.list_(pa.float32())),
            "timestamp": pa.array((frame / FPS).astype(np.float32), type=pa.float32()),
            "frame_index": pa.array(frame, type=pa.int64()),
            "episode_index": pa.array(np.full(keep, k, dtype=np.int64), type=pa.int64()),
            "index": pa.array(frame + total, type=pa.int64()),
            "task_index": pa.array(np.zeros(keep, dtype=np.int64), type=pa.int64()),
        }
        stats = {"observation.state": legacy.feature_stats(state), "action": legacy.feature_stats(action),
                 "timestamp": legacy.feature_stats(frame / FPS), "frame_index": legacy.feature_stats(frame),
                 "episode_index": legacy.feature_stats(np.full(keep, k)), "index": legacy.feature_stats(frame + total),
                 "task_index": legacy.feature_stats(np.zeros(keep))}
        if profile.eef:
            grip_state = state_raw[sl][:, [GRIP["left_arm"], GRIP["right_arm"]]]
            grip_action = action_raw[sl][:, [GRIP["left_arm"], GRIP["right_arm"]]]
            obs_eef = eef_xyzw(col("observations.state.eef")[sl], zero, grip_state).astype(np.float32)
            act_eef = eef_xyzw(col("action.eef")[sl], zero, grip_action).astype(np.float32)
            cap = capture[sl]
            columns["observation.eef"] = pa.array(list(obs_eef), type=pa.list_(pa.float32()))
            columns["action.eef"] = pa.array(list(act_eef), type=pa.list_(pa.float32()))
            columns["capture_time"] = pa.array(cap, type=pa.float64())
            stats.update({"observation.eef": legacy.feature_stats(obs_eef), "action.eef": legacy.feature_stats(act_eef),
                          "capture_time": legacy.feature_stats(cap)})
        data = out / "data" / "chunk-000" / f"episode_{k:06d}.parquet"
        data.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(columns), data)
        for cam in CAMS:
            src = raw / "videos" / "chunk-000" / cam / f"episode_{i:06d}.mp4"
            dst = out / "videos" / "chunk-000" / cam / f"episode_{k:06d}.mp4"
            cut_video(ffmpeg, src, dst, start, end, n)
            stats[cam] = legacy.video_stats(dst, keep)
        if profile.hardware:
            hw_src = raw / "meta" / "hardware" / f"episode_{i:06d}.parquet"
            if hw_src.exists():
                hw = pq.read_table(hw_src)
                t = np.asarray(hw.column("capture_time").to_pylist(), dtype=np.float64)
                inside = (t >= capture[start] - 0.05) & (t <= capture[end - 1] + 0.05)
                hw_dst = out / "meta" / "hardware" / f"episode_{k:06d}.parquet"
                hw_dst.parent.mkdir(parents=True, exist_ok=True)
                pq.write_table(hw.filter(pa.array(inside)), hw_dst)
        record = {"episode_index": k, "tasks": [PROMPT], "length": keep, "success": True,
                  "source_episode_index": i, "trimmed_tail_frames": n - end,
                  "alignment_image_max_skew_sec": source.get("alignment_image_max_skew_sec")}
        if profile.extras:
            skew = max((source.get("alignment_image_max_skew_sec") or {"x": 0}).values())
            record.update({
                "trimmed_head_frames": start,
                "quality": "green" if rescue is not None else source.get("quality"),
                "quality_issues": source.get("quality_issues", []),
                "operator": args.operator, "layout_id": layouts.get(i),
                "collected_at": source.get("started_at"), "session_id": source.get("session_id"),
                "joint_zero": zero, "max_camera_skew_sec": skew,
                "end_home_max_dev_rad": round(end_home_deviation(state_raw[sl]), 4)})
            record.update(annotation_extras(raw, i))
            if rescue is not None:
                # every exported frame passes the recorder's own per-frame test (<= 35 ms); the raw maximum
                # below belongs to the frames that were cut
                record["quality_rescue"] = {
                    "original_quality": "red", "dropped_head_frames": rescue[0], "dropped_tail_frames": n - rescue[1],
                    "reason": "image_skew_exceeded only at the edge of the episode"}
                record["alignment_image_max_skew_sec_raw"] = source.get("alignment_image_max_skew_sec")
                record["alignment_image_max_skew_sec"] = {
                    cam: MAX_SKEW_S for cam in (source.get("alignment_image_max_skew_sec") or {})}
                record["max_camera_skew_sec"] = MAX_SKEW_S
        record["stats"] = stats
        delivered.append(record)
        cut = f" (head -{start / FPS:.1f}s, tail -{(n - end) / FPS:.1f}s)" if keep < n else ""
        report.append(f"episode {i} -> {k}: {keep} frames{cut}")
        total += keep
    for line in report:
        print(line)
    if not delivered:
        raise SystemExit("no episode to export")
    write_meta(raw, out, profile, zero, delivered, total)
    return delivered


def write_meta(raw: Path, out: Path, profile: Profile, zero: str, delivered: list[dict], total: int) -> None:
    meta = out / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    video_info = {"video.height": H, "video.width": W, "video.codec": "h264", "video.pix_fmt": "yuv420p",
                  "video.is_depth_map": False, "video.fps": FPS, "video.channels": 3, "has_audio": False}
    features = {"observation.state": {"dtype": "float32", "shape": [14], "names": NAMES},
                "action": {"dtype": "float32", "shape": [14], "names": NAMES}}
    if profile.eef:
        features["observation.eef"] = {"dtype": "float32", "shape": [16], "names": EEF_NAMES_XYZW}
        features["action.eef"] = {"dtype": "float32", "shape": [16], "names": EEF_NAMES_XYZW}
        features["capture_time"] = {"dtype": "float64", "shape": [1], "names": None}
    features.update({cam: {"dtype": "video", "shape": [H, W, 3], "names": ["height", "width", "channels"], "info": video_info}
                     for cam in CAMS})
    features.update({"timestamp": {"dtype": "float32", "shape": [1], "names": None},
                     "frame_index": {"dtype": "int64", "shape": [1], "names": None},
                     "episode_index": {"dtype": "int64", "shape": [1], "names": None},
                     "index": {"dtype": "int64", "shape": [1], "names": None},
                     "task_index": {"dtype": "int64", "shape": [1], "names": None}})
    info = {"codebase_version": "v2.1", "robot_type": "arx_x5", "total_episodes": len(delivered), "total_frames": total,
            "total_tasks": 1, "total_videos": len(delivered) * len(CAMS), "total_chunks": 1, "chunks_size": 1000, "fps": FPS,
            "splits": {"train": f"0:{len(delivered)}"},
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
            "features": features}
    (meta / "info.json").write_text(json.dumps(info, indent=4))
    (meta / "tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": PROMPT}) + "\n")
    (meta / "episodes.jsonl").write_text("".join(json.dumps({k: v for k, v in e.items() if k != "stats"}) + "\n" for e in delivered))
    (meta / "episodes_stats.jsonl").write_text("".join(
        json.dumps({"episode_index": e["episode_index"], "stats": e["stats"]}) + "\n" for e in delivered))
    if profile.extras:
        spec = Path.home() / "Downloads" / "EXACT_realdata_spec" / "modality.json"
        modality = json.loads(spec.read_text()) if spec.exists() else MODALITY
        (meta / "modality.json").write_text(json.dumps(modality, indent=2))
        (out / "README.md").write_text(readme(raw, zero, delivered))


MODALITY = {
    "state": {"left_arm": {"start": 0, "end": 6}, "left_gripper": {"start": 6, "end": 7},
              "right_arm": {"start": 7, "end": 13}, "right_gripper": {"start": 13, "end": 14}},
    "action": {"left_arm": {"start": 0, "end": 6}, "left_gripper": {"start": 6, "end": 7},
               "right_arm": {"start": 7, "end": 13}, "right_gripper": {"start": 13, "end": 14}},
    "video": {cam.split(".")[-1]: {"original_key": cam} for cam in CAMS},
    "annotation": {"human.task_description": {"original_key": "task_index"}},
}


def readme(raw: Path, zero: str, delivered: list[dict]) -> str:
    dates = sorted(e["collected_at"] for e in delivered if e.get("collected_at"))
    zero_text = (
        "**raw(真机控制器零位)**:关节值就是 ARX X5 SDK 读回和接收的原始关节角(电机编码器零点不变),EVA 硬件节点和 "
        "部署端读回/下发的都是这一套。HOME 为软件零位:左臂 J1=+90°,右臂 J1=-90°(各基座相对工位转 ∓90°,J1=±90° 才朝前),"
        "其余关节左 (0.2, 0.5, -3.2, 0.9, -1.1)°、右 (0.3, 0.3, -5.4, -1.5, -4.1)°。"
        if zero == "raw" else
        "**sim(官方 arx_x5_sim 零位)**:相对真机原始关节角,左臂 J1 减 π/2、右臂 J1 加 π/2,J2~J6 不变;eef 位姿已绕各自基座 z 轴转同样的角度。"
        "与真机控制器读回的值**不同**,部署前必须换回(real = sim + [π/2 左 J1, -π/2 右 J1])。")
    few_note = "- 数据量低于规格的 ≥50 条,仅用于联调。\n" if len(delivered) < 50 else ""
    return f"""# ARX X5 双臂 Plug In Charger 真机数据

任务:`{PROMPT}`  ·  robot_type `arx_x5`  ·  25 fps  ·  {len(delivered)} 条成功 episode(见 `meta/episodes.jsonl`)。
由 `robodojo/export_plug.py --profile p2` 从原始采集(`raw/`,只读不改)导出,规格 EXACT 真机数据格式 v1。

## 采集
- 采集日期:{dates[0] if dates else '?'} ~ {dates[-1] if dates else '?'}(每条的 `collected_at`、`session_id`)。
- 机器:双臂 ARX X5 2023 款(SDK type 0,单轨二指夹爪),左臂 can1、右臂 can3。标定日期:**未记录(待补)**。
- 遥操作:PICO(WebXR)手柄,握把授权,位置/姿态相对增量,IK 求关节;硬件节点观测与动作 30 Hz,按 25 Hz 对齐后写入。
- 相机(640×480,三路 RGB,均正立、不旋转):`cam_high` Orbbec Gemini 335L `CP28563000VV`(在两臂基座中间的正上方、离桌面约 0.60 m,朝前向下约 60° 看工作台,和机器人朝向相同,画面左侧是机器人左侧;与 RoboDojo 仿真的头部相机基本一致);
  `cam_left_wrist` RealSense D435 `261922074923`;`cam_right_wrist` RealSense D435i `243522074886`。腕部相机水平偏置安装,使彩色画面左右居中,两根夹爪指分别在画面左右两侧。安装位置照片:**未提供(待补)**。

## 数值约定
- 关节角单位弧度,顺序 `left.j0..j5, left.gripper, right.j0..j5, right.gripper`。
- 关节零位:{zero_text}
- 夹爪:归一化 0..1,state 与 action 同一尺度。**1 = 张开,0 = 闭合**(SDK 夹爪位置 4.0 -> 1.0,0.0 -> 0.0)。
  action 是遥操作的开合指令(几乎只取 0/1);state 是 SDK 实测位置按同一标定归一化,逐帧插值到 capture_time。
- `observation.eef` / `action.eef`:每臂 `x y z qx qy qz qw gripper`(四元数 **xyzw**,位姿在各自基座系,link6),与 `names` 一致。
- `action` 为时刻 t 下发的**绝对**关节目标;`action` 平均领先 `observation.state` 约 4 帧(160 ms)。
- 首尾静止段超过 2 s 的已裁到 1 s(`trimmed_head_frames` / `trimmed_tail_frames`)。每条的 `end_home_max_dev_rad` 是结尾与 HOME 的最大关节偏差(rad)。

## 质量与筛选
- 只导出标注为成功的 episode;相机对齐(三路与对齐网格偏差 ≤ 35 ms)为 green 才进入训练集,其余在 `quality` 标 red。
- 只在开头或结尾 2 s 内有相机偏差的 red episode,导出时裁掉不合格的帧后保留(`quality_rescue` 记录裁掉的帧数和原质量,
  原始偏差在 `alignment_image_max_skew_sec_raw`);保留下来的每一帧都满足 ≤ 35 ms。中间有偏差的仍然排除。
- 每条的 `labels` / `scores` 是操作员在控制台输入的分数/标签,按输入顺序、重复项保留。
- 每条的 `layout_id`、`operator` 来自导出命令的参数;**未提供时为 null**。

## 已知问题
{few_note}- 部分 episode 中左臂手腕关节(J4/J5/J6)会贴近命令限位(限位内缩 5°),此时命令抖动变大,见 `check_realdata.py` 的 `action.pinned`。
"""


def episode_ids(raw: Path) -> list[int]:
    """Raw episodes that are saved right now (their parquet exists)."""
    return sorted(int(m.group(1)) for p in (raw / "data" / "chunk-000").glob("episode_*.parquet")
                  if (m := re.fullmatch(r"episode_(\d{6})\.parquet", p.name)))


def raw_fingerprint(raw: Path, episodes: set[int] | None = None) -> dict:
    """sha256 over the files of the raw dataset (parquet / json hashed, mp4 by size) so an export can prove which
    untouched raw it came from. With ``episodes`` only the files of those episodes count (data, videos, hardware
    stream, annotation): collection may go on while an export runs, new episodes and the global meta files
    (episodes.jsonl, info.json, stats) then change without touching what is being exported."""
    import hashlib

    digest, files, size = hashlib.sha256(), 0, 0
    for path in sorted(p for p in raw.rglob("*") if p.is_file()):
        rel = path.relative_to(raw).as_posix()
        if episodes is not None:
            match = re.search(r"episode_(\d{6})", rel)
            if match is None or int(match.group(1)) not in episodes:
                continue
        digest.update(rel.encode())
        digest.update(str(path.stat().st_size).encode())
        if path.suffix != ".mp4":
            digest.update(hashlib.sha256(path.read_bytes()).digest())
        files += 1
        size += path.stat().st_size
    out = {"sha256": digest.hexdigest(), "files": files, "bytes": size}
    if episodes is not None:
        out["scope_episodes"] = sorted(episodes)
    return out


def refuse_inside(out: Path, raw: Path) -> None:
    if out == raw or raw in out.parents or out in raw.parents:
        raise SystemExit(f"refusing: {out} and the raw dataset {raw} overlap (raw is never written to)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--profile", choices=sorted(PROFILES), required=True)
    ap.add_argument("--zero", choices=["raw", "sim"], default=None, help="override the profile's joint zero")
    ap.add_argument("--episodes", type=lambda v: {int(x) for x in v.split(",") if x.strip()}, default=None)
    ap.add_argument("--include-red", action="store_true", help="p2: keep quality-red episodes (flagged red)")
    ap.add_argument("--no-skew-rescue", action="store_true",
                    help="p2: do not rescue red episodes whose only issue is camera skew in the first / last 2 s")
    ap.add_argument("--trim-tail", action="store_true", help="p1: end each episode on its last still window")
    ap.add_argument("--operator", default=None)
    ap.add_argument("--layouts", type=lambda v: {int(a): b for a, b in (p.split("=", 1) for p in v.split(",") if p)},
                    default=None, help="raw episode -> layout id, e.g. 3=A,5=B")
    ap.add_argument("--gripper-open", type=float, default=4.0)
    ap.add_argument("--gripper-close", type=float, default=0.0)
    ap.add_argument("--ffmpeg", default="")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    profile = PROFILES[args.profile]
    raw, out = args.raw.resolve(), args.out.resolve()
    refuse_inside(out, raw)
    scope = set(episode_ids(raw))  # what exists now: later episodes (collection goes on) are not this export's business
    before = raw_fingerprint(raw, scope)
    if out.exists():
        if not args.force:
            raise SystemExit(f"{out} exists (use --force to replace it)")
        shutil.rmtree(out)
    delivered = build(raw, out, profile, args)
    if profile.version == "v30":
        legacy.convert_v30(out)
        legacy.add_success(out, delivered)
    after = raw_fingerprint(raw, scope)
    if after != before:
        shutil.rmtree(out, ignore_errors=True)
        raise SystemExit("files of the exported raw episodes changed while exporting (raw must stay read only): "
                         "the half-written export was deleted")
    (out / "export_manifest.json").write_text(json.dumps(
        {"profile": profile.name, "joint_zero": args.zero or profile.zero, "format": profile.version,
         "source": str(raw), "raw_fingerprint": after,
         "episodes": [e["source_episode_index"] for e in delivered]}, indent=2))
    print(f"export written: {out} ({len(delivered)} episodes, profile {profile.name}, zero {args.zero or profile.zero})")


if __name__ == "__main__":
    sys.exit(main())
