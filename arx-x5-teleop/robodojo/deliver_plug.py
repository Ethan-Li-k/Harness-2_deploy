#!/usr/bin/env python3
"""Build a plug_in_charger delivery (spec v1, lzk5090:/lizekai/RSIws/data/real/_spec/
validate_plug_delivery.py) from a Robodojo collection dataset. Offline only.

    python robodojo/deliver_plug.py <raw_dataset_dir> <out_dir> [--episodes 3,4] [--trim-tail] [--force]

Run it in the conda env lerobot044 (lerobot==0.4.4, av, pyarrow, numpy, pillow): the
v2.1 -> v3.0 step is lerobot's own converter. Steps:
1. episodes: only those annotated outcome "success" (meta/annotations, or the old
   boolean success); others are listed and skipped.
2. joints to the official arx_x5_sim zero: Robodojo HOME has J1 = +90 deg (left) /
   -90 deg (right) because each base is turned -90 / +90 deg; in the simulation J1 = 0
   faces the front. official = real - [pi/2 left J1, -pi/2 right J1]; J2-J6 unchanged
   (same URDF, same encoder zero). Applied to state and action.
3. gripper state: the measured position from meta/hardware/episode_*.parquet
   (gripper_pos_sdk, 30 Hz), normalised with the open/close calibration and
   interpolated onto each frame's capture_time. Episodes recorded before 2026-11-06
   stored the command as state (spec check gripper.echo). The action stays the command.
4. --trim-tail: cut the frames after the last still window (spec: the last 10 frames
   within 0.05 rad), so an episode that ended while the arms still moved can be kept.
   The LAST frame then needs the visual check (charger fully inserted).
5. LeRobot v2.1 (observation.state / action float32[14], the three cameras), then
   lerobot's convert_dataset_v21_to_v30, then success=true into meta/episodes.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

FPS = 25
PROMPT = "Plug the charger into the power strip."
CAMS = ("observation.images.cam_high", "observation.images.cam_left_wrist", "observation.images.cam_right_wrist")
W, H = 640, 480
NAMES = [f"left.j{i}" for i in range(6)] + ["left.gripper"] + [f"right.j{i}" for i in range(6)] + ["right.gripper"]
ARM = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
GRIP = {"left_arm": 6, "right_arm": 13}
J1_OFFSET = np.zeros(14)
J1_OFFSET[0], J1_OFFSET[7] = -np.pi / 2, np.pi / 2  # real -> official
TAIL_FRAMES, TAIL_RANGE = 10, 0.05
SRC_STATE, SRC_ACTION = "observations.state.qpos", "action.qpos"


def find_ffmpeg() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    for path in sorted(Path.home().glob("anaconda3/envs/*/lib/python3*/site-packages/imageio_ffmpeg/binaries/ffmpeg-*")):
        return str(path)
    raise SystemExit("ffmpeg not found (needs libx264): pass --ffmpeg")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def outcome(raw: Path, episode: int) -> str:
    path = raw / "meta" / "annotations" / f"episode_{episode:06d}.json"
    if not path.exists():
        return "unannotated"
    record = json.loads(path.read_text())
    if record.get("outcome") in ("success", "failure", "invalid"):
        return record["outcome"]
    if isinstance(record.get("success"), bool):
        return "success" if record["success"] else "failure"
    return "unannotated"


def still_end(state: np.ndarray) -> int:
    """Number of frames to keep so that the last TAIL_FRAMES are within TAIL_RANGE."""
    for end in range(len(state), TAIL_FRAMES - 1, -1):
        window = state[end - TAIL_FRAMES:end][:, ARM]
        if (window.max(0) - window.min(0)).max() <= TAIL_RANGE:
            return end
    return 0


def measured_gripper(raw: Path, episode: int, capture_time: np.ndarray, open_pos: float, close_pos: float) -> dict[int, np.ndarray]:
    path = raw / "meta" / "hardware" / f"episode_{episode:06d}.parquet"
    if not path.exists():
        return {}
    table = pq.read_table(path)
    t = np.asarray(table.column("capture_time").to_pylist(), dtype=np.float64)
    out = {}
    for arm, column in GRIP.items():
        name = f"{arm}.gripper_pos_sdk"
        if name not in table.column_names:
            continue
        values = table.column(name).to_pylist()
        keep = [i for i, v in enumerate(values) if v is not None and np.isfinite(np.asarray(v, float)).all()]
        if len(keep) < 2:
            continue
        sdk = np.asarray([np.asarray(values[i], float).reshape(-1)[0] for i in keep])
        scalar = np.clip((sdk - close_pos) / (open_pos - close_pos), 0.0, 1.0)
        out[column] = np.interp(capture_time, t[keep], scalar).astype(np.float32)
    return out


def feature_stats(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    return {"min": values.min(0).tolist(), "max": values.max(0).tolist(), "mean": values.mean(0).tolist(),
            "std": values.std(0).tolist(), "count": [int(len(values))]}


def video_stats(path: Path, frames: int, samples: int = 40) -> dict:
    import av
    picks = set(np.linspace(0, frames - 1, min(samples, frames)).astype(int).tolist())
    images = []
    with av.open(str(path)) as f:
        for k, frame in enumerate(f.decode(video=0)):
            if k >= frames:
                break
            if k in picks:
                images.append(frame.to_ndarray(format="rgb24")[::4, ::4].astype(np.float64) / 255.0)
    stack = np.stack(images)  # n, h, w, 3
    per = lambda fn: [[[float(v)]] for v in fn(stack, axis=(0, 1, 2))]  # noqa: E731
    return {"min": per(np.min), "max": per(np.max), "mean": per(np.mean), "std": per(np.std), "count": [len(images)]}


def write_video(ffmpeg: str, src: Path, dst: Path, frames: int, source_frames: int) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if frames == source_frames:
        shutil.copyfile(src, dst)
        return
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(src), "-frames:v", str(frames), "-an",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", str(FPS), "-g", str(FPS),
                    "-movflags", "+faststart", str(dst)], check=True)


def build_v21(raw: Path, out: Path, args) -> list[dict]:
    episodes = read_jsonl(raw / "meta" / "episodes.jsonl")
    delivered, total, report = [], 0, []
    ffmpeg = args.ffmpeg or find_ffmpeg()
    for source in episodes:
        i = int(source["episode_index"])
        if getattr(args, "episodes", None) is not None and i not in args.episodes:
            report.append(f"skip episode {i}: not in --episodes")
            continue
        verdict = outcome(raw, i)
        if verdict != "success":
            report.append(f"skip episode {i}: {verdict}")
            continue
        table = pq.read_table(raw / "data" / "chunk-000" / f"episode_{i:06d}.parquet")
        state = np.asarray(table.column(SRC_STATE).to_pylist(), dtype=np.float64) + J1_OFFSET
        action = np.asarray(table.column(SRC_ACTION).to_pylist(), dtype=np.float64) + J1_OFFSET
        capture = np.asarray(table.column("capture_time").to_pylist(), dtype=np.float64)
        for column, values in measured_gripper(raw, i, capture, args.gripper_open, args.gripper_close).items():
            state[:, column] = values
        n = len(state)
        keep = n
        if args.trim_tail:
            keep = still_end(state)
            if keep < FPS:
                report.append(f"skip episode {i}: no still window to end on")
                continue
        k = len(delivered)
        state, action = state[:keep].astype(np.float32), action[:keep].astype(np.float32)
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
        data = out / "data" / "chunk-000" / f"episode_{k:06d}.parquet"
        data.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(columns), data)
        stats = {"observation.state": feature_stats(state), "action": feature_stats(action),
                 "timestamp": feature_stats(frame / FPS), "frame_index": feature_stats(frame),
                 "episode_index": feature_stats(np.full(keep, k)), "index": feature_stats(frame + total),
                 "task_index": feature_stats(np.zeros(keep))}
        for cam in CAMS:
            src = raw / "videos" / "chunk-000" / cam / f"episode_{i:06d}.mp4"
            dst = out / "videos" / "chunk-000" / cam / f"episode_{k:06d}.mp4"
            write_video(ffmpeg, src, dst, keep, n)
            stats[cam] = video_stats(dst, keep)
        delivered.append({"episode_index": k, "tasks": [PROMPT], "length": keep, "success": True,
                          "source_episode_index": i, "trimmed_tail_frames": n - keep,
                          "alignment_image_max_skew_sec": source.get("alignment_image_max_skew_sec"),
                          "stats": stats})
        report.append(f"episode {i} -> {k}: {keep} frames" + (f" (tail trimmed {n - keep} frames = {(n - keep) / FPS:.2f} s)" if keep < n else ""))
        total += keep
    for line in report:
        print(line)
    if not delivered:
        raise SystemExit("no successful episode to deliver")
    meta = out / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    video_info = {"video.height": H, "video.width": W, "video.codec": "h264", "video.pix_fmt": "yuv420p",
                  "video.is_depth_map": False, "video.fps": FPS, "video.channels": 3, "has_audio": False}
    features = {
        "observation.state": {"dtype": "float32", "shape": [14], "names": NAMES},
        "action": {"dtype": "float32", "shape": [14], "names": NAMES},
        **{cam: {"dtype": "video", "shape": [H, W, 3], "names": ["height", "width", "channels"], "info": video_info} for cam in CAMS},
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
    }
    info = {"codebase_version": "v2.1", "robot_type": "arx_x5", "total_episodes": len(delivered), "total_frames": total,
            "total_tasks": 1, "total_videos": len(delivered) * len(CAMS), "total_chunks": 1, "chunks_size": 1000, "fps": FPS,
            "splits": {"train": f"0:{len(delivered)}"},
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
            "features": features}
    (meta / "info.json").write_text(json.dumps(info, indent=4))
    (meta / "tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": PROMPT}) + "\n")
    (meta / "episodes.jsonl").write_text("".join(json.dumps({k: v for k, v in e.items() if k != "stats"}) + "\n" for e in delivered))
    (meta / "episodes_stats.jsonl").write_text("".join(json.dumps({"episode_index": e["episode_index"], "stats": e["stats"]}) + "\n" for e in delivered))
    return delivered


def convert_v30(out: Path) -> None:
    """lerobot's own v2.1 -> v3.0 converter. It works on <root>/<repo_id> and leaves the
    v2.1 copy next to it as <repo_id>_old; the v3.0 result is moved to ``out``."""
    import os
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from lerobot.datasets.v30.convert_dataset_v21_to_v30 import convert_dataset

    work = out.parent / f".{out.name}.convert"
    if work.exists():
        shutil.rmtree(work)
    (work / "local").mkdir(parents=True)
    shutil.move(str(out), str(work / "local" / "plug_delivery"))
    convert_dataset(repo_id="local/plug_delivery", root=str(work), push_to_hub=False)
    shutil.move(str(work / "local" / "plug_delivery"), str(out))
    shutil.rmtree(work)


def add_success(out: Path, delivered: list[dict]) -> None:
    """meta/episodes must carry a boolean success (spec episode.success)."""
    by_index = {e["episode_index"]: e for e in delivered}
    for path in sorted((out / "meta" / "episodes").glob("chunk-*/file-*.parquet")):
        table = pq.read_table(path)
        rows = table.column("episode_index").to_pylist()
        for name, values in (("success", [True for _ in rows]),
                             ("source_episode_index", [by_index[r]["source_episode_index"] for r in rows]),
                             ("trimmed_tail_frames", [by_index[r]["trimmed_tail_frames"] for r in rows])):
            if name in table.column_names:
                table = table.drop([name])
            table = table.append_column(name, pa.array(values))
        pq.write_table(table, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw", type=Path, help="collection dataset dir holding data/, videos/, meta/")
    ap.add_argument("out", type=Path)
    ap.add_argument("--trim-tail", action="store_true", help="end each episode on its last still window")
    ap.add_argument("--gripper-open", type=float, default=4.0, help="SDK gripper position of EVA 1.0 (GRIPPER_OPEN_POS)")
    ap.add_argument("--gripper-close", type=float, default=0.0, help="SDK gripper position of EVA 0.0 (GRIPPER_CLOSE_POS)")
    ap.add_argument("--ffmpeg", default="", help="ffmpeg with libx264 (default: PATH or an imageio_ffmpeg binary)")
    ap.add_argument("--force", action="store_true", help="replace an existing out dir")
    ap.add_argument("--episodes", type=lambda v: {int(x) for x in v.split(",") if x.strip()}, default=None,
                    help="only these raw episode indices, e.g. 3,4,5 (still only success-annotated ones); "
                         "use it to leave out episodes recorded before the 2026-11-06 tail-loss fix")
    args = ap.parse_args()
    raw, out = args.raw.resolve(), args.out.resolve()
    if out.exists():
        if not args.force:
            raise SystemExit(f"{out} exists (use --force to replace it)")
        shutil.rmtree(out)
    delivered = build_v21(raw, out, args)
    convert_v30(out)
    add_success(out, delivered)
    print(f"delivery written: {out} ({len(delivered)} episodes)")


if __name__ == "__main__":
    sys.exit(main())
