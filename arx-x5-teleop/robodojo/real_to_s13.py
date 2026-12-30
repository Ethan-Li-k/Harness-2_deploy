"""Real plug_in_charger teleop episodes (raw collection, never modified) -> s13 student training npz
(the format of plug-native-teacher-20261104/src/student/train_student.py: images / states / actions / stage / success).

    python robodojo/real_to_s13.py <raw dir> <out dir> [--stride 3] [--idle-keep 4] [--tail 50]
                                   [--episodes 0-65,70] [--skip-red] [--workers 2]

Per episode (user 2026-11-10):

* stages from the gripper commands / measured openings / link6 poses only, the deploy-only rules of plug_tools.py
  with the real gripper (holding = commanded closed and measured opening in 0.12..0.7; the charger reads ~0.42),
  except S2, which ends when the receiving hand starts to move (> 2 cm): the sim rule (giver < 3 mm/step) fires
  within 0.3 s at teleop speed. Codes as in sim: S1 grasp+lift 0, S2 carry 1, S3 handover 2, S4/S5 align+insert 3,
  S6 release+home 5 (relocate R = 6 does not occur: every real episode so far is a right-to-left handover);
* the teleop pauses go: a run of frames where no action dim moves (> 1e-3, the checker's test), no measured gripper
  moves (> 5e-3) and no fingertip moves (> 1 mm/frame) keeps only its first --idle-keep frames;
* then every --stride-th remaining frame (3, user 2026-11-10: closest to the sim teacher of the strides tried; S1-S3 joint
  step median 0.015-0.017 rad vs sim 0.042-0.055, stride 2 gave 0.010-0.011; teleop is 7-10x slower than the teacher);
* frames up to the end of S3 plus --tail kept frames (the label chunk of the last S3 frames is real motion, not a
  repeated last action); train with ``dir@3`` so only S1-S3 frames are sampled;
* joints in the official arx_x5_sim zero (export_plug.apply_zero: left J1 - pi/2, right J1 + pi/2), grippers
  normalised 0..1 (1 = open), images letterboxed to 224 exactly as plug_tools.letterbox224;
* the state gripper is the previous kept frame's gripper command kept within +-0.2 of the measured opening, as in
  the sim (obs_manager: the state carries the clamped last command, gripper_eps 0.2; plug-real-collect-format.md
  "state 夹爪 = 上一步指令"); the measured opening is kept as ``grip_measured`` (2026-11-10 fix: before, the
  state carried the measured opening);
* annotation scores = stage scores (grasp / 2, handover / 3, align+insert / 5). An episode whose grasp and handover
  scores are full goes to <out>/full/, otherwise to <out>/partial/; train_student.py --weights sets the mix.
  Unannotated and invalid episodes, and episodes whose S3 never completes, are skipped (see manifest.jsonl).

Video decoding is CPU heavy: like export_all.sh it refuses while the hardware node or EVA runs (FORCE_LIVE=1 to
override) and runs at nice 19. Offline only. Env: lerobot044 (numpy, pandas, pyarrow, av, pillow).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_plug import apply_zero  # noqa: E402

FPS = 25.0
CAMS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
GRIP = {"L": 6, "R": 13}
# real workstation frame (x forward, y left, z up, origin between the bases): each base turned by J1 HOME
BASE_YAW = {"L": -np.pi / 2, "R": np.pi / 2}
BASE_XYZ = {"L": np.array([0.0, 0.3, 0.0]), "R": np.array([0.0, -0.3, 0.0])}
TCP_OFFSET = 0.13  # fingertip along link6 x (CLAUDE.md)
HOLD_RANGE = (0.12, 0.7)
GRIP_STATE_BAND = 0.2  # sim gripper_eps
STAGE_CODE = dict(S1=0, S2=1, S3=2, S45=3, S6=5)
MOVE_EPS = 1e-3
GRIP_EPS = 5e-3
TCP_STILL_M = 1e-3
LIVE = "examples/hardware/arx_x5/node.py|/bin/eva --config"


# ------------------------------------------------------------------ geometry and segmentation
def quat_matrix(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def fingertips(eef: np.ndarray) -> dict[str, np.ndarray]:
    """(T, 16) observations.state.eef (per arm x y z qw qx qy qz gripper, own base frame) -> fingertips (T, 3)
    per arm in the workstation frame."""
    out = {}
    for arm, o in (("L", 0), ("R", 8)):
        c, s = np.cos(BASE_YAW[arm]), np.sin(BASE_YAW[arm])
        rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        pts = np.empty((len(eef), 3))
        for t, e in enumerate(eef):
            pts[t] = rz @ (np.asarray(e[o:o + 3]) + quat_matrix(e[o + 3:o + 7])[:, 0] * TCP_OFFSET) + BASE_XYZ[arm]
        out[arm] = pts
    return out


def sustained(mask: np.ndarray, n: int) -> int | None:
    """First index where ``mask`` holds for ``n`` consecutive frames."""
    run = 0
    for t, m in enumerate(mask):
        run = run + 1 if m else 0
        if run >= n:
            return t - n + 1
    return None


def segment(state: np.ndarray, action: np.ndarray, tips: dict[str, np.ndarray]) -> dict:
    """Stage boundaries (frame indices into the episode). kind: handover | relocate_or_drop | no_grasp."""
    hold = {k: (action[:, g] < 0.5) & (state[:, g] > HOLD_RANGE[0]) & (state[:, g] < HOLD_RANGE[1]) for k, g in GRIP.items()}
    opened = {k: (action[:, g] > 0.5) & (state[:, g] > 0.9) for k, g in GRIP.items()}
    starts = [(t, k) for k in GRIP if (t := sustained(hold[k], 10)) is not None]
    if not starts:
        return dict(kind="no_grasp")
    t_hold, giver = min(starts)
    recv = "L" if giver == "R" else "R"
    moved = np.maximum(np.linalg.norm(tips["L"] - tips["L"][0], axis=1), np.linalg.norm(tips["R"] - tips["R"][0], axis=1))
    seg = dict(kind="", giver=giver, t0=int(np.argmax(moved > 0.01)), t_hold=t_hold)
    lift = sustained(hold[giver][t_hold:] & (tips[giver][t_hold:, 2] - tips[giver][t_hold, 2] >= 0.03), 5)
    b = sustained(hold[recv][t_hold:], 10)
    rel = sustained(~hold[giver][t_hold:] & (action[t_hold:, GRIP[giver]] > 0.5), 10)
    if b is None or (rel is not None and rel < b):
        seg["kind"] = "relocate_or_drop" if rel is not None else "single_arm"
        return seg
    seg["kind"] = "handover"
    if lift is None:
        return seg
    t1 = t_hold + lift + 4
    recv_moved = sustained(np.linalg.norm(tips[recv][t1:] - tips[recv][t1], axis=1) > 0.02, 1)
    t2 = t1 + (recv_moved if recv_moved is not None else 0)
    apart = np.linalg.norm(tips[giver] - tips[recv], axis=1) > 0.10
    s3 = sustained(hold[recv][t2:] & opened[giver][t2:] & apart[t2:], 10)
    seg.update(t1=t1, t2=t2)
    if s3 is None:
        return seg
    t3 = t2 + s3 + 9
    released = sustained(opened[recv][t3:], 10)
    seg.update(t3=t3, t45=None if released is None else t3 + released)
    return seg


def stage_codes(n: int, seg: dict) -> np.ndarray:
    codes = np.full(n, STAGE_CODE["S1"], np.int8)
    for key, name in (("t1", "S2"), ("t2", "S3"), ("t3", "S45"), ("t45", "S6")):
        if seg.get(key) is not None:
            codes[seg[key]:] = STAGE_CODE[name]
    return codes


def keep_frames(state: np.ndarray, action: np.ndarray, tips: dict[str, np.ndarray], start: int, end: int,
                idle_keep: int, stride: int) -> np.ndarray:
    """Frame indices in [start, end): pauses cut to their first ``idle_keep`` frames, then every ``stride``-th."""
    act_step = np.r_[np.inf, np.abs(np.diff(action, axis=0)).max(axis=1)]
    grip_step = np.r_[np.inf, np.abs(np.diff(state[:, [6, 13]], axis=0)).max(axis=1)]
    tip_step = np.r_[np.inf, np.maximum(*(np.linalg.norm(np.diff(tips[k], axis=0), axis=1) for k in ("L", "R")))]
    idle = (act_step <= MOVE_EPS) & (grip_step <= GRIP_EPS) & (tip_step <= TCP_STILL_M)
    keep, run = [], 0
    for t in range(start, end):
        run = run + 1 if idle[t] else 0
        if run <= idle_keep:
            keep.append(t)
    return np.asarray(keep[::stride], np.int64)


# ------------------------------------------------------------------ images
def student_states(state_raw: np.ndarray, action_raw: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """States at ``frames``; grippers = the previous kept frame's command within +-0.2 of the measured opening."""
    states = state_raw[frames].copy()
    prev = np.r_[max(frames[0] - 1, 0), frames[:-1]]
    for g in GRIP.values():
        meas = state_raw[frames, g]
        states[:, g] = np.clip(action_raw[prev, g], meas - GRIP_STATE_BAND, meas + GRIP_STATE_BAND)
    return states


def letterbox224(frame: np.ndarray) -> np.ndarray:
    """Same as plug_tools.letterbox224 (PIL bilinear, centred, black bars)."""
    from PIL import Image
    h, w = frame.shape[:2]
    r = max(w / 224, h / 224)
    nh, nw = int(h / r), int(w / r)
    small = np.asarray(Image.fromarray(frame).resize((nw, nh), Image.BILINEAR), np.uint8)
    out = np.zeros((224, 224, 3), np.uint8)
    top, left = (224 - nh) // 2, (224 - nw) // 2
    out[top:top + nh, left:left + nw] = small
    return out


def decode(video: Path, frames: np.ndarray) -> np.ndarray:
    """Letterboxed RGB frames at the given indices (decoding stops after the last one)."""
    import av
    want = {int(f): i for i, f in enumerate(frames)}
    out = np.zeros((len(frames), 224, 224, 3), np.uint8)
    last, got = int(frames.max()), 0
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        for i, frame in enumerate(container.decode(stream)):
            if i in want:
                out[want[i]] = letterbox224(frame.to_ndarray(format="rgb24"))
                got += 1
            if i >= last:
                break
    if got != len(frames):
        raise RuntimeError(f"{video}: decoded {got} of {len(frames)} frames")
    return out


# ------------------------------------------------------------------ episodes
def stage_scores(annotation: dict | None) -> list[float] | None:
    if not annotation:
        return None
    scores = annotation.get("scores") or []
    return [float(x) for x in scores[:3]] if len(scores) >= 3 else None


def convert(raw: Path, out: Path, row: dict, args) -> dict:
    import pandas as pd
    index = int(row["episode_index"])
    info = dict(episode=index, quality=row.get("quality"))
    ann_path = raw / "meta" / "annotations" / f"episode_{index:06d}.json"
    ann = json.loads(ann_path.read_text()) if ann_path.exists() else None
    info.update(outcome=(ann or {}).get("outcome"), scores=stage_scores(ann))
    if ann is None:
        return {**info, "skipped": "unannotated"}
    if info["outcome"] == "invalid":
        return {**info, "skipped": "invalid"}
    if args.skip_red and row.get("quality") != "green":
        return {**info, "skipped": "quality red"}
    data = pd.read_parquet(raw / "data" / "chunk-000" / f"episode_{index:06d}.parquet")
    state_raw = np.stack(data["observations.state.qpos"]).astype(np.float64)
    action_raw = np.stack(data["action.qpos"]).astype(np.float64)
    tips = fingertips(np.stack(data["observations.state.eef"]))
    seg = segment(state_raw, action_raw, tips)
    info["segment"] = {k: (int(v) if isinstance(v, (int, np.integer)) else v) for k, v in seg.items()}
    if seg.get("t3") is None:
        return {**info, "skipped": f"S3 not completed ({seg['kind']})"}
    n = len(state_raw)
    pre = keep_frames(state_raw, action_raw, tips, seg["t0"], seg["t3"] + 1, args.idle_keep, args.stride)
    post = keep_frames(state_raw, action_raw, tips, seg["t3"] + 1, n, args.idle_keep, args.stride)
    frames = np.concatenate([pre, post[:args.tail]])
    codes = stage_codes(n, seg)[frames]
    images = np.stack([decode(raw / "videos" / "chunk-000" / f"observation.images.{cam}" / f"episode_{index:06d}.mp4", frames)
                       for cam in CAMS], axis=1)
    scores = info["scores"]
    full = scores is not None and scores[0] >= 2 and scores[1] >= 3
    group = "full" if full else "partial"
    path = out / group / f"ep-r{index:04d}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(
        tmp,
        images=images,
        states=apply_zero(student_states(state_raw, action_raw, frames), "sim").astype(np.float32),
        grip_measured=state_raw[frames][:, list(GRIP.values())].astype(np.float32),
        actions=apply_zero(action_raw[frames], "sim").astype(np.float32),
        stage=codes,
        success=np.bool_(info["outcome"] == "success"),
        noisy=np.bool_(False),
        layout=np.int16(-1),
        real_episode=np.int32(index),
        raw_frame=frames.astype(np.int32),
        scores=np.asarray(scores if scores else [np.nan] * 3, np.float32),
    )
    tmp.replace(path)
    counts = {name: int((codes == code).sum()) for name, code in STAGE_CODE.items()}
    return {**info, "file": str(path.relative_to(out)), "group": group, "frames_raw": n, "frames_kept": int(len(frames)),
            "frames_by_stage": counts}


def parse_episodes(text: str | None, available: list[int]) -> list[int]:
    if not text:
        return available
    wanted: set[int] = set()
    for part in text.split(","):
        if "-" in part:
            lo, hi = part.split("-", 1)
            wanted.update(range(int(lo), (int(hi) if hi else max(available)) + 1))
        elif part.strip():
            wanted.add(int(part))
    return [i for i in available if i in wanted]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--idle-keep", type=int, default=4)
    ap.add_argument("--tail", type=int, default=50, help="kept frames after the end of S3 (label horizon)")
    ap.add_argument("--episodes", default=None)
    ap.add_argument("--skip-red", action="store_true", help="skip episodes whose camera alignment is not green")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    raw, out = args.raw.resolve(), args.out.resolve()
    if out.is_relative_to(raw):
        sys.exit("the output must not be inside the raw dataset")
    live = subprocess.run(["pgrep", "-af", LIVE], capture_output=True, text=True).stdout
    live = "\n".join(line for line in live.splitlines() if "pgrep" not in line)
    if live and os.environ.get("FORCE_LIVE") != "1":
        sys.exit("refused: the hardware node / EVA is running; decoding video slows the arm control loop. "
                 "Stop the stack first, or FORCE_LIVE=1.\n" + live)
    os.nice(19)
    rows = [json.loads(line) for line in (raw / "meta" / "episodes.jsonl").read_text().splitlines() if line.strip()]
    by_index = {int(r["episode_index"]): r for r in rows}
    episodes = parse_episodes(args.episodes, sorted(by_index))
    out.mkdir(parents=True, exist_ok=True)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(convert, raw, out, by_index[i], args) for i in episodes]
        for fut in futures:
            r = fut.result()
            results.append(r)
            print(f"ep {r['episode']}: " + (f"skipped ({r['skipped']})" if "skipped" in r else
                  f"{r['group']} {r['frames_raw']} -> {r['frames_kept']} frames {r['frames_by_stage']}"), flush=True)
    (out / "manifest.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results))
    (out / "conversion.json").write_text(json.dumps(dict(
        source=str(raw), stride=args.stride, idle_keep=args.idle_keep, tail=args.tail, skip_red=args.skip_red,
        stage_codes=STAGE_CODE, joint_zero="sim (official arx_x5_sim)", image="letterbox 224, CAMS " + ",".join(CAMS),
        train_hint="train_student.py --data <out>/full@3,<out>/partial@3[,sim dirs] --weights ...",
    ), indent=2, ensure_ascii=False))
    done = [r for r in results if "skipped" not in r]
    print(f"converted {len(done)} of {len(results)} (full {sum(r['group'] == 'full' for r in done)}, "
          f"partial {sum(r['group'] == 'partial' for r in done)}); S1-S3 frames "
          f"{sum(r['frames_by_stage']['S1'] + r['frames_by_stage']['S2'] + r['frames_by_stage']['S3'] for r in done)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
