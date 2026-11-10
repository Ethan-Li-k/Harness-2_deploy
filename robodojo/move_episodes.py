"""Move recorded episodes from one collection dataset (raw/) to another, e.g. episodes that
were recorded under the wrong Console task.

    python robodojo/move_episodes.py <src raw dir> <dst raw dir> --episodes 202- \
        --task "<prompt of the destination task>" [--required-episodes 1] [--apply]

Without --apply it only prints the plan. With --apply:

* the destination gets the episodes renumbered after its last one (0.. for a new dataset):
  data parquet rewritten with the new episode_index / index (global frame index) /
  task_index, videos and meta/hardware copied under the new number, episodes.jsonl rows
  with the new task and a ``migrated_from`` record, episodes_stats.jsonl with the index
  columns recomputed, annotations with the new episode / task / dataset;
* the source loses the episodes from episodes.jsonl / episodes_stats.jsonl and gets info.json
  and stats.json rebuilt the way the recorder builds them (gaps in the source numbering are
  fine, the recorder already has them from cancelled episodes);
* nothing is deleted: the source's original meta/ and the moved originals go to
  robodojo/data/archive/<time>_move_<src>_to_<dst>/ with mapping.json.

The EVA recorder caches the next episode / frame index per dataset in memory, so this
refuses to run while EVA is running (bash robodojo/stop_stack.sh first; the hardware node can
stay up, the arms keep holding); FORCE_LIVE=1 skips that check (only for copies of the data).
Offline only.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROBODOJO_DIR = Path(__file__).resolve().parent
ARCHIVE_ROOT = ROBODOJO_DIR / "data" / "archive"
INDEX_COLUMNS = ("episode_index", "index", "task_index")
STACK_PATTERN = "/bin/eva --config"  # the recorder lives in EVA; the hardware node may keep running


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    tmp.replace(path)


def write_json(path: Path, value: dict, **kwargs) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, **kwargs))
    tmp.replace(path)


def parse_episodes(text: str, last: int) -> list[int]:
    """'3,5,7-9'; 'N-' runs to the source's last episode (``last``)."""
    out: set[int] = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_text, hi_text = part.split("-", 1)
            lo, hi = int(lo_text), (int(hi_text) if hi_text.strip() else last)
            out.update(range(lo, hi + 1))
        else:
            out.add(int(part))
    return sorted(out)


def column_stats(values: np.ndarray) -> dict:
    v = values.astype(np.float64)
    return {
        "min": [float(v.min())],
        "max": [float(v.max())],
        "mean": [float(v.mean())],
        "std": [float(v.std())],
        "count": [int(v.size)],
    }


def combine_stats(rows: list[dict]) -> dict | None:
    """Same pooling as CollectionEpisodeWriter._combine_episode_stats."""
    count, lo, hi, total, squares = 0, None, None, None, None
    for row in rows:
        n = int(row["count"][0])
        mean, std = np.asarray(row["mean"], float), np.asarray(row["std"], float)
        rmin, rmax = np.asarray(row["min"], float), np.asarray(row["max"], float)
        lo = rmin if lo is None else np.minimum(lo, rmin)
        hi = rmax if hi is None else np.maximum(hi, rmax)
        total = mean * n if total is None else total + mean * n
        squares = (std * std + mean * mean) * n if squares is None else squares + (std * std + mean * mean) * n
        count += n
    if not count:
        return None
    mean = total / count
    std = np.sqrt(np.maximum(squares / count - mean * mean, 0.0))
    return {"min": lo.tolist(), "max": hi.tolist(), "mean": mean.tolist(), "std": std.tolist()}


def episode_files(raw: Path, index: int, row: dict) -> dict[str, Path]:
    """Every file of one episode, keyed by its path relative to the dataset root."""
    name = f"episode_{index:06d}"
    files = {"data": raw / "data" / "chunk-000" / f"{name}.parquet"}
    for key in row.get("video_keys") or []:
        files[f"video:{key}"] = raw / "videos" / "chunk-000" / key / f"{name}.mp4"
    for kind, path in (("hardware", raw / "meta" / "hardware" / f"{name}.parquet"),
                       ("annotation", raw / "meta" / "annotations" / f"{name}.json")):
        if path.exists():
            files[kind] = path
    return files


def target_path(raw: Path, kind: str, index: int) -> Path:
    name = f"episode_{index:06d}"
    if kind == "data":
        return raw / "data" / "chunk-000" / f"{name}.parquet"
    if kind.startswith("video:"):
        return raw / "videos" / "chunk-000" / kind.split(":", 1)[1] / f"{name}.mp4"
    if kind == "hardware":
        return raw / "meta" / "hardware" / f"{name}.parquet"
    return raw / "meta" / "annotations" / f"{name}.json"


def next_global_index(raw: Path) -> int:
    top = -1
    for path in (raw / "data").glob("chunk-*/episode_*.parquet"):
        col = pq.read_table(path, columns=["index"]).column("index")
        if len(col):
            top = max(top, int(pa.compute.max(col).as_py()))
    return top + 1


def rebuild_info_and_stats(raw: Path, template_info: dict) -> None:
    episodes = read_jsonl(raw / "meta" / "episodes.jsonl")
    stats_rows = {int(r["episode_index"]): r["stats"] for r in read_jsonl(raw / "meta" / "episodes_stats.jsonl")}
    tasks = read_jsonl(raw / "meta" / "tasks.jsonl")
    info = dict(template_info)
    total = len(episodes)
    info.update(
        total_episodes=total,
        total_frames=sum(int(e.get("length", 0)) for e in episodes),
        total_tasks=len(tasks),
        total_videos=sum(len(e.get("video_keys") or []) for e in episodes),
        splits={"train": f"0:{total}"},
    )
    write_json(raw / "meta" / "info.json", info, indent=2, ensure_ascii=False)
    keys = [k for k, v in template_info.get("features", {}).items()
            if v.get("dtype") == "float32" and k not in ("timestamp", "capture_time")]
    stats = {}
    for key in keys:
        combined = combine_stats([stats_rows[int(e["episode_index"])][key] for e in episodes])
        if combined is not None:
            stats[key] = combined
    write_json(raw / "meta" / "stats.json", stats, indent=2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--episodes", required=True, help="e.g. 202- (to the last), 202-238 or 3,5,7-9 (source numbering)")
    ap.add_argument("--task", required=True, help="prompt of the destination task (as in the config)")
    ap.add_argument("--required-episodes", type=int, default=1, help="tasks.jsonl target for a new task")
    ap.add_argument("--apply", action="store_true", help="do it (default: print the plan only)")
    ap.add_argument("--archive-root", type=Path, default=ARCHIVE_ROOT)
    args = ap.parse_args()
    src, dst = args.src.resolve(), args.dst.resolve()
    if src == dst or dst.is_relative_to(src) or src.is_relative_to(dst):
        sys.exit("source and destination must be separate datasets")
    if src.name != "raw" or dst.name != "raw":
        sys.exit("pass the raw/ directories of both datasets")

    live = subprocess.run(["pgrep", "-af", STACK_PATTERN], capture_output=True, text=True).stdout.strip()
    live = "\n".join(line for line in live.splitlines() if "pgrep" not in line and "move_episodes" not in line)
    if live and args.apply and os.environ.get("FORCE_LIVE") != "1":
        sys.exit(f"refused: EVA is running (its recorder caches episode numbers). Stop it first: bash robodojo/stop_stack.sh\n{live}")

    src_meta = src / "meta"
    src_info = json.loads((src_meta / "info.json").read_text())
    src_rows = read_jsonl(src_meta / "episodes.jsonl")
    src_stats = read_jsonl(src_meta / "episodes_stats.jsonl")
    by_index = {int(r["episode_index"]): r for r in src_rows}
    stats_by_index = {int(r["episode_index"]): r for r in src_stats}
    wanted = parse_episodes(args.episodes, max(by_index, default=-1))
    present = [i for i in wanted if i in by_index]
    missing = [i for i in wanted if i not in by_index]
    if not present:
        sys.exit("none of the requested episodes is in the source")
    for i in present:
        if i not in stats_by_index:
            sys.exit(f"episode {i} has no episodes_stats.jsonl row")
        for kind, path in episode_files(src, i, by_index[i]).items():
            if not path.exists():
                sys.exit(f"episode {i}: missing {kind} file {path}")

    dst_rows = read_jsonl(dst / "meta" / "episodes.jsonl")
    dst_stats = read_jsonl(dst / "meta" / "episodes_stats.jsonl")
    dst_tasks = read_jsonl(dst / "meta" / "tasks.jsonl")
    used = {int(r["episode_index"]) for r in dst_rows}
    used |= {int(p.stem.rsplit("_", 1)[1]) for p in (dst / "data").glob("chunk-*/episode_*.parquet")}
    first_new = max(used, default=-1) + 1
    task_index = next((int(t["task_index"]) for t in dst_tasks if t["task"] == args.task), None)
    if task_index is None:
        task_index = max((int(t["task_index"]) for t in dst_tasks), default=-1) + 1
        dst_tasks.append({"task_index": task_index, "task": args.task, "required_episodes": args.required_episodes})
    mapping = {old: first_new + k for k, old in enumerate(present)}

    print(f"source      {src}")
    print(f"destination {dst}  ({len(dst_rows)} episodes there now)")
    print(f"task        [{task_index}] {args.task}")
    print(f"move        {len(present)} episodes, {sum(int(by_index[i]['length']) for i in present)} frames")
    print("            " + ", ".join(f"{o}->{n}" for o, n in mapping.items()))
    if missing:
        print(f"not in source (skipped): {missing}")
    print(f"source keeps {len(src_rows) - len(present)} episodes")
    if not args.apply:
        print("dry run: add --apply to move")
        return 0

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    src_name, dst_name = src.parent.name, dst.parent.name
    archive = args.archive_root / f"{stamp}_move_{src_name}_to_{dst_name}"
    archive.mkdir(parents=True)
    shutil.copytree(src_meta, archive / "source_meta_before", ignore=shutil.ignore_patterns("hardware"))
    if (dst / "meta").exists():
        shutil.copytree(dst / "meta", archive / "destination_meta_before", ignore=shutil.ignore_patterns("hardware"))
    now = dt.datetime.now().astimezone().isoformat(timespec="seconds")

    # 1. destination files (never overwrite)
    global_index = next_global_index(dst) if dst.exists() else 0
    new_rows, new_stats = [], []
    for old, new in mapping.items():
        files = episode_files(src, old, by_index[old])
        for kind in files:
            if target_path(dst, kind, new).exists():
                sys.exit(f"refused: {target_path(dst, kind, new)} already exists (archive: {archive})")
        table = pq.read_table(files["data"])
        n = table.num_rows
        replaced = {
            "episode_index": np.full(n, new, dtype=np.int64),
            "index": np.arange(global_index, global_index + n, dtype=np.int64),
            "task_index": np.full(n, task_index, dtype=np.int64),
        }
        for col, values in replaced.items():
            table = table.set_column(table.schema.get_field_index(col), col, pa.array(values, pa.int64()))
        out = target_path(dst, "data", new)
        out.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, out, compression="snappy")
        global_index += n
        for kind, path in files.items():
            if kind == "data":
                continue
            target = target_path(dst, kind, new)
            target.parent.mkdir(parents=True, exist_ok=True)
            if kind == "annotation":
                ann = json.loads(path.read_text())
                ann.update(episode_index=new, task=args.task, dataset=dst_name,
                           migrated_from={"dataset": src_name, "episode_index": old, "task": ann.get("task")})
                target.write_text(json.dumps(ann, indent=2, ensure_ascii=False))
            else:
                shutil.copy2(path, target)
        row = dict(by_index[old])
        row["migrated_from"] = {"dataset": src_name, "episode_index": old,
                                "tasks": row.get("tasks"), "migrated_at": now}
        row.update(episode_index=new, tasks=[args.task])
        new_rows.append(row)
        stats = json.loads(json.dumps(stats_by_index[old]))
        stats["episode_index"] = new
        for col, values in replaced.items():
            stats["stats"][col] = column_stats(values)
        new_stats.append(stats)
    write_jsonl(dst / "meta" / "tasks.jsonl", dst_tasks)
    write_jsonl(dst / "meta" / "episodes.jsonl", dst_rows + new_rows)
    write_jsonl(dst / "meta" / "episodes_stats.jsonl", dst_stats + new_stats)
    template = json.loads((dst / "meta" / "info.json").read_text()) if (dst / "meta" / "info.json").exists() else src_info
    rebuild_info_and_stats(dst, template)

    # 2. source: originals to the archive, meta without them
    for old in mapping:
        for kind, path in episode_files(src, old, by_index[old]).items():
            target = archive / "moved_originals" / path.relative_to(src)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), target)
    write_jsonl(src_meta / "episodes.jsonl", [r for r in src_rows if int(r["episode_index"]) not in mapping])
    write_jsonl(src_meta / "episodes_stats.jsonl", [r for r in src_stats if int(r["episode_index"]) not in mapping])
    rebuild_info_and_stats(src, src_info)

    write_json(archive / "mapping.json", {
        "moved_at": now, "source": str(src), "destination": str(dst), "task": args.task,
        "task_index": task_index, "episodes": {str(o): n for o, n in mapping.items()},
        "skipped_not_in_source": missing,
    }, indent=2, ensure_ascii=False)
    print(f"moved. originals and meta backup: {archive}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
