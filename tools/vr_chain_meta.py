"""Write meta.json for a full-chain log directory (run by robodojo/record_chain.sh, offline).

Records what the later analysis needs to know about the run: the exact code (git describe, HEAD,
a hash of the uncommitted diff, tags), the resolved teleop config actually used (the preset in
EVA_CONFIG or x5_vr.py), the monotonic <-> wall clock pair (the CSV ``t`` columns and the recorder's
``capture_time`` are on that monotonic clock, seconds since boot) and the environment switches.

    python tools/vr_chain_meta.py <log dir> [--tag NAME]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]


def git(*args: str) -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def plain(value):
    if isinstance(value, dict) or hasattr(value, "items"):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    return value if isinstance(value, (int, float, str, bool)) or value is None else str(value)


def resolved_config() -> tuple[str, dict]:
    path = os.environ.get("EVA_CONFIG") or "robodojo/configs/x5_vr.py"
    full = (ROOT / path) if not os.path.isabs(path) else Path(path)
    try:
        from core.config import load_config

        teleop = load_config(str(full)).collection.teleop
        return str(full), {"safety": plain(teleop.get("safety") or {}), "client": plain(teleop.get("client") or {})}
    except Exception as error:  # noqa: BLE001 - meta is best effort
        return str(full), {"error": repr(error)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    mono, wall = time.monotonic(), time.time()
    diff = git("diff", "HEAD")
    config_path, config = resolved_config()
    meta = {
        "tag": args.tag,
        "git": {
            "describe": git("describe", "--tags", "--always", "--dirty"),
            "head": git("rev-parse", "HEAD"),
            "tags_at_head": git("tag", "--points-at", "HEAD").splitlines(),
            "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "uncommitted_diff_sha256": hashlib.sha256(diff.encode()).hexdigest() if diff else "",
            "status": git("status", "--porcelain").splitlines(),
        },
        "config_path": config_path,
        "config": config,
        "clock": {"monotonic_s": mono, "wall_s": wall, "boot_wall_s": wall - mono,
                  "wall_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(wall)),
                  "note": "CSV t column and capture_time = time.monotonic() (s since boot); wall = boot_wall_s + t"},
        "env": {k: os.environ.get(k, "") for k in ("EVA_CONFIG", "GRIP_MODE", "PICO_SERIAL", "VR_POSE_LOG_DIR",
                                                    "GRIPPER_OPEN_POS", "GRIPPER_CLOSE_POS")},
        "host": {"node": platform.node(), "python": platform.python_version()},
    }
    (args.directory / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"meta.json: {meta['git']['describe']} config {config_path}")


if __name__ == "__main__":
    main()
