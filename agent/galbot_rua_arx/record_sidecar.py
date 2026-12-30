"""Read-only 3-camera H.264 MP4 sidecar recorder (OBS :5555 only, never touches :5556)."""
from __future__ import annotations

import argparse
import signal
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for p in (str(HERE.parent), str(REPO_ROOT / "robodojo"), str(REPO_ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from zs import go
from zs.link import NodeLink
from galbot_rua_arx.video_recorder import ThreeCamRecorder


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--fps", type=float, default=20.0)
    ap.add_argument("--label", default="home_reset")
    ap.add_argument("--max-s", type=float, default=0.0)
    args = ap.parse_args()

    stop = False

    def _on_sig(_signum, _frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    link = NodeLink(go.OBS_EP, None)
    rec = None
    try:
        link.wait_ready(timeout=5.0)
        rec = ThreeCamRecorder(link, Path(args.out_dir), fps=args.fps, label=args.label)
        rec.start()
        print(f"[recorder] 三路录制已启动 ({args.fps:g} fps) -> {args.out_dir}", flush=True)
        t0 = time.monotonic()
        while not stop:
            if args.max_s > 0 and (time.monotonic() - t0) >= args.max_s:
                break
            time.sleep(0.1)
    finally:
        if rec is not None:
            info = rec.stop()
            print(f"[recorder] 三路视频已保存: {info['dir']} ({info['duration_s']}s)", flush=True)
        link.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
