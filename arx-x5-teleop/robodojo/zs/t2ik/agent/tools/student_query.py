"""Ask the simulator pi05 student (T1, lzk5090 26540 via the franka tunnel) offline (no arm motion).

  python student_query.py --info
  python student_query.py --npz input.npz --ckpt a2         npz{images (3,224,224,3) uint8, state (14,) sim-zero}
  python student_query.py --images head.jpg left.jpg right.jpg --state "q1,...,q14" --ckpt a3
Images: already letterboxed 224 x 224 (as the student saw them) or any size (letterboxed here, like zs.common.letterbox224),
order cam_high, cam_left_wrist, cam_right_wrist. Prints the 50 x 14 chunk summary (first rows, per-joint range, gripper);
--out chunk.npy to save it.
"""
import argparse
import io
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

ZS = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ZS.parent))

from zs import common as C  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    try:
        from zs.t2ik.core import load_cfg
        default_url = load_cfg().get("student_url") or "http://127.0.0.1:26540/"
    except Exception:  # noqa: BLE001
        default_url = "http://127.0.0.1:26540/"
    ap.add_argument("--url", default=default_url)
    ap.add_argument("--info", action="store_true")
    ap.add_argument("--ckpt", default="a2")
    ap.add_argument("--npz")
    ap.add_argument("--images", nargs=3)
    ap.add_argument("--state")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.info:
        with urllib.request.urlopen(a.url, timeout=10) as r:
            print(json.dumps(json.loads(r.read()), ensure_ascii=False, indent=1))
        return 0
    if a.npz:
        z = np.load(a.npz)
        images, state = np.asarray(z["images"], np.uint8), np.asarray(z["state"], np.float32)
    else:
        import cv2
        if not (a.images and a.state):
            ap.error("要 --npz，或 --images 三张 + --state")
        ims = []
        for p in a.images:
            rgb = cv2.imread(p)[..., ::-1]
            ims.append(rgb if rgb.shape[:2] == (224, 224) else C.letterbox224(rgb))
        images = np.stack(ims).astype(np.uint8)
        state = np.asarray([float(x) for x in a.state.split(",")], np.float32)
    assert images.shape == (3, 224, 224, 3) and state.shape == (14,), (images.shape, state.shape)
    buf = io.BytesIO()
    np.savez(buf, images=images, state=state)
    sess = "t2q-" + time.strftime("%H%M%S")
    q = urllib.parse.urlencode(dict(ckpt=a.ckpt, session=sess, nk=sess))
    req = urllib.request.Request(a.url.rstrip("/") + "/?" + q, data=buf.getvalue(), method="POST",
                                 headers={"Content-Type": "application/octet-stream"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=30) as r:
        chunk = np.asarray(np.load(io.BytesIO(r.read()), allow_pickle=False), np.float64)
    ms = (time.monotonic() - t0) * 1e3
    np.set_printoptions(precision=3, suppress=True, linewidth=160)
    print(f"ckpt {a.ckpt}，{ms:.0f} ms，chunk {chunk.shape}")
    print("前 3 行：\n", chunk[:3])
    print("相对 state 的最大关节变化（rad）：", np.abs(chunk - state.astype(np.float64)).max(axis=0))
    print("夹爪（左 / 右）首末：", chunk[[0, -1]][:, [6, 13]])
    if a.out:
        np.save(a.out, chunk)
    return 0


if __name__ == "__main__":
    sys.exit(main())
