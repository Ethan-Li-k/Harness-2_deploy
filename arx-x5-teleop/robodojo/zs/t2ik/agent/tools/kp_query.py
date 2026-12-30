"""Run the T1 KPNet on recorded images (no arm motion). Needs the T1 service (franka tunnel 127.0.0.1:26560).

  python kp_query.py --info
  python kp_query.py <image.jpg> [...] --cam cam_right_wrist     raw wrist images (as published by the node)
  python kp_query.py --trial trials/<dir> [--glob 'probe_*cam_right_wrist*']   every matching image of a trial
Prints [[u, v, vis] x 8] (key tip, tooth1, tooth2, blade_root, bow, hole_centre, slot_end, far_rim) per image;
--out file.jsonl to save.
"""
import argparse
import json
import sys
from pathlib import Path

ZS = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ZS.parent))

from zs.t2ik import kpq  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="*")
    ap.add_argument("--info", action="store_true")
    ap.add_argument("--cam", default=None, help="cam_right_wrist / cam_left_wrist（不写就从文件名猜）")
    ap.add_argument("--trial")
    ap.add_argument("--glob", default="*wrist*.jpg")
    ap.add_argument("--base", default=kpq.base_from_cfg())
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.info:
        print(json.dumps(kpq.info(a.base), ensure_ascii=False, indent=1))
        return 0
    files = [Path(p) for p in a.images]
    if a.trial:
        t = Path(a.trial) if Path(a.trial).is_absolute() else ZS / a.trial
        files += sorted((t / "img").glob(a.glob))
    out = []
    for f in files:
        cam = a.cam or ("cam_left_wrist" if "left_wrist" in f.name else "cam_right_wrist" if "right_wrist" in f.name else None)
        if cam is None:
            print(f"{f.name}: 猜不出是哪只腕部相机，用 --cam")
            continue
        try:
            r = kpq.detect_jpeg(f.read_bytes(), cam, a.base)
        except Exception as e:  # noqa: BLE001
            r = {"error": repr(e)[:200]}
        r.update(file=str(f), cam=cam)
        out.append(r)
        print(json.dumps(r, ensure_ascii=False))
    if a.out:
        Path(a.out).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
