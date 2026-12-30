"""T040: a synthetic 'real' wrist image for the t1_up.sh self-check: a held-out simulator frame (right receiver, near the
lock) warped into the real right-wrist camera (inverse of the server's camera adapter). Not a real photo.
usage: python3 make_sample.py <records.jsonl> <frames root> <calibration_v3.1.json> <sim_cameras.json> <server dir> <out.jpg>"""
import json
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np

recs, froot, calib, simf, sdir, out = sys.argv[1:7]
sys.path.insert(0, sdir)
import kp_server_t1 as S  # noqa: E402

pre = "/lizekai/RSIws/experiments/insertkey-a4kp-20261107/runs/"
R = [json.loads(l) for l in open(recs)]
R = [r for r in R if zlib.crc32(r["ep"].encode()) % 8 == 0 and r["giver"] == "left" and 10 <= r["above_mm"] <= 30 and r["lat_mm"] < 5]
r = R[len(R) // 2]
ad = S.Adapter("cam_right_wrist", json.loads(Path(calib).read_text()), json.loads(Path(simf).read_text()))
uu, vv = np.meshgrid(np.arange(640, dtype=np.float64), np.arange(480, dtype=np.float64))
pts = cv2.undistortPoints(np.stack([uu.ravel(), vv.ravel()], 1).reshape(-1, 1, 2), ad.K_real, ad.dist).reshape(-1, 2)
rv = np.c_[pts, np.ones(len(pts))] @ ad.R_vr.T
mx = (ad.K_sim[0, 0] * rv[:, 0] / rv[:, 2] + ad.K_sim[0, 2]).reshape(480, 640).astype(np.float32)
my = (ad.K_sim[1, 1] * rv[:, 1] / rv[:, 2] + ad.K_sim[1, 2]).reshape(480, 640).astype(np.float32)
img = cv2.imread(str(Path(froot) / r["path"][len(pre):]))
real = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
cv2.imwrite(out, real, [cv2.IMWRITE_JPEG_QUALITY, 92])
truth = ad.to_real(np.asarray(r["uv"], float))
Path(out).with_suffix(".json").write_text(json.dumps({"ep": r["ep"], "step": r["step"], "truth_real_px": truth.tolist(),
                                                      "note": "synthetic: sim frame warped into the real right wrist camera"}))
print(out, r["ep"], r["step"])
