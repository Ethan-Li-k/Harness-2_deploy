#!/usr/bin/env python3
"""EXACT layout check (11-16, read-only: only SUBSCRIBES to the hardware node's observation stream like cam_record.py; never moves anything).
The head camera moved since the 11-14 B0/B1 session, so matching the old overlay images by eye puts the objects off. This aligns the table
plane (SIFT on the wood grain + robot, white objects masked, RANSAC homography) of the CURRENT head frame onto the B0 start frame of the same
trial (runs/videos/b0_*/label.txt trial=<pNN>_b0 -> run.txt -> blocks/0000_cam_high.jpg), then measures where the strip and the charger are
relative to that reference. Offsets are in reference-image pixels (~4-5 px per cm on the strip, ~3-4 px per cm near the charger; rough).
  python layout_check.py p13            -> prints offsets + writes runs/layout_check/p13_<ts>.jpg (reference | current aligned | 50/50 overlay)
  python layout_check.py p11 --image F  -> check a saved frame instead of the live stream"""
import argparse, glob, json, os, sys, time
from pathlib import Path
import cv2, numpy as np

DEP = Path("~/exact_deploy").expanduser()
HERE = Path(os.environ.get("ARX_ROBODOJO", "~/arx-x5-teleop/robodojo")).expanduser().resolve()
for _p in (str(HERE.parent), str(HERE.parent / "src"), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

def ref_frame(trial, arm="b0"):
    for lab in sorted(glob.glob(str(DEP / f"runs/videos/{arm}_*/label.txt"))):
        if f"trial={trial}_{arm} " in open(lab).read() + " ":
            run = open(Path(lab).parent / "run.txt").read().strip()
            return cv2.imread(f"{run}/blocks/0000_cam_high.jpg"), run
    sys.exit(f"no {arm} reference for {trial}")

def live_frame(endpoint, timeout_s=5.0):
    import zmq
    from transport.zmq import unpack_observation
    sub = zmq.Context.instance().socket(zmq.SUB); sub.setsockopt(zmq.RCVHWM, 5); sub.setsockopt(zmq.SUBSCRIBE, b""); sub.connect(endpoint)
    t = time.time(); im = None
    while time.time() - t < timeout_s:
        if sub.poll(200):
            obs = unpack_observation(sub.recv())
            for k, v in obs.images.items():
                if k.split(".")[-1] == "cam_high":
                    im = np.asarray(v)   # node images are BGR (cv2 order), as the client's docstring says
            if im is not None and time.time() - t > 0.5:
                break
    sub.close()
    if im is None:
        sys.exit("no cam_high frame from the hardware node (is it running?)")
    return np.ascontiguousarray(im)

def white(im):
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV); H, S, V = (hsv[..., i].astype(int) for i in range(3))
    m = ((V > 215) & ((S < 35) | ((H >= 70) & (H <= 120) & (S < 110)))).astype(np.uint8) * 255  # white / cool-white objects, not the orange wood
    m[:130] = 0; m[330:] = 0
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

def objects(im):
    n, lab, st, _ = cv2.connectedComponentsWithStats(white(im))
    blobs = sorted([tuple(st[i]) for i in range(1, n) if st[i][4] > 60], key=lambda s: -s[4])
    strip = next((b for b in blobs if b[2] > 2.5 * b[3]), None)             # long thin
    chg = next((b for b in blobs if b is not strip and 12 <= b[2] <= 45 and 12 <= b[3] <= 45 and b[0] > 320), None)
    return strip, chg

def align(ref, cur):
    sift = cv2.SIFT_create(4000)
    def mask(im):
        m = np.zeros(im.shape[:2], np.uint8); m[140:330] = 255
        m[cv2.dilate(white(im), np.ones((25, 25), np.uint8)) > 0] = 0
        return m
    g1, g2 = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY)
    k1, d1 = sift.detectAndCompute(g1, mask(ref)); k2, d2 = sift.detectAndCompute(g2, mask(cur))
    m = [a for a, b in cv2.BFMatcher().knnMatch(d2, d1, k=2) if a.distance < 0.75 * b.distance]
    if len(m) < 12:
        sys.exit(f"too few table matches ({len(m)})")
    h, inl = cv2.findHomography(np.float32([k2[x.queryIdx].pt for x in m]), np.float32([k1[x.trainIdx].pt for x in m]), cv2.RANSAC, 2.0)
    return h, int(inl.sum()), len(m)

def offset(ref, warped, box, pad=60):
    x, y, w, h = box[:4]; t = ref[y:y + h, x:x + w]
    X0, Y0 = max(0, x - pad), max(0, y - pad); S = warped[Y0:y + h + pad, X0:x + w + pad]
    r = cv2.matchTemplate(S, t, cv2.TM_CCOEFF_NORMED); _, v, _, loc = cv2.minMaxLoc(r)
    return loc[0] + X0 - x, loc[1] + Y0 - y, round(float(v), 2)

def advise(name, dx, dy, tol):
    if abs(dx) <= tol and abs(dy) <= tol:
        return f"{name}: OK (dx {dx:+d}, dy {dy:+d} px)"
    s = []
    if abs(dx) > tol: s.append(f"往画面{'右' if dx < 0 else '左'}移 ~{abs(dx)} px")
    if abs(dy) > tol: s.append(f"往{'远处（离机器人远）' if dy > 0 else '近处（靠机器人）'}移 ~{abs(dy)} px")
    return f"{name}: 偏了 (dx {dx:+d}, dy {dy:+d} px) -> " + "，".join(s)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("trial"); ap.add_argument("--image"); ap.add_argument("--tol", type=int, default=8); ap.add_argument("--ref-image", help="reference start frame instead of the B0 one (e.g. test/A_usual_layout_headcam.jpg)")
    ap.add_argument("--obs-endpoint", default="tcp://127.0.0.1:5555"); a = ap.parse_args()
    ref, run = (cv2.imread(a.ref_image), a.ref_image) if a.ref_image else ref_frame(a.trial)
    cur = cv2.imread(a.image) if a.image else live_frame(a.obs_endpoint)
    h, ni, nm = align(ref, cur); w = cv2.warpPerspective(cur, h, (ref.shape[1], ref.shape[0]))
    strip, chg = objects(ref)
    res = {"trial": a.trial, "ref": run, "inliers": [ni, nm]}
    lines = [f"{a.trial}: reference = {run} (table alignment {ni}/{nm} inliers)"]
    for name, box in (("插线板", strip), ("充电器", chg)):
        if box is None:
            lines.append(f"{name}: not found in the reference"); continue
        dx, dy, v = offset(ref, w, box); res[name] = [int(dx), int(dy), v]
        lines.append(advise(name, int(dx), int(dy), a.tol) + ("" if v > 0.6 else f"  (match {v}: 没找到，物体可能不在画面里)"))
    ov = (0.5 * ref + 0.5 * w).astype(np.uint8)
    for im, t in ((ref, "B0 reference"), (w, "now (table-aligned)"), (ov, "50/50 overlay")):
        cv2.rectangle(im, (0, 0), (640, 28), (0, 0, 0), -1); cv2.putText(im, f"{a.trial} {t}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    out = DEP / "runs/layout_check"; out.mkdir(parents=True, exist_ok=True)
    f = out / f"{a.trial}_{time.strftime('%Y%m%d_%H%M%S')}.jpg"; cv2.imwrite(str(f), np.hstack([ref, w, ov]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    with open(out / "checks.jsonl", "a") as g:
        g.write(json.dumps({**res, "t": time.time(), "image": str(f)}, ensure_ascii=False) + "\n")
    print("\n".join(lines)); print(f"image: {f}")

if __name__ == "__main__":
    main()
