"""T042 FillEggHolder perception server (lzk5090, 127.0.0.1 only; franka reaches it through ssh -L).

The of3 networks were trained only on simulator images (official RoboDojo cameras): kp-hb-v0 (head: 4 holder cup-rim
centres + basket centre) and kp-egg-wrist-v1 (wrist: egg centre + the two ends). A real image is first mapped into the
simulator camera model (zs camadapt: same optical centre, sim orientation relative to its parent, sim intrinsics,
undistorted; black outside the real field of view), the net runs, and the points are mapped back to pixels of the REAL
published image (distorted, real K). Geometry is done here in the STATION frame with the real calibration:

  GET  /                  {"ready": true, "models": {...}, "calib_md5": ...}
  POST /head              JSON {"jpeg_b64", "table_z"} -> cups (4 x xy, raw ray-plane), fit (cups xy, yaw, centre),
                          basket (xy), vis (5), points (5 x [u, v, vis] real pixels)
  POST /wrist/l|r         JSON {"jpeg_b64", "T_station_cam" (4x4, OpenCV axes), "z0" (egg centre height prior, station)}
                          -> points (3 x [u, v, vis]), centre, axis, rms_px, n_vis, ok, why
Keypoints: head 0..3 = cups (holder_kp_locate CUPS order, sim holder frame), 4 = basket centre; wrist 0 = egg centre, 1, 2 = ends.
usage: python egg_server.py --hb kp-hb-v0.pt --wrist kp-egg-wrist-v1.pt --port 26570 --calib calibration_v3.1.json
                            --sim sim_cameras.json [--gpu 0] [--ready file]
"""
import argparse
import base64
import hashlib
import json
import math
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
W, H = 640, 480
WRIST = {"l": "cam_left_wrist", "r": "cam_right_wrist"}
CUPS = np.array(((-0.027, -0.028), (0.027, -0.028), (-0.027, 0.028), (0.027, 0.028)))   # sim holder frame (holder_kp_locate)
SIM2ST = np.array([[0.0, 1.0], [-1.0, 0.0]])                                              # sim xy -> station xy
CUPS_ST = CUPS @ SIM2ST.T
CUP_RIM_DZ = 0.04          # holder_kp_locate ZK: cup-rim keypoints 40 mm above the holder base
BASKET_DZ = 0.0557         # sim basket origin 0.8207 - sim table 0.765


class Adapter:
    """real camera image -> simulator camera model (rotation-only re-projection, as zs/camadapt) and back."""

    def __init__(self, K_real, dist, R_par_r, K_sim, R_par_v):
        import cv2
        self.K_real, self.dist, self.K_sim = np.asarray(K_real, float), np.asarray(dist, float), np.asarray(K_sim, float)
        self.R_vr = np.asarray(R_par_v, float).T @ np.asarray(R_par_r, float)
        self.map1, self.map2 = cv2.initUndistortRectifyMap(self.K_real, self.dist, self.R_vr, self.K_sim, (W, H), cv2.CV_32FC1)
        self.valid = ((self.map1 >= 0) & (self.map1 <= W - 1) & (self.map2 >= 0) & (self.map2 <= H - 1)).astype(np.uint8)

    def adapt(self, rgb):
        import cv2
        return cv2.remap(rgb, self.map1, self.map2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    def to_real(self, uv_virtual):
        import cv2
        uv = np.asarray(uv_virtual, float)
        rays_v = np.c_[(uv[:, 0] - self.K_sim[0, 2]) / self.K_sim[0, 0], (uv[:, 1] - self.K_sim[1, 2]) / self.K_sim[1, 1], np.ones(len(uv))]
        pts, _ = cv2.projectPoints((rays_v @ self.R_vr).reshape(-1, 1, 3), np.zeros(3), np.zeros(3), self.K_real, self.dist)
        return pts.reshape(-1, 2)

    def covered(self, uv_virtual):
        uv = np.asarray(uv_virtual, float)
        ui = np.clip(np.round(uv[:, 0]).astype(int), 0, W - 1)
        vi = np.clip(np.round(uv[:, 1]).astype(int), 0, H - 1)
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        return inside & (self.valid[vi, ui] > 0)


def undistort(uv, K, dist):
    """real distorted pixels -> ideal pinhole pixels (same K)."""
    import cv2
    return cv2.undistortPoints(np.asarray(uv, float).reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)


def ray_plane(uv_ideal, K, T_station_cam, z):
    """ideal pixel -> station point on the plane z (OpenCV camera axes)."""
    d_c = np.array([(uv_ideal[0] - K[0, 2]) / K[0, 0], (uv_ideal[1] - K[1, 2]) / K[1, 1], 1.0])
    d = T_station_cam[:3, :3] @ d_c
    o = T_station_cam[:3, 3]
    return o + d * (z - o[2]) / d[2]


def fit_rigid(P, w):
    """least squares cups_station = R(yaw) CUPS_ST + t over the weighted measured cups (holder_kp_locate.fit_rigid)."""
    w = np.asarray(w, float)
    W_ = w.sum()
    cq = (CUPS_ST * w[:, None]).sum(0) / W_
    cp = (P * w[:, None]).sum(0) / W_
    A, B = CUPS_ST - cq, P - cp
    Hm = (A * w[:, None]).T @ B
    yaw = math.atan2(Hm[0, 1] - Hm[1, 0], Hm[0, 0] + Hm[1, 1])
    Rm = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    t = ((P - CUPS_ST @ Rm.T) * w[:, None]).sum(0) / W_
    return CUPS_ST @ Rm.T + t, yaw, t


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hb", required=True)
    p.add_argument("--wrist", required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--calib", required=True)
    p.add_argument("--sim", required=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--headegg", default="", help="T042 11-16: head-camera egg detector (kp-headegg-v0, 4 slots): coarse egg hints")
    p.add_argument("--kpnet3", default=str(HERE / "kpnet3.py"))
    p.add_argument("--ready", default="")
    a = p.parse_args()
    sys.path.insert(0, str(Path(a.kpnet3).resolve().parent))
    sys.path.insert(0, str(HERE))
    import cv2
    import kpnet3
    import eggfit
    det_h, det_w = kpnet3.Detector(a.hb, a.gpu), kpnet3.Detector(a.wrist, a.gpu)
    det_he = kpnet3.Detector(a.headegg, a.gpu) if a.headegg else None
    if det_h.nk != 5 or det_w.nk != 3:
        raise SystemExit(f"need hb nk=5 and wrist nk=3, got {det_h.nk} / {det_w.nk}")
    calib, sim = json.loads(Path(a.calib).read_text()), json.loads(Path(a.sim).read_text())
    ch = calib["cam_high"]
    Kh, dh, Th = np.array(ch["K"], float), np.array(ch["dist"], float), np.array(ch["v2_after_20261111"]["T_station_cam"], float)
    ad_h = Adapter(Kh, dh, Th[:3, :3], sim["head"]["K"], np.array(sim["head"]["T_station_cam"])[:3, :3])
    ad_w = {}
    for k, cam in WRIST.items():
        w = calib["wrist_cameras"][cam]
        ad_w[k] = Adapter(w["K"], w["dist"], np.array(w["T_link6_cam"])[:3, :3], sim["wrist"]["K"], np.array(sim["wrist"]["T_link6_cam"])[:3, :3])
    lock = threading.Lock()
    sha = {n: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:16] for n, f in (("hb", a.hb), ("wrist", a.wrist))}
    if a.headegg:
        sha["headegg"] = hashlib.sha256(Path(a.headegg).read_bytes()).hexdigest()[:16]
    info = dict(ready=True, models=dict(hb=a.hb, wrist=a.wrist, headegg=a.headegg or None), sha256=sha, calib=a.calib, calib_md5=hashlib.md5(Path(a.calib).read_bytes()).hexdigest(),
                coverage=dict(head=round(float(ad_h.valid.mean()), 3), **{k: round(float(v.valid.mean()), 3) for k, v in ad_w.items()}),
                contract="T042 egg_server: real pixels, station frame")

    def decode(b64):
        bgr = cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape[:2] != (H, W):
            raise ValueError(f"need a {W}x{H} JPEG, got {None if bgr is None else bgr.shape}")
        return bgr[..., ::-1].copy()

    def detect(det, ad, rgb):
        im = ad.adapt(rgb)
        with lock:
            d = np.asarray(det(im), np.float64)
        cov = ad.covered(d[:, :2])
        return np.c_[ad.to_real(d[:, :2]), np.where(cov, d[:, 2], 0.0)], im

    def head(req):
        rgb = decode(req["jpeg_b64"])
        tz = float(req.get("table_z", -0.010))
        pts, _ = detect(det_h, ad_h, rgb)
        ideal = undistort(pts[:, :2], Kh, dh)
        cups = np.array([ray_plane(ideal[k], Kh, Th, tz + CUP_RIM_DZ)[:2] for k in range(4)])
        vis = pts[:, 2]
        w = (vis[:4] > 0.5).astype(float)
        if w.sum() < 2:
            w = np.ones(4)
        fitted, yaw, t = fit_rigid(cups, w)
        bk = ray_plane(ideal[4], Kh, Th, tz + BASKET_DZ)[:2]
        return dict(points=pts.tolist(), cups_raw=cups.tolist(), cups=fitted.tolist(), holder_xy=t.tolist(), holder_yaw=yaw,
                    basket_xy=bk.tolist(), vis=vis.tolist(), n_cups_vis=int((vis[:4] > 0.5).sum()), basket_vis=float(vis[4]),
                    fit_rms_mm=round(float(np.sqrt(np.mean(np.sum((fitted - cups) ** 2, 1)))) * 1000, 2))

    def head_eggs(req):
        """coarse egg centres in the basket from the head camera (sim-trained 4-slot net; real: 20-40 mm, misses some):
        used only to order the wrist search."""
        if det_he is None:
            return dict(eggs=[], why="no --headegg model")
        rgb = decode(req["jpeg_b64"])
        pts, _ = detect(det_he, ad_h, rgb)
        ideal = undistort(pts[:, :2], Kh, dh)
        z = float(req.get("egg_z", -0.008))
        eggs = [dict(xy=ray_plane(ideal[k], Kh, Th, z)[:2].tolist(), vis=float(pts[k, 2])) for k in range(len(pts)) if pts[k, 2] > 0.5]
        return dict(eggs=eggs, points=pts.tolist())

    def wrist(k, req):
        rgb = decode(req["jpeg_b64"])
        T = np.asarray(req["T_station_cam"], float)
        z0 = req.get("z0")
        pts, _ = detect(det_w, ad_w[k], rgb)
        vis = (pts[:, 2] > 0.5).astype(float)
        out = dict(points=pts.tolist(), n_vis=int(vis.sum()))
        if vis[0] < 0.5 or vis[1] + vis[2] < 1:
            out.update(ok=False, why=f"egg not visible enough ({int(vis.sum())}/3 keypoints)")
            return out
        wc = calib["wrist_cameras"][WRIST[k]]
        K, dist = np.array(wc["K"], float), np.array(wc["dist"], float)
        ideal = undistort(pts[:, :2], K, dist)
        T_gl = T @ np.diag([1.0, -1.0, -1.0, 1.0])                 # eggfit: OpenGL camera axes (x right, y up, -z forward)
        c, u, rms = eggfit.fit([dict(K=K.tolist(), Tc2w=T_gl, uv=ideal.tolist(), vis=vis.tolist())],
                               tilt_prior_deg=float(req.get("tilt_prior_deg", 25.0)), z0=None if z0 is None else float(z0))
        out.update(ok=True, centre=np.asarray(c).tolist(), axis=np.asarray(u).tolist(), rms_px=float(rms))
        return out

    class Hd(BaseHTTPRequestHandler):
        def log_message(self, *x):
            pass

        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send(200, info)

        def do_POST(self):
            parts = self.path.strip("/").split("/")
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                t0 = time.monotonic()
                if parts == ["head"]:
                    out = head(req)
                elif parts == ["head_eggs"]:
                    out = head_eggs(req)
                elif len(parts) == 2 and parts[0] == "wrist" and parts[1] in WRIST:
                    out = wrist(parts[1], req)
                else:
                    return self._send(404, dict(error="POST /head | /wrist/l | /wrist/r"))
                out["ms"] = round((time.monotonic() - t0) * 1e3, 1)
                self._send(200, out)
            except Exception as e:  # noqa: BLE001
                self._send(500, dict(error=repr(e)[:300]))

    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Hd)
    if a.ready:
        Path(a.ready).write_text(json.dumps(info))
    print("EGG_SERVER_READY", json.dumps(info), flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
