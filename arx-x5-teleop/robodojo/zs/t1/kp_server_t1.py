"""T039 T1 KPNet server (lzk5090, 127.0.0.1 only; franka reaches it via ssh -L). One process, both receiving wrists.

The network (kpt1, kpnet3 format) was trained only on simulator images (official RoboDojo wrist camera: pinhole fx = fy =
397.04, 640 x 480, left receiver mirrored). A real wrist image is first mapped into that camera model (zs camadapt: same
optical centre, sim orientation relative to link6, sim intrinsics, undistorted; black outside the real field of view),
the left wrist is mirrored like the simulator's left-receiver path, the net runs, and the 8 points are mapped back to
pixels of the REAL published image (distorted, real K) - so the client contract is the same as T024 kp_server_ik:

  GET  /                {"ready": true, "model": <ckpt>, "sha256": <16>, "receivers": ["right", "left"], ...}
  POST /r/detect        body = JPEG of cam_right_wrist as published (640 x 480)  -> {"points": [[u, v, vis] x 8],
  POST /l/detect        body = JPEG of cam_left_wrist                                 "virtual": [[u, v, vis, peak] x 8], "ms": ..}
  POST /r/adapted       body = JPEG -> JPEG of the adapted (sim-camera) image the net sees (debug)
Keypoint order (kpgeom): key tip, tooth1, tooth2, blade_root, bow; lock hole_centre, slot_end, far_rim.
vis is the net's visibility, set to 0 where the point falls outside the real camera's coverage in the sim image.
usage: python kp_server_t1.py --ckpt kp.pt --port 26560 --calib calibration_v3.1.json --sim sim_cameras.json [--gpu 0]
"""
import argparse
import hashlib
import io
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
W, H = 640, 480
CAM = {"r": "cam_right_wrist", "l": "cam_left_wrist"}


class Adapter:
    """Copy of zs/camadapt.CamAdapter (wrists only) + the inverse pixel map back to the real distorted image."""

    def __init__(self, cam, calib, sim):
        import cv2
        w = calib["wrist_cameras"][cam]
        self.K_real, self.dist = np.array(w["K"], float), np.array(w["dist"], float)
        R_par_r = np.array(w["T_link6_cam"], float)[:3, :3]
        self.K_sim = np.array(sim["wrist"]["K"], float)
        R_par_v = np.array(sim["wrist"]["T_link6_cam"], float)[:3, :3]
        self.R_vr = R_par_v.T @ R_par_r                         # real camera coords -> virtual camera coords
        self.map1, self.map2 = cv2.initUndistortRectifyMap(self.K_real, self.dist, self.R_vr, self.K_sim, (W, H), cv2.CV_32FC1)
        self.valid = ((self.map1 >= 0) & (self.map1 <= W - 1) & (self.map2 >= 0) & (self.map2 <= H - 1)).astype(np.uint8)

    def adapt(self, rgb):
        import cv2
        return cv2.remap(rgb, self.map1, self.map2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    def to_real(self, uv_virtual):
        """virtual (sim-camera) pixels (n, 2) -> real distorted pixels (n, 2)."""
        import cv2
        uv = np.asarray(uv_virtual, float)
        rays_v = np.c_[(uv[:, 0] - self.K_sim[0, 2]) / self.K_sim[0, 0], (uv[:, 1] - self.K_sim[1, 2]) / self.K_sim[1, 1], np.ones(len(uv))]
        rays_r = rays_v @ self.R_vr                                # = (R_vr^T d_v)^T
        pts, _ = cv2.projectPoints(rays_r.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), self.K_real, self.dist)
        return pts.reshape(-1, 2)

    def covered(self, uv_virtual):
        uv = np.asarray(uv_virtual, float)
        ui = np.clip(np.round(uv[:, 0]).astype(int), 0, W - 1)
        vi = np.clip(np.round(uv[:, 1]).astype(int), 0, H - 1)
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        return inside & (self.valid[vi, ui] > 0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--calib", required=True)
    p.add_argument("--sim", required=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--kpnet3", default=str(HERE / "kpnet3.py"))
    p.add_argument("--ready", default="")
    a = p.parse_args()
    sys.path.insert(0, str(Path(a.kpnet3).resolve().parent))
    import cv2
    import kpnet3
    det = kpnet3.Detector(a.ckpt, a.gpu)
    if det.nk != 8:
        raise SystemExit(f"ckpt has nk={det.nk}, need 8")
    calib, sim = json.loads(Path(a.calib).read_text()), json.loads(Path(a.sim).read_text())
    ad = {k: Adapter(c, calib, sim) for k, c in CAM.items()}
    sha = hashlib.sha256(Path(a.ckpt).read_bytes()).hexdigest()[:16]
    calib_md5 = hashlib.md5(Path(a.calib).read_bytes()).hexdigest()
    lock = threading.Lock()
    info = dict(ready=True, model=a.ckpt, sha256=sha, receivers=["right", "left"], calib=a.calib, calib_md5=calib_md5,
                coverage={k: round(float(v.valid.mean()), 3) for k, v in ad.items()}, contract="T039 kp_server_t1: real pixels out")

    def run(k, rgb):
        im = ad[k].adapt(rgb)
        if k == "l":
            im = im[:, ::-1].copy()
        with lock:
            d = np.asarray(det(im), np.float64)              # (8, 4): u, v, vis, peak in the (mirrored) virtual image
        if k == "l":
            d[:, 0] = W - 1 - d[:, 0]
        cov = ad[k].covered(d[:, :2])
        real = ad[k].to_real(d[:, :2])
        vis = np.where(cov, d[:, 2], 0.0)
        return np.c_[real, vis], d, im

    class Hd(BaseHTTPRequestHandler):
        def log_message(self, *x):
            pass

        def _send(self, code, obj=None, body=None, ctype="application/json"):
            body = json.dumps(obj).encode() if body is None else body
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send(200, info)

        def do_POST(self):
            parts = self.path.strip("/").split("/")
            if len(parts) != 2 or parts[0] not in CAM or parts[1] not in ("detect", "adapted"):
                return self._send(404, dict(error="POST /r/detect | /l/detect | /r/adapted | /l/adapted"))
            n = int(self.headers.get("Content-Length", 0))
            try:
                buf = np.frombuffer(self.rfile.read(n), np.uint8)
                bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                if bgr is None or bgr.shape[:2] != (H, W):
                    return self._send(400, dict(error=f"need a {W}x{H} JPEG, got {None if bgr is None else bgr.shape}"))
                rgb = bgr[..., ::-1].copy()
                t0 = time.monotonic()
                pts, virt, im = run(parts[0], rgb)
                if parts[1] == "adapted":
                    ok, enc = cv2.imencode(".jpg", im[..., ::-1].copy(), [cv2.IMWRITE_JPEG_QUALITY, 90])
                    return self._send(200, body=enc.tobytes(), ctype="image/jpeg")
                self._send(200, dict(points=pts.tolist(), virtual=virt.tolist(), ms=round((time.monotonic() - t0) * 1e3, 1)))
            except Exception as e:  # noqa: BLE001
                self._send(500, dict(error=repr(e)[:300]))

    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Hd)
    if a.ready:
        Path(a.ready).write_text(json.dumps(info))
    print("KP_SERVER_T1_READY", json.dumps(info), flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
