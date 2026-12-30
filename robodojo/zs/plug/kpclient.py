"""zs/plug KPNet client (T039): the T1 KPNet server on lzk5090 (zs-kp-20261115, tmux real-zs-kp-26560, reached
through the franka ssh tunnel 127.0.0.1:26560; right wrist 26561). Same wire format as kp_insert.Vision
(npz {jpg, q}); the server maps the real wrist image into the official sim camera, runs the sim-trained KPNet and
does the PnP. It never commands anything.

Fields of /measure used by zs/plug/insert.py (station frame, metres): ok, why, tips_station_m, seat_station_m,
strip_normal_station, rot_err_station_rotvec, charger_station_m, n_charger, n_strip, offset_mm, dyaw_deg.
"""
from __future__ import annotations

import io
import json
import urllib.request

import numpy as np

DEFAULT_URLS = {0: "http://127.0.0.1:26560", 1: "http://127.0.0.1:26561"}   # by wrist / inserting arm


class KpClient:
    def __init__(self, url: str = DEFAULT_URLS[0], timeout: float = 5.0):
        self.url, self.timeout = url.rstrip("/"), timeout

    def get(self) -> dict:
        with urllib.request.urlopen(self.url + "/", timeout=self.timeout) as r:
            return json.loads(r.read())

    def post(self, path: str, data: bytes = b"", ctype: str = "application/octet-stream") -> dict:
        req = urllib.request.Request(self.url + path, data=data, method="POST", headers={"Content-Type": ctype})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def post_json(self, path: str, obj) -> dict:
        return self.post(path, json.dumps(obj).encode(), "application/json")

    def frame(self, path: str, rgb, q6) -> dict:
        import cv2
        ok, jpg = cv2.imencode(".jpg", np.ascontiguousarray(np.asarray(rgb)[:, :, ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 95])
        buf = io.BytesIO()
        np.savez(buf, jpg=np.frombuffer(jpg.tobytes(), np.uint8), q=np.asarray(q6, np.float64))
        return self.post(path, buf.getvalue())

    # convenience
    def measure(self, rgb, q6) -> dict:
        return self.frame("/measure", rgb, q6)

    def kp(self, rgb, q6) -> dict:
        return self.frame("/kp", rgb, q6)

    def acquire(self, rgb, q6) -> dict:
        return self.frame("/acquire", rgb, q6)

    def reset(self) -> dict:
        return self.post("/reset")

    def get_strip(self) -> dict:
        return self.post("/get_strip")

    def set_strip(self, T) -> dict:
        return self.post_json("/set_strip", {"T": np.asarray(T, float).tolist()})

    def set_target(self, outlet) -> dict:
        return self.post_json("/set_target", {"outlet": outlet})
