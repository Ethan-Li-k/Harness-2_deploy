"""KPNet for InsertKey. Real network = bus T022_insertkey_kpnet_real (kpnet3 format, right-wrist receiver only), served
on lzk5090 by robodojo/ik_kp.sh (r2 = kpft_r2_fs_newlab, best evaluated; r3 = kpft_r3_all, + the 30 eval episodes).

HTTP contract for the trained network (server skeleton: lzk5090 insertkey-real-20261112/code/kp_server_ik.py, which
loads any `module:factory` returning a callable rgb -> (8, 3); default kpnet3.Detector like the simulator):
  GET  /                         {"ready": true, "receiver": "right", "model": "<ckpt path>", "sha256": "..."}
  POST /detect                   body = JPEG of the receiver wrist image as published (640x480, distorted)
                                 -> {"points": [[u, v, vis] x 8], "ms": <inference time>}
  Keypoint order = kpgeom: key tip, tooth1, tooth2, blade_root, bow; lock hole_centre, slot_end, far_rim.
  Pixels = the published image (the framework undistorts with the calibration). vis in 0..1 (>= .5 counts as visible).
One server per receiver wrist (right: 26542, left: 26543 by default)."""
from __future__ import annotations

import json
import time
import urllib.request

import numpy as np

from insertkey.components import KeyLockKeypoints


class KpPlaceholder(KeyLockKeypoints):
    """No network: ready False, detect None. A3RV releases (simulator behaviour on a KPNet error), carry uses the
    nominal grasp + the A1 lock, A4 refuses to start."""

    def __init__(self, spec, ctx):
        spec.done()

    def ready(self, receiver=None) -> dict:
        return dict(ready=False, why="components.kpnet 是 placeholder（真机 KPNet：impl http + bash robodojo/ik_kp.sh up）")

    def detect(self, rgb, receiver):
        return None


class KpHttp(KeyLockKeypoints):
    """components.kpnet: impl http, url_right, url_left (omit a receiver that has no model), expect (suffix the
    server's "model" path must end with, e.g. kpft_r2_fs_newlab.pt; a mismatch = not ready), timeout_s, jpeg_quality.
    ready(receiver) is per receiving hand: a placement whose receiver has no url is not ready (A4 refuses to start)."""

    def __init__(self, spec, ctx):
        self.urls = {1: spec.take("url_right", None), 0: spec.take("url_left", None)}
        self.expect = spec.take("expect", None)
        self.timeout = float(spec.take("timeout_s", 3.0))
        self.quality = int(spec.take("jpeg_quality", 95))
        spec.done()
        self.last_ms = None

    def _get(self, url):
        with urllib.request.urlopen(url, timeout=self.timeout) as r:
            return json.loads(r.read())

    def ready(self, receiver=None) -> dict:
        out = dict(ready=False, receivers={}, expect=self.expect)
        for rcv, url in self.urls.items():
            if receiver is not None and rcv != receiver:
                continue
            name = ("left", "right")[rcv]
            if not url:
                out["why"] = f"{name} 接收没有 KPNet（components.kpnet.url_{name} 未配置；T022 只训了右腕）"
                continue
            try:
                info = self._get(url)
                ok = bool(info.get("ready"))
                if ok and self.expect and not str(info.get("model", "")).endswith(self.expect):
                    ok = False
                    out["why"] = f"{name} KPNet 服务加载的是 {info.get('model')}，不是配置要求的 …{self.expect}（bash robodojo/ik_kp.sh up <版本>）"
                info["ok"] = ok
                out["receivers"][name] = info
                out["ready"] = out["ready"] or ok
            except Exception as e:  # noqa: BLE001
                out["receivers"][name] = dict(ready=False, error=repr(e)[:120])
                out.setdefault("why", f"{name} KPNet 服务不可达（bash robodojo/ik_kp.sh up）")
        if receiver is not None and receiver not in self.urls:
            out["why"] = "receiver 不在 0 / 1"
        return out

    def detect(self, rgb, receiver):
        url = self.urls.get(receiver)
        if not url:
            return None
        import cv2
        ok, jpg = cv2.imencode(".jpg", np.ascontiguousarray(np.asarray(rgb)[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if not ok:
            raise RuntimeError("jpeg encode failed")
        base = url if url.endswith("/") else url + "/"
        req = urllib.request.Request(base + "detect", data=jpg.tobytes(), method="POST", headers={"Content-Type": "image/jpeg"})
        t0 = time.monotonic()
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            rep = json.loads(r.read())
        self.last_ms = (time.monotonic() - t0) * 1e3
        d = np.asarray(rep["points"], np.float64)
        if d.shape != (8, 3):
            raise ValueError(f"KPNet 返回形状 {d.shape}，应为 (8, 3)")
        return d
