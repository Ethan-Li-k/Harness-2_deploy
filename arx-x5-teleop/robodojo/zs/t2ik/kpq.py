"""T1 KPNet client for T2 (T040): POST the node's raw wrist JPEG to the T1 service (franka tunnel 127.0.0.1:26560),
get [[u, v, vis] x 8] in raw-image pixels (order: key tip, tooth1, tooth2, blade_root, bow; lock hole_centre, slot_end,
far_rim). The service may be down: callers degrade to images only."""
from __future__ import annotations

import json
import time
import urllib.request

import numpy as np

BASE = "http://127.0.0.1:26565"     # default (T1 InsertKey KPNet, 26560 = plug T039); configs/t2.yaml kp_url wins


def base_from_cfg() -> str:
    try:
        from .core import load_cfg
        return load_cfg().get("kp_url") or BASE
    except Exception:  # noqa: BLE001
        return BASE
PATH = {"cam_right_wrist": "r", "cam_left_wrist": "l", "right": "r", "left": "l", 1: "r", 0: "l"}
NAMES = ("key_tip", "tooth1", "tooth2", "blade_root", "bow", "hole_centre", "slot_end", "far_rim")


def info(base: str = BASE, timeout: float = 2.0) -> dict:
    with urllib.request.urlopen(base.rstrip("/") + "/", timeout=timeout) as r:
        return json.loads(r.read())


def detect_jpeg(jpg: bytes, which, base: str = BASE, timeout: float = 5.0) -> dict:
    url = f"{base.rstrip('/')}/{PATH[which]}/detect"
    req = urllib.request.Request(url, data=jpg, method="POST", headers={"Content-Type": "image/jpeg"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        rep = json.loads(r.read())
    pts = np.asarray(rep["points"], np.float64)
    if pts.shape != (8, 3):
        raise ValueError(f"KPNet 返回形状 {pts.shape}")
    return {"points": pts.tolist(), "ms": round((time.monotonic() - t0) * 1e3, 1),
            "visible": [NAMES[i] for i in range(8) if pts[i, 2] >= 0.5]}


def detect_rgb(rgb, which, base: str = BASE, timeout: float = 5.0, quality: int = 95) -> dict:
    import cv2
    ok, jpg = cv2.imencode(".jpg", np.ascontiguousarray(np.asarray(rgb)[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("jpeg encode failed")
    return detect_jpeg(jpg.tobytes(), which, base, timeout)
