"""Real -> official-sim camera adapter (T1, T037; user 11-15: KPNet is trained on images rendered with the RoboDojo
official scene and cameras, so real images are mapped into that camera model at inference).

Virtual camera = real optical centre + sim orientation (relative to the camera's parent: link6 for the wrists, the
station for the head) + sim intrinsics (pinhole, no distortion, 640 x 480).
For a virtual pixel p: ray d_v = K_sim^-1 p; in the real camera d_r = R_rv d_v with R_rv = R_par_r^T R_par_v; the real
pixel = project_with_distortion(K_real, dist_real, d_r). cv2.initUndistortRectifyMap does exactly this with R = R_vr.
Real pixels outside the real image become 0 (the real wrist sees 70 x 43 deg, the sim wrist 78 x 62 deg; the real head
82 x 66 deg, the sim head 96 x 80 deg). The translation between the real and the sim optical centre (wrist ~1 cm, head
3.6 / 3.2 / 5.3 cm) cannot be compensated by an image warp; `residual_px` estimates its effect for a given depth.

KPNet pixels in the adapted image are pixels of the virtual camera: PnP with K_sim and T_parent_virtual().
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import common as C


def load_real(calib_path) -> dict:
    c = json.loads(Path(calib_path).read_text())
    out = {}
    for cam in C.WRISTS:
        w = c["wrist_cameras"][cam]
        out[cam] = {"K": np.array(w["K"], float), "dist": np.array(w["dist"], float), "T_parent_cam": np.array(w["T_link6_cam"], float),
                    "parent": "link6"}
    h = c["cam_high"]
    out["cam_high"] = {"K": np.array(h["K"], float), "dist": np.array(h["dist"], float),
                       "T_parent_cam": np.array(h["v2_after_20261111"]["T_station_cam"], float), "parent": "station"}
    return out


def load_sim(path=None) -> dict:
    s = json.loads(Path(path or C.ZS_DIR / "sim_cameras.json").read_text())
    w = {"K": np.array(s["wrist"]["K"], float), "T_parent_cam": np.array(s["wrist"]["T_link6_cam"], float), "parent": "link6"}
    return {"cam_left_wrist": w, "cam_right_wrist": w,
            "cam_high": {"K": np.array(s["head"]["K"], float), "T_parent_cam": np.array(s["head"]["T_station_cam"], float),
                         "parent": "station"}}


class CamAdapter:
    def __init__(self, cam: str, real: dict, sim: dict, size=(640, 480)):
        import cv2
        self.cam, self.size = cam, tuple(size)
        r, s = real[cam], sim[cam]
        assert r["parent"] == s["parent"]
        self.K_real, self.dist_real, self.K_sim = r["K"], r["dist"], s["K"]
        self.R_par_r, self.R_par_v = r["T_parent_cam"][:3, :3], s["T_parent_cam"][:3, :3]
        self.t_par_r, self.t_par_s = r["T_parent_cam"][:3, 3], s["T_parent_cam"][:3, 3]
        self.R_vr = self.R_par_v.T @ self.R_par_r                     # real camera coords -> virtual camera coords
        self.map1, self.map2 = cv2.initUndistortRectifyMap(self.K_real, self.dist_real, self.R_vr, self.K_sim, self.size, cv2.CV_32FC1)
        w, h = self.size
        self.valid = (self.map1 >= 0) & (self.map1 <= w - 1) & (self.map2 >= 0) & (self.map2 <= h - 1)

    def adapt(self, rgb: np.ndarray) -> np.ndarray:
        import cv2
        return cv2.remap(rgb, self.map1, self.map2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    def T_parent_virtual(self) -> np.ndarray:
        """Pose of the virtual camera in its parent frame (link6 or station): sim orientation, real optical centre."""
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = self.R_par_v, self.t_par_r
        return T

    def coverage(self) -> float:
        """Fraction of the virtual (sim) image that the real camera actually sees."""
        return float(self.valid.mean())

    def rotation_deg(self) -> float:
        return float(np.degrees(np.arccos(np.clip((np.trace(self.R_vr) - 1) / 2, -1, 1))))

    def residual_px(self, depth_m: float) -> float:
        """Image shift (sim pixels, at the image centre) caused by the real-vs-sim optical-centre offset for a point at
        depth_m in front of the camera: |offset perpendicular to the optical axis| * f / depth."""
        d = self.R_par_v.T @ (self.t_par_r - self.t_par_s)          # offset in virtual-camera coordinates
        return float(np.hypot(d[0], d[1]) * self.K_sim[0, 0] / depth_m)


def build_all(calib_path, sim_path=None) -> dict:
    real, sim = load_real(calib_path), load_sim(sim_path)
    return {cam: CamAdapter(cam, real, sim) for cam in C.CAMS}
