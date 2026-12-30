"""Key / keyhole geometry on the REAL wrist cameras: the simulator's key_measure.measure (insertkey-a4kp
src/key_measure.py + kpgeom.py) on an OpenCV camera with distortion.

Differences to the simulator (on purpose, see T022_insertkey_kpnet_real):
  * real wrist images are 848x480 resized to 640x480 (fx != fy) with lens distortion -> pixels are undistorted to
    normalised coordinates first (cv2.undistortPoints with the calibration K / dist), everything else works on rays;
  * camera frame = OpenCV (x right, y down, z forward), pose = T_station_cam = link6 FK x calibrated mount;
  * the reprojection residual is reported in pixels (normalised residual x mean focal length).
Inputs: KPNet (8, 3) [u, v, vis] in the published 640x480 image, K (3x3), dist (5,), T_station_cam (4x4),
T_init (key root prior = receiver TCP x in-hand G), lock-top height. Output: the simulator's measure_key_offset dict."""
from __future__ import annotations

import math

import numpy as np

from insertkey import frames as F

VIS, RMS_MAX = 0.5, 5.0
ROLL_Z = np.diag([-1.0, -1.0, 1.0, 1.0])     # key turned 180 deg about its long axis (key root frame z)


def undistort(uv, K, dist):
    """(n, 2) pixels -> (n, 2) normalised undistorted coordinates."""
    import cv2
    pts = np.asarray(uv, np.float64).reshape(-1, 1, 2)
    return cv2.undistortPoints(pts, np.asarray(K, np.float64), np.asarray(dist, np.float64)).reshape(-1, 2)


def project_norm(T_station_cam, X):
    """station points (n, 3) -> normalised camera coordinates (n, 2), depth (n,)."""
    Ti = np.linalg.inv(T_station_cam)
    Xc = (Ti[:3, :3] @ np.asarray(X, float).T).T + Ti[:3, 3]
    return Xc[:, :2] / Xc[:, 2:3], Xc[:, 2]


def project_px(K, dist, T_station_cam, X):
    """station points -> distorted pixels (for synthetic tests and overlays)."""
    import cv2
    Ti = np.linalg.inv(T_station_cam)
    rv, _ = cv2.Rodrigues(Ti[:3, :3])
    px, _ = cv2.projectPoints(np.asarray(X, np.float64).reshape(-1, 1, 3), rv, Ti[:3, 3], np.asarray(K, np.float64), np.asarray(dist, np.float64))
    return px.reshape(-1, 2)


def ray(T_station_cam, xn):
    d = T_station_cam[:3, :3] @ np.array([xn[0], xn[1], 1.0])
    return T_station_cam[:3, 3], d / np.linalg.norm(d)


def plane_point(T_station_cam, xn, z):
    o, d = ray(T_station_cam, xn)
    if abs(d[2]) < 1e-6:
        return None
    s = (z - o[2]) / d[2]
    return o + s * d if s > 0 else None


def pnp_key(T_station_cam, xn, idx, T_init, f_px):
    """key root pose from >= 4 key keypoints (normalised coords) in one view, LM from T_init. Returns (T, rms_px)."""
    from scipy.optimize import least_squares
    P = F.KEY_PTS[idx]
    obs = np.asarray(xn)[idx]

    def res(x):
        T = F.T_of(x[3:], F.from_rotvec(x[:3]))
        pr, z = project_norm(T_station_cam, (T[:3, :3] @ P.T).T + T[:3, 3])
        return (pr - obs).ravel() * f_px
    x0 = np.r_[F.rotvec(T_init[:3, :3]), T_init[:3, 3]]
    r = least_squares(res, x0, method="lm")
    return F.T_of(r.x[3:], F.from_rotvec(r.x[:3])), float(np.sqrt(np.mean(r.fun ** 2)))


def measure_key_offset(d, K, dist, T_station_cam, T_init, top_z):
    """The simulator's measure_key_offset on a real camera. d: (8, 3) KPNet [u, v, vis]. Returns dict(valid, n_key,
    hole_vis, rms_px, dx_mm, dy_mm (key tip - keyhole centre, station; move the hand by -dx, -dy), tip_above_mm,
    depth_mm, tilt_deg, tilt_axis_deg, upright_rotvec_world_deg, dyaw_deg, T_key, tip, hole)."""
    d = np.asarray(d, float)
    vis = d[:, 2] >= VIS
    kidx = [i for i in range(5) if vis[i]]
    out = dict(valid=False, n_key=len(kidx), hole_vis=bool(vis[F.HOLE]))
    if len(kidx) < 4 or not vis[F.HOLE]:
        return out
    K = np.asarray(K, float)
    f_px = 0.5 * (K[0, 0] + K[1, 1])
    xn = undistort(d[:, :2], K, dist)
    Tk, rms = None, None
    for Ti in (T_init, T_init @ ROLL_Z):     # the receiver may hold the key rolled 180 deg about its long axis vs the prior
        T_, r_ = pnp_key(T_station_cam, xn, kidx, Ti, f_px)
        if rms is None or r_ < rms - 0.05:
            Tk, rms = T_, r_
    hole = plane_point(T_station_cam, xn[F.HOLE], top_z)
    if hole is None:
        return out
    tip = Tk[:3, :3] @ F.KEY_PTS[F.TIP] + Tk[:3, 3]
    kz = Tk[:3, 2]
    tilt = math.degrees(math.acos(np.clip(kz[2], -1, 1)))
    ax = np.cross(kz, [0.0, 0.0, 1.0])
    s = np.linalg.norm(ax)
    up = np.zeros(3) if s < 1e-9 else ax / s * math.degrees(math.atan2(s, kz[2]))
    dyaw = None
    if vis[F.SLOT]:
        se = plane_point(T_station_cam, xn[F.SLOT], top_z)
        if se is not None:
            kyaw = math.atan2(Tk[1, 0], Tk[0, 0])
            syaw = math.atan2(se[1] - hole[1], se[0] - hole[0])
            dyaw = math.degrees((kyaw - syaw + math.pi / 2) % math.pi - math.pi / 2)
    tilt_axis = None       # simulator 11-09: blade root from the prior, tip on its own ray at the key length
    try:
        root = T_init[:3, :3] @ F.KEY_PTS[F.ROOT] + T_init[:3, 3]
        Lk = float(np.linalg.norm(F.KPM[F.ROOT] - F.KPM[F.TIP]))
        o, dr = ray(T_station_cam, xn[F.TIP])
        b = dr @ (o - root)
        c = (o - root) @ (o - root) - Lk * Lk
        disc = b * b - c
        if disc >= 0:
            cand = [o + s_ * dr for s_ in (-b - math.sqrt(disc), -b + math.sqrt(disc)) if s_ > 0]
            if cand:
                tp = min(cand, key=lambda p_: np.linalg.norm(p_ - tip))
                ax_ = (root - tp) / np.linalg.norm(root - tp)
                tilt_axis = math.degrees(math.acos(np.clip(ax_[2], -1, 1)))
    except Exception:  # noqa: BLE001
        pass
    out.update(valid=bool(rms < RMS_MAX), rms_px=rms, tilt_axis_deg=tilt_axis,
               dx_mm=1e3 * float(tip[0] - hole[0]), dy_mm=1e3 * float(tip[1] - hole[1]),
               tip_above_mm=1e3 * float(tip[2] - top_z), depth_mm=-1e3 * float(tip[2] - top_z), tilt_deg=tilt,
               upright_rotvec_world_deg=up.tolist(), dyaw_deg=dyaw, T_key=Tk, tip=tip, hole=hole)
    return out


def fit_inhand_G(frames, T_tcp_list, G0, cams, sig_px=2.0, sig_t=(0.002, 0.001, 0.0015), sig_r_deg=3.0):
    """Key-in-TCP pose G over several frames (simulator a4kp_est.Estimator.fit_G, soft-L1): frames = [(d (8,3),
    T_station_cam)], T_tcp_list = receiver TCP per frame, prior G0. Uses frames with all 5 key points visible.
    cams = (K, dist). Returns (G, info) or (None, info)."""
    from scipy.optimize import least_squares
    K, dist = cams
    K = np.asarray(K, float)
    f_px = 0.5 * (K[0, 0] + K[1, 1])
    use = []
    for (dd, Tc), Tt in zip(frames, T_tcp_list):
        dd = np.asarray(dd, float)
        if (dd[:5, 2] >= VIS).all():
            use.append((undistort(dd[:5, :2], K, dist), Tc, Tt))
    if len(use) < 2:
        return None, dict(n_frames=len(use))
    sig_t = np.asarray(sig_t, float)
    sr = math.radians(sig_r_deg)

    def Gx(x):
        T = np.eye(4)
        T[:3, :3] = F.from_rotvec(x[:3]) @ G0[:3, :3]
        T[:3, 3] = G0[:3, 3] + x[3:]
        return T

    def res(x):
        Gm = Gx(x)
        r = []
        for xn, Tc, Tt in use:
            Tk = Tt @ Gm
            pr, _ = project_norm(Tc, (Tk[:3, :3] @ F.KEY_PTS.T).T + Tk[:3, 3])
            r.append(((pr - xn) * f_px / sig_px).ravel())
        r.append(x[:3] / sr)
        r.append(x[3:] / sig_t)
        return np.concatenate(r)
    best = None
    for rolled, G0_ in enumerate((G0, G0 @ ROLL_Z)):     # prior and its 180 deg roll about the key axis
        G0 = G0_                                          # Gx / res read G0 from this scope
        sol = least_squares(res, np.zeros(6), loss="soft_l1", f_scale=2.0)
        if best is None or sol.cost < best[1]:
            best = (Gx(sol.x), float(sol.cost), bool(rolled))
    Gb = best[0]
    e = []
    for xn, Tc, Tt in use:
        Tk = Tt @ Gb
        pr, _ = project_norm(Tc, (Tk[:3, :3] @ F.KEY_PTS.T).T + Tk[:3, 3])
        e.append(np.linalg.norm((pr - xn) * f_px, axis=1))
    return Gb, dict(n_frames=len(use), cost=best[1], rolled=best[2], rms_px=float(np.sqrt(np.mean(np.concatenate(e) ** 2))))


def fit_hole(frames, top_z):
    """Keyhole centre + slot heading on the lock-top plane from several frames [(d, K, dist, T_station_cam)]
    (simulator Estimator.fit_slot: |slot_end - hole| = 14 +- 2 mm consistency, median). Returns (hole, yaw) or None."""
    cand = []
    for d, K, dist, Tc in frames:
        d = np.asarray(d, float)
        if d[F.HOLE, 2] < VIS or d[F.SLOT, 2] < VIS:
            continue
        xn = undistort(d[[F.HOLE, F.SLOT], :2], K, dist)
        h = plane_point(Tc, xn[0], top_z)
        s = plane_point(Tc, xn[1], top_z)
        if h is None or s is None:
            continue
        if abs(np.linalg.norm((s - h)[:2]) - 0.014) > 0.002:
            continue
        cand.append((h, math.atan2(s[1] - h[1], s[0] - h[0])))
    if not cand:
        return None
    H = np.array([c[0] for c in cand])
    med = np.median(H, axis=0)
    keep = [c for c in cand if np.linalg.norm(c[0] - med) < 0.0015] or cand
    yaw = math.atan2(np.mean([math.sin(c[1]) for c in keep]), np.mean([math.cos(c[1]) for c in keep]))
    return np.median(np.array([c[0] for c in keep]), axis=0), yaw
