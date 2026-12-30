"""Gripper midpoint (fingertip centre) trajectory of one real PlugCharger episode, offline only.

FK of the recorded raw encoder qpos (observations.state.qpos) with the calibrated joint zeros
(station.JOINT_ZERO_OFFSET_RAD, kin_v3.1), link6 -> fingertip centre 0.13 m along link6 x
(CLAUDE.md tip offset), base -> station with calibration_v3.1 `bases`, projected into cam_high
with its K / dist / T_station_cam (v2 for episodes from PlugCharger ep230 on, v1 before).
Writes <out>/episode_XXXXXX_gripper_mid.csv, an overlay PNG and an overlay MP4.
Usage: python robodojo/tools_gripper_traj.py EPISODE [OUT_DIR]
"""
import csv, json, sys
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "src")]
from robots.zoo.arx_x5 import ArxX5, station  # noqa: E402

DS = REPO / "robodojo/data/collection/x5_vr/ArxX5_PlugCharger_PowerStrip_v1/raw"
CAL = json.loads((REPO / "robodojo/calib/calibration_v3.1.json").read_text())
TIP = np.array([CAL["tip_offset_m"], 0.0, 0.0])
FPS = 25.0
COLORS = {"left": (255, 128, 0), "right": (0, 80, 255)}  # BGR: left blue, right red


def main(ep: int, out: Path) -> None:
    name = f"episode_{ep:06d}"
    t = pq.read_table(DS / f"data/chunk-000/{name}.parquet")
    q = np.asarray(t["observations.state.qpos"].to_pylist(), dtype=np.float64)
    robot = ArxX5()
    solver = robot.build_kinematics(dt=1 / 30, initial_qpos_groups=[[*station.home_qpos(g), 0.0] for g in station.GROUP_NAMES])
    cam = CAL["cam_high"]["v2_after_20261111" if ep >= 230 else "v1_before_20261111"]
    T_sc = np.asarray(cam["T_station_cam"]); K = np.asarray(CAL["cam_high"]["K"]); dist = np.asarray(CAL["cam_high"]["dist"])
    Ti = np.linalg.inv(T_sc); rv, _ = cv2.Rodrigues(Ti[:3, :3])
    tips, px = {}, {}
    for i, (side, key) in enumerate((("left", "left"), ("right", "right"))):
        M = np.concatenate([np.asarray(solver.arm_link_matrices(i, q[s:s + 32], ["link6"]))[:, 0] for s in range(0, len(q), 32)])
        p_base = M[:, :3, 3] + M[:, :3, :3] @ TIP
        B = np.asarray(CAL["bases"][key])
        tips[side] = (B[:3, :3] @ p_base.T).T + B[:3, 3]
        px[side] = cv2.projectPoints(tips[side].reshape(-1, 1, 3), rv, Ti[:3, 3], K, dist)[0].reshape(-1, 2)
    grip = {"left": q[:, 6], "right": q[:, 13]}
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{name}_gripper_mid.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "t_s", *[f"{s}_{c}" for s in ("left", "right") for c in ("x_m", "y_m", "z_m", "u_px", "v_px", "gripper")]])
        for k in range(len(q)):
            w.writerow([k, f"{k / FPS:.2f}", *[f"{v:.5f}" for s in ("left", "right") for v in (*tips[s][k], *px[s][k], grip[s][k])]])
    video = DS / f"videos/chunk-000/observation.images.cam_high/{name}.mp4"
    cap = cv2.VideoCapture(str(video)); ok, first = cap.read()
    canvas = first.copy()
    for s in ("left", "right"):
        cv2.polylines(canvas, [px[s].round().astype(np.int32).reshape(-1, 1, 2)], False, COLORS[s], 2, cv2.LINE_AA)
        cv2.circle(canvas, tuple(px[s][0].round().astype(int)), 5, (0, 255, 0), -1)
        cv2.circle(canvas, tuple(px[s][-1].round().astype(int)), 5, (0, 0, 0), -1)
    cv2.imwrite(str(out / f"{name}_gripper_mid_overlay.png"), canvas)
    writer = cv2.VideoWriter(str(out / f"{name}_gripper_mid_overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, first.shape[1::-1])
    frame, k = first, 0
    while ok and k < len(q):
        for s in ("left", "right"):
            cv2.polylines(frame, [px[s][: k + 1].round().astype(np.int32).reshape(-1, 1, 2)], False, COLORS[s], 2, cv2.LINE_AA)
            cv2.circle(frame, tuple(px[s][k].round().astype(int)), 5, (0, 255, 255), -1)
        writer.write(frame); k += 1; ok, frame = cap.read()
    writer.release()
    lo = {s: tips[s].min(0).round(3).tolist() for s in tips}; hi = {s: tips[s].max(0).round(3).tolist() for s in tips}
    print(name, len(q), "frames", f"{len(q) / FPS:.2f} s", "station min", lo, "max", hi)


if __name__ == "__main__":
    main(int(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else REPO / "robodojo/out/charger_traj")
