"""Build zs/sim_cameras.json from the official RoboDojo demo cameras (T037).

input: sim_cameras_raw.json (lzk5090 /lizekai/RSIws/data/official/sim_train/plug_in_charger/episode_0000011.hdf5:
       vision/<cam>/intrinsic_matrix, extrinsic_matrix[0] (camera -> world, OpenGL axes: x right, y up, z back),
       state/<arm>_ee_poses[0] (link6 in world: xyz + quat wxyz)).
output (OpenCV camera axes: x right, y down, z forward):
  head:  K, size, T_station_cam   (station = sim world rotated -90 deg about z, + (0.45, 0, -0.765))
  wrist: K, size, T_link6_cam     (the same for both arms; checked)
usage: python3 make_sim_cameras.py sim_cameras_raw.json out.json
"""
import json
import sys

import numpy as np

raw = json.load(open(sys.argv[1]))
GL2CV = np.diag([1.0, -1.0, -1.0, 1.0])
A = np.eye(4)
A[:3, :3] = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])   # station = Rz(-90) world
A[:3, 3] = [0.45, 0.0, -0.765]


def quat_T(p):
    x, y, z, w, xx, yy, zz = p[0], p[1], p[2], p[3], p[4], p[5], p[6]
    q = np.array([w, xx, yy, zz]) / np.linalg.norm([w, xx, yy, zz])
    w, a, b, c = q
    R = np.array([[1 - 2 * (b * b + c * c), 2 * (a * b - c * w), 2 * (a * c + b * w)],
                  [2 * (a * b + c * w), 1 - 2 * (a * a + c * c), 2 * (b * c - a * w)],
                  [2 * (a * c - b * w), 2 * (b * c + a * w), 1 - 2 * (a * a + b * b)]])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, [x, y, z]
    return T


out = {"source": "RoboDojo official sim_train plug_in_charger episode_0000011 (frame 0)", "convention": "OpenCV camera axes"}
head = raw["cam_head"]
T_wc = np.array(head["E0"]) @ GL2CV
out["head"] = {"K": head["K"], "size": [640, 480], "T_station_cam": (A @ T_wc).tolist()}
mounts = []
for cam, arm in (("cam_left_wrist", "left_ee"), ("cam_right_wrist", "right_ee")):
    T_wl6 = quat_T(raw[arm][0])
    T_wc = np.array(raw[cam]["E0"]) @ GL2CV
    mounts.append(np.linalg.inv(T_wl6) @ T_wc)
assert np.allclose(mounts[0], mounts[1], atol=1e-4), "left / right sim wrist mounts differ"
out["wrist"] = {"K": raw["cam_left_wrist"]["K"], "size": [640, 480], "T_link6_cam": mounts[0].tolist()}
z = mounts[0][:3, 2]
print("sim wrist mount in link6 (mm):", np.round(mounts[0][:3, 3] * 1000, 1), "optical axis:", np.round(z, 3),
      "angle to link6 x %.1f deg" % np.degrees(np.arccos(z[0])))
Th = A @ np.array(head["E0"]) @ GL2CV
print("sim head in station (m):", np.round(Th[:3, 3], 4), "optical axis:", np.round(Th[:3, 2], 3))
json.dump(out, open(sys.argv[2], "w"), indent=1)
