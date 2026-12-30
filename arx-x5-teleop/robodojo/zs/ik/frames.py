"""Frames, joint conventions and the simulator constants the InsertKey tools use (pure numpy, no robot imports).

Frames
  sim world (RoboDojo insert_key)  x = robot's right, y = forward, z up; table top z = 0.765 = base height;
                                   bases (-0.3, -0.45) left / (0.3, -0.45) right.
  station (franka calibration)     x forward, y left, z up; origin midway between the bases at base height;
                                   the real table is 10 mm below the bases (robot.table_z_m).
  p_station = A @ p_sim + b,  A = rot_z(-90 deg),  b = (0.45, 0, -0.765)   (left base -> (0, +0.3, 0)).
  Both frames have z up, so "clockwise seen from above" is a negative rotation about z in both.

Joints
  raw (node / EVA / ArmFK) and sim (students, simulator constants) differ only in J1: sim = raw + J1_OFFSET
  (left -pi/2, right +pi/2), same as student_rollout.to_sim. Grippers: 0 closed .. 1 open in both.

The constants below are copied verbatim from the simulator modules named next to them (lzk5090
/lizekai/RSIws/experiments/...); they are in the sim world / sim joint convention and are converted with the
functions here, never edited.
"""
from __future__ import annotations

import math

import numpy as np

A = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
B_DEFAULT = np.array([0.45, 0.0, -0.765])
J1_OFFSET = np.zeros(14)
J1_OFFSET[0], J1_OFFSET[7] = -np.pi / 2, np.pi / 2
GRIPS = (6, 13)
ARM_JOINTS = (np.arange(0, 6), np.arange(7, 13))
NM = ("left", "right")
MY = np.diag([1.0, -1.0, 1.0])          # station mirror y -> -y (left <-> right)

# ---- insertkey-a2teacher-20261108/src/a2native.py (sim world, sim joints)
CANON_P = np.array([0.0213028, -0.0001084, -0.0173718])            # key root in the giver TCP (two-finger template)
CANON_R = np.array([[-0.0084, -0.9798, 0.1997], [-1.0, 0.0086, 0.0004], [-0.0022, -0.1997, -0.9799]])
CANON_GIVER_TCP = np.array([-0.0629, -0.1499, 0.9297])             # A2.5 giver TCP (left giver)
CANON_GIVER_R = np.array([[-0.0063, -0.3173, -0.9483], [-0.0284, -0.9479, 0.3174], [-0.9996, 0.029, -0.0031]])
CANON_RECV_KEY = np.array([0.0522192, -0.0081071, -0.0012724])     # key root in the receiver TCP after A3
RECV_ENTRY_Q = np.array([0.5533, 1.6416, 0.4753, 1.1241, -0.6629, 1.6013])   # right receiver joints 1..6 (sim zero)
FY = np.diag([1.0, -1.0, 1.0])
FLIP_X = np.diag([1.0, -1.0, -1.0])                                 # the other two-finger template (rgb_harness)

# ---- insertkey-a4kp-20261107/src/a4kp_est.py (nominal key-in-receiver-TCP at the A4 handoff, right receiver)
TK_ROT = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
TK_P = np.array([0.012, -0.0003, -0.0018])

# ---- insertkey-a4kp-20261107/src/kpgeom.py (key root frame / slot frame)
KPM = np.array([[-0.0021, 0, -0.0314], [0.0106, 0, -0.0258], [0.0106, 0, -0.0150], [-0.0021, 0, 0.0114], [-0.0021, 0, 0.0214]])
CENTRE = np.array([0.0021, 0, -0.02135])
KEY_PTS = KPM + CENTRE                     # 5 key keypoints in the key root frame: tip, tooth1, tooth2, blade_root, bow
LOCKP = np.array([[-0.002, 0, 0.055], [0.012, 0, 0.055], [-0.0064, 0, 0.055]])   # hole_centre, slot_end, far_rim
TIP, T1, T2, ROOT, BOW, HOLE, SLOT, RIM = range(8)
KP_NAMES = ("tip", "tooth1", "tooth2", "blade_root", "bow", "hole_centre", "slot_end", "far_rim")
SLOT_TOP = 0.055


def _orth(R):
    U, _, Vt = np.linalg.svd(np.asarray(R, float))
    return U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt


CANON_R, CANON_GIVER_R = _orth(CANON_R), _orth(CANON_GIVER_R)


# ----------------------------------------------------------------------------- frames

class SimStation:
    """sim world <-> station. b defaults to (0.45, 0, -0.765) (frames.sim_to_station_b in the config)."""

    def __init__(self, b=None):
        self.b = B_DEFAULT.copy() if b is None else np.asarray(b, float)

    def p(self, p_sim):
        return A @ np.asarray(p_sim, float) + self.b

    def R(self, R_sim):
        return A @ np.asarray(R_sim, float)

    def T(self, T_sim):
        T = np.eye(4)
        T[:3, :3] = self.R(np.asarray(T_sim)[:3, :3])
        T[:3, 3] = self.p(np.asarray(T_sim)[:3, 3])
        return T

    def p_inv(self, p_st):
        return A.T @ (np.asarray(p_st, float) - self.b)


def to_sim(q):
    return np.asarray(q, np.float64) + J1_OFFSET


def to_raw(q):
    return np.asarray(q, np.float64) - J1_OFFSET


def T_of(p, R):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rotvec(R):
    from scipy.spatial.transform import Rotation as Rt
    return Rt.from_matrix(R).as_rotvec()


def from_rotvec(w):
    from scipy.spatial.transform import Rotation as Rt
    return Rt.from_rotvec(np.asarray(w, float)).as_matrix()


def tcp_of_link6(T6, off):
    T = np.array(T6, float, copy=True)
    T[:3, 3] = T[:3, 3] + off * T[:3, 0]
    return T


def link6_of_tcp(Ttcp, off):
    T = np.array(Ttcp, float, copy=True)
    T[:3, 3] = T[:3, 3] - off * T[:3, 0]
    return T


def key_on_table(xy, yaw, table_z, key_half_thickness=0.005):
    """Key root pose lying flat (key local y up, as the simulator lays it), long axis (local z, root -> bow)
    heading ``yaw`` [rad] in the station frame. The root is at the key's mid thickness."""
    z_ax = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    y_ax = np.array([0.0, 0.0, 1.0])
    x_ax = np.cross(y_ax, z_ax)
    return T_of(np.array([xy[0], xy[1], table_z + key_half_thickness]), np.stack([x_ax, y_ax, z_ax], 1))


def lock_pose(xy, yaw, table_z):
    """Slot asset frame: origin at the bottom centre on the table, +x = hole -> slot end."""
    return T_of(np.array([xy[0], xy[1], table_z]), rot_z(yaw))


def lock_hole(T_lock):
    return T_lock[:3, :3] @ LOCKP[0] + T_lock[:3, 3]          # LOCKP rows: hole_centre, slot_end, far_rim


def key_points(T_key):
    return (T_key[:3, :3] @ KEY_PTS.T).T + T_key[:3, 3]


def lock_points(T_lock):
    return (T_lock[:3, :3] @ LOCKP.T).T + T_lock[:3, 3]


# ----------------------------------------------------------------------------- canonical poses in the station frame

def canon_giver_tcp(ss: SimStation, giver: int):
    """A2.5 giver TCP pose (station). Left giver = the sim constant; right giver = mirrored (sim: x -> -x with the
    two-finger-symmetric TCP y flipped, R' = M R F), which in the station frame is y -> -y."""
    p = ss.p(CANON_GIVER_TCP)
    R = ss.R(CANON_GIVER_R)
    if giver == 1:
        p, R = MY @ p, MY @ R @ FY
    return p, R


def canon_key_point(ss: SimStation, giver: int, recv_x_axis=None, rx_bias=0.0065):
    """Key root target of A2.5 (station): giver canonical TCP x canonical grasp, shifted by -rx_bias along the
    receiver TCP x axis at its entry pose (sim smoke2b bias)."""
    p = ss.p(CANON_GIVER_TCP + CANON_GIVER_R @ CANON_P)
    if recv_x_axis is not None:
        p = p - rx_bias * np.asarray(recv_x_axis, float)
    return MY @ p if giver == 1 else p


def recv_entry_raw(receiver: int):
    """Receiver joints at the A3 entry (raw). Right receiver = sim RECV_ENTRY_Q; left receiver: mirrored joints
    (q1, q5, q6 negated, the simulator's MirrorRPC rule) -- an initial guess, refined by IK on the mirrored pose."""
    q = RECV_ENTRY_Q.copy()
    if receiver == 0:
        q = q * np.array([-1, 1, 1, 1, -1, -1])
    full = np.zeros(14)
    full[ARM_JOINTS[receiver]] = q
    return to_raw(full)[ARM_JOINTS[receiver]]


def nominal_recv_G(fk, ss: SimStation, receiver: int, tcp_off: float):
    """Key root in the receiver TCP after the handover (4x4): the simulator's A4 nominal grasp G0 (a4kp_est TK_ROT /
    TK_P = median of the native A4 handoff in-hand poses, right receiver): key x (bit / teeth side) = TCP z, key y =
    TCP y, key z (tip -> bow) = -TCP x. Left receiver: conjugated by the TCP-frame y flip. (v1-v4 inferred it from the
    exchange pose instead; that one was rolled ~180 deg about the key axis against this.) The real grasp depth varies
    +-15 mm and the roll can be 180 deg off: carry decides the roll from the KPNet teeth, A4 measures the tip by touch."""
    G = T_of(TK_P, TK_ROT)
    if receiver == 0:
        G[:3, :3] = FY @ G[:3, :3] @ FY
        G[:3, 3] = FY @ G[:3, 3]
    return G
