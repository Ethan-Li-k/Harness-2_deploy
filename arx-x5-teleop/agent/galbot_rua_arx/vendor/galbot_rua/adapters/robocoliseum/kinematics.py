"""General-purpose URDF kinematics, dexterous hand shapes, torso IK, and RGB-D visual odometry for RoboColiseum II.

100% task-agnostic robotics geometry derived strictly from official Genie Sim robot URDFs and standard
computer vision (ORB + calibrated RGB-D RANSAC SE(2)). Zero per-task rules or playbooks.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import cv2
import numpy as np


# ==============================================================================
# 1. Exact URDF G2_crsB_wuji 20-DoF Dexterous Hand Model
# ==============================================================================
# Joint order (20 DoF/hand): thumb[0..3], index[4..7], middle[8..11], ring[12..15], pinky[16..19].
# Exact joint limits parsed from G2_crsB_wuji.urdf (radians). Notice negative hyperextension lower bounds
# (down to -0.477 rad) which are essential for wide pre-grasp opening!
WUJI_URDF_LIMITS: tuple[tuple[float, float], ...] = (
    (0.0475, 1.6033), (-0.1387, 0.9324), (-0.4642, 1.5623), (-0.4699, 1.5568),  # thumb
    (-0.1585, 1.5604), (-0.3700, 0.3700), (-0.4777, 1.5485), (-0.4683, 1.5753),  # index
    (-0.1644, 1.5516), (-0.3700, 0.3700), (-0.4739, 1.5512), (-0.4684, 1.5745),  # middle
    (-0.1554, 1.5585), (-0.3700, 0.3700), (-0.4765, 1.5487), (-0.4777, 1.5634),  # ring
    (-0.1626, 1.5585), (-0.3700, 0.3700), (-0.4768, 1.5490), (-0.4683, 1.5735),  # pinky
)

# Abduction indices negated when mirroring right <-> left hand joint vectors.
WUJI_ABDUCTION_INDICES: tuple[int, ...] = (5, 9, 13, 17)
WUJI_FLEXION_INDICES: tuple[int, ...] = (0, 1, 2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19)
WUJI_FINGER_GROUPS: dict[str, tuple[int, int, int, int]] = {
    "thumb": (0, 1, 2, 3),
    "index": (4, 5, 6, 7),
    "middle": (8, 9, 10, 11),
    "ring": (12, 13, 14, 15),
    "pinky": (16, 17, 18, 19),
}
WUJI_FINGER_FLEXION: dict[str, tuple[int, ...]] = {
    "thumb": (2, 3),
    "index": (4, 6, 7),
    "middle": (8, 10, 11),
    "ring": (12, 14, 15),
    "pinky": (16, 18, 19),
}


@dataclass(frozen=True)
class WujiShapeSpec:
    """URDF-verified Wuji hand grasp shape in `arm_r_end_link` (left hand mirrors Y & abduction indices)."""

    name: str
    closed_q: tuple[float, ...]            # 20 right-hand radians at opening=0.0
    open_q: tuple[float, ...]              # 20 right-hand radians at opening=1.0
    wp_right_m: tuple[float, float, float]  # Exact pad-contact working point in `arm_r_end_link` (meters)
    approach_right: tuple[float, float, float]  # Unit approach direction in `arm_r_end_link`
    jaw_right: tuple[float, float, float]       # Unit opening/jaw direction in `arm_r_end_link`
    gap_closed_mm: float
    gap_open_mm: float
    description: str


# Every working point, pad-contact gap, and approach axis below was solved directly via exact FK/IK
# over G2_crsB_wuji.urdf (`arm_r_end_link -> hand_r_base_link -> hand_r_*_pad_link`):
#   - `pinch`: thumb pad meets index pad at 0.34 mm closed / 82 mm open!
#   - `tips`:  extended precision fingertip pinch at 1.4 mm closed / 82 mm open!
#   - `clamp`: lateral key/handle pinch (thumb pad onto curled index phalanx) at 1.2 mm closed / 85.6 mm open!
#   - `wrap`:  5-finger cylindrical power wrap (140 mm open -> 56 mm pocket)!
#   - `point`: index finger extended straight to [43, 14, 229] mm, others curled out of the way!
#   - `flat`:  all 5 fingers open flat!
WUJI_SHAPES: dict[str, WujiShapeSpec] = {
    "flat": WujiShapeSpec(
        name="flat",
        closed_q=(
            0.10, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0,
        ),
        open_q=(
            0.10, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0,
        ),
        wp_right_m=(0.02523, 0.01857, 0.22772),
        approach_right=(0.0, 0.0, 1.0),
        jaw_right=(1.0, 0.0, 0.0),
        gap_closed_mm=151.7,
        gap_open_mm=151.7,
        description="Flat open hand (release, scoop, press flat)",
    ),
    "pinch": WujiShapeSpec(
        name="pinch",
        closed_q=(
            1.1800, 0.1600, 0.5200, 0.5000,
            0.8200, 0.0264, 1.0800, 0.8000,
            1.2500, 0.0000, 1.3000, 1.0500,
            1.3500, 0.0000, 1.3500, 1.1000,
            1.3500, 0.0000, 1.3500, 1.1000,
        ),
        open_q=(
            0.9772, 0.1332, -0.0757, -0.0461,
            0.2529, 0.0264, 0.5397, 0.2950,
            1.2500, 0.0000, 1.3000, 1.0500,
            1.3500, 0.0000, 1.3500, 1.1000,
            1.3500, 0.0000, 1.3500, 1.1000,
        ),
        wp_right_m=(0.01633, -0.07046, 0.15040),
        approach_right=(0.0, 0.0, 1.0),
        jaw_right=(1.0, 0.0, 0.0),
        gap_closed_mm=0.34,
        gap_open_mm=82.0,
        description="Tight thumb-index pad pinch (0.3mm closed -> 82mm open; rims, cloth edges, thin tools)",
    ),
    "tips": WujiShapeSpec(
        name="tips",
        closed_q=(
            1.4673, 0.0467, 0.0899, 0.0117,
            1.0000, -0.0159, 0.5922, 0.5064,
            1.2500, 0.0000, 1.3000, 1.0500,
            1.3000, 0.0000, 1.3500, 1.1000,
            1.3000, 0.0000, 1.3500, 1.1000,
        ),
        open_q=(
            1.4673, -0.1387, -0.2101, -0.2883,
            0.5500, -0.0159, 0.3422, 0.5064,
            1.2500, 0.0000, 1.3000, 1.0500,
            1.3000, 0.0000, 1.3500, 1.1000,
            1.3000, 0.0000, 1.3500, 1.1000,
        ),
        wp_right_m=(0.01025, -0.08200, 0.14679),
        approach_right=(0.0, 0.0, 1.0),
        jaw_right=(1.0, 0.0, 0.0),
        gap_closed_mm=1.4,
        gap_open_mm=82.0,
        description="Extended precision fingertip pinch (1.4mm closed -> 82mm open; small/flat pickups)",
    ),
    "wrap": WujiShapeSpec(
        name="wrap",
        closed_q=(
            1.4500, 0.7500, 1.2500, 1.2500,
            1.4800, 0.0000, 1.4800, 1.4500,
            1.4800, 0.0000, 1.4800, 1.4500,
            1.4800, 0.0000, 1.4800, 1.4500,
            1.4800, 0.0000, 1.4800, 1.4500,
        ),
        open_q=(
            0.4500, 0.1500, -0.2500, -0.2000,
            0.1000, -0.0500, 0.1500, 0.1000,
            0.1000, 0.0000, 0.1500, 0.1000,
            0.1000, 0.0500, 0.1500, 0.1000,
            0.1000, 0.0800, 0.1500, 0.1000,
        ),
        wp_right_m=(-0.00315, -0.03920, 0.12086),
        approach_right=(0.0, 0.0, 1.0),
        jaw_right=(1.0, 0.0, 0.0),
        gap_closed_mm=18.0,
        gap_open_mm=139.6,
        description="5-finger cylindrical power wrap (firm PD squeeze fist; handles, bottles, bowls, large objects)",
    ),
    "clamp": WujiShapeSpec(
        name="clamp",
        closed_q=(
            1.0200, 0.6800, 0.5200, 0.5000,
            1.3000, 0.0000, 1.3800, 1.1800,
            1.2800, 0.0000, 1.3500, 1.1200,
            1.2800, 0.0000, 1.3500, 1.1200,
            1.2800, 0.0000, 1.3500, 1.1200,
        ),
        open_q=(
            0.5820, 0.1537, -0.1158, -0.0709,
            1.2000, 0.0000, 1.3000, 1.0500,
            1.2000, 0.0000, 1.3000, 1.0500,
            1.2000, 0.0000, 1.3000, 1.0500,
            1.2000, 0.0000, 1.3000, 1.0500,
        ),
        wp_right_m=(0.02248, -0.03567, 0.16418),
        approach_right=(0.0, 0.0, 1.0),
        jaw_right=(1.0, 0.0, 0.0),
        gap_closed_mm=1.2,
        gap_open_mm=85.6,
        description="Lateral thumb-to-index clamp (1.2mm closed -> 86mm open; thin handles, rings, keys, cards)",
    ),
    "point": WujiShapeSpec(
        name="point",
        closed_q=(
            1.1000, 0.3500, 0.6000, 0.5500,
            0.0000, 0.0000, 0.0000, 0.0000,
            1.3000, 0.0000, 1.3500, 1.0500,
            1.3000, 0.0000, 1.3500, 1.0500,
            1.3000, 0.0000, 1.3500, 1.0500,
        ),
        open_q=(
            1.1000, 0.3500, 0.6000, 0.5500,
            0.0000, 0.0000, 0.0000, 0.0000,
            1.3000, 0.0000, 1.3500, 1.0500,
            1.3000, 0.0000, 1.3500, 1.0500,
            1.3000, 0.0000, 1.3500, 1.0500,
        ),
        wp_right_m=(0.04300, 0.01405, 0.22868),
        approach_right=(0.0, 0.0, 1.0),
        jaw_right=(1.0, 0.0, 0.0),
        gap_closed_mm=0.0,
        gap_open_mm=0.0,
        description="Index finger extended straight (poke, push, hook loop, press button)",
    ),
}

# Backwards-compatible preset aliases mapping -> (canonical_shape, default_opening)
WUJI_SHAPE_ALIASES: dict[str, tuple[str, float]] = {
    "flat": ("flat", 1.0),
    "open": ("flat", 1.0),
    "release": ("flat", 1.0),
    "flat_scoop": ("flat", 1.0),
    "pinch": ("pinch", 0.0),
    "tripod": ("pinch", 0.0),
    "tips": ("tips", 0.0),
    "wrap": ("wrap", 0.0),
    "power": ("wrap", 0.0),
    "tight_power": ("wrap", 0.0),
    "fist": ("wrap", 0.0),
    "close": ("wrap", 0.0),
    "grasp": ("wrap", 0.0),
    "pregrasp": ("wrap", 0.85),
    "clamp": ("clamp", 0.0),
    "hook": ("clamp", 0.35),
    "scissors": ("clamp", 0.0),
    "point": ("point", 0.0),
}


def mirror_wuji_joints(q20: Sequence[float]) -> list[float]:
    """Mirror 20-DoF Wuji joint vector between right and left hands (negates finger abduction indices)."""
    arr = [float(v) for v in q20]
    if len(arr) != 20:
        raise ValueError(f"Expected 20 Wuji hand joints, got {len(arr)}")
    for idx in WUJI_ABDUCTION_INDICES:
        arr[idx] = -arr[idx]
    return arr


def clip_wuji_urdf_limits(
    q20: Sequence[float],
    action_bounds: np.ndarray | None = None,
    side: str = "right",
    margin_rad: float = 0.025,
) -> list[float]:
    """Clip 20-DoF Wuji hand joints strictly to URDF limits (with interior safety margin on strict Rubik action_bounds)."""
    arr = np.asarray([float(v) for v in q20], dtype=np.float64)
    if arr.shape != (20,):
        raise ValueError(f"Wuji hand requires 20 values, got {arr.shape}")
    if action_bounds is not None and action_bounds.shape == (54, 2):
        off = 14 if side == "left" else 34
        lo = action_bounds[off : off + 20, 0].astype(np.float64)
        hi = action_bounds[off : off + 20, 1].astype(np.float64)
        # Keep >=25 mrad inside MuJoCo jnt_range so contact/PD overshoot never trips TaskFailure("joint_limit") (>10 mrad)!
        m = np.minimum(max(0.0, float(margin_rad)), 0.15 * np.maximum(0.0, hi - lo))
        arr = np.clip(arr, lo + m, hi - m)
    else:
        lo = np.asarray([b[0] for b in WUJI_URDF_LIMITS], dtype=np.float64)
        hi = np.asarray([b[1] for b in WUJI_URDF_LIMITS], dtype=np.float64)
        arr = np.clip(arr, lo, hi)
    return [round(float(v), 5) for v in arr]


def resolve_wuji_shape(name: str, opening: float | None = None) -> tuple[WujiShapeSpec, float]:
    """Resolve canonical Wuji shape name or backwards-compatible alias + continuous opening in [0.0, 1.0]."""
    key = str(name or "flat").strip().lower()
    if key not in WUJI_SHAPE_ALIASES:
        raise ValueError(f"Unknown Wuji shape {name!r}; canonical={sorted(WUJI_SHAPES.keys())}, aliases={sorted(WUJI_SHAPE_ALIASES.keys())}")
    canon, default_open = WUJI_SHAPE_ALIASES[key]
    u = default_open if opening is None else max(0.0, min(1.0, float(opening)))
    return WUJI_SHAPES[canon], u


def wuji_shape_joints(
    side: str,
    shape: str,
    *,
    opening: float | None = None,
    strength: float = 1.0,
    fingers: dict[str, float] | None = None,
    action_bounds: np.ndarray | None = None,
) -> tuple[list[float], WujiShapeSpec, float]:
    """Return URDF-clipped 20-DoF joint vector for `(side, shape, opening)` (0.0=closed, 1.0=open), with optional per-finger opening overrides `fingers={'thumb': 0.0, 'index': 0.2, ...}`."""
    spec, u = resolve_wuji_shape(shape, opening=opening)
    qc = np.asarray(spec.closed_q, dtype=np.float64)
    qo = np.asarray(spec.open_q, dtype=np.float64)
    q = qc + u * (qo - qc)
    if fingers:
        wrap_c = np.asarray(WUJI_SHAPES["wrap"].closed_q, dtype=np.float64)
        flat_o = np.asarray(WUJI_SHAPES["flat"].open_q, dtype=np.float64)
        for fname, fopen in fingers.items():
            key = str(fname).strip().lower()
            if key not in WUJI_FINGER_GROUPS:
                raise ValueError(f"Unknown Wuji finger {fname!r}; expected one of {sorted(WUJI_FINGER_GROUPS.keys())}")
            fu = max(0.0, min(1.0, float(fopen)))
            idxs = WUJI_FINGER_GROUPS[key]
            # Use shape's own closed/open bounds if that finger actually moves in this shape, else wrap_closed <-> flat_open
            fc = np.array([qc[i] for i in idxs], dtype=np.float64)
            fo = np.array([qo[i] for i in idxs], dtype=np.float64)
            if float(np.max(np.abs(fc - fo))) < 0.05:
                fc = np.array([wrap_c[i] for i in idxs], dtype=np.float64)
                fo = np.array([flat_o[i] for i in idxs], dtype=np.float64)
            fq = fc + fu * (fo - fc)
            for k_i, j_idx in enumerate(idxs):
                q[j_idx] = fq[k_i]
    # Apply optional strength multiplier only toward tighter closure when strength != 1.0
    if abs(float(strength) - 1.0) > 1e-6:
        s = max(0.0, min(1.35, float(strength)))
        q = q * s
    if str(side).lower().startswith("l"):
        q = np.asarray(mirror_wuji_joints(q.tolist()), dtype=np.float64)
    clipped = clip_wuji_urdf_limits(q, action_bounds=action_bounds, side=("left" if str(side).lower().startswith("l") else "right"))
    return clipped, spec, u


def analyze_wuji_finger_contact(
    start_q20: Sequence[float],
    cmd_q20: Sequence[float],
    actual_q20: Sequence[float],
) -> dict[str, Any]:
    """Tactile-free 20-DoF Wuji grasp contact detector via commanded vs actual finger flexion lag."""
    if len(start_q20) != 20 or len(cmd_q20) != 20 or len(actual_q20) != 20:
        return {"ok": False, "closed_any": False, "finger_contact": False, "likely_empty": False, "contact_fingers": [], "max_lag_rad": 0.0}
    sq = np.asarray(start_q20, dtype=np.float64)
    cq = np.asarray(cmd_q20, dtype=np.float64)
    aq = np.asarray(actual_q20, dtype=np.float64)
    contact_fingers: list[str] = []
    max_close_delta = 0.0
    max_pos_lag = 0.0
    per_finger: dict[str, float] = {}
    for fname, idxs in WUJI_FINGER_FLEXION.items():
        idx_arr = list(idxs)
        close_d = float(np.max(cq[idx_arr] - sq[idx_arr]))
        pos_lag = float(np.max(cq[idx_arr] - aq[idx_arr]))
        per_finger[fname] = round(pos_lag, 3)
        if close_d > max_close_delta:
            max_close_delta = close_d
        if pos_lag > max_pos_lag:
            max_pos_lag = pos_lag
        if (close_d >= 0.12 and pos_lag >= 0.08) or (float(np.max(cq[idx_arr])) >= 0.45 and pos_lag >= 0.14):
            contact_fingers.append(fname)
    closed_any = max_close_delta >= 0.20
    finger_contact = len(contact_fingers) > 0
    likely_empty = (max_close_delta >= 0.35) and (not finger_contact) and (max_pos_lag < 0.025)
    return {
        "ok": True,
        "closed_any": bool(closed_any),
        "max_close_delta_rad": round(max_close_delta, 3),
        "finger_contact": bool(finger_contact),
        "likely_empty": bool(likely_empty),
        "contact_fingers": contact_fingers,
        "max_lag_rad": round(max_pos_lag, 3),
        "per_finger_lag_rad": per_finger,
    }


def triangulate_two_rays(
    o1: Sequence[float],
    d1: Sequence[float],
    o2: Sequence[float],
    d2: Sequence[float],
) -> dict[str, Any]:
    """Exact closed-form 3D closest-approach midpoint triangulation between two calibrated camera rays."""
    p1_o = np.asarray(o1, dtype=np.float64).reshape(3)
    p2_o = np.asarray(o2, dtype=np.float64).reshape(3)
    u1 = np.asarray(d1, dtype=np.float64).reshape(3)
    u2 = np.asarray(d2, dtype=np.float64).reshape(3)
    n1, n2 = float(np.linalg.norm(u1)), float(np.linalg.norm(u2))
    if n1 < 1e-8 or n2 < 1e-8:
        return {"ok": False, "error": "degenerate ray direction"}
    u1 /= n1
    u2 /= n2
    b = float(np.clip(np.dot(u1, u2), -1.0, 1.0))
    denom = 1.0 - b * b
    ray_angle_deg = math.degrees(math.acos(abs(b)))
    baseline_m = float(np.linalg.norm(p1_o - p2_o))
    if denom < 1e-4 or baseline_m < 0.015:
        return {
            "ok": False,
            "error": f"rays nearly parallel or baseline too small (angle={ray_angle_deg:.2f}deg, baseline={baseline_m*100:.1f}cm)",
            "ray_angle_deg": round(ray_angle_deg, 2),
            "baseline_m": round(baseline_m, 4),
        }
    w0 = p1_o - p2_o
    d_val = float(np.dot(u1, w0))
    e_val = float(np.dot(u2, w0))
    t1 = (b * e_val - d_val) / denom
    t2 = (e_val - b * d_val) / denom
    if t1 <= 0.02 or t2 <= 0.02 or t1 > 10.0 or t2 > 10.0:
        return {
            "ok": False,
            "error": f"triangulated point behind camera or out of range (t1={t1:.3f}m, t2={t2:.3f}m)",
            "ray_angle_deg": round(ray_angle_deg, 2),
            "baseline_m": round(baseline_m, 4),
        }
    c1 = p1_o + t1 * u1
    c2 = p2_o + t2 * u2
    mid = 0.5 * (c1 + c2)
    err_mm = float(np.linalg.norm(c1 - c2)) * 1000.0
    return {
        "ok": True,
        "xyz": [round(float(v), 4) for v in mid],
        "epipolar_err_mm": round(err_mm, 2),
        "ray_angle_deg": round(ray_angle_deg, 2),
        "baseline_m": round(baseline_m, 4),
        "depths_m": [round(float(t1), 4), round(float(t2), 4)],
    }


def wuji_shape_tip_frame(side: str, shape: str) -> dict[str, tuple[float, float, float]]:
    """Return exact `(tip_offset, approach_axis, jaw_axis)` in `arm_*_end_link` for `(side, shape)`."""
    spec, _ = resolve_wuji_shape(shape)
    is_left = str(side).lower().startswith("l")
    sx, sy, sz = spec.wp_right_m
    ax, ay, az = spec.approach_right
    jx, jy, jz = spec.jaw_right
    if is_left:
        # Exact URDF symmetry: left hand mirrors Y in arm_l_end_link!
        # Keep right-handed frame by also mirroring Y of approach & jaw.
        return {
            "tip_offset": (sx, -sy, sz),
            "approach_axis": (ax, -ay, az),
            "jaw_axis": (jx, -jy, jz),
        }
    return {
        "tip_offset": (sx, sy, sz),
        "approach_axis": (ax, ay, az),
        "jaw_axis": (jx, jy, jz),
    }


_WORLD_DIR_ALIASES: dict[str, tuple[float, float, float]] = {
    "+x": (1.0, 0.0, 0.0),
    "x": (1.0, 0.0, 0.0),
    "forward": (1.0, 0.0, 0.0),
    "front": (1.0, 0.0, 0.0),
    "-x": (-1.0, 0.0, 0.0),
    "back": (-1.0, 0.0, 0.0),
    "backward": (-1.0, 0.0, 0.0),
    "+y": (0.0, 1.0, 0.0),
    "y": (0.0, 1.0, 0.0),
    "left": (0.0, 1.0, 0.0),
    "-y": (0.0, -1.0, 0.0),
    "right": (0.0, -1.0, 0.0),
    "+z": (0.0, 0.0, 1.0),
    "z": (0.0, 0.0, 1.0),
    "up": (0.0, 0.0, 1.0),
    "-z": (0.0, 0.0, -1.0),
    "down": (0.0, 0.0, -1.0),
}


def _parse_world_dir(spec: str | Sequence[float], side: str) -> np.ndarray:
    if isinstance(spec, str):
        key = spec.strip().lower()
        is_left = str(side).lower().startswith("l")
        if key == "inward":
            vec = (0.0, -1.0, 0.0) if is_left else (0.0, 1.0, 0.0)
        elif key == "outward":
            vec = (0.0, 1.0, 0.0) if is_left else (0.0, -1.0, 0.0)
        elif key in _WORLD_DIR_ALIASES:
            vec = _WORLD_DIR_ALIASES[key]
        else:
            raise ValueError(
                f"Unknown direction {spec!r}; use a 3D vector [x,y,z] or one of "
                f"{sorted(list(_WORLD_DIR_ALIASES.keys()) + ['inward', 'outward'])}"
            )
        arr = np.asarray(vec, dtype=np.float64)
    else:
        arr = np.asarray([float(v) for v in spec], dtype=np.float64)
        if arr.shape != (3,):
            raise ValueError(f"Expected 3D direction vector, got shape {arr.shape}")
    nrm = float(np.linalg.norm(arr))
    if nrm < 1e-8:
        raise ValueError("Direction vector cannot be zero")
    return arr / nrm


def wuji_hand_quat(
    side: str,
    palm: str | Sequence[float] = "down",
    fingers: str | Sequence[float] = "forward",
) -> list[float]:
    """Exact `arm_*_end_link` `[qx,qy,qz,qw]` aligning Wuji hand palm normal and finger axis to world `base_link` vectors.

    URDF-verified Wuji hand local basis in `arm_*_end_link`:
      - Local `+Z`: finger extension axis (wrist -> fingertips).
      - Local `-Y` (right hand) / `+Y` (left hand): palm facing normal (finger curl side).
    Accepts 3D vectors `[vx, vy, vz]` or string shorthands:
      `'down'`, `'up'`, `'forward'`, `'back'`, `'left'`, `'right'`, `'inward'`, `'outward'`, `'+x'`, `'-x'`, `'+y'`, `'-y'`, `'+z'`, `'-z'`.
    """
    from scipy.spatial.transform import Rotation as _SciRot

    f_hat = _parse_world_dir(fingers, side)
    p_raw = _parse_world_dir(palm, side)
    p_orth = p_raw - float(np.dot(p_raw, f_hat)) * f_hat
    pn = float(np.linalg.norm(p_orth))
    if pn < 1e-5:
        raise ValueError(f"palm={palm!r} and fingers={fingers!r} are collinear; provide non-parallel directions")
    p_hat = p_orth / pn

    is_left = str(side).lower().startswith("l")
    z_hat = f_hat
    y_hat = p_hat if is_left else -p_hat
    x_hat = np.cross(y_hat, z_hat)
    xn = float(np.linalg.norm(x_hat))
    if xn < 1e-6:
        raise ValueError("Degenerate Wuji hand basis")
    x_hat = x_hat / xn
    y_hat = np.cross(z_hat, x_hat)
    R = np.column_stack([x_hat, y_hat, z_hat])
    q = _SciRot.from_matrix(R).as_quat()
    if q[3] < 0:
        q = -q
    return [round(float(v), 6) for v in q]


# ==============================================================================
# 2. Exact G2 Closed-Form Sagittal Torso Kinematics (`idx01..idx05_body_joint`)
# ==============================================================================
# Verified to 0.000 mm against G2_crsB_90D.urdf (`base_link -> arm_base_link`):
#   J1=(0.102, 0, 0.144), SHIN=0.36, THIGH=0.38, HIP_TO_TURN=0.149, TURN_TO_ARM_BASE=0.3085 -> TORSO=0.4575.
G2_J1_X: float = 0.102
G2_J1_Z: float = 0.144
G2_SHIN: float = 0.36
G2_THIGH: float = 0.38
G2_TORSO: float = 0.4575
G2_BODY_LIMITS: tuple[tuple[float, float], ...] = (
    (-1.0822, 0.0000),   # idx01_body_joint1 (ankle pitch about +Y, <=0 leans shin back)
    (0.0000, 2.6530),    # idx02_body_joint2 (knee pitch about +Y, >=0 bends knee forward)
    (-1.9070, 1.0390),   # idx03_body_joint3 (hip pitch about +Y)
    (-0.4364, 0.4364),   # idx04_body_joint4 (waist roll about +X)
    (-3.0456, 3.0456),   # idx05_body_joint5 (waist yaw about +Z)
)


def g2_body_posture(q5: Sequence[float]) -> dict[str, float]:
    """Forward kinematics for G2 5-DoF waist -> exact `(lean_deg, shoulder_z, shoulder_x, hip_x, hip_z, turn_deg)`."""
    if len(q5) < 5:
        raise ValueError(f"Expected 5 G2 waist joints, got {len(q5)}")
    j1, j2, j3, j4, j5 = [float(v) for v in q5[:5]]
    a1 = j1
    a2 = j1 + j2
    lean_rad = j1 + j2 + j3
    hip_x = G2_J1_X + G2_SHIN * math.sin(a1) + G2_THIGH * math.sin(a2)
    hip_z = G2_J1_Z + G2_SHIN * math.cos(a1) + G2_THIGH * math.cos(a2)
    # Valid for small/zero roll j4 (exact when j4 == 0)
    sh_x = hip_x + G2_TORSO * math.sin(lean_rad) * math.cos(j4)
    sh_z = hip_z + G2_TORSO * math.cos(lean_rad) * math.cos(j4)
    return {
        "lean_deg": round(math.degrees(lean_rad), 2),
        "shoulder_z": round(sh_z, 4),
        "shoulder_x": round(sh_x, 4),
        "hip_x": round(hip_x, 4),
        "hip_z": round(hip_z, 4),
        "roll_deg": round(math.degrees(j4), 2),
        "turn_deg": round(math.degrees(j5), 2),
    }


def solve_g2_body(
    lean_deg: float,
    shoulder_z: float,
    turn_deg: float = 0.0,
    *,
    cur_q5: Sequence[float] | None = None,
) -> list[float] | None:
    """Closed-form sagittal IK for G2 5-DoF waist achieving exact `(lean_deg, shoulder_z, turn_deg)` to <0.1mm."""
    lean = math.radians(float(lean_deg))
    turn = max(G2_BODY_LIMITS[4][0], min(G2_BODY_LIMITS[4][1], math.radians(float(turn_deg))))
    hip_z = float(shoulder_z) - G2_TORSO * math.cos(lean)
    dz = hip_z - G2_J1_Z
    if hip_z < 0.34 or hip_z > G2_J1_Z + G2_SHIN + G2_THIGH:
        return None

    best: list[float] | None = None
    best_cost = float("inf")
    # Search balanced hip_x in [-0.05, 0.25] (meters in base_link)
    for dx_hip in np.linspace(-0.152, 0.148, 241):
        hip_x = G2_J1_X + float(dx_hip)
        r2 = float(dx_hip) ** 2 + dz * dz
        r = math.sqrt(r2)
        if r > G2_SHIN + G2_THIGH - 1e-6 or r < abs(G2_SHIN - G2_THIGH) + 1e-6:
            continue
        cos_j2 = (r2 - G2_SHIN * G2_SHIN - G2_THIGH * G2_THIGH) / (2.0 * G2_SHIN * G2_THIGH)
        if cos_j2 < -1.0 or cos_j2 > 1.0:
            continue
        j2 = math.acos(max(-1.0, min(1.0, cos_j2)))
        if not (G2_BODY_LIMITS[1][0] - 1e-6 <= j2 <= G2_BODY_LIMITS[1][1] + 1e-6):
            continue
        phi = math.atan2(float(dx_hip), dz)
        psi = math.atan2(G2_THIGH * math.sin(j2), G2_SHIN + G2_THIGH * math.cos(j2))
        j1 = phi - psi
        if not (G2_BODY_LIMITS[0][0] - 1e-6 <= j1 <= G2_BODY_LIMITS[0][1] + 1e-6):
            continue
        j3 = lean - (j1 + j2)
        if not (G2_BODY_LIMITS[2][0] - 1e-6 <= j3 <= G2_BODY_LIMITS[2][1] + 1e-6):
            continue
        q5 = [
            max(G2_BODY_LIMITS[0][0], min(G2_BODY_LIMITS[0][1], j1)),
            max(G2_BODY_LIMITS[1][0], min(G2_BODY_LIMITS[1][1], j2)),
            max(G2_BODY_LIMITS[2][0], min(G2_BODY_LIMITS[2][1], j3)),
            0.0,
            turn,
        ]
        cost = (hip_x - G2_J1_X) ** 2 + 0.04 * (j1 * j1 + j2 * j2 + j3 * j3)
        if cur_q5 is not None and len(cur_q5) >= 3:
            cost += 0.02 * sum((q5[i] - float(cur_q5[i])) ** 2 for i in range(3))
        if cost < best_cost:
            best_cost = cost
            best = [round(v, 5) for v in q5]
    return best


# ==============================================================================
# 3. WBC RGB-D Visual Odometry (`ORB + WorldMap + 2D SE(2) RANSAC`)
# ==============================================================================
def estimate_base_motion_rgbd(
    rgb_pre: np.ndarray | None,
    wm_pre: np.ndarray | None,
    rgb_post: np.ndarray | None,
    wm_post: np.ndarray | None,
    *,
    max_features: int = 800,
    inlier_thresh_m: float = 0.035,
    max_z_diff_m: float = 0.07,
    ransac_iters: int = 240,
) -> dict[str, Any]:
    """Estimate actual mobile-base 2D SE(2) displacement `(dx, dy, dyaw_rad)` in pre-move `base_link`.

    For a static 3D point seen at `p_pre` before driving and `p_post` after driving:
        p_pre_xy = R(dyaw) @ p_post_xy + [dx, dy]
    Masking out the lower 24% of the frame avoids robot arms/hands/chassis foreground.
    """
    if rgb_pre is None or wm_pre is None or rgb_post is None or wm_post is None:
        return {"ok": False, "reason": "missing rgb or world_map"}
    if rgb_pre.shape[:2] != wm_pre.shape[:2] or rgb_post.shape[:2] != wm_post.shape[:2]:
        return {"ok": False, "reason": "rgb/world_map shape mismatch"}

    h, w = rgb_pre.shape[:2]
    gray1 = cv2.cvtColor(rgb_pre, cv2.COLOR_RGB2GRAY) if rgb_pre.ndim == 3 else rgb_pre
    gray2 = cv2.cvtColor(rgb_post, cv2.COLOR_RGB2GRAY) if rgb_post.ndim == 3 else rgb_post

    # Mask out lower foreground (arms/chassis), extreme 3% border, AND any pixels inside the robot's
    # horizontal manipulation envelope (r_xy < 0.95m in base_link) BEFORE running ORB so high-texture
    # carried boxes/trays/arms NEVER steal ORB's keypoint budget or trick RANSAC into a false zero-motion lock!
    base_mask = np.zeros((h, w), dtype=np.uint8)
    r0, r1 = int(h * 0.03), int(h * 0.76)
    c0, c1 = int(w * 0.03), int(w * 0.97)
    base_mask[r0:r1, c0:c1] = 255
    upper_row_limit = int(h * 0.44)

    def _build_bg_mask(wm: np.ndarray) -> tuple[np.ndarray, bool]:
        rxy = np.hypot(wm[:, :, 0], wm[:, :, 1])
        valid = np.all(np.isfinite(wm), axis=-1) & (rxy <= 6.5)
        far = (base_mask > 0) & valid & (rxy >= 0.95)
        if int(far.sum()) >= 400:
            return (far.astype(np.uint8) * 255), True
        # Close-wall fallback: allow 0.50..6.5m strictly in the upper 44% of the frame (above arms/carried items)
        up = (base_mask > 0) & valid & (rxy >= 0.50)
        up[upper_row_limit:, :] = False
        comb = far | up
        return (comb.astype(np.uint8) * 255), False

    mask1, used_far1 = _build_bg_mask(wm_pre)
    mask2, used_far2 = _build_bg_mask(wm_post)

    orb = cv2.ORB_create(nfeatures=int(max_features), fastThreshold=10)
    kp1, des1 = orb.detectAndCompute(gray1, mask1)
    kp2, des2 = orb.detectAndCompute(gray2, mask2)
    if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:
        return {"ok": False, "reason": f"insufficient ORB features ({len(kp1 or [])}, {len(kp2 or [])})"}

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des1, des2)
    if len(matches) < 8:
        return {"ok": False, "reason": f"insufficient matches ({len(matches)})"}
    matches = sorted(matches, key=lambda m: m.distance)[:300]

    pts_pre_far: list[np.ndarray] = []
    pts_post_far: list[np.ndarray] = []
    rxy_far: list[float] = []
    pts_pre_upper: list[np.ndarray] = []
    pts_post_upper: list[np.ndarray] = []
    rxy_upper: list[float] = []
    for m in matches:
        u1, v1 = kp1[m.queryIdx].pt
        u2, v2 = kp2[m.trainIdx].pt
        r1i, c1i = int(round(v1)), int(round(u1))
        r2i, c2i = int(round(v2)), int(round(u2))
        if not (0 <= r1i < h and 0 <= c1i < w and 0 <= r2i < h and 0 <= c2i < w):
            continue
        p1 = wm_pre[r1i, c1i]
        p2 = wm_post[r2i, c2i]
        if not (np.all(np.isfinite(p1)) and np.all(np.isfinite(p2))):
            continue
        r1_xy = math.hypot(float(p1[0]), float(p1[1]))
        r2_xy = math.hypot(float(p2[0]), float(p2[1]))
        if r1_xy > 6.5 or r2_xy > 6.5:
            continue
        # Static background on flat floor preserves Z in base_link!
        if abs(float(p1[2]) - float(p2[2])) > float(max_z_diff_m):
            continue
        if r1_xy >= 0.95 and r2_xy >= 0.95:
            pts_pre_far.append(p1[:2])
            pts_post_far.append(p2[:2])
            rxy_far.append(0.5 * (r1_xy + r2_xy))
        elif r1_xy >= 0.50 and r2_xy >= 0.50 and r1i < upper_row_limit and r2i < upper_row_limit:
            pts_pre_upper.append(p1[:2])
            pts_post_upper.append(p2[:2])
            rxy_upper.append(0.5 * (r1_xy + r2_xy))

    if len(pts_pre_far) >= 8:
        pts_pre, pts_post, rxy_list = pts_pre_far, pts_post_far, rxy_far
    else:
        pts_pre = pts_pre_far + pts_pre_upper
        pts_post = pts_post_far + pts_post_upper
        rxy_list = rxy_far + rxy_upper

    n = len(pts_pre)
    if n < 6:
        return {"ok": False, "reason": f"insufficient 3D static background correspondences ({n})"}

    P1 = np.asarray(pts_pre, dtype=np.float64)   # (N, 2)
    P2 = np.asarray(pts_post, dtype=np.float64)  # (N, 2)
    RXY = np.asarray(rxy_list, dtype=np.float64)

    def _fit_se2(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
        """Solve a ≈ R(yaw) @ b + t in least-squares sense."""
        ca = np.mean(a, axis=0)
        cb = np.mean(b, axis=0)
        ac = a - ca
        bc = b - cb
        # Maximize sum(ac_i . R(yaw) bc_i) = cos(yaw)*sum(ac_x*bc_x + ac_y*bc_y) + sin(yaw)*sum(ac_y*bc_x - ac_x*bc_y)
        c_sum = float(np.sum(ac[:, 0] * bc[:, 0] + ac[:, 1] * bc[:, 1]))
        s_sum = float(np.sum(ac[:, 1] * bc[:, 0] - ac[:, 0] * bc[:, 1]))
        yaw = math.atan2(s_sum, c_sum)
        cy, sy = math.cos(yaw), math.sin(yaw)
        Rm = np.array([[cy, -sy], [sy, cy]], dtype=np.float64)
        t = ca - Rm @ cb
        return float(t[0]), float(t[1]), float(yaw)

    rng = np.random.default_rng(42)
    best_inliers: np.ndarray | None = None
    best_cnt = 0
    thr2 = float(inlier_thresh_m) ** 2
    for _ in range(int(ransac_iters)):
        idx = rng.choice(n, size=2, replace=False)
        d_pre = float(np.linalg.norm(P1[idx[0]] - P1[idx[1]]))
        d_post = float(np.linalg.norm(P2[idx[0]] - P2[idx[1]]))
        if d_pre < 0.08 or abs(d_pre - d_post) > 0.05:
            continue
        dx, dy, yaw = _fit_se2(P1[idx], P2[idx])
        cy, sy = math.cos(yaw), math.sin(yaw)
        pred = np.column_stack([cy * P2[:, 0] - sy * P2[:, 1] + dx, sy * P2[:, 0] + cy * P2[:, 1] + dy])
        err2 = np.sum((P1 - pred) ** 2, axis=1)
        inl = err2 <= thr2
        cnt = int(inl.sum())
        if cnt > best_cnt:
            best_cnt = cnt
            best_inliers = inl

    if best_inliers is None or best_cnt < 5:
        return {"ok": False, "reason": f"RANSAC consensus too low ({best_cnt}/{n})"}

    dx, dy, yaw = _fit_se2(P1[best_inliers], P2[best_inliers])
    cy, sy = math.cos(yaw), math.sin(yaw)
    pred = np.column_stack([cy * P2[best_inliers, 0] - sy * P2[best_inliers, 1] + dx, sy * P2[best_inliers, 0] + cy * P2[best_inliers, 1] + dy])
    rms_mm = float(np.sqrt(np.mean(np.sum((P1[best_inliers] - pred) ** 2, axis=1)))) * 1000.0
    med_rxy = float(np.median(RXY[best_inliers]))
    inlier_ratio = float(best_cnt) / float(max(1, n))

    # Anti-foreground-lock sanity check: if RANSAC claims near-zero motion while the upper background
    # clearly changed appearance or depth, suppress false zero-motion lock instead of triggering [BASE_BLOCKED]!
    if math.hypot(dx, dy) < 0.025 and abs(yaw) < 0.025:
        r_top0, r_top1 = int(h * 0.04), int(h * 0.44)
        c_top0, c_top1 = int(w * 0.05), int(w * 0.95)
        bg_mae = float(np.mean(np.abs(gray1[r_top0:r_top1, c_top0:c_top1].astype(np.float32) - gray2[r_top0:r_top1, c_top0:c_top1].astype(np.float32))))
        wm1_top = wm_pre[r_top0:r_top1, c_top0:c_top1].reshape(-1, 3)
        wm2_top = wm_post[r_top0:r_top1, c_top0:c_top1].reshape(-1, 3)
        f1 = np.all(np.isfinite(wm1_top), axis=1)
        f2 = np.all(np.isfinite(wm2_top), axis=1)
        depth_shift = 0.0
        if int(f1.sum()) >= 50 and int(f2.sum()) >= 50:
            rxy1 = np.hypot(wm1_top[f1, 0], wm1_top[f1, 1])
            rxy2 = np.hypot(wm2_top[f2, 0], wm2_top[f2, 1])
            depth_shift = abs(float(np.median(rxy2)) - float(np.median(rxy1)))
        if bg_mae > 10.0 or depth_shift > 0.08:
            return {
                "ok": False,
                "reason": f"foreground_lock_suppressed(bg_mae={bg_mae:.1f}, depth_shift={depth_shift:.2f}m)",
            }

    return {
        "ok": True,
        "dx": round(dx, 4),
        "dy": round(dy, 4),
        "dyaw_rad": round(yaw, 4),
        "dyaw_deg": round(math.degrees(yaw), 2),
        "inliers": int(best_cnt),
        "n_corr": int(n),
        "inlier_ratio": round(inlier_ratio, 3),
        "median_rxy_m": round(med_rxy, 3),
        "rms_mm": round(rms_mm, 2),
    }
