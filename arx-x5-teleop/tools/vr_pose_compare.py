"""Compare the PICO hand rotation with the gripper's, stage by stage (offline, read only).

Input: the CSV(s) written when the stack is started with ``VR_POSE_LOG_DIR=<dir>``
(see ``src/teleop_client/vr/diag_log.py``).

    python tools/vr_pose_compare.py robodojo/logs/vr_pose/vr_pose_left_*.csv [--min-seconds 2]

Per engagement (one grip press) and per channel it compares three series, all as the
change since the grip, in the same physical sense:

  hand      PICO controller pointing axis (-Z of the grip): azimuth about up, elevation, and
            the twist about it (roll)
  target    the retargeted link6 tool axis (+x): azimuth about the base z, elevation, twist
  measured  the measured link6 tool axis, same

and reports, for yaw / pitch / roll:

  gain      slope of gripper vs hand (1.0 = follows 1:1, < 0 = the wrong way, ~0 = ignored)
  reverse%  share of the time the hand is > 8 deg away from its grip pose while the gripper
            moved the opposite way
  lag ms    delay at which the gripper series best matches the hand series
  jitter    RMS angular acceleration (deg/s^2) of each stage; the ratios say where the
            shake enters: hand (PICO tracking) -> target (retarget + filter) -> measured
            (IK + joint following)

Reading the result:
  target gain/reverse% bad            -> the retarget (hand -> target), not PICO and not IK;
  target good, measured gain/lag bad  -> IK / joint following / limits;
  jitter(target)/jitter(hand) > 2     -> the retarget amplifies hand noise;
  jitter(measured)/jitter(target) > 1.5 -> IK or the joints add shake;
  jitter(hand) itself high at rest    -> the PICO tracking.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from teleop_client.vr.retarget import twist_angle  # noqa: E402

D = np.degrees
CHANNELS = ("yaw", "pitch", "roll")
REVERSE_THRESHOLD_DEG = 8.0


def load(path: str) -> dict[str, np.ndarray]:
    # the first line is a "# mono0=... wall0=..." clock comment: genfromtxt(names=True) would take it as the header
    with open(path) as f:
        lines = [line for line in f if not line.startswith("#")]
    if len(lines) < 2:
        return {}
    table = np.genfromtxt(lines, delimiter=",", names=True)
    return {name: np.atleast_1d(table[name]) for name in table.dtype.names}


def segments(t: np.ndarray, latched: np.ndarray, gap_s: float = 0.2) -> list[slice]:
    starts = [0, *np.nonzero((np.diff(t) > gap_s) | (latched[1:] > 0.5))[0] + 1, len(t)]
    return [slice(a, b) for a, b in zip(starts[:-1], starts[1:], strict=True) if b - a > 1]


def _unwrap_delta(angle: np.ndarray) -> np.ndarray:
    angle = np.unwrap(angle)
    return angle - angle[0]


def _roll(rotations: Rotation, axis: np.ndarray) -> np.ndarray:
    first = rotations[0]
    angles = np.array([twist_angle((first.inv() * r).as_matrix(), axis) for r in rotations])
    return _unwrap_delta(angles)


def hand_series(c: dict[str, np.ndarray], sl: slice) -> dict[str, np.ndarray]:
    rot = Rotation.from_quat(np.c_[c["pqx"], c["pqy"], c["pqz"], c["pqw"]][sl])
    pointing = rot.apply([0.0, 0.0, -1.0])  # XR: -Z forward, +X right, +Y up
    return {
        "yaw": _unwrap_delta(np.arctan2(-pointing[:, 0], -pointing[:, 2])),  # + = left
        "pitch": np.arcsin(np.clip(pointing[:, 1], -1, 1)) - np.arcsin(np.clip(pointing[0, 1], -1, 1)),
        "roll": _roll(rot, np.array([0.0, 0.0, -1.0])),
    }


def tool_series(c: dict[str, np.ndarray], prefix: str, sl: slice) -> dict[str, np.ndarray]:
    rot = Rotation.from_quat(np.c_[c[prefix + "qx"], c[prefix + "qy"], c[prefix + "qz"], c[prefix + "qw"]][sl])
    axis = rot.apply([1.0, 0.0, 0.0])  # link6 +x, base z up
    return {
        "yaw": _unwrap_delta(np.arctan2(axis[:, 1], axis[:, 0])),  # + = CCW from above = left
        "pitch": np.arcsin(np.clip(axis[:, 2], -1, 1)) - np.arcsin(np.clip(axis[0, 2], -1, 1)),
        "roll": _roll(rot, np.array([1.0, 0.0, 0.0])),
    }


def gain(hand: np.ndarray, other: np.ndarray) -> float:
    denom = float(hand @ hand)
    return float(hand @ other / denom) if denom > 1e-9 else float("nan")


def reverse_share(hand: np.ndarray, other: np.ndarray) -> float:
    active = np.abs(hand) > np.radians(REVERSE_THRESHOLD_DEG)
    moved = np.abs(other) > np.radians(2.0)
    use = active & moved
    return float(100.0 * np.mean(np.sign(hand[use]) != np.sign(other[use]))) if use.any() else float("nan")


def lag_ms(hand: np.ndarray, other: np.ndarray, fs: float, max_s: float = 1.0) -> float:
    best, best_lag = -np.inf, 0
    for lag in range(0, int(max_s * fs) + 1):
        a, b = hand[: len(hand) - lag], other[lag:]
        if len(a) < 5 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
            continue
        score = float(np.corrcoef(a, b)[0, 1])
        if score > best:
            best, best_lag = score, lag
    return 1000.0 * best_lag / fs


def jitter(series: np.ndarray, fs: float) -> float:
    """RMS angular acceleration, deg/s^2 (second difference)."""
    if len(series) < 4:
        return float("nan")
    return float(np.sqrt(np.mean((np.diff(series, 2) * fs * fs) ** 2)) * 180.0 / np.pi)


def report(path: str, min_seconds: float) -> None:
    c = load(path)
    if not c:
        print(f"\n=== {path}  (no rows: this hand was never engaged)")
        return
    t = c["t"]
    print(f"\n=== {path}  ({len(t)} rows)")
    for sl in segments(t, c["latched"]):
        span = t[sl][-1] - t[sl][0]
        if span < min_seconds:
            continue
        fs = (len(t[sl]) - 1) / span
        hand, target, measured = hand_series(c, sl), tool_series(c, "t", sl), tool_series(c, "m", sl)
        print(f"-- grip {t[sl][0]:.1f}s..{t[sl][-1]:.1f}s ({span:.1f}s, {fs:.0f} Hz); hand range yaw/pitch/roll "
              + "/".join(f"{D(np.ptp(hand[ch])):.0f}" for ch in CHANNELS) + " deg")
        print(f"   {'':6s} {'gain(target)':>12s} {'gain(meas)':>11s} {'rev%(tgt)':>10s} {'rev%(meas)':>11s} "
              f"{'lag tgt ms':>11s} {'lag meas ms':>12s} | {'jit hand':>9s} {'jit tgt':>8s} {'jit meas':>9s}  deg/s^2")
        for ch in CHANNELS:
            h, tg, me = hand[ch], target[ch], measured[ch]
            if np.ptp(h) < np.radians(5.0):
                print(f"   {ch:6s} (hand moved < 5 deg: gain / lag not meaningful) "
                      f"jitter hand {jitter(h, fs):.0f} target {jitter(tg, fs):.0f} measured {jitter(me, fs):.0f} deg/s^2")
                continue
            print(f"   {ch:6s} {gain(h, tg):12.2f} {gain(h, me):11.2f} {reverse_share(h, tg):10.1f} "
                  f"{reverse_share(h, me):11.1f} {lag_ms(h, tg, fs):11.0f} {lag_ms(h, me, fs):12.0f} | "
                  f"{jitter(h, fs):9.0f} {jitter(tg, fs):8.0f} {jitter(me, fs):9.0f}")
        err = np.linalg.norm(
            np.c_[c["tx"], c["ty"], c["tz"]][sl] - np.c_[c["mx"], c["my"], c["mz"]][sl], axis=1
        )
        dead = c["raw_yaw_deg"][sl]
        swallowed = np.abs(dead) > 10.0
        share = f"{100.0 * np.mean(np.abs(c['applied_yaw_deg'][sl][swallowed]) < 0.05):.0f}%" if swallowed.any() else "n/a"
        print(f"   target-vs-measured position error mean {1000 * err.mean():.0f} mm; "
              f"yaw swallowed by the coupling deadband in {share} of the ticks where |raw yaw| > 10 deg")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", nargs="+")
    parser.add_argument("--min-seconds", type=float, default=2.0)
    args = parser.parse_args()
    for path in args.csv:
        report(path, args.min_seconds)


if __name__ == "__main__":
    main()
