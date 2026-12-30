"""Where does the shake come from? One report over a full-chain log directory (offline, read only).

    python tools/vr_chain_report.py robodojo/logs/chain/<run> [--min-seconds 2]

Input: the CSVs written when the stack is started through ``robodojo/record_chain.sh`` (or with
``VR_POSE_LOG_DIR``), see ``src/teleop_client/vr/diag_log.py``:

  vr_raw_<hand>_*.csv    PICO frames at the sender's own rate
  vr_pose_<hand>_*.csv   retarget ticks (hand -> target link6 pose, measured link6 pose)
  arm_<arm>_*.csv        IK stages per tick: ik -> proj -> cand -> act (-> measured)

Sections (per hand / arm):

  1 PICO      rate, interval jitter, orientation / position noise while the hand is nearly still
  2 RETARGET  hand -> target link6 gain / reverse% / lag / jitter (tools/vr_pose_compare.py)
  3 ARM       per phase (approach = until the first gripper command change, align = after it):
              the jitter ladder ik -> proj -> cand -> act -> measured, what each stage removed or
              added, joints at their command limit, holds, and whether the wrist neighbours of a
              limit-pinned joint shake more
  4 READING   the stage where the joint jitter grows the most, in one line

Jitter = RMS joint acceleration (deg/s^2, second difference on the real tick times).
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vr_pose_compare  # noqa: E402

D = np.degrees
LIM = np.radians([[-150, 180], [0, 210], [0, 180], [-90, 90], [-90, 90], [-120, 120]])
MARGIN = np.radians(5.0)
STAGES = ("ik", "proj", "cand", "act", "meas")
STAGE_NOTE = {"ik": "raw IK (+ J6 roll)", "proj": "clipped into the command range", "cand": "after smoothing (if on) + caps",
              "act": "published after the safety gate", "meas": "measured joints"}
JOINTS = [f"J{i}" for i in range(1, 7)]


def load(path: Path) -> dict[str, np.ndarray]:
    """CSV with a '#' clock comment and a header; the 'note' column of the arm logs is text."""
    with path.open() as f:
        lines = [ln for ln in f if not ln.startswith("#")]
    header = lines[0].strip().split(",")
    cols = {name: [] for name in header}
    for ln in lines[1:]:
        parts = ln.rstrip("\n").split(",")
        if len(parts) != len(header):
            continue  # torn last line of a run that was cut
        for name, value in zip(header, parts, strict=True):
            cols[name].append(value)
    out = {}
    for name, values in cols.items():
        try:
            out[name] = np.asarray(values, dtype=np.float64)
        except ValueError:
            out[name] = np.asarray(values, dtype=object)
    return out


def jitter(x: np.ndarray, t: np.ndarray) -> np.ndarray:
    """RMS second derivative (deg/s^2) of columns of x (n, k) on the real tick times."""
    if len(t) < 5:
        return np.full(x.shape[1], np.nan)
    dt = np.diff(t)
    ok = (dt > 1e-3) & (dt < 0.2)
    v = np.diff(x, axis=0) / dt[:, None]
    a = np.diff(v, axis=0) / (0.5 * (dt[1:] + dt[:-1]))[:, None]
    keep = ok[1:] & ok[:-1]
    return D(np.sqrt(np.mean(a[keep] ** 2, axis=0))) if keep.any() else np.full(x.shape[1], np.nan)


def best_lag_ms(command: np.ndarray, measured: np.ndarray, t: np.ndarray) -> float:
    fs = (len(t) - 1) / max(t[-1] - t[0], 1e-6)
    grid = np.arange(t[0], t[-1], 1.0 / 60.0)
    a, m = np.interp(grid, t, command), np.interp(grid, t, measured)
    best, lag = -np.inf, 0
    for k in range(0, int(0.6 * 60)):
        x, y = a[: len(a) - k], m[k:]
        if len(x) < 20 or x.std() < 1e-9 or y.std() < 1e-9:
            continue
        score = float(np.corrcoef(x, y)[0, 1])
        if score > best:
            best, lag = score, k
    del fs
    return 1000.0 * lag / 60.0


def section_pico(path: Path) -> None:
    c = load(path)
    t = c["t"]
    on = c["engaged"] > 0.5
    print(f"\n=== 1 PICO  {path.name}: {len(t)} frames, engaged {100 * on.mean():.0f}%")
    if len(t) < 10:
        return
    dt = np.diff(t) * 1000
    print(f"   rate {1000 / np.median(dt):.0f} Hz | interval ms p50/p95/max {np.median(dt):.1f}/{np.percentile(dt, 95):.1f}/{dt.max():.0f} "
          f"| gaps > 50 ms: {(dt > 50).sum()} | seq jumps: {(np.diff(c['seq']) != 1).sum()}")
    sender = np.diff(c["client_ms"])
    print(f"   sender interval ms p50/p95: {np.median(sender):.1f}/{np.percentile(sender, 95):.1f} "
          f"(receive - sender jitter p95 {np.percentile(np.abs(np.diff(t) * 1000 - sender), 95):.1f} ms)")
    from scipy.spatial.transform import Rotation as R

    rot = R.from_quat(np.c_[c["pqx"], c["pqy"], c["pqz"], c["pqw"]])
    pos = np.c_[c["px"], c["py"], c["pz"]]
    k = max(5, int(0.5 / np.median(np.diff(t))))
    ker = np.ones(k) / k
    smooth_pos = np.stack([np.convolve(pos[:, i], ker, mode="same") for i in range(3)], axis=1)
    speed = np.r_[0, np.linalg.norm(np.diff(smooth_pos, axis=0), axis=1) / np.maximum(np.diff(t), 1e-3)]
    still = (speed < 0.02) & on
    still[:k] = still[-k:] = False
    if still.sum() > 30:
        res_pos = np.linalg.norm(pos - smooth_pos, axis=1)[still] * 1000
        mean = R.from_rotvec(np.stack([np.convolve(rot.as_rotvec()[:, i], ker, mode="same") for i in range(3)], axis=1))
        res_rot = D((rot * mean.inv()).magnitude())[still]
        print(f"   hand nearly still ({still.sum()} frames): orientation noise RMS {np.sqrt(np.mean(res_rot ** 2)):.3f} deg, "
              f"position noise RMS {np.sqrt(np.mean(res_pos ** 2)):.2f} mm")
    else:
        print("   (hand never nearly still while engaged: no rest-noise figure)")


def phases(grip: np.ndarray, moving: np.ndarray, n: int) -> dict[str, slice]:
    changes = np.nonzero(np.abs(np.diff(grip)) > 0.5)[0]
    first = int(np.argmax(moving > 0.5)) if (moving > 0.5).any() else 0
    cut = int(changes[0]) if len(changes) else n // 2
    return {"approach": slice(first, cut), "align": slice(cut, n)}


def section_arm(path: Path, min_seconds: float) -> None:
    c = load(path)
    t = c["t"]
    n = len(t)
    print(f"\n=== 3 ARM  {path.name}: {n} ticks, {t[-1] - t[0]:.0f} s, moving {100 * (c['moving'] > 0.5).mean():.0f}%")
    if n < 20:
        return
    stage = {s: np.stack([c[f"{s}{j}"] for j in range(1, 7)], axis=1) for s in STAGES}
    notes = Counter(re.sub(r"[-+]?\d+\.?\d*", "N", str(v)) for v, m in zip(c["note"], c["moving"], strict=True) if str(v))
    held = int(((c["active"] > 0.5) & (c["moving"] < 0.5)).sum())
    print(f"   held ticks {held} ({100 * held / n:.1f}%) | step/lead-capped ticks {100 * (c['step_capped'] > 0.5).mean():.1f}%")
    for text, count in notes.most_common(4):
        print(f"     {count:5d} x {text[:110]}")
    for name, sl in phases(c["grip_act"], c["moving"], n).items():
        tt = t[sl]
        if len(tt) < 20 or tt[-1] - tt[0] < min_seconds:
            continue
        print(f"-- {name}: {tt[-1] - tt[0]:.0f} s, {len(tt)} ticks")
        print(f"   jitter deg/s^2 {'':>22s} " + " ".join(f"{j:>6s}" for j in JOINTS))
        ladder = {}
        for s in STAGES:
            ladder[s] = jitter(stage[s][sl], tt)
            print(f"   {s:5s} {STAGE_NOTE[s]:<27s} " + " ".join(f"{v:6.0f}" for v in ladder[s]))
        for a, b, what in (("ik", "proj", "projection into the command range"), ("proj", "cand", "smoothing (if on) + step / lead caps"),
                           ("cand", "act", "safety gate"), ("act", "meas", "arm response")):
            removed = D(np.sqrt(np.mean((stage[b][sl] - stage[a][sl]) ** 2, axis=0)))
            print(f"   {what:<36s} changes the command by RMS " + " ".join(f"{v:5.2f}" for v in removed) + " deg")
        act = stage["act"][sl]
        pinned = ((act <= LIM[:, 0] + MARGIN + 1e-3) | (act >= LIM[:, 1] - MARGIN - 1e-3))
        print(f"   at the command limit (5 deg margin), % of ticks     " + " ".join(f"{100 * v:6.0f}" for v in pinned.mean(0)))
        for j in (3, 4, 5):
            if pinned[:, j].sum() < 15:
                continue
            near = np.convolve(pinned[:, j].astype(float), np.ones(15), mode="same") > 0
            others = [k for k in (3, 4, 5) if k != j]
            inside = jitter(act[near][:, others], tt[near]) if near.sum() > 8 else np.full(2, np.nan)
            outside = jitter(act[~near][:, others], tt[~near]) if (~near).sum() > 8 else np.full(2, np.nan)
            print(f"   {JOINTS[j]} at its limit for {pinned[:, j].sum()} ticks: neighbours {JOINTS[others[0]]}/{JOINTS[others[1]]} command jitter "
                  f"{inside[0]:.0f}/{inside[1]:.0f} inside that window vs {outside[0]:.0f}/{outside[1]:.0f} outside")
        lags = [best_lag_ms(act[:, j], stage["meas"][sl][:, j], tt) for j in range(6)]
        print("   measured follows the published command with a delay of ms " + " ".join(f"{v:5.0f}" for v in lags))
        # reading: where does the (mean) jitter grow the most between consecutive stages?
        mean = {s: float(np.nanmean(ladder[s])) for s in STAGES}
        steps = [(mean[b] / max(mean[a], 1e-9), a, b) for a, b in zip(STAGES[:-2], STAGES[1:-1], strict=True)]
        ratio, a, b = max(steps)
        print(f"   READING {name}: mean joint jitter ik {mean['ik']:.0f} -> act {mean['act']:.0f} -> measured {mean['meas']:.0f}; "
              f"the largest growth before the arm is {a}->{b} (x{ratio:.2f})"
              + ("; the arm itself already filters it" if mean["meas"] < 0.6 * mean["act"] else "; the arm reproduces it"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--min-seconds", type=float, default=2.0)
    args = parser.parse_args()
    meta = args.directory / "meta.json"
    if meta.exists():
        import json

        m = json.loads(meta.read_text())
        print(f"run {args.directory.name}: code {m['git']['describe']} (diff {m['git']['uncommitted_diff_sha256'][:10] or 'clean'}), "
              f"config {Path(m['config_path']).name}, started {m['clock']['wall_iso']}")
    files = sorted(args.directory.glob("*.csv"))
    if not files:
        raise SystemExit(f"no CSV in {args.directory}")
    for path in (f for f in files if f.name.startswith("vr_raw_")):
        section_pico(path)
    for path in (f for f in files if f.name.startswith("vr_pose_")):
        print(f"\n=== 2 RETARGET  {path.name}")
        vr_pose_compare.report(str(path), args.min_seconds)
    for path in (f for f in files if f.name.startswith("arm_")):
        section_arm(path, args.min_seconds)


if __name__ == "__main__":
    main()
