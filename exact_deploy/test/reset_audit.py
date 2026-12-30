"""EXACT offline: replay plan_direct_home / retrace checks on a recorded run final pose (no node, no motion)."""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import exact_b0_rollout as R
run = Path(sys.argv[1])
files = sorted((run / "blocks").glob("[0-9][0-9][0-9][0-9].npz"))
last = np.load(files[-1])
q = np.asarray(last["measured"].reshape(-1, 14)[-1], np.float64)
path, start = R.load_path(run)
print("final meas grip", q[6].round(3), q[13].round(3), "| HOME err deg", round(R.home_error_deg(q), 1), "| start HOME err", round(R.home_error_deg(start), 2))
kin = R.Kin(str(R.HERE / "configs" / "x5_vr.py"))
C = kin.clearance
print("min_z_m", C.min_z_m, "pair_limits max", float(np.max(C.pair_limits())))
home = R.home_pose()
now = R.pose_metrics(kin, q)[0]
print("now link/grip/lowz (cm):", (now * 100).round(1))
link_limit = float(np.max(C.pair_limits()))
max_step = 0.3 / R.PUBLISH_HZ
for name, stages in R.DIRECT_PLANS.items():
    x = q.copy(); x[list(R.GRIPS)] = 1.0; poses = []
    for arms in stages:
        idx = np.concatenate([R.ARM_JOINTS[a] for a in arms]); a0, b = x.copy(), x.copy(); b[idx] = home[idx]
        n = max(1, int(np.ceil(np.abs(b - a0)[idx].max() / max_step)))
        poses += [a0 + (b - a0) * i / n for i in range(1, n + 1)]; x = b
    m = R.pose_metrics(kin, np.array(poses)); w = m.min(axis=0); am = m.argmin(axis=0)
    c = [bool(w[0] >= min(now[0], link_limit) - 0.005), bool(w[1] >= now[1] - 0.005), bool(w[2] >= min(now[2], C.min_z_m) - 0.005)]
    print(f"{name:28s} n={len(poses):4d} worst link/grip/lowz cm {(w*100).round(1)} at idx {am} ok(link,grip,z)={c}")
    print("   first-quarter grip trend cm:", (m[: max(1, len(m)//4):max(1, len(m)//20), 1] * 100).round(1))
joints = np.r_[R.ARM_JOINTS[0], R.ARM_JOINTS[1]]
off = float(np.degrees(min(np.abs(p[joints] - q[joints]).max() for p in path)))
print("retrace: path len", len(path), "nearest-point off deg", round(off, 2))
print("final q raw", q.round(3).tolist())
print("home raw   ", home.round(3).tolist())
