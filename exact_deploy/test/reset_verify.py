import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import importlib
for modname in ("exact_b0_rollout", "exact_b1_rollout"):
    R = importlib.import_module(modname)
    run = Path(sys.argv[1])
    files = sorted((run / "blocks").glob("[0-9][0-9][0-9][0-9].npz"))
    q = np.asarray(np.load(files[-1])["measured"].reshape(-1, 14)[-1], np.float64)
    path, start = R.load_path(run)
    kin = R.Kin(str(R.HERE / "configs" / "x5_vr.py"))
    home = R.home_pose(); ms = 0.3 / R.PUBLISH_HZ
    p = R.plan_direct_home(kin, q, home, ms)
    print(modname, "final pose ->", None if p is None else (p[0], len(p[1]), "worst cm", (p[3] * 100).round(1)))
    if p is not None:
        print("   plan ends at HOME err deg", round(R.home_error_deg(p[1][-1]), 2), "max step rad", float(np.abs(np.diff(np.r_[q[None], p[1]], axis=0)).max().round(4)))
    P = np.array(path[::5]); m = R.pose_metrics(kin, P); i = int(m[:, 1].argmin())
    qc = P[i]; pc = R.plan_direct_home(kin, qc, home, ms)
    print("   tightest path pose grip gap cm", round(m[i, 1] * 100, 1), "-> plan", None if pc is None else (pc[0], "worst grip cm", round(pc[3][1] * 100, 1)))
    if modname == "exact_b0_rollout":
        # strictness: from that tight pose, does every accepted plan keep the gripper gap >= now - slack?
        if pc is not None: assert pc[3][1] >= min(m[i, 1], R.GRIP_SAFE_M) - 0.005
