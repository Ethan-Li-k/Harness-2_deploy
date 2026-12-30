"""EXACT B0-EE offline FK / IK checks on the control machine, through the B0-EE CLIENT's own code (exact_b0ee_rollout.EEStudentClient:
state28 / solve / residuals). No node, no server, no motion. Run ONLY while no robot client runs (JAX CPU load).
  T1  FK(state14 raw joints) == the delivery's observation.eef (state28[:, :16]): pos (mm) / angle (deg), joint-zero correction on / off
  T2  IK(action.eef chunk t..t+H-1, seed state14[t]) vs the recorded action joints: arm-joint MAE rows 1..16 (B0 metric) and max;
      FK(IK) residuals; dt 0.04 and 1/30
  T3  one 50-row IK: p50 / p95 ms
  T4  (--dump = b0ee gate _dump.npz) IK(B0-EE predicted EE, seed state14) vs GT joints: arm-joint MAE rows 1..16 (B0 v2 40k = 0.0095);
      floor IK(GT EE); guard trip rate at the client defaults
usage: taskset -c 0-3 python test/ee_ik_check.py --data test/ee_ik_heldout10.npz [--dump X_dump.npz] [--n 150] --out test/ee_ik_check.json"""
import argparse, json, os, sys, time, types
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import exact_b0ee_rollout as R

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--dump", default=None); ap.add_argument("--n", type=int, default=150)
ap.add_argument("--out", required=True)
a = ap.parse_args()
d = dict(np.load(a.data)); H, EX = 50, 16
ARM = np.r_[R.ARM_JOINTS[0], R.ARM_JOINTS[1]]


def client(dt, corr=True):
    c = object.__new__(R.EEStudentClient)
    c.a = types.SimpleNamespace(ik_dt=dt, no_joint_zero_correction=not corr, exec=EX, ik_pos_tol=0.01, ik_rot_tol_deg=5.0, ik_jump_rad=0.2)
    from robots.zoo.arx_x5 import station
    station.JOINT_ZERO_CORRECTION = corr
    c.build()
    return c


def angle(q1, q2):
    q1 = q1 / np.linalg.norm(q1, axis=-1, keepdims=True); q2 = q2 / np.linalg.norm(q2, axis=-1, keepdims=True)
    return np.degrees(2 * np.arccos(np.clip(np.abs((q1 * q2).sum(-1)), 0, 1)))


res = {"data": a.data, "frames": int(len(d["state14"]))}
rng = np.random.default_rng(0)
# ---- T1
for corr in (True, False):
    c = client(0.04, corr)
    idx = rng.choice(len(d["state14"]), size=min(2000, len(d["state14"])), replace=False)
    s = np.array([c.state28(d["state14"][i]) for i in idx])
    t = d["state28"][idx]
    pe = np.stack([np.linalg.norm(s[:, o:o + 3] - t[:, o:o + 3], axis=1) for o in (0, 8)], 1) * 1000
    ae = np.stack([angle(s[:, o + 3:o + 7], t[:, o + 3:o + 7]) for o in (0, 8)], 1)
    res[f"T1_corr_{corr}"] = {"pos_mm_median": np.median(pe, 0).tolist(), "pos_mm_max": pe.max(0).tolist(),
                              "ang_deg_median": np.median(ae, 0).tolist(), "ang_deg_max": ae.max(0).tolist(),
                              "quat_sign_same_frac": float((np.sign(s[:, [3, 11]]) == np.sign(t[:, [3, 11]])).mean())}
    print("T1 corr", corr, res[f"T1_corr_{corr}"], flush=True)
corr = res["T1_corr_True"]["pos_mm_median"][0] <= res["T1_corr_False"]["pos_mm_median"][0]
res["T1_use_correction"] = bool(corr)
# ---- T2 / T3
b = d["bounds"]; starts = []
for _ in range(a.n):
    s0, s1 = b[rng.integers(len(b))]; starts.append((int(rng.integers(s0, s1)), int(s1 - 1)))
for dt in (0.04, 1 / 30):
    c = client(dt, corr)
    c.solve(c.solver.fk_chunk(np.tile(d["state14"][0], (H, 1))), d["state14"][0])  # compile
    mae, mx, pmax, rmax, jmax, ms = [], [], [], [], [], []
    for t0, last in starts:
        rows = np.minimum(np.arange(t0, t0 + H), last)
        ee, seed = d["action16"][rows], d["state14"][t0]
        tt = time.perf_counter(); j = c.solve(ee, seed); ms.append(1e3 * (time.perf_counter() - tt))
        err = np.abs(j[:EX, ARM] - d["action14"][rows][:EX, ARM])
        mae.append(err.mean()); mx.append(err.max())
        p, r, jp = c.residuals(j, ee, seed); pmax.append(p[:EX].max()); rmax.append(np.degrees(r[:EX].max())); jmax.append(jp[:EX].max())
    key = f"T2_dt_{dt:.4f}"
    res[key] = {"n": len(starts), "joint_mae_exec_mean": float(np.mean(mae)), "joint_mae_exec_median": float(np.median(mae)),
                "joint_abs_max_p95": float(np.percentile(mx, 95)), "res_pos_mm_p95": float(np.percentile(pmax, 95) * 1000),
                "res_rot_deg_p95": float(np.percentile(rmax, 95)), "jump_rad_p99": float(np.percentile(jmax, 99)),
                "T3_ms_p50": float(np.percentile(ms, 50)), "T3_ms_p95": float(np.percentile(ms, 95))}
    print(key, res[key], flush=True)
# ---- T4
if a.dump:
    z = dict(np.load(a.dump)); c = client(0.04, corr)
    c.solve(c.solver.fk_chunk(np.tile(z["state14"][0], (H, 1))), z["state14"][0])
    m_pred, m_floor, trips = [], [], 0
    for i in range(len(z["frame"])):
        seed = z["state14"][i]
        jp = c.solve(z["pred_ee"][i], seed); jg = c.solve(z["gt_ee"][i], seed)
        m_pred.append(np.abs(jp[:EX, ARM] - z["gt_joint"][i][:EX, ARM]).mean()); m_floor.append(np.abs(jg[:EX, ARM] - z["gt_joint"][i][:EX, ARM]).mean())
        p, r, jj = c.residuals(jp, z["pred_ee"][i], seed)
        trips += bool(p[:EX].max() > 0.01 or np.degrees(r[:EX].max()) > 5 or jj[:EX].max() > 0.2)
    res["T4"] = {"n": len(m_pred), "pred_joint_mae_exec": float(np.mean(m_pred)), "floor_ik_gt_joint_mae_exec": float(np.mean(m_floor)),
                 "b0_v2_40k_ref": 0.0095, "guard_trip_frac": trips / len(m_pred)}
    print("T4", res["T4"], flush=True)
json.dump(res, open(a.out, "w"), indent=1)
print("wrote", a.out)
