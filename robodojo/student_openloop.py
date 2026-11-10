"""Open-loop check of the sim S1-S3 student on recorded real plug teleop (no robot): at sampled frames of
S1-S3 feed the recorded view and state, exactly as student_rollout.py would, and compare the predicted
chunk with what the operator did next.

    python robodojo/student_openloop.py <raw dir> <out.json> --url http://127.0.0.1:26520/ [--episodes 190-200]

Time: one sim step ~ --stride raw frames (3: the real teleop moves ~3x slower than the sim teacher, see
real_to_s13.py). For k sim steps ahead the prediction chunk[k-1] is compared with the recorded action
k * stride frames later. Reported per stage, per arm that moves (the giver in S1/S2, both in S3):
* joint_err_k: |pred - real| max over the six joints (rad), against a "hold still" baseline (the state);
* dir_cos_k: cosine between the predicted and the real joint displacement (direction, speed-free);
* tip_cos_k / tip_ratio_k: the same for the fingertip displacement (sim FK) and its length ratio;
* grip_agree_k: predicted command closed (< 0.5) == recorded command closed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import real_to_s13 as R  # noqa: E402
import student_rollout as S  # noqa: E402

KS = (5, 15, 30)


def episodes_arg(text: str, available: list[int]) -> list[int]:
    out = []
    for part in text.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            out += [e for e in available if int(lo) <= e <= (int(hi) if hi else 10 ** 9)]
        elif part:
            out.append(int(part))
    return [e for e in out if e in available]


def fk_tips(q14_sim: np.ndarray, K) -> np.ndarray:
    out = []
    for arm, o in (("left", 0), ("right", 7)):
        T = np.asarray(K.tcp(K.fk(arm, q14_sim[o:o + 6])))
        out.append(T[:3, 3] if T.ndim == 2 else T[:3])
    return np.stack(out)


def evaluate_episode(raw: Path, ep: int, client, K, every: int, stride: int) -> list[dict]:
    import pyarrow.parquet as pq
    d = pq.read_table(raw / f"data/chunk-000/episode_{ep:06d}.parquet",
                      columns=["observations.state.qpos", "action.qpos", "observations.state.eef"]).to_pydict()
    state = np.asarray(d["observations.state.qpos"], float)
    action = np.asarray(d["action.qpos"], float)
    tips_ws = R.fingertips(np.asarray(d["observations.state.eef"], float))
    seg = R.segment(state, action, tips_ws)
    if seg.get("kind") != "handover" or seg.get("t3") is None:
        return []
    t0, t1, t2, t3 = seg["t0"], seg["t1"], seg["t2"], seg["t3"]
    giver = 0 if seg["giver"] == "L" else 1
    kmax = max(KS) * stride
    frames = np.arange(t0, min(t3, len(state) - 1 - kmax), every)
    if len(frames) == 0:
        return []
    imgs = {c: R.decode(raw / f"videos/chunk-000/observation.images.{c}/episode_{ep:06d}.mp4", frames) for c in R.CAMS}
    s_sim, a_sim = S.to_sim(state), S.to_sim(action)
    rows = []
    for j, t in enumerate(frames):
        stage = "S1" if t < t1 else "S2" if t < t2 else "S3"
        prev = a_sim[t - 1] if t > 0 else s_sim[t]
        st = S.student_state(s_sim[t], prev)
        chunk = client.infer(np.stack([imgs[c][j] for c in R.CAMS]), st)
        arms = [giver] if stage != "S3" else [0, 1]
        tip0 = fk_tips(s_sim[t], K)
        r = dict(ep=ep, t=int(t), stage=stage)
        for k in KS:
            pred, real = chunk[k - 1], a_sim[t + k * stride]
            tp, tr = fk_tips(pred, K), fk_tips(real, K)
            je, jh, dc, tc, tq = [], [], [], [], []
            for a in arms:
                idx = S.ARM_JOINTS[a]
                je.append(np.abs(pred[idx] - real[idx]).max())
                jh.append(np.abs(st[idx] - real[idx]).max())
                dp, dr = pred[idx] - st[idx], real[idx] - st[idx]
                if np.linalg.norm(dr) > 0.02:
                    dc.append(float(dp @ dr / (np.linalg.norm(dp) * np.linalg.norm(dr) + 1e-9)))
                vp, vr = tp[a] - tip0[a], tr[a] - tip0[a]
                if np.linalg.norm(vr) > 0.01:
                    tc.append(float(vp @ vr / (np.linalg.norm(vp) * np.linalg.norm(vr) + 1e-9)))
                    tq.append(float(np.linalg.norm(vp) / np.linalg.norm(vr)))
            r[f"joint_err_{k}"] = float(np.mean(je))
            r[f"hold_err_{k}"] = float(np.mean(jh))
            r[f"dir_cos_{k}"] = float(np.mean(dc)) if dc else None
            r[f"tip_cos_{k}"] = float(np.mean(tc)) if tc else None
            r[f"tip_ratio_{k}"] = float(np.mean(tq)) if tq else None
            r[f"grip_agree_{k}"] = float(np.mean([(pred[g] < 0.5) == (real[g] < 0.5) for g in S.GRIPS]))
        rows.append(r)
    return rows


def summarize(rows: list[dict]) -> dict:
    out = {}
    for stage in ("S1", "S2", "S3", "all"):
        sel = [r for r in rows if stage == "all" or r["stage"] == stage]
        if not sel:
            continue
        s = dict(n=len(sel))
        for key in sel[0]:
            if key in ("ep", "t", "stage"):
                continue
            v = [r[key] for r in sel if r[key] is not None]
            if v:
                s[key] = round(float(np.median(v)), 3)
        out[stage] = s
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--url", default="http://127.0.0.1:26520/")
    ap.add_argument("--episodes", default="190-")
    ap.add_argument("--every", type=int, default=15, help="raw frames between sampled frames")
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--sim-kin", required=True, help="dir with pyrua_locate (robodojo_kinematics, sim FK)")
    a = ap.parse_args(argv)
    sys.path.insert(0, a.sim_kin)
    from pyrua_locate.hosts import robodojo_kinematics as K
    available = sorted(json.loads(line)["episode_index"] for line in open(a.raw / "meta/episodes.jsonl"))
    eps = episodes_arg(a.episodes, available)
    client = S.StudentClient(a.url, timeout=120)
    rows = []
    for ep in eps:
        got = evaluate_episode(a.raw, ep, client, K, a.every, a.stride)
        rows += got
        print(f"ep{ep}: {len(got)} frames", flush=True)
    result = dict(student=client.ready().get("trained"), episodes=eps, every=a.every, stride=a.stride,
                  summary=summarize(rows), rows=rows)
    a.out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result["summary"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
