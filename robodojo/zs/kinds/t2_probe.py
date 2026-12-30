"""T2 measurement probe (T040): move one arm through a few wrist-camera viewpoints, record images + joints + T1 KPNet.

Card (tier T2, params.t2_round = the open round):
  params:
    t2_round: 1
    arm: right                     # left | right: the arm that moves (the other one holds)
    poses:                         # visited in order, then both arms go HOME
      - look_at: [x, y, z]         # station point (m) the wrist camera looks at
        dist_m: 0.25               # camera - point distance
        elev_deg: 60               # 90 = straight down
        azim_deg: 180              # station-xy direction point -> camera (0 = +x, 180 = toward the robot)
        roll_deg: 0                # about the optical axis
      - q_deg: [j1, j2, j3, j4, j5, j6]   # or explicit raw joints of that arm (deg)
    settle_s: 1.0                  # wait after arriving
    frames: 3                      # snapshots per pose (three cameras each)
    kpnet: true                    # also query the T1 KPNet on the moving arm's wrist image (service down -> images only)
Every pose is checked first, without moving: IK within the gate's joint margins (pos < 5 mm, rot < 3 deg) and a
simulated 30 Hz joint line through the safety gate from the previous pose (no refusal). Infeasible poses are skipped
and reported. All motion goes through ctx.make_world() (gate + record + space / q).
"""
from __future__ import annotations

import json
import time

import numpy as np

from .. import common as C
from ..t2ik import core as T2

MOVES_ARM = True
DESCRIPTION = "T2 测量探索：一只手带腕部相机依次到几个观察位姿，存三路图像 + 关节 + T1 KPNet 读数，然后回 HOME"

POS_TOL_M, ROT_TOL_RAD = 0.005, np.radians(3.0)


def _arm(v) -> int:
    if v in (0, 1):
        return int(v)
    s = str(v).lower()
    if s in ("left", "l"):
        return 0
    if s in ("right", "r"):
        return 1
    raise ValueError(f"arm 必须是 left / right，不是 {v!r}")


def cam_pose_look_at(target, dist_m, elev_deg, azim_deg, roll_deg=0.0) -> np.ndarray:
    """Station pose of an OpenCV camera (z forward, y image-down) at dist_m from target, seen from (azim, elev)."""
    t = np.asarray(target, np.float64)
    el, az = np.radians(elev_deg), np.radians(azim_deg)
    h = np.array([np.cos(az), np.sin(az), 0.0])
    p = t + dist_m * (np.cos(el) * h + np.sin(el) * np.array([0, 0, 1.0]))
    z = (t - p) / np.linalg.norm(t - p)
    up = np.array([0, 0, 1.0])
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-3:
        x = np.cross(-h, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z], axis=1)
    r = np.radians(roll_deg)
    Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R @ Rz, p
    return T


def wrist_mount(calib_path, arm: int) -> np.ndarray:
    c = json.loads(open(calib_path, encoding="utf-8").read())
    return np.asarray(c["wrist_cameras"][C.WRISTS[arm]]["T_link6_cam"], np.float64)


def solve(fk, q_start, arm, T_link6, margin_rad):
    q = np.asarray(q_start, np.float64).copy()
    ep = er = np.inf
    for _ in range(8):
        q, ep, er = fk.solve_link6(q, arm, T_link6, margin_rad=margin_rad)
        if ep < 1e-4 and er < 1e-4:
            break
    return q, ep, er


def gate_feasible(gate, q_from, q_to, max_ticks: int = 6000) -> tuple[bool, str, int]:
    """Simulate the 30 Hz joint line q_from -> q_to through the gate assuming perfect tracking; (ok, why, ticks)."""
    last = np.asarray(q_from, np.float64).copy()
    target = np.asarray(q_to, np.float64)
    arms = np.r_[C.ARM_JOINTS[0], C.ARM_JOINTS[1]]
    saved = gate.refusals_in_a_row
    try:
        for k in range(max_ticks):
            r = gate.check(target, last, last, 0.0, "")
            if r.verdict in ("refused", "stop"):
                return False, "; ".join(r.reasons), k
            last = r.cmd
            if np.abs(last[arms] - target[arms]).max() < 1e-6:
                return True, "ok", k
        return False, "没走到（裁剪后无法到达，可能是限位余量）", max_ticks
    finally:
        gate.refusals_in_a_row = saved


def plan(ctx, q0) -> tuple[list, list]:
    """(targets [(i, q14)], skipped [{i, why}]) without moving."""
    p = ctx.card.get("params") or {}
    arm = _arm(p.get("arm", "right"))
    gate = ctx.gate
    fk = gate.fk
    margin = float(np.max(np.broadcast_to(np.asarray(gate.cfg["margin_deg"], float), (6,)))) + 0.5
    mount = wrist_mount(ctx.calib, arm) if ctx.calib else None
    prev = np.asarray(q0, np.float64).copy()
    targets, skipped = [], []
    for i, pose in enumerate(p.get("poses") or []):
        q = prev.copy()
        if "q_deg" in pose:
            q[C.ARM_JOINTS[arm]] = np.radians(np.asarray(pose["q_deg"], float))
        elif "look_at" in pose:
            if mount is None:
                skipped.append({"i": i, "why": "没有标定文件，算不了相机位姿"})
                continue
            Tc = cam_pose_look_at(pose["look_at"], float(pose.get("dist_m", 0.25)), float(pose.get("elev_deg", 60)),
                                  float(pose.get("azim_deg", 180)), float(pose.get("roll_deg", 0)))
            T6 = Tc @ np.linalg.inv(mount)
            q, ep, er = solve(fk, prev, arm, T6, np.radians(margin))
            if ep > POS_TOL_M or er > ROT_TOL_RAD:
                skipped.append({"i": i, "why": f"IK 够不到（位置差 {ep * 1000:.1f} mm，姿态差 {np.degrees(er):.1f}°）"})
                continue
        else:
            skipped.append({"i": i, "why": "位姿要写 look_at 或 q_deg"})
            continue
        ok, why, n = gate_feasible(gate, prev, q)
        if not ok:
            skipped.append({"i": i, "why": f"闸门模拟不通过：{why}"})
            continue
        targets.append((i, q))
        prev = q
    return targets, skipped


def run(ctx):
    card = ctx.card
    ok, why, use = T2.admit(card, ctx.zs_dir)
    if not ok:
        ctx.trial.event("t2_refused", why=why, usage=use)
        print(f"✗ T2 不允许运行这张卡：{why}")
        return "refused_t2", {"why": why, "usage": use}
    p = card.get("params") or {}
    arm = _arm(p.get("arm", "right"))
    world = ctx.make_world(max_trial_s=min(float(use["remaining_s"]), float(ctx.gate.cfg["max_trial_s"])))
    targets, skipped = plan(ctx, world.last)
    ctx.trial.event("t2_probe_plan", arm=arm, n_targets=len(targets), skipped=skipped)
    print(f"T2 探测：{len(targets)} 个位姿可行，跳过 {len(skipped)} 个" + (f"：{skipped}" if skipped else ""))
    settle, frames, use_kp = float(p.get("settle_s", 1.0)), int(p.get("frames", 3)), bool(p.get("kpnet", True))
    t0 = time.monotonic()
    readings, outcome = [], "ok"
    try:
        for i, q in targets:
            if not world.move_raw(q, mode="run"):
                outcome = "partial"
                ctx.trial.event("t2_probe_move_timeout", pose=i)
                break
            time.sleep(settle)
            for k in range(frames):
                qm, _, _, images, _ = ctx.link.snapshot()
                rec = {"pose": i, "frame": k, "q_raw": np.asarray(qm).tolist(),
                       "link6": ctx.gate.fk.link6(qm, arm).tolist(), "images": {}}
                for cam in C.CAMS:
                    if cam in images:
                        rec["images"][cam] = str(ctx.trial.image(f"probe_p{i:02d}_f{k}_{cam}", images[cam]).name)
                if use_kp and C.WRISTS[arm] in images:
                    from ..t2ik import kpq
                    try:
                        rec["kpnet"] = kpq.detect_rgb(images[C.WRISTS[arm]], C.WRISTS[arm],
                                                      base=T2.load_cfg(ctx.zs_dir).get("kp_url") or kpq.BASE, timeout=2.0)
                    except Exception as e:  # noqa: BLE001
                        rec["kpnet_error"] = repr(e)[:200]
                readings.append(rec)
                ctx.trial.event("t2_probe_frame", **{k2: v for k2, v in rec.items() if k2 != "q_raw"})
                time.sleep(0.2)
    finally:   # robot time is booked even when the trial stops (gate / q); a stop holds the arms (zs rule), no homing
        T2.write_t2_json(ctx.trial, time.monotonic() - t0, kind="t2_probe", arm=arm, round=p.get("t2_round"),
                         n_targets=len(targets), skipped=skipped, home_ok=None)
        ctx.trial.save_json("probe.json", readings)
    home_ok = world.go_home(open_grippers=False)
    T2.write_t2_json(ctx.trial, time.monotonic() - t0, kind="t2_probe", arm=arm, round=p.get("t2_round"),
                     n_targets=len(targets), skipped=skipped, home_ok=home_ok)
    return (outcome if home_ok else "home_failed"), {"poses_done": len({r["pose"] for r in readings}), "frames": len(readings),
                                                    "skipped": skipped, "kpnet_ok": sum("kpnet" in r for r in readings)}
