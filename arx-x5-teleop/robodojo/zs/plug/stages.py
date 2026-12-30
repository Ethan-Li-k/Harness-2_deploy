"""zs/plug S1-S3 (T039): the sim pi05 student, executed through World (every 30 Hz row: keys -> gate -> record).

Same loop as student_rollout.run_sync (md5 a4b3278d, the sim harness' synchronous chunks): infer with the arms still,
execute the first `exec_rows` (5) rows, one sim step = 40 ms x slow (3), linear interpolation at 30 Hz, re-infer.
Around the student (execution layer, not training data; the same as the real framework since 11-11):
anchor 'command' (no gravity-sag re-anchoring), GripLock (binary steady grippers + release interlock),
HandoverGuard (T001 keep-out / re-grasp), block scaling (fingertip <= 4.5 cm, link6 <= 0.33 rad per block).
T045 (11-16, default on, params.student can turn them off): the S1 midline guard of the 11-11 runs (midline.py, giver
finger ends kept 3 mm behind the charger's mid plane until it clamps; T016) and the table compensation (tablecomp.py:
the student sees the hands 10 mm higher, its commands are lowered 10 mm: real table = sim table - 10 mm).
The student has no stage input: S1..S3 are milestones of one continuous rollout (Milestones).

`chunk_filter(stage, chunk_sim, ctx) -> chunk_sim` is the T2 skill hook (zs.t2.skillpack.SkillPack.filter_chunk):
applied to every raw student chunk before anything else; errors there are logged and the chunk is used unchanged.
"""
from __future__ import annotations

import time

import numpy as np

from .. import common as C
from ..world import Refused
from .guard import HandoverGuard
from .seat import HandoverSeat
from .tablecomp import from_student, shift_arms, to_student
from .student import GripLock, Milestones, anchor_joints, interpolate, scale_block, student_state

STAGES = ("S1", "S2", "S3")


class StudentDefaults:
    exec_rows = 5
    slow = 3.0
    anchor = "command"
    anchor_tol_deg = 3.0
    block_tip_m = 0.045
    block_rot_rad = 0.33
    max_steps = 400
    # T045 (user 11-16, trials 316 / 317): the 3D-printed (sim asset) charger reads 0.49-0.51 in either gripper (teleop
    # ep408-437: p50 0.504 left / 0.502 right; the old commercial charger read 0.3-0.5). With hold_band (0.3, 0.5) and the
    # guard's mis_band (0.5, 0.8) a good receiver grasp at 0.51 counted as "closed on the giver's fingers" (forced
    # re-grasp opens, 317 blocks 26 / 29 / 35) and as "not holding" (the giver's release interlock refused every open the
    # student asked for, 317 blocks 34-55). Both bands moved clear of 0.50.
    hold_band = (0.3, 0.57)
    guard_mis_band = (0.60, 0.80)
    grip_min_closed = 15
    grip_open_confirm = 3
    handover_zone_m = 0.15
    guard = True
    max_latency_s = 3.0
    # T045 (user 11-16: as in the first successful plug runs of 11-11, + the 10 mm table offset)
    midline = True               # S1 midline guard on the giver (zs/plug/midline.py, copy of T016 s1_midline.py)
    midline_arm = 1              # giver = right (all R->L layouts); task.py sets 1 - insert_arm
    midline_margin_m = 0.003
    midline_depth_max_m = 0.12
    midline_max_shift_m = 0.020
    table_dz_m = 0.010           # real table below the student's (sim) table: state +dz, commands -dz (tablecomp.py)
    # T045 (user 11-16 22:1x, trials 310 / 311): gravity sag feed-forward + receiver offset toward the charger in z
    sag_comp = True              # commands raised by the measured steady sag (cmd z - measured z at block start, EMA)
    sag_alpha = 0.5
    sag_max_m = 0.015
    # win/claude 11-17 (trials 318 / 319): the 4 cm down put one receiver finger on the charger's end face (blocked
    # 4-5 s) and did not fix the shallow grasp (that is along the charger, not world z) -> off; replaced by seat.py
    recv_dz_m = 0.0              # receiver's z offset toward the charger in the handover (S1 reached .. S3); 0 = off
    recv_dz_zone_m = 0.25        # starts when the fingertips are closer than this
    recv_dz_ramp_blocks = 3
    recv_dz_dir = "down"         # down | up | auto (toward the giver's fingertip height)
    handover_floor_m = 0.03      # S2..S3: giver's fingertip not commanded below (its height at S2 - this); 0 = off
    # win/claude 11-17 handover seat (seat.py): receiver centred on the giver's jaw (y -> 0) and pushed to seat_z from
    # the giver's jaw plane while its gripper is open; frozen once it closes
    seat = True
    seat_z_m = 0.022             # guard keep-out is 0.020
    seat_engage_z_m = 0.075      # charger end ~ +55 mm from the giver's jaw plane
    seat_max_dy_m = 0.025
    seat_max_dz_m = 0.035


def _tips(fk, q):
    return np.stack([fk.tip(q, 0), fk.tip(q, 1)])


def _rot_angle(fk, qa, qb, arm):
    Ra, Rb = fk.link6(qa, arm)[:3, :3], fk.link6(qb, arm)[:3, :3]
    return float(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1)))


def run_student(world, client, trial, stop_after: str = "S3", params: dict | None = None, chunk_filter=None,
                state: dict | None = None, log_images: bool = True) -> dict:
    """Run the student until milestone `stop_after` (S1 / S2 / S3) is reached, the charger drops, max_steps, or a stop.
    `state` (optional dict) carries Milestones / GripLock / guard across calls (T2 calls stage by stage).
    Returns {result, reached, giver, steps, blocks, refusals, latency_ms_median}. Raises ZsStop subclasses except
    Refused (refusals are counted; after the gate's limit the operator decides)."""
    P = StudentDefaults()
    for k, v in (params or {}).items():
        if hasattr(P, k):
            setattr(P, k, v)
    fk = world.gate.fk
    st = state if state is not None else {}
    ms = st.setdefault("ms", Milestones())
    lock = st.setdefault("grip_lock", GripLock(min_closed=P.grip_min_closed, open_confirm=P.grip_open_confirm,
                                               zone_m=P.handover_zone_m, hold_band=tuple(P.hold_band)))
    guard = st.setdefault("guard", HandoverGuard(fk, mis_band=tuple(P.guard_mis_band)) if P.guard else None)
    seat = st.setdefault("seat", HandoverSeat(fk, seat_z=P.seat_z_m, engage_z=P.seat_engage_z_m, max_dy=P.seat_max_dy_m,
                                              max_dz=P.seat_max_dz_m) if P.seat else None)
    if "midline" not in st:
        st["midline"], why = None, "params.student.midline = false"
        if P.midline:
            try:
                from .midline import S1MidlineFilter
                st["midline"] = S1MidlineFilter(fk, arm=int(P.midline_arm), margin=P.midline_margin_m,
                                                depth_max=P.midline_depth_max_m, max_shift=P.midline_max_shift_m)
                why = None
            except Exception as e:  # noqa: BLE001  (no cv2 / no calibration file: the guard is off, the run goes on)
                why = repr(e)
        trial.event("s1_midline", on=st["midline"] is not None, why=why, arm=int(P.midline_arm),
                    margin_m=P.midline_margin_m, depth_max_m=P.midline_depth_max_m, max_shift_m=P.midline_max_shift_m)
        print(f"  S1 中线约束：{'开' if st['midline'] is not None else '关（' + str(why) + '）'}"
              f"（{C.ARM_NAMES[int(P.midline_arm)]} 指尖留在充电器中线后 {P.midline_margin_m * 1000:.0f} mm）；"
              f"桌面补偿 {P.table_dz_m * 1000:.0f} mm；交接间距 {'开' if guard is not None else '关'}；"
              f"重力下垂前馈 {'开' if P.sag_comp else '关'}（≤ {P.sag_max_m * 1000:.0f} mm）；"
              f"交接时接收手向充电器偏 {P.recv_dz_m * 100:.0f} cm", flush=True)
    midline = st["midline"]
    dz = float(P.table_dz_m or 0.0)
    tc_miss = st.setdefault("table_ik_miss", [0, 0])
    zo = st.setdefault("zoff", {"sag": [0.0, 0.0], "used": [0.0, 0.0], "recv_k": 0, "recv_sign": 0.0, "recv_arm": None})
    st.setdefault("blocks", 0)
    step_s = C.SIM_DT * P.slow
    tol = np.radians(P.anchor_tol_deg)
    lat, refusals, result = [], 0, "max_steps"
    trial.event("student_start", stop_after=stop_after, params={k: getattr(P, k) for k in dir(P) if not k.startswith("_")},
                reached=dict(ms.reached), url=getattr(client, "url", None))
    if stop_after in ms.reached:
        return {"result": f"reached {stop_after}", "reached": dict(ms.reached), "giver": ms.giver, "steps": ms.step,
                "blocks": 0, "refusals": 0, "latency_ms_median": None}
    step0 = ms.step
    while ms.step - step0 < P.max_steps:
        obs = world.observe()
        q = obs.q
        imgs = np.stack([C.letterbox224(obs.images[c]) for c in C.CAMS])
        # the student's own last command = what was sent minus this framework's z offsets (sag / receiver)
        intended = shift_arms(fk, world.last, [-u for u in zo["used"]])[0] if any(zo["used"]) else world.last.copy()
        seat_on = seat is not None and seat.arm is not None and float(np.linalg.norm(seat.last_d)) >= 1e-4
        if seat_on:                                     # and minus the handover seat offset (seat.py)
            intended = seat.unshift(intended)
        intended[list(C.GRIPS)] = world.last[list(C.GRIPS)]
        tips_cmd = _tips(fk, world.last)
        tips_now = _tips(fk, q)
        prev_cmd = zo.get("prev_cmd_tip")
        zo["prev_cmd_tip"] = tips_cmd.copy()
        if P.sag_comp and prev_cmd is not None:   # sync loop: the arms are still here; only blocks whose command hardly
            for a in (0, 1):                      # moved (< 8 mm) count, so tracking lag is not taken for sag
                e = float(tips_cmd[a, 2] - tips_now[a, 2])
                if abs(e) < 0.03 and float(np.linalg.norm(tips_cmd[a] - prev_cmd[a])) < 0.008:
                    zo["sag"][a] = (1 - P.sag_alpha) * zo["sag"][a] + P.sag_alpha * float(np.clip(e, 0.0, P.sag_max_m))
        extra = [zo["sag"][a] if P.sag_comp else 0.0 for a in (0, 1)]
        if P.recv_dz_m and "S1" in ms.reached and ms.giver is not None:
            rc, gv = 1 - ms.giver, ms.giver
            if zo["recv_k"] == 0 and np.linalg.norm(tips_now[0] - tips_now[1]) < P.recv_dz_zone_m:
                # toward the charger: user 11-16 "左臂夹爪的位置太过靠上" -> down by default; auto = toward the giver's tip
                zo["recv_sign"] = {"down": -1.0, "up": 1.0}.get(str(P.recv_dz_dir),
                                                               float(np.sign(tips_now[gv, 2] - tips_now[rc, 2]) or -1.0))
                zo["recv_arm"] = rc
                trial.event("recv_dz_start", arm=rc, sign=zo["recv_sign"], dz_m=P.recv_dz_m,
                            recv_tip_z=round(float(tips_now[rc, 2]), 4), giver_tip_z=round(float(tips_now[gv, 2]), 4))
                print(f"  交接偏置：{C.ARM_NAMES[rc]} 沿 z {'向下' if zo['recv_sign'] < 0 else '向上'} "
                      f"{P.recv_dz_m * 100:.0f} cm（朝充电器，{P.recv_dz_ramp_blocks} 块内加满）", flush=True)
            if zo["recv_arm"] == rc:
                zo["recv_k"] += 1
                extra[rc] += zo["recv_sign"] * P.recv_dz_m * min(1.0, zo["recv_k"] / max(1, P.recv_dz_ramp_blocks))
        # anchor (the old framework's gravity handling, 'command'): an arm that tracks what was SENT (within tol) is
        # given the student's own command; otherwise its measured pose minus the offsets in use (never the offsets)
        if any(zo["used"]) or seat_on:
            q_wo = shift_arms(fk, q, [-u for u in zo["used"]])[0] if any(zo["used"]) else np.asarray(q, np.float64).copy()
            if seat_on:
                q_wo = seat.unshift(q_wo)
            anchor = anchor_joints(q, world.last, P.anchor, tol)
            for a, idx in enumerate(C.ARM_JOINTS):
                anchor[idx] = intended[idx] if np.array_equal(anchor[idx], world.last[idx]) else q_wo[idx]
        else:
            anchor = anchor_joints(q, intended, P.anchor, tol)
        anchor_s, m_ = to_student(fk, anchor, dz)
        tc_miss[0] += m_
        s_in = student_state(C.to_sim(anchor_s), C.to_sim(intended))
        t0 = time.monotonic()
        chunk = client.infer(imgs, s_in)
        lat.append(time.monotonic() - t0)
        if lat[-1] > P.max_latency_s:
            trial.event("student_slow", latency_s=round(lat[-1], 3))
        if chunk_filter is not None:
            ctx = {"q_raw": q.copy(), "tips_station": tips_now, "stage": _stage_now(ms), "step": ms.step,
                   "giver": ms.giver, "reached": dict(ms.reached)}
            try:
                c2 = np.asarray(chunk_filter(_stage_now(ms), chunk.copy(), ctx), np.float64)
                if c2.shape != chunk.shape or not np.all(np.isfinite(c2)):
                    raise ValueError(f"filter output {c2.shape}")
                chunk = c2
            except Exception as e:  # noqa: BLE001
                trial.event("skill_filter_error", error=repr(e))
        rows = C.to_raw(chunk[:P.exec_rows])
        rows[:, list(C.GRIPS)] = np.clip(chunk[:P.exec_rows, list(C.GRIPS)], 0, 1)
        rows, m_, ok_last = from_student(fk, rows, dz, extra)
        tc_miss[1] += m_
        zo["used"] = [extra[a] if ok_last[a] else 0.0 for a in (0, 1)]
        # handover height floor (11-16 310 / 311: both hands went down together ~9 cm during the handover, the student's
        # own commands): from S2 on the giver's commanded fingertip stays >= its height at S2 - handover_floor_m
        if P.handover_floor_m and "S2" in ms.reached and "S3" not in ms.reached and ms.giver is not None:
            gv = ms.giver
            if zo.get("floor") is None:
                zo["floor"] = float(tips_now[gv, 2]) - float(P.handover_floor_m)
                trial.event("handover_floor", arm=gv, floor_z=round(zo["floor"], 4), tip_z=round(float(tips_now[gv, 2]), 4))
            nfl = 0
            for k in range(len(rows)):
                z = float(fk.tip(rows[k], gv)[2])
                if z < zo["floor"]:
                    g_ = rows[k, list(C.GRIPS)].copy()
                    d = [0.0, 0.0]
                    d[gv] = zo["floor"] - z
                    rows[k], _ = shift_arms(fk, rows[k], d)
                    rows[k, list(C.GRIPS)] = g_
                    nfl += 1
            if nfl:
                trial.event("handover_floor_hit", rows=nfl)
        disp = np.linalg.norm(_tips(fk, rows[-1]) - tips_now, axis=1)
        rot = np.array([_rot_angle(fk, q, rows[-1], a) for a in (0, 1)])
        rows, fracs = scale_block(world.last, rows, disp, rot, P.block_tip_m, P.block_rot_rad)
        notes = []
        lock.observe(q)
        ctx = {"ms": ms, "grip_lock": lock}
        defer, force = set(), set()
        if guard is not None:
            defer, force, gn = guard.gate(q, ctx)
            notes += gn
        mctx = {"ms": ms, "link": world.link}
        if midline is not None:
            notes += midline.gate(q, mctx)[2]
        for k in range(len(rows)):
            rows[k], gn = lock.step(rows[k], q, tips_now, defer, force if k == 0 else ())
            notes += gn
            if midline is not None:                     # T016 order: midline before the handover guard
                rows[k], gn = midline.filter_row(rows[k], q, mctx)
                notes += gn
            if seat is not None:                        # seat before the guard: the keep-out has the last word
                rows[k], gn = seat.filter_row(rows[k], q, ctx)
                notes += gn
            if guard is not None:
                rows[k], gn = guard.filter_row(rows[k], q, ctx)
                notes += gn
        stop = None
        block_start = world.last.copy()
        t_start = time.monotonic()
        k_next = 1
        n_ticks = int(round(len(rows) * step_s * C.PUBLISH_HZ))
        for i in range(1, n_ticks + 1):
            target = interpolate(block_start, rows, step_s, i / C.PUBLISH_HZ)
            try:
                world._send(target)
            except Refused as e:
                refusals += 1
                stop = f"refused: {e}"
                break
            qm = world.link.snapshot()[0]
            while i / C.PUBLISH_HZ >= k_next * step_s - 1e-9 and k_next <= len(rows) and not stop:
                r = ms.update(C.to_sim(world.last), C.to_sim(qm), _tips(fk, qm))
                k_next += 1
                if r == "drop":
                    stop = "drop"
                elif stop_after in ms.reached:
                    stop = f"reached {stop_after}"
            if stop:
                break
            time.sleep(max(0.0, t_start + i / C.PUBLISH_HZ - time.monotonic()))
        n = st["blocks"]
        st["blocks"] += 1
        _save_block(trial, n, obs.images if log_images else None, imgs, s_in, chunk, rows, q)
        trial.event("student_block", n=n, step=ms.step, latency_s=round(lat[-1], 3), scale=[round(f, 3) for f in fracs],
                    notes=sorted(set(notes)), reached=dict(ms.reached), giver=ms.giver, stop=stop,
                    guard=(guard.drain_log() if guard is not None else []) + (midline.drain_log() if midline is not None else [])
                    + (seat.drain_log() if seat is not None else []),
                    table_ik_miss=list(tc_miss),
                    zoff_mm=dict(sag=[round(v * 1000, 1) for v in zo["sag"]], used=[round(v * 1000, 1) for v in zo["used"]]))
        print(f"  [{n}] 步 {ms.step} | {lat[-1] * 1000:.0f} ms | 夹爪指令 {rows[-1, 6]:.2f}/{rows[-1, 13]:.2f} "
              f"实测 {q[6]:.2f}/{q[13]:.2f} | 里程碑 {ms.reached}" + (f" | {stop}" if stop else ""), flush=True)
        if stop and stop.startswith("refused"):
            if world.gate.too_many_refusals():
                k = world.keys.ask(f"  闸门连续拒绝 {world.gate.refusals_in_a_row} 次（两臂保持）：c 继续 / q 结束这一段", "cq") \
                    if world.keys is not None else "q"
                trial.event("operator", key=k, why="too_many_refusals")
                if k == "q":
                    result = "refused"
                    break
                world.gate.refusals_in_a_row = 0
            continue
        if stop:
            result = stop
            break
    out = {"result": result, "reached": dict(ms.reached), "giver": ms.giver, "steps": ms.step - step0,
           "blocks": st["blocks"], "refusals": refusals,
           "latency_ms_median": round(float(np.median(lat)) * 1000, 1) if lat else None}
    trial.event("student_end", **out)
    return out


def run_student_stage(world, client, stage: str, max_steps: int, chunk_filter=None, params: dict | None = None) -> dict:
    """T2 tool entry (zs/t2/toolbox.py): run until milestone `stage`; the milestone state lives on the World, so
    S1, S2, S3 called one after another continue the same rollout (as the sim harness' stage tools)."""
    st = getattr(world, "_plug_student_state", None)
    if st is None:
        st = world._plug_student_state = {}
    p = dict(params or {})
    p["max_steps"] = int(max_steps)
    return run_student(world, client, world.trial, stop_after=stage, params=p, chunk_filter=chunk_filter, state=st)


def _stage_now(ms) -> str:
    for s in STAGES:
        if s not in ms.reached:
            return s
    return "S3_done"


def _save_block(trial, n, images, imgs224, state, chunk, rows, q):
    d = trial.dir / "student"
    d.mkdir(exist_ok=True)
    np.savez_compressed(d / f"{n:04d}.npz", images224=imgs224, state=state, chunk=chunk, rows=rows, q=q)
    if images:
        import cv2
        for cam in C.CAMS:
            if cam in images:
                cv2.imwrite(str(d / f"{n:04d}_{cam}.jpg"), np.ascontiguousarray(images[cam][..., ::-1]),
                            [cv2.IMWRITE_JPEG_QUALITY, 80])
