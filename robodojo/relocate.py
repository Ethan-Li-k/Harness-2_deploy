"""T021 同侧布局的"搬运放下"（2026-11-12，win/claude/1fb48433）：手里拿着充电器的那只臂把它搬到另一侧桌面放下，再回 HOME。

依据（仿真，/mnt/lizekai/PLUG-PIPELINE-20261106.md 10.x"同侧复用异侧 checkpoint"）：同侧布局先由抓起手用异侧 S1 抓起充电器，
脚本把它搬到另一只手那一侧的桌面放下（保持偏航），抓起手回原位，再原样跑整条异侧链（另一只手抓起 -> 交给抓起手 -> 插入），
官方同侧 57/58。这里是真机版的第二步。会动臂：只能由站在急停旁的人运行（sameside_run.py 调用）。

    python robodojo/relocate.py --arm left --to 0.30 -0.15 --rollout <S1 记录目录> --rollout-mirror   # 都在左：左手搬到右侧
    python robodojo/relocate.py --arm right --to 0.30 0.15 --rollout <S1 记录目录>                    # 都在右：右手搬到左侧
    python robodojo/relocate.py ... --plan-only     # 不动臂：只算路径、打印可达性

做法（真实工位系，标定 v3.1 的 FK / IK，与 kp_insert 相同）：
  1. 放下高度：S1 记录里这只手刚夹住充电器那一块（夹爪实测开度进入 0.12-0.7）的 link6 高度 + --place-up-mm；
     没给记录时 = 现在的高度 - --lift-guess-m。
  2. 路径：抬到"放下高度 + --carry-up-m" -> 水平平移，使夹爪中心（link6 + 0.13 m）到 --to 的 x / y -> 下降到放下高度。
     link6 姿态全程不变（充电器偏航保持，和仿真一致）。每 --step-m 一个路点，限位内 IK（关节离官方限位 >= --margin-deg），
     任何一个路点到不了就不动臂、退出码 2。
  3. 执行：30 Hz 流式发送，经过 student_rollout 的 TickFilter（限位余量、--max-vel、领先量）和 EVA 避障检查；
     下降时臂落后指令 > --contact-mm 连续 2 次 = 充电器碰到桌面，提前停。
  4. 张开这只手的夹爪，等 1 s，抬起 --release-lift-mm，这只臂关节直线回 HOME（另一只臂不动）。
按键：space 暂停，c 继续，q 停止（臂保持）。记录：robodojo/data/relocate/<时间>/events.jsonl。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (str(HERE.parent), str(HERE.parent / "src"), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

TIP_OFFSET_M = 0.13
HOLD_RANGE = (0.12, 0.7)          # student_rollout.HOLD_RANGE：夹着充电器时的实测开度
IDX = {"left": np.arange(0, 6), "right": np.arange(7, 13)}
GRIP = {"left": 6, "right": 13}


def load_calib(path: Path) -> dict:
    c = json.loads(Path(path).read_text())
    return {a: dict(TB=np.array(c["bases"][a], float), DQ=np.array(c["joint_zero_offsets"][f"{a}_arm"], float))
            for a in ("left", "right")}


def link6(cal: dict, arm: str, q14) -> np.ndarray:
    from kp_insert import fk
    return cal[arm]["TB"] @ fk(np.asarray(q14, float)[IDX[arm]], cal[arm]["DQ"])


def grasp_q_from_rollout(rollout: Path, arm: str, mirrored: bool, calib_path: Path) -> np.ndarray | None:
    """S1 记录里这只手第一次夹住充电器那一块开始时的真实 14 维关节（镜像世界的记录先换回真实关节）。"""
    blocks = sorted((Path(rollout) / "blocks").glob("[0-9][0-9][0-9][0-9].npz"))
    m = None
    if mirrored:
        from mirror_geom import Mirror
        m = Mirror(calib_path)
    for b in blocks:
        z = np.load(b)
        # 每个仿真步一条实测（夹爪合拢的那几步臂还停在抓取高度）；老记录没有 measured 时用块开始时的实测
        rows = np.asarray(z["measured"], float) if "measured" in z.files and len(z["measured"]) else np.asarray(z["meas"], float)[None]
        for meas in rows:
            q = m.joints(meas) if m is not None else meas
            if HOLD_RANGE[0] < q[GRIP[arm]] < HOLD_RANGE[1]:
                return q
    return None


def plan(cal: dict, arm: str, q14, to_xy, z_place_l6: float, carry_up: float, step: float, limits, margin: float):
    """真实关节路径。返回 (lift+carry 的 q6 列表, descend 的 q6 列表, info)；到不了时 q6 列表为 None。"""
    from kp_insert import ik, inv, joint_bounds
    q14 = np.asarray(q14, float)
    TB, DQ = cal[arm]["TB"], cal[arm]["DQ"]
    T0 = link6(cal, arm, q14)
    tip0 = T0[:3, 3] + TIP_OFFSET_M * T0[:3, 0]
    z_carry = max(T0[2, 3], z_place_l6 + carry_up)
    d = np.r_[np.asarray(to_xy, float) - tip0[:2], 0.0]
    P0 = T0[:3, 3].copy()
    P1 = np.r_[P0[:2], z_carry]
    P2 = P1 + d
    P3 = np.r_[P2[:2], z_place_l6]
    info = dict(link6_start=P0.round(4).tolist(), tip_start=tip0.round(4).tolist(), carry_z=round(float(z_carry), 4),
                place_link6=P3.round(4).tolist(), place_tip=(P3 + TIP_OFFSET_M * T0[:3, 0]).round(4).tolist(),
                travel_m=round(float(np.linalg.norm(d)), 3))

    def seg(A, B):
        n = max(int(math.ceil(np.linalg.norm(B - A) / step)), 1)
        return [A + (B - A) * (k / n) for k in range(1, n + 1)]

    def solve(points, q6):
        out, worst = [], 0.0
        for P in points:
            T = T0.copy(); T[:3, 3] = P
            lo, hi = joint_bounds(limits, margin, q6)
            q6, ep, er = ik(inv(TB) @ T, q6, DQ, lo=lo, hi=hi)
            worst = max(worst, ep)
            if ep > 1e-3 or er > 5e-3:
                return None, dict(fail_at=np.round(P, 4).tolist(), err_mm=round(ep * 1000, 1), err_deg=round(math.degrees(er), 2),
                                  q_deg=np.degrees(q6).round(1).tolist())
            out.append(q6.copy())
        return out, dict(worst_mm=round(worst * 1000, 2))
    q6 = q14[IDX[arm]].copy()
    up, i1 = solve(seg(P0, P1) + seg(P1, P2), q6)
    info["carry"] = i1
    if up is None:
        return None, None, info
    down, i2 = solve(seg(P2, P3), up[-1])
    info["descend"] = i2
    return up, down, info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=("left", "right"), required=True, help="手里拿着充电器的那只臂（真实）")
    ap.add_argument("--to", type=float, nargs=2, required=True, metavar=("X", "Y"), help="放下后夹爪中心的位置（真实工位系，米）")
    ap.add_argument("--rollout", default="", help="刚跑完的 S1 记录目录（取抓住时的高度）")
    ap.add_argument("--rollout-mirror", action="store_true", help="--rollout 是镜像世界的记录（mirror_run / sameside 左侧）")
    ap.add_argument("--calib", default=str(HERE / "calib" / "calibration_v3.1.json"))
    ap.add_argument("--eva-config", default=str(HERE / "configs" / "x5_vr.py"))
    ap.add_argument("--place-up-mm", type=float, default=5.0, help="松手高度比抓住时高多少")
    ap.add_argument("--lift-guess-m", type=float, default=0.04, help="没有 --rollout 时：认为现在比抓住时高这么多")
    ap.add_argument("--carry-up-m", type=float, default=0.08, help="搬运时比放下高度高多少")
    ap.add_argument("--step-m", type=float, default=0.01, help="路点间距")
    ap.add_argument("--lin-vel", type=float, default=0.05, help="末端直线速度上限 m/s")
    ap.add_argument("--max-vel", type=float, default=0.3, help="关节速度上限 rad/s")
    ap.add_argument("--margin-deg", type=float, default=5.0)
    ap.add_argument("--contact-mm", type=float, default=6.0)
    ap.add_argument("--release-lift-mm", type=float, default=60.0)
    ap.add_argument("--home-vel", type=float, default=0.3)
    ap.add_argument("--plan-only", action="store_true", help="不动臂：只算路径")
    a = ap.parse_args(argv)

    from examples.hardware.arx_x5.robot import ARX_X5_ARM_JOINT_LIMITS as LIM
    from kp_insert import ik, inv, joint_bounds
    from student_rollout import GRIPS, PUBLISH_HZ, Keys, Kin, NodeLink, TickFilter, eva_running, home_pose
    cal = load_calib(Path(a.calib))
    margin = math.radians(a.margin_deg)
    run = HERE / "data" / "relocate" / time.strftime("%Y%m%d_%H%M%S"); run.mkdir(parents=True, exist_ok=True)
    ev = open(run / "events.jsonl", "a")

    def log(kind, **f):
        ev.write(json.dumps(dict(t=time.time(), kind=kind, **{k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                                               for k, v in f.items()})) + "\n"); ev.flush()

    if not a.plan_only and eva_running():
        print("EVA 客户端在运行（会和本脚本抢指令）。先停: bash robodojo/stop_stack.sh"); return 2
    node = NodeLink("tcp://127.0.0.1:5555", None if a.plan_only else "tcp://127.0.0.1:5556")
    try:
        node.wait_ready()
        q, _, fault, _, _ = node.snapshot()
        if fault:
            print(f"硬件节点报错: {fault}，不动。"); return 1
        g = GRIP[a.arm]
        if not HOLD_RANGE[0] < q[g] < HOLD_RANGE[1] and not a.plan_only:
            print(f"{a.arm} 夹爪开度 {q[g]:.2f}：看起来没夹着充电器，不搬。"); log("end", result="not_holding"); return 1
        T0 = link6(cal, a.arm, q)
        z_place, src = None, "lift_guess"
        if a.rollout:
            qg = grasp_q_from_rollout(Path(a.rollout), a.arm, a.rollout_mirror, Path(a.calib))
            if qg is not None:
                z_place, src = float(link6(cal, a.arm, qg)[2, 3]) + a.place_up_mm / 1000, "rollout"
        if z_place is None:
            z_place = float(T0[2, 3]) - a.lift_guess_m + a.place_up_mm / 1000
        up, down, info = plan(cal, a.arm, q, a.to, z_place, a.carry_up_m, a.step_m, LIM, margin)
        info.update(place_z_src=src, arm=a.arm, to=a.to)
        log("plan", **info)
        print(f"搬运计划（{a.arm} 手）：夹爪中心 {np.round(info['tip_start'][:2], 3)} -> {np.round(info['place_tip'][:2], 3)} m，"
              f"平移 {info['travel_m'] * 100:.0f} cm，搬运高度 link6 z {info['carry_z']:.3f}，放下 link6 z {z_place:.3f}（{src}）")
        if up is None or down is None:
            bad = info.get("carry") if up is None else info.get("descend")
            print(f"\033[1;31m到不了（关节限位内 IK 不收敛）：{bad}。不动臂。把 configs/sameside_run.yaml 的放下位置往中间 / 往前挪。\033[0m")
            log("end", result="unreachable"); return 2
        print(f"  可达：{len(up)} + {len(down)} 个路点，最大 IK 误差 {max(info['carry']['worst_mm'], info['descend']['worst_mm']):.2f} mm")
        if a.plan_only:
            log("end", result="plan_only"); return 0

        kin = Kin(a.eva_config)
        tick = TickFilter(LIM, margin, a.max_vel / PUBLISH_HZ)
        last = np.asarray(q, float).copy(); last[g] = 0.0                 # 拿着的手保持闭合
        other = GRIPS[1] if g == GRIPS[0] else GRIPS[0]
        last[other] = 1.0 if q[other] > 0.8 else q[other]
        kin.violations(q, q, q)
        idx = IDX[a.arm]
        lin_t = a.step_m / a.lin_vel

        def stream(goal14, min_time, keys) -> bool:
            nonlocal last
            steps = max(int(math.ceil(np.abs((goal14 - last)[np.r_[0:6, 7:13]]).max() / tick.max_step)), int(min_time * PUBLISH_HZ), 1)
            start = last.copy()
            for k in range(1, steps + 1):
                if keys.quit.is_set():
                    return False
                while keys.pause.is_set() and not keys.quit.is_set():
                    time.sleep(0.05)
                qm, _, flt, _, _ = node.snapshot()
                if flt:
                    print(f"\n硬件故障: {flt}"); keys.quit.set(); return False
                cmd, _ = tick.apply(start + (goal14 - start) * (k / steps), qm, last)
                viol = kin.violations(cmd, qm, last)
                if viol:
                    print(f"\n避障检查不通过: {viol}，臂保持。"); log("clearance", viol=[list(v) for v in viol]); keys.quit.set(); return False
                node.publish(cmd); last = cmd
                time.sleep(1.0 / PUBLISH_HZ)
            return True

        res = "?"
        with Keys() as keys:
            print("开始搬运（space 暂停 / c 继续 / q 停止）", flush=True)
            for q6 in up:
                goal = last.copy(); goal[idx] = q6
                if not stream(goal, lin_t, keys):
                    res = "stopped"; break
            else:
                contact = 0
                for q6 in down:
                    goal = last.copy(); goal[idx] = q6
                    if not stream(goal, lin_t, keys):
                        res = "stopped"; break
                    time.sleep(0.05)
                    qm, _, _, _, _ = node.snapshot()
                    lag = float(link6(cal, a.arm, last)[2, 3] - link6(cal, a.arm, qm)[2, 3])
                    contact = contact + 1 if lag < -a.contact_mm / 1000 else 0
                    if contact >= 2:
                        print(f"  碰到桌面（落后指令 {-lag * 1000:.1f} mm），在这里放下。", flush=True); log("contact", lag_mm=-lag * 1000)
                        qm, _, _, _, _ = node.snapshot()
                        last[idx] = qm[idx]                                # 不再往下压
                        break
                if res == "?":
                    goal = last.copy(); goal[g] = 1.0
                    if stream(goal, 1.0, keys):
                        time.sleep(1.0)
                        T = link6(cal, a.arm, last); T[2, 3] += a.release_lift_mm / 1000
                        lo, hi = joint_bounds(LIM, margin, last[idx])
                        q6, ep, er = ik(inv(cal[a.arm]["TB"]) @ T, last[idx], cal[a.arm]["DQ"], lo=lo, hi=hi)
                        goal = last.copy(); goal[idx] = q6
                        ok = ep < 2e-3 and stream(goal, 1.2, keys)
                        log("released", lifted=bool(ok))
                        home = home_pose()
                        goal = last.copy(); goal[idx] = home[idx]
                        tick_home = TickFilter(LIM, 0.0, a.home_vel / PUBLISH_HZ)
                        tick_save, tick = tick, tick_home
                        ok = stream(goal, 0.5, keys)
                        tick = tick_save
                        res = "placed_home" if ok else "placed"
                    else:
                        res = "stopped"
        qm, _, _, _, _ = node.snapshot()
        log("end", result=res, q=qm)
        print(f"\n搬运结果: {res}（{'已放下并回 HOME' if res == 'placed_home' else '已放下，臂没回 HOME' if res == 'placed' else '没放下，臂保持'}）。记录 {run}")
        return 0 if res == "placed_home" else 1
    finally:
        node.close(); ev.close()


if __name__ == "__main__":
    sys.exit(main())
