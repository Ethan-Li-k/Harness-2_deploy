"""Read-only summary of one full test (S1-S3 student_rollout run + kp_insert runs), for full_test.sh (T016, omen/claude).
    python robodojo/full_test_report.py [--rollout RUN_DIR] [--kp KP_DIR ...] [--strip]
Prints what the guards did (S1 midline, T001 handover, T002 upright), how S1-S3 ended, the kp_insert reach check
(charger tilt in the left gripper), phases and result. Reads events.jsonl only."""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def events(d: Path):
    f = Path(d) / "events.jsonl"
    if not f.is_file():
        return []
    out = []
    for line in f.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def rollout(d: Path):
    ev = events(d)
    print(f"== S1-S3 学生: {d}")
    if not ev:
        print("   (没有 events.jsonl)"); return
    for k in ("s1_midline", "handover_guard", "upright_grasp"):
        on = [e for e in ev if e.get("kind") == k]
        if on:
            e = on[-1]
            print(f"   {k}: {'开' if e.get('on') else '关'}" + ("" if e.get("on") else f"（{e.get('why')}）"))
    entries = [x for e in ev if e.get("kind") == "guard" for x in e.get("entries", [])]
    kinds = Counter(x.get("kind") for x in entries)
    meas = [x for x in entries if x.get("kind") == "s1_midline_measure"]
    used = [x for x in meas if x.get("used")]
    shifts = [x for x in entries if x.get("kind") == "s1_midline"]
    if not any(e.get("kind") == "s1_midline" for e in ev):
        print("   S1 中线: 这次运行没有该约束（T016 之前的版本）")
    else:
        print(f"   S1 中线: 测量 {len(meas)} 次，采用 {len(used)} 次"
              + (f"（最近一次远端边距相机 {used[-1]['depth'] * 1000:.0f} mm）" if used else "（没拿到可用测量，约束没有生效）"))
    if shifts:
        before = max(x["excess_cmd"] for x in shifts) * 1000
        after = max(x["excess_new"] for x in shifts) * 1000
        pb = sum(x.get("how", "shift") != "shift" for x in shifts)
        print(f"   S1 中线: 改了 {len(shifts)} 行指令，指令指尖越线最多 {before:+.1f} mm -> 改后 {after:+.1f} mm"
              + (f"，其中 {pb} 行封顶/回拉" if pb else ""))
    fails = Counter(x.get("why") for x in meas if not x.get("used"))
    if fails:
        print("   S1 中线未采用的测量: " + "，".join(f"{k} ×{v}" for k, v in fails.most_common(4)))
    other = {k: v for k, v in kinds.items() if k not in ("s1_midline_measure", "s1_midline")}
    if other:
        print("   其他约束条目: " + "，".join(f"{k} ×{v}" for k, v in sorted(other.items())))
    res = [e for e in ev if e.get("kind") == "result"]
    if res:
        r = res[-1]
        print(f"   结果: {r.get('result')}，达到 {list(r.get('reached', {}))}，步数 {r.get('steps')}")
    else:
        print("   结果: 没有 result 事件（中途退出？）")


def kp(d: Path):
    ev = events(d)
    print(f"== S4-S6 kp_insert: {d}")
    if not ev:
        print("   (没有 events.jsonl)"); return
    st = next((e for e in ev if e.get("kind") == "start"), {})
    ar = st.get('args', {})
    print(f"   stop-after: {ar.get('stop_after')}，right-away: {ar.get('right_away')}，倾斜模型: {ar.get('tilt')}，"
          f"平行转轴: {ar.get('straight_pivot', 'grasp(旧)')}，插入偏置: {ar.get('target_shift_mm', [0, 0, 0])} mm")
    rc = [e for e in ev if e.get("kind") == "reach_check"]
    if rc:
        e = rc[0]
        print(f"   可达性预检: 充电器倾斜 {e.get('tilt_deg', float('nan')):.1f} 度，可达 {e.get('reachable')}")
    n_meas = sum(e.get("kind") == "measure" for e in ev)
    for e in ev:
        k = e.get("kind")
        if k == "phase_done":
            off = e.get("off_mm") or [float("nan")] * 3
            print(f"   完成 {e['phase']}: 插脚尖相对目标 x {off[0]:+.1f} y {off[1]:+.1f} z {off[2]:+.1f} mm，姿态 {e.get('rot', float('nan')):.1f} 度")
        elif k == "human" and "answer" in e:
            print(f"   问人: {e.get('prompt', '').strip()[:60]} -> {e['answer']}")
        elif k in ("touch", "seated", "jam", "stall", "ik_fail", "clearance", "released"):
            brief = {x: e[x] for x in ("h", "lag", "retries", "travel", "by", "xy_mm", "h_mm", "rot_deg", "err_mm", "at_limit") if x in e}
            print(f"   {k}: {json.dumps(brief, default=str)[:200]}")
    end = [e for e in ev if e.get("kind") == "end"]
    print(f"   KPNet 测量 {n_meas} 次；结果: {end[-1].get('result') if end else '没有 end 事件'}")


def strip():
    f = HERE / "run" / "kp_strip.json"
    if not f.is_file():
        print("== 插排: 没有锁定"); return
    s = json.loads(f.read_text())
    age = (time.time() - s["t"]) / 60
    xyz = s.get("info", {}).get("xyz_m") or [s["T"][i][3] for i in range(3)]
    print(f"== 插排锁定: {age:.0f} 分钟前，x {xyz[0]:.3f} y {xyz[1]:.3f} z {xyz[2]:.3f} m，"
          f"yaw {s.get('info', {}).get('yaw_deg')}，spread {s.get('info', {}).get('spread_mm')} mm")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollout")
    ap.add_argument("--kp", nargs="*", default=[])
    ap.add_argument("--strip", action="store_true")
    a = ap.parse_args()
    if a.strip:
        strip()
    if a.rollout:
        rollout(Path(a.rollout))
    for d in a.kp:
        kp(Path(d))
