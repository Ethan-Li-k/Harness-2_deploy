"""Card execution (T037). Each kind returns (outcome, details). Read-only kinds get a read-only link and never publish."""
from __future__ import annotations

import numpy as np

from . import common as C
from .safety import Gate


def run_check(link, gate: Gate, trial, card, calib_path=None) -> tuple[str, dict]:
    """No motion: snapshot, cameras, the gate's clearance numbers at the measured pose, camera-adapter previews."""
    q, t, fault, images, image_t = link.snapshot()
    det = {"fault": fault, "q_raw_deg": np.round(np.degrees(q), 2).tolist(),
           "home_dev_deg": round(float(np.degrees(np.abs((q - C.home_raw())[np.r_[0:6, 7:13]]).max())), 2),
           "cameras": sorted(images)}
    m = gate.clearance(q)
    det["clearance_at_measured"] = {"floor_mm": [round(v * 1000, 1) for v in m["floor"]], "box_mm": [round(v * 1000, 1) for v in m["box"]],
                                    "gap_mm": round(m["gap"] * 1000, 1), "tips_station_m": np.round(m["tip"], 4).tolist()}
    for cam in C.CAMS:
        if cam in images:
            trial.image(f"check_{cam}", images[cam])
    if calib_path:
        try:
            from .camadapt import build_all
            ad = build_all(calib_path)
            det["camadapt"] = {}
            for cam, a in ad.items():
                if cam in images:
                    trial.image(f"check_{cam}_simview", a.adapt(images[cam]))
                det["camadapt"][cam] = {"coverage": round(a.coverage(), 3), "rotation_deg": round(a.rotation_deg(), 2),
                                        "residual_px_at_0p3m": round(a.residual_px(0.3), 1)}
        except Exception as e:  # noqa: BLE001
            det["camadapt_error"] = str(e)
    trial.event("check", **det)
    return ("ok" if not fault else "fault"), det


def run_gate_selftest(link, gate: Gate, trial, card) -> tuple[str, dict]:
    """No motion: commands built from the measured pose must be refused / clipped as expected. Nothing is published."""
    q = link.snapshot()[0]
    last = q.copy()
    cases = []

    def case(name, target, expect):
        r = gate.check(target, q, last, 0.01, "")
        ok = r.verdict in expect
        cases.append({"case": name, "verdict": r.verdict, "expect": list(expect), "pass": ok, "reasons": r.reasons, "notes": r.notes})
        gate.refusals_in_a_row = 0

    case("当前位姿原样", q, ("ok",))
    t = q.copy(); t[3] += 0.5
    case("左 j4 一步跳 0.5 rad", t, ("clipped",))
    t = q.copy(); t[0] = np.radians(C.LIMITS_DEG[0, 1]) + 0.2
    case("左 j1 超出限位", t, ("clipped",))
    # clearance rules: a real violating pose near the measured one, then the first 30 Hz tick that crosses the boundary
    for name, rule, arm in (("左臂穿过桌面", "floor", 0), ("右臂穿过桌面", "floor", 1), ("两臂间隙不足", "gap", 1)):
        bad = gate.violating_pose(q, arm, rule)
        if bad is None:
            cases.append({"case": name, "verdict": "-", "expect": ["refused"], "pass": False, "reasons": ["找不到违规位姿"]})
            continue
        prev, cross = gate.first_crossing(q, bad, rule, arm)
        r = gate.check(cross, prev, prev, 0.01, "")
        cases.append({"case": name + "（越界的第一条指令）", "verdict": r.verdict, "expect": ["refused"], "pass": r.verdict == "refused",
                      "reasons": r.reasons, "notes": r.notes})
        gate.refusals_in_a_row = 0
    t = q.copy(); t[6] = 1.7
    case("夹爪指令 1.7", t, ("clipped",))
    r = gate.check(q, q, last, 5.0, "")
    cases.append({"case": "观测过期 5 s", "verdict": r.verdict, "expect": ["refused"], "pass": r.verdict == "refused"})
    r = gate.check(q, q, last, 0.01, "test fault")
    cases.append({"case": "硬件故障", "verdict": r.verdict, "expect": ["stop"], "pass": r.verdict == "stop"})
    gate.refusals_in_a_row = 0
    n_pass = sum(c["pass"] for c in cases)
    trial.event("gate_selftest", cases=cases)
    return ("ok" if n_pass == len(cases) else "fail"), {"passed": n_pass, "total": len(cases), "cases": cases}


def run_home(world, card) -> tuple[str, dict]:
    ok = world.go_home(open_grippers=bool(card.get("params", {}).get("open_grippers", False)))
    q = world.link.snapshot()[0]
    dev = float(np.degrees(np.abs((q - C.home_raw())[np.r_[0:6, 7:13]]).max()))
    return ("ok" if ok else "fail"), {"home_dev_deg": round(dev, 2)}
