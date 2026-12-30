"""zs safety gate (T037): every 30 Hz command passes through Gate.check, nothing else may publish.

Rules (numbers in zs/safety.yaml, which only the human approves: approve_safety.sh -> safety.approved):
  stop (hold + end the trial): hardware fault, non-finite command;
  refuse (hold this command, the caller decides): stale observation;
                          per arm, a clearance rule made worse than the measured state
                          (table floor for every key point, arm-to-arm gap for pairs with a link point,
                           fingertip workspace box) - EVA StationClearance logic: an arm already outside
                           may move back in;
  clip (command changed, recorded): joints into [limit + margin, limit - margin] (a joint already in the band may stay
                          or move inward), per-tick step <= max_vel / 30 Hz, lead over the measured joint <= LEAD_CAP,
                          grippers into [0, 1].
Modes: "run" (student / skills) and "home" (slower, homing), each its own max_vel.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import yaml

from . import common as C
from .fk import ArmFK

REQUIRED = ("max_vel_rad_s", "home_vel_rad_s", "margin_deg", "max_obs_age_s", "table_clearance_m",
            "arm_gap_m", "tip_box", "max_trial_s", "max_refusals_in_a_row")


class SafetyConfigError(RuntimeError):
    pass


def load_config(path: Path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    missing = [k for k in REQUIRED if k not in cfg]
    if missing:
        raise SafetyConfigError(f"{path}: missing {missing}")
    m = np.broadcast_to(np.asarray(cfg["margin_deg"], float), (6,))
    if np.any(m < 0) or np.any(m > 20):
        raise SafetyConfigError("margin_deg must be within 0..20 deg")
    if not (0 < cfg["max_vel_rad_s"] <= 1.5 and 0 < cfg["home_vel_rad_s"] <= 1.0):
        raise SafetyConfigError("max_vel_rad_s must be in (0, 1.5], home_vel_rad_s in (0, 1.0]")
    b = cfg["tip_box"]
    for k in ("x", "abs_y_max", "z"):
        if k not in b:
            raise SafetyConfigError(f"tip_box.{k} missing")
    return cfg


def approval_status(zs_dir: Path) -> tuple[bool, str]:
    """(approved, message): safety.yaml must have the md5 a human wrote into safety.approved via approve_safety.sh."""
    y, a = Path(zs_dir) / "safety.yaml", Path(zs_dir) / "safety.approved"
    if not y.is_file():
        return False, "缺少 zs/safety.yaml"
    if not a.is_file():
        return False, "safety.yaml 还没有被人批准：bash robodojo/zs/approve_safety.sh"
    rec = {}
    for line in a.read_text(encoding="utf-8").splitlines():
        if ":" in line:
            k, _, v = line.partition(":")
            rec[k.strip()] = v.strip()
    if rec.get("md5") != C.md5_file(y):
        return False, "safety.yaml 在批准之后被改过（md5 不一致），需要重新批准：bash robodojo/zs/approve_safety.sh"
    return True, f"safety.yaml 已批准（{rec.get('approved_at', '?')}，{rec.get('by', '?')}）"


@dataclasses.dataclass
class GateResult:
    cmd: np.ndarray            # what may be published (for refuse / stop: the last command = hold)
    verdict: str               # ok | clipped | refused | stop
    notes: list                # clipping notes
    reasons: list              # refuse / stop reasons
    metrics: dict              # clearance numbers of the checked command (for the log)


def _seg_dist(p, q):
    return float(np.linalg.norm(np.asarray(p) - np.asarray(q)))


class Gate:
    def __init__(self, cfg: dict, fk: ArmFK | None = None):
        self.cfg = cfg
        self.fk = fk or ArmFK()
        self.limits = np.radians(C.LIMITS_DEG)
        self.margin = np.radians(np.broadcast_to(np.asarray(cfg["margin_deg"], float), (6,)).copy())
        self.mode = "run"
        self.refusals_in_a_row = 0

    # ----------------------------------------------------------------- geometry
    def clearance(self, q14) -> dict:
        """Per arm: lowest key point above the table floor (m, < 0 = violation), tip outside the box (m, 0 = inside);
        both arms: smallest link-involving gap minus arm_gap_m (m, < 0 = violation)."""
        c = self.cfg
        floor = C.TABLE_Z_M + float(c["table_clearance_m"])
        kp = [self.fk.key_points(q14, a) for a in (0, 1)]
        out = {"floor": [], "box": [], "gap": None}
        for a in (0, 1):
            pts = np.vstack([kp[a]["links"][1:], kp[a]["grip"]])     # link3..link6 + grip points (link2 sits on the base)
            out["floor"].append(float(pts[:, 2].min() - floor))
            t = kp[a]["tip"]
            bx, by, bz = c["tip_box"]["x"], c["tip_box"]["abs_y_max"], c["tip_box"]["z"]
            ex = max(bx[0] - t[0], t[0] - bx[1], 0.0)
            ey = max(abs(t[1]) - by, 0.0)
            ez = max(bz[0] - t[2], t[2] - bz[1], 0.0)
            out["box"].append(float(max(ex, ey, ez)))
        gap = np.inf
        for i, P in enumerate(kp[0]["links"][1:]):
            for Q in np.vstack([kp[1]["links"][1:], kp[1]["grip"]]):
                gap = min(gap, _seg_dist(P, Q))
        for P in kp[0]["grip"]:
            for Q in kp[1]["links"][1:]:
                gap = min(gap, _seg_dist(P, Q))
        out["gap"] = float(gap - float(c["arm_gap_m"]))
        out["tip"] = [kp[a]["tip"].tolist() for a in (0, 1)]
        return out

    # ----------------------------------------------------------------- the check
    def check(self, target, meas, last, obs_age_s: float, fault: str = "") -> GateResult:
        c = self.cfg
        last = np.asarray(last, np.float64)
        if fault:
            return GateResult(last.copy(), "stop", [], [f"hardware fault: {fault}"], {})
        cmd = np.asarray(target, np.float64).copy()
        if not np.all(np.isfinite(cmd)):
            return GateResult(last.copy(), "stop", [], ["non-finite command"], {})
        if obs_age_s > float(c["max_obs_age_s"]):
            return self._refuse(last, [f"stale observation {obs_age_s * 1000:.0f} ms > {c['max_obs_age_s'] * 1000:.0f} ms"], {})
        meas = np.asarray(meas, np.float64)
        vel = float(c["home_vel_rad_s"] if self.mode == "home" else c["max_vel_rad_s"])
        step = vel / C.PUBLISH_HZ
        notes = []
        for a, idx in enumerate(C.ARM_JOINTS):
            lo = np.minimum(self.limits[:, 0] + self.margin, meas[idx])
            hi = np.maximum(self.limits[:, 1] - self.margin, meas[idx])
            q = np.clip(cmd[idx], lo, hi)
            if not np.allclose(q, cmd[idx]):
                notes.append(f"{C.ARM_NAMES[a]} margin")
            q2 = np.clip(q, last[idx] - step, last[idx] + step)
            if not np.allclose(q2, q):
                notes.append(f"{C.ARM_NAMES[a]} speed")
            q3 = np.clip(q2, meas[idx] - C.LEAD_CAP, meas[idx] + C.LEAD_CAP)
            if not np.allclose(q3, q2):
                notes.append(f"{C.ARM_NAMES[a]} lead")
            cmd[idx] = q3
        for g in C.GRIPS:
            g2 = float(np.clip(cmd[g], 0.0, 1.0))
            if g2 != cmd[g]:
                notes.append("gripper range")
            cmd[g] = g2
        mc, mm = self.clearance(cmd), self.clearance(meas)
        reasons = []
        eps = 1e-4
        for a in (0, 1):
            if mc["floor"][a] < 0 and mc["floor"][a] < mm["floor"][a] - eps:
                reasons.append(f"{C.ARM_NAMES[a]} 离桌面不足（最低关键点 {mc['floor'][a] * 1000:+.0f} mm）")
            if mc["box"][a] > 0 and mc["box"][a] > mm["box"][a] + eps:
                reasons.append(f"{C.ARM_NAMES[a]} 指尖出工作区 {mc['box'][a] * 1000:.0f} mm")
        if mc["gap"] < 0 and mc["gap"] < mm["gap"] - eps:
            reasons.append(f"两臂间隙不足（{(mc['gap'] + c['arm_gap_m']) * 100:.1f} cm < {c['arm_gap_m'] * 100:.0f} cm）")
        metrics = {"floor_mm": [round(v * 1000, 1) for v in mc["floor"]], "box_mm": [round(v * 1000, 1) for v in mc["box"]],
                   "gap_mm": round(mc["gap"] * 1000, 1)}
        if reasons:
            return self._refuse(last, reasons, metrics)
        self.refusals_in_a_row = 0
        return GateResult(cmd, "clipped" if notes else "ok", notes, [], metrics)

    def violating_pose(self, q, arm: int, rule: str):
        """A pose near q (grid over the arm's j1 / j2 / j3 / j5) that breaks ``rule`` ("floor": this arm below the table
        floor; "gap": the arms closer than arm_gap_m), the closest one in joint space; None if none found. For the gate
        self-test: nothing is commanded."""
        q = np.asarray(q, np.float64)
        best, best_d = None, np.inf
        if rule == "gap":           # both arms swing toward each other (j1) and reach out (j2 / j3)
            j1s, reach = np.linspace(-1.6, 1.6, 9), np.linspace(0.0, 1.2, 5)
            for dl in j1s:
                for dr in j1s:
                    for d1 in reach:
                        for d2 in reach:
                            t = q.copy()
                            t[[0, 7]] += [dl, dr]
                            t[[1, 8]] += d1
                            t[[2, 9]] += d2
                            arms = np.r_[C.ARM_JOINTS[0], C.ARM_JOINTS[1]]
                            lim = np.vstack([self.limits, self.limits])
                            if np.any(t[arms] < lim[:, 0]) or np.any(t[arms] > lim[:, 1]):
                                continue
                            m = self.clearance(t)
                            dist = float(np.linalg.norm([dl, dr, d1, d2]))
                            if m["gap"] < -0.01 and min(m["floor"]) > 0 and dist < best_d:
                                best, best_d = t, dist
            return best
        idx = C.ARM_JOINTS[arm]
        grid = np.linspace(-1.2, 1.2, 9)
        joints = (0, 1, 2, 4)
        for d0 in [0.0]:
            for d1 in grid:
                for d2 in grid:
                    for d4 in (grid[::2] if rule == "floor" else [0.0]):
                        t = q.copy()
                        t[idx[list(joints)]] += [d0, d1, d2, d4]
                        if np.any(t[idx] < self.limits[:, 0]) or np.any(t[idx] > self.limits[:, 1]):
                            continue
                        m = self.clearance(t)
                        bad = m["floor"][arm] < -0.01 if rule == "floor" else m["gap"] < -0.01
                        dist = float(np.linalg.norm([d0, d1, d2, d4]))
                        if bad and dist < best_d:
                            best, best_d = t, dist
        return best

    def first_crossing(self, q, bad, rule: str, arm: int, n: int = 400):
        """(previous, crossing) poses on the joint line q -> bad where ``rule`` first turns violated."""
        prev = np.asarray(q, np.float64)
        for s in np.linspace(0, 1, n + 1)[1:]:
            p = np.asarray(q) + (np.asarray(bad) - np.asarray(q)) * s
            m = self.clearance(p)
            v = m["floor"][arm] if rule == "floor" else m["gap"]
            if v < 0:
                return prev, p
            prev = p
        return None, None

    def _refuse(self, last, reasons, metrics) -> GateResult:
        self.refusals_in_a_row += 1
        return GateResult(np.asarray(last, np.float64).copy(), "refused", [], reasons, metrics)

    def too_many_refusals(self) -> bool:
        return self.refusals_in_a_row >= int(self.cfg["max_refusals_in_a_row"])
