"""Gripper reading -> the simulator's telemetry opening scale (rgb_harness / harness_tools.gm). Every downstream threshold
is written on that scale: open >= .5, holding the key [GMIN .205, .5), closed empty .19, G1 .3, A3 receiver window
[.2, .6], giver open > .9. deploy_real.md §4.2: the real reading has a different meaning -> calibrate here, not in the tools."""
from __future__ import annotations

from insertkey.components import GripperModel


class RealOpening(GripperModel):
    """components.gripper: impl real_opening, open_min, hold_band [lo, hi], key_reading.
    measured >= open_min -> open, value kept; inside hold_band -> holding, piecewise linear with the typical reading of
    the key held flat (key_reading) -> .22 (the simulator's typical held value; GMIN .205 at lo, .49 at hi, so G1 > .3 =
    clearly wider than a normal key grasp); below the band -> closed empty (.19); between the band and open_min -> an
    object wider than the key (.55: neither open nor holding).
    hold_band / key_reading are 真机待定: record (command 0, reading) closed empty, closed on the key flat and crosswise."""

    def __init__(self, spec, ctx):
        self.open_min = float(spec.take("open_min", 0.5))
        lo, hi = spec.take("hold_band", [0.03, 0.45])
        self.lo, self.hi = float(lo), float(hi)
        self.key = float(spec.take("key_reading", 0.10))
        # per-arm overrides {hold_band, key_reading}: the two grippers read differently on the same key
        # (teleop data, 208 InsertKey episodes: left holding 0.021, right holding 0.058)
        self.arms = {}
        for arm, name in ((0, "left"), (1, "right")):
            sub = dict(spec.take(name, None) or {})
            bad = set(sub) - {"hold_band", "key_reading"}
            if bad:
                from insertkey.components import ConfigError
                raise ConfigError(f"gripper.{name}: 不认识的参数 {sorted(bad)}")
            lo_, hi_ = sub.get("hold_band", [self.lo, self.hi])
            self.arms[arm] = (float(lo_), float(hi_), float(sub.get("key_reading", self.key)))
        spec.done()
        from insertkey.components import ConfigError
        for lo_, hi_, key_ in [(self.lo, self.hi, self.key)] + list(self.arms.values()):
            if not (0 <= lo_ < key_ < hi_ <= self.open_min):
                raise ConfigError("gripper：需要 0 <= hold_band[0] < key_reading < hold_band[1] <= open_min"
                                  f"（{lo_}, {key_}, {hi_}）")

    def params(self, arm=None):
        return (self.lo, self.hi, self.key) if arm is None else self.arms[arm]

    def opening(self, meas, last_cmd, arm=None):
        if arm is not None:
            saved = (self.lo, self.hi, self.key)
            self.lo, self.hi, self.key = self.arms[arm]
            try:
                return self.opening(meas, last_cmd)
            finally:
                self.lo, self.hi, self.key = saved
        if meas >= self.open_min:
            return float(meas)
        if self.lo <= meas <= self.key:
            return 0.206 + (meas - self.lo) / (self.key - self.lo) * (0.22 - 0.206)
        if self.key < meas <= self.hi:
            return 0.22 + (meas - self.key) / (self.hi - self.key) * (0.49 - 0.22)
        if meas < self.lo:
            return 0.19
        return 0.55


def suggest(empty: float, key: float, wide: float, open_min: float = 0.5) -> dict:
    """real_opening parameters from three measured readings (insertkey_run.sh --grip-calib): closed on nothing, closed on
    the key as the A2 / A3 students grasp it, closed on the key crosswise (a wide / bad grasp). key_reading = key;
    hold_band lo = halfway between empty and key (empty stays < GMIN); hi so that the wide reading maps to ~.33 (> G1 .3)
    and kept below open_min."""
    if not (empty < key < wide < open_min):
        raise ValueError(f"读数顺序不对：空闭 {empty:.3f} < 平夹 {key:.3f} < 横夹 {wide:.3f} < open_min {open_min}")
    lo = empty + 0.5 * (key - empty)
    hi = min(open_min - 0.02, key + 2.5 * (wide - key))
    if hi <= wide:
        hi = 0.5 * (wide + open_min)
    out = dict(open_min=open_min, hold_band=[round(lo, 3), round(hi, 3)], key_reading=round(key, 3))
    m = RealOpening.__new__(RealOpening)
    m.open_min, m.lo, m.hi, m.key = open_min, lo, hi, key
    out["mapped"] = dict(empty=round(m.opening(empty, 0), 3), key=round(m.opening(key, 0), 3), wide=round(m.opening(wide, 0), 3))
    return out


class SimStateRule(GripperModel):
    """The simulator's GRIP_SRC=state rule (harness_tools.gm), valid only on simulator-like observations (FakeWorld):
    state >= .5 open; state - last command >= d1 or state >= s2 -> holding max(.2 + state, .206); else empty .19."""

    def __init__(self, spec, ctx):
        self.d1 = float(spec.take("d1", 0.002))
        self.s2 = float(spec.take("s2", 0.10))
        spec.done()

    def opening(self, meas, last_cmd, arm=None):
        if meas >= 0.5:
            return float(meas)
        if meas - last_cmd >= self.d1 or meas >= self.s2:
            return max(0.2 + meas, 0.206)
        return 0.19
