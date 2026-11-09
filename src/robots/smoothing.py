"""Speed-adaptive smoothing of the arm joint command (One Euro filter per joint).

Why (2026-11-07, recorded commands of the latest VR following, alignment phase): the command
carries a small 3-12 Hz component (4-13 % of its energy, 2-7x the joint acceleration of the
measured joints) that the arm only partly reproduces, and next to a wrist joint at its limit it
grows 6-17x. A joint-space One Euro filter passes slow, deliberate motion with little delay and
removes most of that component. Offline on the recorded commands (see
``tools/vr_chain_report.py``) it cut the command's jitter by ~45 % for ~25-40 ms of extra delay on
top of the arm's own 130-250 ms.

Off unless ``collection.teleop.safety.command_smoothing`` is configured. It runs on the solved
command after the IK pose check and before the follow caps and the safety gate, so every limit,
clearance and lead check still sees the command that is actually sent.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np

_MAX_GAP_S = 0.5      # a longer gap (arm held / released) restarts from the new value
_MIN_DT_S = 1.0 / 400


@dataclasses.dataclass(frozen=True)
class JointSmoothingConfig:
    min_cutoff_hz: float = 2.0      # cutoff while the joint is (nearly) still: lower = steadier, more delay
    beta: float = 3.0               # cutoff added per rad/s of joint speed: higher = less delay when moving
    d_cutoff_hz: float = 3.0        # smoothing of the speed estimate

    def __post_init__(self) -> None:
        for name in ("min_cutoff_hz", "beta", "d_cutoff_hz"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0 or (name != "beta" and value <= 0.0):
                raise ValueError(f"command_smoothing.{name} must be finite and positive")
        if self.min_cutoff_hz > 30.0 or self.d_cutoff_hz > 30.0:
            raise ValueError("command_smoothing cutoffs above 30 Hz do nothing at the control rate")

    @classmethod
    def from_config(cls, value) -> JointSmoothingConfig | None:
        if not value:
            return None
        known = {"min_cutoff_hz", "beta", "d_cutoff_hz"}
        unknown = set(value) - known
        if unknown:
            raise ValueError(f"command_smoothing has unknown keys {sorted(unknown)}")
        return cls(**{k: float(v) for k, v in value.items()})


def _alpha(cutoff_hz: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * cutoff_hz)
    return 1.0 / (1.0 + tau / dt)


class JointSmoother:
    """One state per arm; ``prime`` on an engagement / hold, ``apply`` on every moving tick."""

    def __init__(self, config: JointSmoothingConfig) -> None:
        self.config = config
        self._state: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}

    def reset(self, arm: int | None = None) -> None:
        if arm is None:
            self._state.clear()
        else:
            self._state.pop(arm, None)

    def prime(self, arm: int, joints: np.ndarray, now: float) -> None:
        q = np.asarray(joints, dtype=np.float64).copy()
        self._state[arm] = (q, q.copy(), np.zeros_like(q), float(now))

    def apply(self, arm: int, joints: np.ndarray, now: float) -> np.ndarray:
        x = np.asarray(joints, dtype=np.float64)
        previous = self._state.get(arm)
        if previous is None or now - previous[3] > _MAX_GAP_S or now <= previous[3]:
            self.prime(arm, x, now)
            return x.copy()
        last_out, last_x, last_dx, last_t = previous
        dt = max(now - last_t, _MIN_DT_S)
        cfg = self.config
        dx = last_dx + _alpha(cfg.d_cutoff_hz, dt) * ((x - last_x) / dt - last_dx)
        cutoff = cfg.min_cutoff_hz + cfg.beta * np.abs(dx)
        alpha = 1.0 / (1.0 + (1.0 / (2.0 * math.pi * cutoff)) / dt)
        out = last_out + alpha * (x - last_out)
        self._state[arm] = (out, x.copy(), dx, now)
        return out
