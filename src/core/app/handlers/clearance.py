"""Dual-arm station clearance for teleop commands (table height and arm-to-arm distance).

Mirrors the Robodojo PhysRSI real-arm check (``physrsi_real/kinematics.py``
``_violations`` / ``check``): key points are the origins of ``links`` plus the
fingertip (``tool.length_m`` along ``tool.axis`` of ``tool_link``); here the two
finger edges (``tool.half_span_m`` either side along ``tool.finger_axis``) are added.
In the common station frame (z up) every key point must stay at or above
``min_z_m``, and every pair of points of different arms at least
``min_arm_distance_m`` apart, except that a pair of two gripper points (fingertip and
finger edges of both arms) needs only ``min_gripper_distance_m`` (default: the same),
so grippers may meet for a handover while links stay apart from everything (2026-11-06:
the left wrist link5 pressed into the right fingers). As in PhysRSI, a command may not make any violation
worse than it is now (measured), beyond a fixed ``_TOLERANCE_M`` that does not
accumulate from tick to tick; an arm already inside a band may move out of it.

The real arms trail their commands, so "now" is the measured pose and each arm's
whole joint-space path from it to the command is checked. The path is cut into
pieces of at most ``_SUB_STEP_RAD`` summed over the joints; along such a piece a key
point leaves the straight segment between its ends by at most
``_REACH_M * _SUB_STEP_RAD**2 / 8`` (~0.07 mm: its second derivative is bounded by
the distance to the joint axes times the squared joint step). Heights are checked at
the piece ends (a straight segment is lowest at an end); arm distances between every
pair of segments of the two arms, so either arm may be anywhere on its path when the
other is anywhere on its own. All in all a key point can end up at most
``_TOLERANCE_M`` + 2 x 0.07 mm deeper into a band than it is now.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

# A violation may grow up to this absolute depth (FK roundoff), never more; it does
# not accumulate because it is measured from the measured pose every tick.
_TOLERANCE_M = 2e-4
# How much deeper than measured a kept last command may be. It changes nothing: the target
# already passed as a new command, so this only stops feedback noise (about 1 mm at the
# wrist per 2 mrad) from reading as a violation and stopping an arm that is fine.
_HOLD_SLACK_M = 3e-3
# Joint-space path pieces: at most this much summed |joint step| each.
_SUB_STEP_RAD = 0.025
# Upper bound of any key point's distance to any joint axis of its arm (X5: ~0.27 m
# upper arm + ~0.24 m forearm + ~0.1 m wrist + 0.13 m tool + 0.07 m finger).
_REACH_M = 0.85
# Fixed FK batch size (padded), so the jitted FK compiles once.
_FK_BATCH = 32
# Squared lengths (m^2) below this are points.
_EPS = 1e-18


def _vector(value: object, field: str) -> np.ndarray:
    try:
        vector = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field} must be a 3D vector") from error
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{field} must be a finite 3D vector")
    return vector


def _number(value: object, field: str, *, minimum: float | None = None) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field} must be a number") from error
    if not np.isfinite(number) or (minimum is not None and number < minimum):
        raise ValueError(f"{field} must be finite" + ("" if minimum is None else f" and >= {minimum}"))
    return number


@dataclasses.dataclass(frozen=True)
class StationClearance:
    links: tuple[str, ...]
    tool_link: str
    tool_offset: np.ndarray  # fingertip in the tool link frame
    finger_offset: np.ndarray  # tip -> finger edge in the tool link frame
    station_from_base: tuple[np.ndarray, ...]  # per arm, 4x4
    min_z_m: float
    min_arm_distance_m: float
    # Pairs of two gripper points (tip and finger edges); None = min_arm_distance_m.
    min_gripper_distance_m: float | None = None
    # Per key point pair overrides, ((left point indices), (right point indices), min distance):
    # the configured ``pair_limits_m``; applied after the two distances above.
    pair_overrides: tuple[tuple[tuple[int, ...], tuple[int, ...], float], ...] = ()

    @classmethod
    def from_config(cls, value: object, arm_names: Sequence[str]) -> StationClearance | None:
        field = "collection.teleop.safety.clearance"
        if value in (None, {}):
            return None
        if not isinstance(value, Mapping):
            raise ValueError(f"{field} must be a mapping")
        links = tuple(str(name) for name in value.get("links") or ())
        if not links:
            raise ValueError(f"{field}.links must not be empty")
        tool = value.get("tool") or {}
        if not isinstance(tool, Mapping):
            raise ValueError(f"{field}.tool must be a mapping")
        axis = _vector(tool.get("axis"), f"{field}.tool.axis")
        finger_axis = _vector(tool.get("finger_axis"), f"{field}.tool.finger_axis")
        if np.linalg.norm(axis) < 1e-6 or np.linalg.norm(finger_axis) < 1e-6:
            raise ValueError(f"{field}.tool axes must be non-zero")
        axis, finger_axis = axis / np.linalg.norm(axis), finger_axis / np.linalg.norm(finger_axis)
        length = _number(tool.get("length_m"), f"{field}.tool.length_m", minimum=0.0)
        half_span = _number(tool.get("half_span_m"), f"{field}.tool.half_span_m", minimum=0.0)
        arms = value.get("arms") or {}
        if not isinstance(arms, Mapping) or set(arms) != set(arm_names):
            raise ValueError(f"{field}.arms must list exactly the arms {sorted(arm_names)}")
        frames = []
        for name in arm_names:
            arm = arms[name]
            if not isinstance(arm, Mapping):
                raise ValueError(f"{field}.arms.{name} must be a mapping")
            yaw = np.deg2rad(_number(arm.get("base_yaw_deg"), f"{field}.arms.{name}.base_yaw_deg"))
            frame = np.eye(4)
            frame[:2, :2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
            frame[:3, 3] = _vector(arm.get("base_xyz_m"), f"{field}.arms.{name}.base_xyz_m")
            frames.append(frame)
        overrides = _pair_overrides(value.get("pair_limits_m"), links, field)
        return cls(
            links=links,
            tool_link=str(value.get("tool_link") or links[-1]),
            tool_offset=axis * length,
            finger_offset=finger_axis * half_span,
            station_from_base=tuple(frames),
            min_z_m=_number(value.get("min_z_m"), f"{field}.min_z_m"),
            min_arm_distance_m=_number(
                value.get("min_arm_distance_m", 0.0), f"{field}.min_arm_distance_m", minimum=0.0
            ),
            min_gripper_distance_m=(
                None
                if value.get("min_gripper_distance_m") is None
                else _number(
                    value["min_gripper_distance_m"], f"{field}.min_gripper_distance_m", minimum=0.0
                )
            ),
            pair_overrides=overrides,
        )

    def pair_limits(self) -> np.ndarray:
        """[k, k] minimum distance per key point pair (left point, right point). The last
        three key points of an arm are its gripper points (tip and the two finger edges)."""
        count = len(self.links) + 3
        limits = np.full((count, count), self.min_arm_distance_m)
        gripper = self.min_arm_distance_m if self.min_gripper_distance_m is None else self.min_gripper_distance_m
        limits[-3:, -3:] = gripper
        for left, right, distance in self.pair_overrides:
            for i in left:
                for j in right:
                    limits[i, j] = distance
        return limits

    def arm_points(self, solver: Any, arm_index: int, qpos: np.ndarray) -> np.ndarray:
        """Key points [k, 3] of one arm in the station frame, for a full qpos."""
        return self._arm_points(solver, arm_index, np.asarray(qpos, dtype=np.float64)[None])[0]

    def _arm_points(self, solver: Any, arm_index: int, qpos: np.ndarray) -> np.ndarray:
        """Key points [b, k, 3] of one arm for a batch of full qpos [b, n]."""
        names = (*self.links, self.tool_link)
        batch = np.asarray(qpos, dtype=np.float64)
        chunks = []
        for start in range(0, len(batch), _FK_BATCH):
            chunk = batch[start : start + _FK_BATCH]
            padded = np.concatenate([chunk, np.repeat(chunk[-1:], _FK_BATCH - len(chunk), axis=0)])
            chunks.append(np.asarray(solver.arm_link_matrices(arm_index, padded, names))[: len(chunk)])
        matrices = self.station_from_base[arm_index] @ np.concatenate(chunks)  # [b, l, 4, 4]
        tool = matrices[:, -1]
        tip = tool[:, :3, 3] + tool[:, :3, :3] @ self.tool_offset
        spread = tool[:, :3, :3] @ self.finger_offset
        return np.concatenate(
            [matrices[:, :-1, :3, 3], tip[:, None], (tip + spread)[:, None], (tip - spread)[:, None]],
            axis=1,
        )

    def points(self, solver: Any, qpos: np.ndarray) -> list[np.ndarray]:
        """Per arm: key points [k, 3] in the station frame."""
        return [self.arm_points(solver, index, qpos) for index in range(len(self.station_from_base))]

    def _low(self, points: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, self.min_z_m - points[..., 2])

    def _path(
        self, solver: Any, arm_index: int, joints: np.ndarray, start: np.ndarray, end: np.ndarray
    ) -> np.ndarray:
        """Key points [s, k, 3] along the joint-space path start -> end, start first."""
        step = float(np.sum(np.abs(end[joints] - start[joints]))) if joints.size else 0.0
        pieces = max(1, int(np.ceil(step / _SUB_STEP_RAD))) if step > 1e-12 else 0
        fractions = np.arange(pieces + 1, dtype=np.float64)[:, None] / max(pieces, 1)
        return self._arm_points(solver, arm_index, start[None] + fractions * (end - start)[None])

    def violations(
        self,
        solver: Any,
        command: np.ndarray,
        measured: np.ndarray,
        arm_joints: Sequence[np.ndarray],
        fixed: Sequence[int] = (),
        holding: Sequence[int] = (),
        previous: np.ndarray | None = None,
    ) -> list[tuple[int, str]]:
        """Arms whose command makes a clearance violation worse, with why.

        Table height and arm distance are judged separately, each from where the arms
        are measured now, each with ``_TOLERANCE_M`` slack.

        - A new command (the default) is judged per key point: its path from ``measured``
          never gets a point deeper than that point is now, and its end is no deeper than
          at ``previous`` (default ``measured``), so overshoot does not become a baseline.
        - An arm in ``holding`` keeps its last command, which is not a new request, so it
          is judged by the band's single worst depth: the path to it may not exceed the
          worst depth now by more than ``_HOLD_SLACK_M``. Encoder noise, which trades one
          finger against the other, or a
          sag, which makes the last command the way back up, then pass; a last command
          truly deeper than the arm, or a path through a violation, does not.
        - An arm in ``fixed`` is asked not to move, so it is never blamed: the other is.

        When the two arms come too close, an arm is blamed if its own move is worse with
        the other standing still; if neither alone is, new commands are blamed first.
        """
        command = np.asarray(command, dtype=np.float64).reshape(-1)
        measured = np.asarray(measured, dtype=np.float64).reshape(-1)
        previous = measured if previous is None else np.asarray(previous, dtype=np.float64).reshape(-1)
        arms = range(len(self.station_from_base))
        paths = [
            self._path(solver, index, np.asarray(arm_joints[index], dtype=np.int64), measured, command)
            for index in arms
        ]
        last = [self._arm_points(solver, index, previous[None])[0] for index in arms]
        free = [index for index in arms if index not in fixed]
        new_commands = [index for index in free if index not in holding]
        found: dict[int, str] = {}
        for index in free:
            low = self._low(paths[index])  # [s, k]
            if index in new_commands:
                allowed = np.maximum(low[0], _TOLERANCE_M)
                end_allowed = np.minimum(allowed, np.maximum(self._low(last[index]), _TOLERANCE_M))
                bad = np.any(low > allowed) or np.any(low[-1] > end_allowed)
            else:
                bad = float(np.max(low)) > float(np.max(low[0])) + _HOLD_SLACK_M
            if bad:
                found[index] = (
                    f"a key point would be {float(np.max(low)):.4f} m below the table clearance "
                    f"(z >= {self.min_z_m:.3f} m)"
                )
        if len(paths) != 2 or float(np.max(self.pair_limits())) <= 0.0:
            return sorted(found.items())
        now = [path[:1] for path in paths]
        ends = [path[-1] for path in paths]
        shortfall_now = self._shortfall(now[0], now[1])  # [k0, k1]
        # The baseline for new commands: the arms now, with an arm that is not given a new
        # command (held on its last command, or fixed) on its own path to that command.
        # That path was judged on its own above (worst depth), so it is not charged to the
        # other arm. Before (2026-11-06, 00:12): a held arm resting a few mrad short of its
        # last command, on the side of the other arm, made every command of that other arm
        # "closer" — pulling straight back out included — and both arms stayed held for a
        # minute 9.6 cm apart. Moving toward that held path still fails: the baseline is
        # the distance to it from where the arm is now, so it cannot shrink tick by tick.
        standing = [now[index] if index in new_commands else paths[index] for index in arms]
        baseline = (
            self._shortfall(standing[0], standing[1])
            if new_commands and len(new_commands) < len(paths)
            else shortfall_now
        )
        per_pair = np.maximum(np.maximum(shortfall_now, baseline), _TOLERANCE_M)
        worst_now = float(np.max(shortfall_now))
        end_allowed = np.minimum(per_pair, np.maximum(self._close(last[0], last[1]), _TOLERANCE_M))

        def worse(first, second, first_end, second_end, strict) -> bool:
            if strict:
                return bool(
                    np.any(self._shortfall(first, second) > per_pair)
                    or np.any(self._close(first_end, second_end) > end_allowed)
                )
            return bool(np.any(self._shortfall(first, second) > worst_now + _HOLD_SLACK_M))

        if worse(paths[0], paths[1], ends[0], ends[1], bool(new_commands)):
            alone_cases = (
                (paths[0], now[1], ends[0], last[1]),  # left moves, right stays put
                (now[0], paths[1], last[0], ends[1]),
            )
            alone = [i for i in free if worse(*alone_cases[i], i in new_commands)]
            message = f"the arms would come closer than {self.min_arm_distance_m:.2f} m"
            if self.min_gripper_distance_m is not None:
                message += f" (gripper to gripper {self.min_gripper_distance_m:.2f} m)"
            if self.pair_overrides:
                message += f" ({len(self.pair_overrides)} pair override(s), min {min(o[2] for o in self.pair_overrides):.2f} m)"
            for index in alone or new_commands or free:
                found.setdefault(index, message)
        return sorted(found.items())

    def _close(self, first: np.ndarray, second: np.ndarray) -> np.ndarray:
        """[k0, k1]: how far each key point pair of two poses [k, 3] is inside the band."""
        gap = np.linalg.norm(first[:, None, :] - second[None, :, :], axis=-1)
        return np.maximum(0.0, self.pair_limits() - gap)

    def _shortfall(self, first: np.ndarray, second: np.ndarray) -> np.ndarray:
        """[k0, k1]: how far each key point pair gets inside the arm distance, over the
        two piecewise-linear paths [s0, k0, 3] and [s1, k1, 3] (any timing)."""
        limits = self.pair_limits()
        gap = _path_gap(first, second, float(np.max(limits)))
        return np.maximum(0.0, limits - gap)


def _pair_overrides(value: object, links: Sequence[str], field: str):
    """``pair_limits_m``: [{left: <point>, right: <point>, min_m: <m>}, ...]. A point is a link name,
    ``tip`` or ``edge`` (both finger edges); ``left`` is a key point of the first (left) arm and ``right``
    one of the second arm. The distance replaces the arm / gripper distance for those pairs only."""
    if value in (None, (), []):
        return ()
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{field}.pair_limits_m must be a list")
    count = len(links) + 3
    named = {name: (index,) for index, name in enumerate(links)}
    named["tip"], named["edge"] = (count - 3,), (count - 2, count - 1)
    out = []
    for position, item in enumerate(value):
        if not isinstance(item, Mapping) or set(item) - {"left", "right", "min_m"}:
            raise ValueError(f"{field}.pair_limits_m[{position}] must be a mapping with left, right, min_m")
        points = []
        for side in ("left", "right"):
            name = str(item.get(side))
            if name not in named:
                raise ValueError(f"{field}.pair_limits_m[{position}].{side} must be one of {sorted(named)}, got {name!r}")
            points.append(named[name])
        out.append((points[0], points[1], _number(item.get("min_m"), f"{field}.pair_limits_m[{position}].min_m", minimum=0.0)))
    return tuple(out)


def _segments(path: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[s, k, 3] path -> segment starts and ends [max(s - 1, 1), k, 3]."""
    if len(path) == 1:
        return path, path
    return path[:-1], path[1:]


def _path_gap(first: np.ndarray, second: np.ndarray, within: float) -> np.ndarray:
    """[k0, k1] smallest distance between key point i of ``first`` anywhere on its
    piecewise-linear path and key point j of ``second`` anywhere on its own.

    Only pairs whose path bounding boxes come within ``within`` get the exact distance;
    for the others the box gap (a lower bound, > ``within``) is returned. All pairs of
    all segments would take 120 ms for two fast arms, far over the 33 ms control tick.
    """
    low0, high0 = first.min(axis=0), first.max(axis=0)  # [k0, 3]
    low1, high1 = second.min(axis=0), second.max(axis=0)  # [k1, 3]
    apart = np.maximum(low0[:, None] - high1[None], low1[None] - high0[:, None])
    gap = np.linalg.norm(np.maximum(apart, 0.0), axis=-1)
    a0, a1 = _segments(first)
    b0, b1 = _segments(second)
    for i, j in zip(*np.nonzero(gap <= within), strict=True):
        gap[i, j] = _segment_distance(
            a0[:, None, i], a1[:, None, i], b0[None, :, j], b1[None, :, j]
        ).min()
    return gap


def _segment_distance(p0, p1, q0, q1) -> np.ndarray:
    """Closest distance between segments p0-p1 and q0-q1 (broadcast over leading axes).

    Ericson, Real-Time Collision Detection 5.1.9, with degenerate segments as points;
    the four endpoint-to-segment distances are taken too, so the (nearly) parallel
    case, where the line solve is ill-conditioned, is exact as well.
    """
    d1, d2, r = p1 - p0, q1 - q0, p0 - q0
    a = np.sum(d1 * d1, axis=-1)
    e = np.sum(d2 * d2, axis=-1)
    f = np.sum(d2 * r, axis=-1)
    c = np.sum(d1 * r, axis=-1)
    b = np.sum(d1 * d2, axis=-1)
    a, e, b, c, f = np.broadcast_arrays(a, e, b, c, f)
    safe_a = np.where(a > _EPS, a, 1.0)
    safe_e = np.where(e > _EPS, e, 1.0)
    denom = a * e - b * b
    s = np.where(denom > _EPS, np.clip((b * f - c * e) / np.where(denom > _EPS, denom, 1.0), 0, 1), 0.0)
    t = (b * s + f) / safe_e

    def s_at(t_end: float) -> np.ndarray:
        return np.where(a > _EPS, np.clip((t_end * b - c) / safe_a, 0, 1), 0.0)

    s = np.where(e > _EPS, np.where(t < 0, s_at(0.0), np.where(t > 1, s_at(1.0), s)), s_at(0.0))
    t = np.where(e > _EPS, np.clip(t, 0, 1), 0.0)
    gap = (p0 + s[..., None] * d1) - (q0 + t[..., None] * d2)
    best = np.sqrt(np.sum(gap * gap, axis=-1))
    for point, start, end in ((p0, q0, q1), (p1, q0, q1), (q0, p0, p1), (q1, p0, p1)):
        best = np.minimum(best, _point_segment_distance(point, start, end))
    return best


def _point_segment_distance(point, start, end) -> np.ndarray:
    direction = end - start
    length = np.sum(direction * direction, axis=-1)
    along = np.sum((point - start) * direction, axis=-1) / np.where(length > _EPS, length, 1.0)
    along = np.where(length > _EPS, np.clip(along, 0, 1), 0.0)
    gap = point - (start + along[..., None] * direction)
    return np.sqrt(np.sum(gap * gap, axis=-1))


__all__ = ["StationClearance"]
