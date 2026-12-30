"""Input-source-neutral contract between teleop clients and the EVA application."""

from __future__ import annotations

import dataclasses
import enum
from typing import Protocol, TypeAlias

import numpy as np


class TeleopClientError(RuntimeError):
    """Raised when a client cannot safely continue after producing motion."""


@dataclasses.dataclass(frozen=True)
class TeleopContext:
    """Robot feedback supplied to a client for one application control tick."""

    measured_qpos: np.ndarray
    measured_eef: np.ndarray
    now: float
    # One flag per arm: the application held that arm last tick because its target
    # was out of reach. A client re-anchors such an arm at its measured pose so the
    # unreachable excess is dropped and reversing the input moves the arm at once.
    rebase_arms: tuple[bool, ...] = ()


@dataclasses.dataclass(frozen=True)
class CanonicalEefCommand:
    """Absolute canonical EEF targets, one 8D pose per configured arm."""

    value: np.ndarray
    active_arms: tuple[bool, ...] = ()
    # Per arm (optional): this command re-anchored the arm at the pose EVA gave as
    # measured, and the tool roll (rad) since that anchor. With a roll the executor sets
    # the last arm joint (X5: J6, whose axis is the tool axis) to its anchor value + roll
    # and lets J1-J5 place the position and the tool axis (roll_only rotation mode).
    latched_arms: tuple[bool, ...] = ()
    tool_roll: tuple[float | None, ...] = ()


@dataclasses.dataclass(frozen=True)
class QposCommand:
    """Absolute robot joint target produced directly by a teleop client."""

    value: np.ndarray


TeleopCommand: TypeAlias = CanonicalEefCommand | QposCommand


class TeleopResultKind(str, enum.Enum):
    """Input-source-neutral outcome of one client poll."""

    COMMAND = "command"
    IDLE = "idle"
    REJECTED = "rejected"


@dataclasses.dataclass(frozen=True)
class TeleopInputToken:
    """Opaque health epoch plus the source-frame timestamp for one poll result."""

    generation: int
    frame_received_at: float | None = None

    def __post_init__(self) -> None:
        if self.generation < 0:
            raise ValueError("teleop input generation must be non-negative")
        if self.frame_received_at is not None and self.frame_received_at < 0.0:
            raise ValueError("teleop source frame timestamp must be non-negative")


@dataclasses.dataclass(frozen=True)
class TeleopResult:
    """One latest-only client result with an explicit non-fatal outcome."""

    kind: TeleopResultKind
    command: TeleopCommand | None = None
    message: str = ""
    source_token: TeleopInputToken | None = None

    def __post_init__(self) -> None:
        has_command = self.command is not None
        if (self.kind is TeleopResultKind.COMMAND) != has_command:
            raise ValueError("teleop command outcome must contain exactly one command")
        if self.kind is TeleopResultKind.REJECTED:
            if not self.message.strip():
                raise ValueError("teleop rejected outcome requires a message")
        elif self.message:
            raise ValueError("teleop result message is only valid for rejected outcomes")

    @classmethod
    def idle(cls, *, source_token: TeleopInputToken | None = None) -> TeleopResult:
        return cls(TeleopResultKind.IDLE, source_token=source_token)

    @classmethod
    def rejected(
        cls,
        message: str,
        *,
        source_token: TeleopInputToken | None = None,
    ) -> TeleopResult:
        return cls(TeleopResultKind.REJECTED, message=message, source_token=source_token)

    @classmethod
    def from_command(
        cls,
        command: TeleopCommand,
        *,
        source_token: TeleopInputToken | None = None,
    ) -> TeleopResult:
        return cls(TeleopResultKind.COMMAND, command=command, source_token=source_token)


@dataclasses.dataclass(frozen=True)
class TeleopOperatorEvent:
    """Reliable high-level operator intent normalized by a teleop client."""

    session_id: str
    event_id: int
    intent: str
    received_at: float


@dataclasses.dataclass(frozen=True)
class TeleopStatus:
    """Input-source-neutral health and engagement snapshot for the Console."""

    source_type: str
    connected: bool
    input_age_ms: float | None = None
    engaged_groups: tuple[str, ...] = ()
    held_groups: tuple[str, ...] = ()
    authorized_groups: tuple[str, ...] = ()
    pressed_controls: tuple[str, ...] = ()
    hold_progress: tuple[tuple[str, float], ...] = ()
    neutral: bool = False
    source_error: str = ""


@dataclasses.dataclass(frozen=True)
class ToolFloor:
    """Lowest safe EEF height so the gripper stays above a floor (arm base frame, z up).

    The gripper is modeled as a segment of ``length_m`` from the EEF origin along
    ``axis`` (EEF frame), with fingers reaching ``half_span_m`` to either side along
    ``finger_axis``. Its lowest point must stay at or above ``min_z_m``; the EEF origin
    itself (wrist housing) at or above ``origin_min_z_m``.
    """

    length_m: float
    axis: tuple[float, float, float]
    finger_axis: tuple[float, float, float]
    half_span_m: float
    min_z_m: float
    origin_min_z_m: float

    def __post_init__(self) -> None:
        for name in ("length_m", "half_span_m", "min_z_m", "origin_min_z_m"):
            value = float(getattr(self, name))
            if not np.isfinite(value):
                raise ValueError(f"tool floor {name} must be finite")
            object.__setattr__(self, name, value)
        if self.length_m < 0.0 or self.half_span_m < 0.0:
            raise ValueError("tool floor length_m and half_span_m must be non-negative")
        unit = []
        for name in ("axis", "finger_axis"):
            vector = np.asarray(getattr(self, name), dtype=np.float64)
            norm = float(np.linalg.norm(vector)) if vector.shape == (3,) else 0.0
            if not np.isfinite(norm) or norm < 1e-6:
                raise ValueError(f"tool floor {name} must be a non-zero 3D vector")
            unit.append(vector / norm)
            object.__setattr__(self, name, tuple(float(v) for v in vector / norm))
        if abs(float(unit[0] @ unit[1])) > 1e-6:
            raise ValueError("tool floor axis and finger_axis must be perpendicular")

    def min_origin_z(self, base_from_eef: np.ndarray) -> float:
        """Lowest allowed EEF origin z for this EEF orientation (3x3 rotation)."""
        row_z = np.asarray(base_from_eef, dtype=np.float64)[2]
        down = min(0.0, self.length_m * float(row_z @ np.asarray(self.axis)))
        spread = self.half_span_m * abs(float(row_z @ np.asarray(self.finger_axis)))
        return max(self.origin_min_z_m, self.min_z_m - down + spread)

    def clearance(self, position: np.ndarray, quaternion_wxyz: np.ndarray) -> float:
        """How far the EEF origin is above its lowest allowed z (negative = below)."""
        w, x, y, z = (float(v) for v in np.asarray(quaternion_wxyz, dtype=np.float64))
        norm = np.sqrt(w * w + x * x + y * y + z * z)
        if not np.isfinite(norm) or norm < 1e-8:
            raise ValueError("tool floor quaternion must be finite and non-zero")
        w, x, y, z = w / norm, x / norm, y / norm, z / norm
        # Bottom row of the rotation matrix: all min_origin_z needs.
        row_z = np.asarray(
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]
        )
        rotation = np.zeros((3, 3))
        rotation[2] = row_z
        return float(np.asarray(position, dtype=np.float64)[2]) - self.min_origin_z(rotation)

    @classmethod
    def from_config(cls, value: object, field: str) -> ToolFloor | None:
        if value in (None, {}):
            return None
        if not hasattr(value, "get"):
            raise ValueError(f"{field} must be a mapping")
        try:
            return cls(
                length_m=value.get("length_m"),  # type: ignore[union-attr]
                axis=tuple(value.get("axis")),  # type: ignore[union-attr,arg-type]
                finger_axis=tuple(value.get("finger_axis")),  # type: ignore[union-attr,arg-type]
                half_span_m=value.get("half_span_m"),  # type: ignore[union-attr]
                min_z_m=value.get("min_z_m"),  # type: ignore[union-attr]
                origin_min_z_m=value.get("origin_min_z_m"),  # type: ignore[union-attr]
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"{field} is invalid: {error}") from error


class TeleopClient(Protocol):
    """Lifecycle and polling contract implemented by every in-process client."""

    def start(self) -> None: ...

    def poll(self, context: TeleopContext) -> TeleopResult: ...

    def validate_result(self, result: TeleopResult) -> bool: ...

    def reset(self, *, require_neutral: bool = False) -> None: ...

    def drain_events(self) -> tuple[TeleopOperatorEvent, ...]: ...

    def acknowledge_event(
        self,
        event: TeleopOperatorEvent,
        *,
        accepted: bool,
        message: str,
    ) -> None: ...

    def status(self, now: float | None = None) -> TeleopStatus: ...

    def close(self) -> None: ...


__all__ = [
    "CanonicalEefCommand",
    "QposCommand",
    "TeleopClient",
    "TeleopClientError",
    "TeleopCommand",
    "TeleopContext",
    "TeleopInputToken",
    "TeleopOperatorEvent",
    "TeleopResult",
    "TeleopResultKind",
    "TeleopStatus",
    "ToolFloor",
]
