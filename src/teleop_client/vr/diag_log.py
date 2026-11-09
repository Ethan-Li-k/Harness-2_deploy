"""Optional full-chain logs for VR following diagnosis (all off unless asked for).

Set ``VR_POSE_LOG_DIR=<dir>`` before starting the stack (``robodojo/record_chain.sh`` does it
and also writes ``meta.json``). Three CSV families are then written, one file per hand / arm and
run, each starting with a ``# mono0=... wall0=...`` comment that ties the monotonic clock of the
``t`` column (the clock of the recorder's ``capture_time``) to wall time:

``vr_raw_<hand>_*.csv``   every PICO frame accepted by the client (~85 Hz): receive time, the
                          sender's own time, sequence, controller pose (XR frame), grip / trigger.
``vr_pose_<hand>_*.csv``  every engaged retarget tick: the pose the retargeter used, the measured
                          link6 pose, the filtered target, the hand-rotation decomposition.
``arm_<arm>_*.csv``       every IK tick of an arm: raw IK solution, after the J6 roll override,
                          after the command-range projection, after the follow caps, the published
                          command (gate result) and the measured joints, plus why it was held.

``tools/vr_chain_report.py`` reads them. Logging is best effort: any write error disables that
file with one warning and never reaches the teleop loop.
"""

from __future__ import annotations

import numpy as np

from teleop_client.diag import _NAN, ENV_DIR, ArmLog, CsvLog, flush, log_dir  # noqa: F401  (re-exported)


class PoseLog(CsvLog):
    """Retarget level: PICO pose used -> measured link6 -> filtered target."""

    prefix = "vr_pose"
    columns = (
        "t", "latched",
        "px", "py", "pz", "pqx", "pqy", "pqz", "pqw",
        "mx", "my", "mz", "mqw", "mqx", "mqy", "mqz",
        "tx", "ty", "tz", "tqw", "tqx", "tqy", "tqz",
        "roll_deg", "raw_pitch_deg", "applied_pitch_deg", "raw_yaw_deg", "applied_yaw_deg", "tool_roll_deg",
    )

    def write(
        self,
        now: float | None,
        latched: bool,
        controller_position: np.ndarray,
        controller_xyzw: np.ndarray,
        measured: np.ndarray,
        target: np.ndarray,
        decomposition_rad: tuple[float, float, float, float] | None,
        roll_rad: float,
        tool_roll_rad: float | None,
    ) -> None:
        dec = decomposition_rad or (_NAN, _NAN, _NAN, _NAN)
        self._row([
            _NAN if now is None else float(now), int(latched),
            *map(float, controller_position[:3]), *map(float, controller_xyzw[:4]),
            *map(float, measured[:7]), *map(float, target[:7]),
            float(np.degrees(roll_rad)), *(float(np.degrees(v)) for v in dec),
            _NAN if tool_roll_rad is None else float(np.degrees(tool_roll_rad)),
        ])


class RawFrameLog(CsvLog):
    """PICO level: every accepted frame of one controller, before any resampling."""

    prefix = "vr_raw"
    columns = ("t", "seq", "client_ms", "valid", "engaged", "trigger",
               "px", "py", "pz", "pqx", "pqy", "pqz", "pqw")

    def write(self, received_at: float, seq: int, client_ms: float, controller) -> None:
        pose = controller.pose
        pos = (_NAN,) * 3 if pose is None else tuple(map(float, pose.position[:3]))
        quat = (_NAN,) * 4 if pose is None else tuple(map(float, pose.orientation_xyzw[:4]))
        self._row([float(received_at), int(seq), float(client_ms), int(bool(controller.valid)),
                   int(bool(controller.grip_engaged)), float(controller.trigger), *pos, *quat])
