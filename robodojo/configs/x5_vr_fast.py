"""Real dual X5 PICO teleop, faster (opt-in): `bash robodojo/start_stack.sh real fast`.

Same as x5_vr.py except two speed limits:
- max_qpos_step 0.08 rad/tick (2.4 rad/s at 30 Hz, the upstream EVA real-X5 value;
  x5_vr.py: 0.05). CLAUDE.md caps a joint step at 0.1 rad.
- max_command_lead_rad 0.16 on J1-J3, 0.30 on the wrist J4-J6 (x5_vr.py: 0.12 / 0.24).
  A lagging arm is capped at lead / lag
  (0.16 rad over 100 ms of lag = 1.6 rad/s; 0.12: 1.2 rad/s), and the lead was what
  held the arm back (user, 2026-11-05: "当前速度过慢"). The lead also bounds how hard a
  blocked joint pushes: the 2026-11-05 stall reached the 27 Nm J1 limit at 0.22 rad
  (~123 Nm/rad, one sample: an estimate, not a guarantee). A kept target may trail by
  lead + _HOLD_LEAD_SLACK_RAD (0.02, teleop.py) = 0.18 rad, ~22 Nm, ~18% under the limit
  (Codex 19: 0.18 + 0.02 left only ~9%). Should a joint still be blocked long enough to
  trip the SDK's stall lock, EVA stops every arm on the node's hardware_fault report
  (teleop.py `_stop_on_hardware_fault`).
Use it only after the default speed has run cleanly on the real arms.
"""

_base_ = ["x5_vr.py"]

collection = dict(
    teleop=dict(
        safety=dict(max_qpos_step=0.08, max_command_lead_rad=[0.16, 0.16, 0.16, 0.30, 0.30, 0.30])
    )
)
