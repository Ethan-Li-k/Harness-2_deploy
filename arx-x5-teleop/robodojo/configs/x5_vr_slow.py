"""Real dual X5 PICO teleop, slower (opt-in downgrade): `bash robodojo/start_stack.sh real slow`.

x5_vr.py is the fastest following (user, 2026-11-06: "默认最高跟随,手动调节只用于速度降级").
This file changes only the two speed limits back to the 2026-11-05 default:
- max_qpos_step 0.05 rad/tick (1.5 rad/s at 30 Hz; x5_vr.py 0.10)
- max_command_lead_rad 0.12 on J1-J3, 0.24 on the wrist (x5_vr.py 0.16 / 0.30), which
  also lowers how hard a blocked joint pushes (J1 ~15 Nm instead of ~20 Nm).
"""

_base_ = ["x5_vr.py"]

collection = dict(
    teleop=dict(
        safety=dict(max_qpos_step=0.05, max_command_lead_rad=[0.12, 0.12, 0.12, 0.24, 0.24, 0.24])
    )
)
