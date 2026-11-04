"""Initial commissioning limits; each workspace is in its own arm's base_link.
Workspace is asymmetric: x>=0.065 and z>=0.1365 keep targets away from the base/shoulder.
Not a collision envelope. Real hardware still requires mounting/CAN/SDK validation.
FK(home): [0.0977000, -0.0005004, 0.1565000] m for each X5A arm.
"""
_base_ = ["EVA-CLIENT/configs/02_collection/arx_x5_vr.py"]
collection = dict(teleop=dict(
    safety=dict(feedback_tolerance_rad=0.004, reset_max_qpos_step=0.01, reset_max_velocity_rad_s=0.15, max_qpos_step=0.03, max_position_error_m=0.03, max_orientation_error_rad=0.20),
    client=dict(position_scale=0.5, arms=dict(
        left_arm=dict(workspace=dict(min=[0.065, -0.1005, 0.1365], max=[0.1977, 0.0995, 0.2565])),
        right_arm=dict(workspace=dict(min=[0.065, -0.1005, 0.1365], max=[0.1977, 0.0995, 0.2565])),
    )),
))
