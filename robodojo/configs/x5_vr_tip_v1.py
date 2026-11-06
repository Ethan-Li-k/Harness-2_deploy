"""The first fingertip-pivot following (tag robodojo-20261106-a, 2026-11-06) on the current
code: the gripper follows the whole hand rotation ("full"), rotations turn about a point
12 cm along link6 +x (near the fingertips), the first One Euro settings. Everything else
(recording without tail loss, measured gripper state, safety, clearance, launchers,
latency fixes in the node) is the current x5_vr.py.

    cd ~/arx-x5-teleop && EVA_CONFIG=robodojo/configs/x5_vr_tip_v1.py bash robodojo/start_real.sh
"""

_base_ = ["x5_vr.py"]

collection = dict(
    teleop=dict(
        client=dict(
            rotation_mode="full",
            pivot_offset_m=[0.12, 0.0, 0.0],
            rotation_scale=1.0,
            one_euro=dict(
                min_cutoff_hz=1.0,
                beta=5.0,
                rotation_min_cutoff_hz=1.0,
                rotation_beta=0.8,
                d_cutoff_hz=2.0,
            ),
            # Not in the first version: no roll-coupling deadband, no hand pivot.
            coupling_deadband_deg=0.0,
            roll_coupling=0.0,
            hand_pivot_offset_m=[0.0, 0.0, 0.0],
        )
    )
)
