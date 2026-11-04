"""Robodojo dual ARX X5 (2023) PICO/WebXR collection config.

Frames follow src/robots/zoo/arx_x5/station.py: each workspace is in its own arm's
base_link. The r4 commissioning box (x[.065,.1977] y[-.1005,.0995] z[.1365,.2565],
built for arms facing base +x) is rotated by the HOME J1 angle, because here J1 =
+90 deg (left) / -90 deg (right) faces the workstation front:
  left  (x, y) -> (-y, x)      right (x, y) -> (y, -x)
It is an end-effector (link6) target box, not a collision envelope. link6 z >= .1365
keeps a downward fingertip (13 cm) >= 16 mm above the table (10 mm below the base).

base_from_xr_rotation per arm = base_from_workstation (Rz(-base_yaw)) @ the upstream
workstation_from_xr mapping [[0,0,-1],[-1,0,0],[0,1,0]] (XR -z forward, +x right,
+y up). The operator faces the workstation front when entering MR.
Tests: tests/teleop_client/test_robodojo_station.py.
"""

_base_ = ["../../configs/02_collection/arx_x5_vr.py"]

# The console drives ARM/RESET on the real X5 arms: loopback only.
console = dict(host="127.0.0.1")

collection = dict(
    storage=dict(log_dir="robodojo/data/collection/x5_vr"),
    teleop=dict(
        safety=dict(
            feedback_tolerance_rad=0.004,
            reset_max_qpos_step=0.01,
            reset_max_velocity_rad_s=0.15,
            # r4 used 0.03 rad/tick. Commissioning keeps 0.01 (about 0.3 rad/s at 30 Hz);
            # raise only after slow real-arm teleop has been observed.
            max_qpos_step=0.01,
            max_position_error_m=0.03,
            max_orientation_error_rad=0.20,
            # The IK keeps joint limits as a soft constraint: at HOME (J2/J3 on their 0
            # lower limit) it overshoots by ~1e-4 rad, and the strict command check used
            # to drop every such tick. Project overshoot up to 0.02 rad back instead.
            # More (e.g. J5 past +-90 deg when the wrist is over-rotated) holds that arm
            # only, and the next tick re-anchors it at its measured pose.
            ik_limit_tolerance_rad=0.02,
            # CLAUDE.md: commands keep >= 5 deg from the joint limits (except toward
            # HOME itself, whose J2/J3 rest within 1 deg of 0).
            command_limit_margin_rad=0.0872665,
        ),
        client=dict(
            position_scale=0.5,
            # Leaving the box stops the target on its face (reject froze teleop until
            # the hand retraced the whole excess).
            workspace_mode="clamp",
            # Each grip engagement (and each re-anchor after an unreachable target)
            # starts at the measured pose. A command may leave link6 up to
            # max_position_error_m (0.03) outside the box and the real arm trails its
            # command by a few mm, so an anchor may start 0.05 m out; the target then
            # starts on the nearest box point. Farther out (e.g. after a policy moved the
            # arm) the engagement is refused: RESET to HOME first.
            workspace_anchor_tolerance_m=0.05,
            arms=dict(
                left_arm=dict(
                    base_from_xr_rotation=[
                        [1.0, 0.0, 0.0],
                        [0.0, 0.0, -1.0],
                        [0.0, 1.0, 0.0],
                    ],
                    workspace=dict(min=[-0.0995, 0.065, 0.1365], max=[0.1005, 0.1977, 0.2565]),
                ),
                right_arm=dict(
                    base_from_xr_rotation=[
                        [-1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0],
                        [0.0, 1.0, 0.0],
                    ],
                    workspace=dict(min=[-0.1005, -0.1977, 0.1365], max=[0.0995, -0.065, 0.2565]),
                ),
            ),
        ),
    ),
    tasks=dict(
        _delete_=True,
        ROBODOJO_PICO_TELEOP_CHECK=[("Slow PICO teleop check on the Robodojo dual X5.", 1)],
    ),
)
