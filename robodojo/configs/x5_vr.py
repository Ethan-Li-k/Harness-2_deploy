"""Robodojo dual ARX X5 (2023) PICO/WebXR collection config.

Frames follow src/robots/zoo/arx_x5/station.py: each workspace is in its own arm's
base_link, whose +y (left) / -y (right) faces the workstation front because HOME J1 =
+90 / -90 deg. Teleop follows the hand 1:1 (2026-11-04: the r4 commissioning box,
position_scale 0.5 and 0.01 rad/tick made the arm lag far behind the hand).

Safety is the PhysRSI real-arm rule set (physrsi_real/config.json safety, CLAUDE.md):
- joints keep >= 5 deg from their limits (command_limit_margin_rad);
- safety.clearance, checked by the handler on every command along each arm's whole
  path from its measured pose: the key points (link2..link6 origins, the fingertip
  13 cm along link6 +x, and the two finger edges 0.07 m either side along link6 y)
  stay at z >= 0 in the base frame (table 10 mm below plus 10 mm clearance) and the
  two arms' key points stay >= 0.10 m apart; a command that makes either worse than
  the measured state holds that arm (an arm already too low may still rise);
- the client's tool_floor applies the same table clearance to the target, so the
  target slides along the table instead of the arm being held: a level gripper may
  go down to link6 z = 0.05 m, one pointing straight down stops at 0.13 m.
The workspace is only a coarse link6 reach box relative to each base, in workstation
axes: forward [0.03, 0.50] m, up [0.05, 0.45] m, sideways 0.30 m either way (inward
up to the midline; the arm distance is the clearance check's job).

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
            # Joint speed cap: 0.05 rad/tick = 1.5 rad/s at 30 Hz (r4: 0.03, upstream EVA
            # real X5: 0.08; x5_vr_fast.py). Near the folded HOME a 15 cm reach needs
            # ~1.5 rad of J2, so this cap, not the IK, sets how fast the arm keeps up.
            max_qpos_step=0.05,
            # Hold an arm (and re-anchor it) only when the best reachable pose is this
            # far from the target, e.g. beyond reach or at the wrist limits.
            max_position_error_m=0.05,
            max_orientation_error_rad=0.35,
            # The IK keeps joint limits as a soft constraint. Any overshoot is projected
            # back inside the 5 deg margin below; the pose-error limits above then decide
            # whether the projected pose is close enough to move to.
            ik_limit_tolerance_rad=3.141592653589793,
            # CLAUDE.md: commands keep >= 5 deg from the joint limits. A joint already in
            # that band (HOME's J2/J3 rest within 1 deg of 0) may stay or move out, never
            # deeper (PhysRSI); only RESET/HOME goes back into it.
            command_limit_margin_rad=0.0872665,
            # A command may run at most this far ahead of the measured joint. This bounds
            # how hard a blocked joint pushes: 2026-11-05 the right J1 hit an obstacle with
            # the command 0.22 rad ahead (0.30 allowed), reached the SDK's 27 Nm torque
            # limit at ~0 velocity for 0.5 s, and the SDK's stall protection locked the arm
            # into damping until the node restarts (J1 stiffness ~120 Nm/rad from that
            # log). 0.12 rad pushes ~15 Nm. It also caps speed at lead / lag (0.12 rad over
            # 100 ms of lag = 1.2 rad/s, under max_qpos_step's 1.5 rad/s).
            # Per joint J1..J6 (2026-11-06): the lead cap bound in half of all teleop
            # seconds, ~75% of them on a wrist joint (J4-J6), so the wrist trailed the hand.
            # The wrist gets 0.24: the J1 stall numbers above do not apply to its smaller
            # motors, and a blocked joint of any kind is yielded by the node within 0.25 s
            # (robot.py StallYield, 0.05 rad ahead), before the SDK's 0.5 s stall lock.
            max_command_lead_rad=[0.12, 0.12, 0.12, 0.24, 0.24, 0.24],
            # Checked on every command, independent of the client (see the docstring).
            # Values: physrsi_real/config.json safety (tip_offset_m, table_z_m +
            # table_clearance_m, min_arm_distance_m) and station.BASE_XYZ_M / BASE_YAW_DEG.
            clearance=dict(
                links=["link2", "link3", "link4", "link5", "link6"],
                tool_link="link6",
                tool=dict(
                    length_m=0.13,
                    axis=[1.0, 0.0, 0.0],
                    finger_axis=[0.0, 1.0, 0.0],
                    half_span_m=0.07,
                ),
                arms=dict(
                    left_arm=dict(base_xyz_m=[0.0, 0.3, 0.0], base_yaw_deg=-90.0),
                    right_arm=dict(base_xyz_m=[0.0, -0.3, 0.0], base_yaw_deg=90.0),
                ),
                min_z_m=0.0,
                min_arm_distance_m=0.10,
            ),
        ),
        client=dict(
            position_scale=1.0,
            # EMA weight per 30 Hz tick: 0.85 is a ~18 ms time constant, ~6 ms behind a
            # steady hand motion (0.6 was ~22 ms, upstream 0.1 ~0.3 s); it still takes
            # the edge off the controller's sub-mm jitter.
            eef_filter_alpha=0.85,
            tool_floor=dict(
                length_m=0.13,
                axis=[1.0, 0.0, 0.0],
                finger_axis=[0.0, 1.0, 0.0],
                half_span_m=0.07,
                min_z_m=0.0,
                origin_min_z_m=0.05,
            ),
            # Leaving the box stops the target on its face (reject froze teleop until
            # the hand retraced the whole excess).
            workspace_mode="clamp",
            # Each grip engagement (and each re-anchor after an unreachable target)
            # starts at the measured pose. A command may leave link6 up to
            # max_position_error_m (0.05) outside the box and the real arm trails its
            # command by a few mm, so an anchor may start 0.07 m out; the target then
            # starts on the nearest box point. Farther out (e.g. after a policy moved the
            # arm) the engagement is refused: RESET to HOME first.
            workspace_anchor_tolerance_m=0.07,
            arms=dict(
                left_arm=dict(
                    base_from_xr_rotation=[
                        [1.0, 0.0, 0.0],
                        [0.0, 0.0, -1.0],
                        [0.0, 1.0, 0.0],
                    ],
                    workspace=dict(min=[-0.30, 0.03, 0.05], max=[0.30, 0.50, 0.45]),
                ),
                right_arm=dict(
                    base_from_xr_rotation=[
                        [-1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0],
                        [0.0, 1.0, 0.0],
                    ],
                    workspace=dict(min=[-0.30, -0.50, 0.05], max=[0.30, -0.03, 0.45]),
                ),
            ),
        ),
    ),
    tasks=dict(
        _delete_=True,
        ArxX5_PlugCharger_PowerStrip_v1=[("Plug the charger into the power strip.", 1)],
    ),
)
