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
  two arms' key points stay >= 0.08 m apart, except gripper point to gripper point
  (handovers); a command that makes either worse than the measured state holds that
  arm (an arm already too low may still rise);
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
            # Joint speed cap: 0.10 rad/tick = 3 rad/s at 30 Hz, the CLAUDE.md maximum for
            # one joint step (user, 2026-11-06: "默认最高跟随", following first;
            # x5_vr_slow.py is the opt-in downgrade). Near the folded HOME a 15 cm reach
            # needs ~1.5 rad of J2, so this cap sets how fast the upper arm keeps up.
            max_qpos_step=0.10,
            # Hold an arm (and re-anchor it) only when the best reachable pose is this
            # far from the target, e.g. beyond reach or at the wrist limits (upstream
            # EVA values; 0.05 / 0.35 held the arms ~25 times in one session).
            max_position_error_m=0.08,
            max_orientation_error_rad=0.5,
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
            # 2026-11-06 (following first): J1-J3 0.16 (+ 0.02 hold slack ~22 Nm on J1,
            # under the 27 Nm limit), wrist 0.30.
            max_command_lead_rad=[0.16, 0.16, 0.16, 0.30, 0.30, 0.30],
            # Checked on every command, independent of the client (see the docstring).
            # Values: physrsi_real/config.json safety (tip_offset_m, table_z_m +
            # table_clearance_m) and station.BASE_XYZ_M / BASE_YAW_DEG.
            # Arm-to-arm distance per key point pair (2026-11-06). The handover task brings
            # the grippers together, so gripper point to gripper point (tip and finger
            # edges of both arms) is not checked (min_gripper_distance_m 0); every pair
            # with a link origin (link2..link6, i.e. elbow, forearm, wrist) keeps 0.08 m.
            # With the check off, the left wrist (link5) pressed into the right fingers
            # (3.6 cm between those key points) and the right J1 overheated. 0.08 m (not
            # PhysRSI's 0.10) leaves room for a crosswise handover: a fingertip 2 cm from
            # the other gripper puts its finger edge ~8 cm from the other link6 origin.
            # These are estimates; check them in the first handovers. The hardware node's
            # startup auto-HOME checks every pair at 0.10 m (node.py).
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
                min_arm_distance_m=0.08,
                min_gripper_distance_m=0.0,
            ),
        ),
        client=dict(
            # ===== 跟随调参 (following tuning, 2026-11-06) =====
            # 手移动多少、夹爪移动多少: 1.0 = 1:1。<1 动作更小更稳。
            position_scale=1.0,
            # 旋转方式(2026-11-06 用户指定):
            #   "roll_only": 只有手柄绕自身指向轴的滚转起作用,夹爪绕自身轴(link6 +x = J6 轴)
            #   同角度转,即只有 J6 转;手柄的俯仰/偏航忽略,夹爪保持握住时的朝向,
            #   手移动时由 J1~J5 跟随位置(IK 离线验证:纯滚转只动 J6,纯平移不动 J6)。
            #   "roll_pitch"(默认,2026-11-06 用户:俯仰主要由 J4 完成,J1~J3 配合):
            #   在 roll_only 基础上加手柄俯仰(绕手柄 +X,指向轴抬起/压低),夹爪指向绕一根
            #   握住时固定的水平轴(垂直于夹爪指向)同角度抬起/压低;J5≈0 时这根轴与 J4 轴
            #   平行,所以主要是 J4 转,J1~J3 配合保持 J6 原点不动;滚转仍只由 J6 完成;
            #   手柄偏航(左右摆)忽略。夹爪接近竖直(±12°内)时改用 link6 y 轴作俯仰轴。
            #   "roll_pitch_yaw"(默认,2026-11-06 用户:J5 的偏航随手柄偏航):在 roll_pitch
            #   基础上加手柄偏航(绕手柄 +Y,指向轴左右摆),夹爪指向绕一根握住时固定、同时垂直
            #   于夹爪指向和俯仰轴的轴(夹爪水平时就是竖直轴,即 J5 轴)同角度左右摆,主要是 J5 转;
            #   滚转(J6)、俯仰(J4 + J1~J3)不变。
            #   "full": 夹爪跟随手的完整旋转(旧行为)。
            rotation_mode="roll_pitch_yaw",
            # 滚转方向反了就改成 -1.0。手柄指向轴: WebXR grip 的 -Z。
            roll_sign=1.0,
            roll_controller_axis=[0.0, 0.0, -1.0],
            roll_tool_axis=[1.0, 0.0, 0.0],
            # 手转多少、夹爪转多少(滚转): 1.0 = 1:1;0.5 = 手转 30° 夹爪转 15°。范围 0~2。
            rotation_scale=1.0,
            # 俯仰:方向反了改成 -1.0;pitch_scale 同 rotation_scale(范围 0~2);
            # 手柄俯仰轴: WebXR grip 的 +X(正角度 = 指向轴抬起)。
            pitch_sign=1.0,
            pitch_scale=1.0,
            pitch_controller_axis=[1.0, 0.0, 0.0],
            # 偏航:方向反了改成 -1.0;yaw_scale 范围 0~2;手柄偏航轴: WebXR grip 的 +Y
            # (正角度 = 指向轴向左)。
            yaw_sign=1.0,
            # 2026-11-07: 1.0 -> 1.2 (user: yaw does not follow in the charger handover, +20%
            # sensitivity). Only the yaw channel: roll / pitch / position stay 1:1, so J6, J4
            # and the reach are unchanged. It scales the angle AFTER the coupling deadband
            # below, so it does not bring back a yaw that the deadband swallowed (hand roll
            # >= 60 deg); see tools/vr_pose_compare.py to measure that on a real handover.
            yaw_scale=1.2,
            yaw_controller_axis=[0.0, 1.0, 0.0],
            # 跟踪点 / 旋转中心(link6 坐标系, m)。2026-11-06 用户:指尖为原点 -> [0.13, 0, 0]
            # (指尖在 link6 +x 0.13 m,也在 J6 轴上,所以滚转仍只转 J6;俯仰/偏航时指尖不动,
            # J1~J3 小幅配合)。[0, 0, 0] = J6 原点。
            pivot_offset_m=[0.13, 0.0, 0.0],
            # 滚转串到俯仰/偏航的抑制(2026-11-06: 手柄滚转时 J5 也大幅转):
            # 俯仰和偏航先过一个软死区 = coupling_deadband_deg + roll_coupling x |滚转角|。
            # 单独俯仰/偏航只损失 coupling_deadband_deg(2°);滚转 60° 时俯仰/偏航 32° 以内被吃掉。
            # 滚转时 J5 仍跟着动: 增大 roll_coupling(最大 1.0);想要同时又滚又偏: 减小它。
            # 偏航的转动中心(link6 坐标系, m)。指尖离 J5 轴约 16 cm,绕指尖偏航必须由 J1 带着手腕
            # 走圆弧(0.4 rad 偏航: J5 37°、J1 16°);绕 J6 原点则主要是 J5(J5 26°、J1 3°),
            # 指尖像人手一样跟着摆。默认 [0, 0, 0](偏航主要靠 J5);要绕指尖改成 [0.13, 0, 0]。
            yaw_pivot_offset_m=[0.0, 0.0, 0.0],
            coupling_deadband_deg=2.0,
            roll_coupling=0.5,
            # 手上作为位置输入的点(手柄坐标系, m),例如手腕,让手绕手腕转时手臂不跟着平移
            # (偏航时 J1 被带动过多的另一来源)。[0, 0, 0] = 握把原点(不补偿)。
            # 标定: eva.log 里 "VR left/right hand since grip: ... moved N mm",只转不移时
            # moved 应接近 0;偏大就按方向填这里(先试 [0, 0, 0.08])。
            hand_pivot_offset_m=[0.0, 0.0, 0.0],
            # "前方"对齐:mode="headset" 时,每次在两只手都未跟随的状态下握住握把,
            # 以过去 average_s 秒头显朝向的平均为前方(进入 MR 时没正对工位也没关系;
            # 握住时请看向工位正前方)。mode="session" = 旧行为(进入 MR 那一刻的朝向)。
            # offset_deg: 人工微调(+ = 向左转)。eva.log 有 "VR heading: ..." 记录实际用的角度。
            heading=dict(mode="headset", average_s=1.0, offset_deg=0.0),
            # One Euro 自适应滤波(取代下面的 eef_filter_alpha):手慢或静止时强滤波(去抖、稳),
            # 手快时弱滤波(延迟小)。
            #   min_cutoff_hz: 静止/慢速时的截止频率,越小越稳、慢速时越"拖"。
            #   beta: 速度每 1 m/s 截止频率增加多少 Hz,越大快速运动延迟越小。
            #   rotation_*: 同上,用于旋转(每 1 rad/s)。d_cutoff_hz: 速度估计的平滑。
            # 离线实测(30 Hz,手柄 1 mm 抖动输入),滞后 @0.1/0.3/0.6 m/s | 旋转 @0.5/1.5 rad/s | 静止残余抖动:
            #   旧  1.0/5/1.0/0.8/2      : 65/38/25 ms | 71/43 ms | 0.26 mm
            #   当前 1.5/10/1.5/2.0/3 (2026-11-06 继续降延迟): 42/24/15 ms | 42/24 ms | 0.34 mm
            #   更快 2.5/15/2.5/3.0/3    : 30/17/11 ms | 30/17 ms | 0.43 mm
            # 想更跟手: 增大 beta / min_cutoff_hz;想更平缓: 减小它们。
            one_euro=dict(
                min_cutoff_hz=1.5,
                beta=10.0,
                rotation_min_cutoff_hz=1.5,
                rotation_beta=2.0,
                d_cutoff_hz=3.0,
            ),
            # 不用 one_euro 时的旧 EMA 滤波(每 30 Hz 一拍的权重,1.0 = 不滤波)。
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
            # max_position_error_m (0.08) outside the box and the real arm trails its
            # command by a few mm, so an anchor may start 0.10 m out; the target then
            # starts on the nearest box point. Farther out (e.g. after a policy moved the
            # arm) the engagement is refused: RESET to HOME first.
            workspace_anchor_tolerance_m=0.10,
            arms=dict(
                left_arm=dict(
                    base_from_xr_rotation=[
                        [1.0, 0.0, 0.0],
                        [0.0, 0.0, -1.0],
                        [0.0, 1.0, 0.0],
                    ],
                    # Base x +-0.45 lets link6 cross the station midline (base x 0.30) for
                    # handovers.
                    workspace=dict(min=[-0.45, 0.03, 0.05], max=[0.45, 0.55, 0.45]),
                ),
                right_arm=dict(
                    base_from_xr_rotation=[
                        [-1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0],
                        [0.0, 1.0, 0.0],
                    ],
                    workspace=dict(min=[-0.45, -0.55, 0.05], max=[0.45, -0.03, 0.45]),
                ),
            ),
        ),
    ),
    tasks=dict(
        _delete_=True,
        ArxX5_PlugCharger_PowerStrip_v1=[("Plug the charger into the power strip.", 1)],
        # 2026-11-10 用户要求在前端加 insert key 任务。提示词取 physrsi_real/tasks/insert_key.json 的
        # native_instruction。两个任务后,A 键录制前必须先在控制台选任务(不再自动用唯一任务)。
        # 11-10 当天先录进插头数据集的 ep202-238 已用 robodojo/move_episodes.py 迁到这里。
        ArxX5_InsertKey_v1=[
            ("Pick up the key, hand it over to the other hand, insert it into the keyhole, then turn it.", 1)
        ],
        # 2026-11-12 用户要求在前端加 fill eggs holder 任务(只加任务, 没有额外分组)。
        ArxX5_FillEggsHolder_v1=[("Fill the eggs holder.", 1)],
    ),
)
