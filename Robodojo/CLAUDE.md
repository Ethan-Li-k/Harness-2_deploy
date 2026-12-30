# Robodojo 项目约束

## 硬件与环境

- 机械臂:**ARX X5 2023 款**(单轨二指夹爪)。SDK 配置 `type: 0`,夹爪范围 `0 ~ 5`。
  - 严禁使用 `type: 2`(2025 款)——会加载错误的 URDF 和夹爪范围(-3.4 ~ 0.1)。
- SDK:`ref/repo/ARX5_beta`(闭源 Cython `.so`,绑定 CPython 3.12)。
- 本机:Ubuntu 20.04 / glibc 2.31 / RT 内核。`ARX_CAN_doctor` 需要 glibc 2.38,**在本机跑不起来**,CAN 用 `scripts/setup_arx_can.sh` 手动配置。
- 相机(2026-10-29 盘点,均为 USB 3):
  - 第三视角:**Orbbec Gemini 335L** `CP28563000VV`(端口 2-8,固件 1.4.60),俯视工作台。23:00 前该端口接的是 D435 `261922074923`,已换下。
  - 腕部(2026-11-05 用户更换):左腕 **RealSense D435** `261922074923`(2-9.1,USB 8086:0b07,固件 5.15.1.55);右腕 **RealSense D435i** `243522074886`(2-9.2,USB 8086:0b3a,固件 5.16.0.1)。两台图像均正立,不旋转。RealSense 的 USB 序列号字符串和机身序列号不同,按 USB 区分左右要看产品号。
    之前的腕部 D405:左 `218622274805`、右 `230322277171`(右腕倒装,需转 180°),已换下。
  - 335L 在两臂基座中间的正上方,离桌面约 0.60 m,朝前向下约 60° 看工作台,和机器人朝向相同,画面左侧是机器人的左侧(2026-11-10 用户确认;用仿真头部相机模型把真机指尖投到真机画面上已核对,基本落在夹爪上)。与 RoboDojo 仿真头部相机(基座中点上方 0.54 m、俯 60°)基本一致。
  - PhysRSI 真机评测只用 RGB(不开深度),入口为 `python -m physrsi_real`,见 `docs/COMMANDS.md`。
  - Python 取图用 `arx5` 环境里的 pyrealsense2 2.59.1 和 pyorbbecsdk2 2.1.2;系统命令行工具为 librealsense 2.57.6(`/usr/local/bin/rs-*`)。Orbbec 不装 udev 规则也能走 V4L2 出图;但不经过 SDK 初始化,V4L2 拿不到深度帧。
  - `arx5` 里 opencv-python(pyorbbecsdk2 强制依赖)和 opencv-python-headless 同时存在,两者共用 `cv2/` 目录。**不要单独卸载其中一个**,否则 cv2 会损坏;要清理就两个一起卸载,再只装 opencv-python。
- 工位几何(2026-10-30 用户实测):桌面比基座**低 10 mm**(±1 mm);指尖到 link6 原点沿夹爪方向 **13 cm**(±0.5 cm)。
  规则:基座系(z 向上)下夹爪和臂上关键点都应在 z ≥ 0 范围内活动,即离桌面至少留约 10 mm。
  零位时 link6 原点在基座系 z = 15.65 cm;SDK 的 FK 原点在零位末端,不是基座,换算时要加这个高度。
  点动脚本和 PhysRSI 共用 `physrsi_real/config.json` 里的 `tip_offset_m`、`table_z_m`。
- **零位(2026-10-30 用户重新指定,软件零位)**:回零目标和"是否在零位"的判断都以 `physrsi_real/config.json` 的 `arms.*.home_q_deg` 为准,
  左臂 can1 `[90, 0.2, 0.5, -3.2, 0.9, -1.1]`,右臂 can3 `[-90, 0.3, 0.3, -5.4, -1.5, -4.1]`(度)。
  电机编码器零点没有改,SDK 读数、URDF 正解、关节限位仍是原来的关节角;文中"零位"均指这个姿态,不是全 0。
  实物上 J1=±90° 朝前(朝烤面包机和吐司),所以基座系与工位系不同向:`base_yaw_deg` 左 -90°、右 +90°。工位系 x 前 y 左 z 上,原点为两基座连线中点,两基座各距中点 0.3 m(用户确认的准确值)。
- 关节限位(度,来自官方文档):

  | | J1 | J2 | J3 | J4 | J5 | J6 | 夹爪 |
  |---|---|---|---|---|---|---|---|
  | min | -150 | 0 | 0 | -90 | -90 | -120 | 0 |
  | max | 180 | 210 | 180 | 90 | 90 | 120 | 5 |

### Python 环境

- **每个项目新建独立 conda 环境**,不往 base 或 `~/.local` 装包。`~/.local` 下已有 py3.12 用户包(openpi-client 要求 numpy<2),新环境一律设 `PYTHONNOUSERSITE=1`。
- ARX SDK 环境为 `arx5`,重建方式:
  ```bash
  conda create -y -n arx5 python=3.12
  conda env config vars set PYTHONNOUSERSITE=1 -n arx5
  conda run -n arx5 python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple numpy "python-can>=4.0" pin ruckig
  # 相机(2026-10-29 加入)
  conda run -n arx5 python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple pyrealsense2==2.59.1.11053 opencv-python-headless
  conda run -n arx5 python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple pyorbbecsdk2==2.1.2 pillow  # 会拉入 opencv-python, 见上方 cv2 说明
  ```

## 机械臂安全约束(最高优先级,高于一切效率考虑)

### Agent 行为红线

1. **Agent 不得自主执行任何可能让机械臂上电使能或运动的代码**,包括但不限于:运行 demo、实例化 `SingleArm` / `BimanualArm`、调用 `go_home` / `set_*` / `gravity_compensation` / `arx_v`。这类命令只能写好后交给用户亲自执行,或每次单独获得用户明确确认。
   - 实测(2026-10-29):实例化 `SingleArm` 会使能电机并进入 **PROTECT(阻尼)模式**,不抵抗重力。在非零位姿态下连接,臂会缓慢下沉,所以连接前臂必须停在零位或用手托住。
   - `get_joint_positions()` 返回 7 个值,第 7 个是夹爪。
2. 允许 Agent 做的:离线代码(FK/IK、URDF 解析、`setup.sh --check`)、只读的 CAN 抓包(`candump`)、写代码和脚本。
3. 不执行来源不明的加密二进制(如 `01_global_nopasswd_sudo.sh.x`,它会开全局 sudo 免密)。

### 上机调试流程

1. **运动前**:基座 1.5 m 半径内清空人员和易碎物;急停/电源开关在手边;基座固定牢靠;确认 `can_port` 对应的就是眼前这台臂。
2. **先只读**:第一次上电只读 `get_joint_positions` / `get_ee_pose_xyzrpy`,手动对照实物确认读数合理,再做运动。
3. **慢速、小步、单关节**:
   - 调试阶段禁止 `duration=0`(最大速度)。首次运动 `duration >= 3 s`。
   - 单次关节增量 <= 0.1 rad,一次只动一个关节,确认方向正确再扩大范围。
   - 笛卡尔指令先用 `inverse_kinematics` 离线算出关节角并检查限位,再下发。
4. **限位自己校验**:SDK 默认 `SafetyConfig(limit_margin=0.0, overlimit_fatal=False)`,不留余量、越限不报错。下发前代码里按上表检查,并至少留 5° 余量。
5. **官方 demo 有快速动作**:`single_arm_demo.py` 启动就执行 `go_home(1)`(1 秒回零),Ctrl+C 时执行 `go_home(0.5)`。直接跑之前先把 duration 改大,或确认臂已在零位附近。
   - 注意"折叠"不等于"零位":折叠状态下 J1 可以自由转动。2026-10-29 实测折叠时左臂 J1≈96°、右臂 J1≈81°,此时 `go_home(1)` 会让底座 1 秒内甩约 90°。回零前必须先读 J1。
6. **重力补偿**:加装相机等末端负载前先改 link6 质量;首次开重力补偿时手扶机械臂,防止坠落或上抬。
7. **退出**:正常退出走 `damp()` → `close()`;出现异常声音、抖动、偏离预期时,第一动作是断电,不是去改代码。
