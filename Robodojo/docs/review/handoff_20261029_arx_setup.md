# 会话交接:ARX X5 双臂 + 三相机工位配置(2026-10-29)

> 面向接手的 coding agent。开工前请先读 `CLAUDE.md`(项目约束,**机械臂安全红线最高优先级**)和 `docs/PROGRESS.md`(全部变更流水,含踩坑记录)。本文是对这两份文件的导读,外加它们里没有写的上下文。

---

## 0. 一句话现状

ARX X5(2023)双臂的 SDK、CAN、只读检查都已打通,零点已人工确认;三台相机(Orbbec 335L + 2×D405)全部在线并能出图。**键盘点动脚本已写好并通过离线测试,但还没在真机上跑过**,下一步是由操作员在现场做第一次运动测试。另一个会话正在并行做 PhysRSI 真机评测(`physrsi_real/`),详见 §6。

---

## 1. 用户与协作方式

- 用户中文交流,在现场操作机械臂。偏好:**安全第一**,理解意图后自主推进,不需要微观确认;但涉及以下事项要先停下来问:删除、不可逆操作、新依赖、对外接口变更。
- 全局约定(`~/.claude/CLAUDE.md`):每次修改都要追加到 `docs/PROGRESS.md`(时间 + 问题 + 改动 + 如何避免 + commit ID);注释写中文、讲原理;中英文之间留空格;单文件约 500 行以内;调试阶段不要吞异常。
- `docs/` 约定:`plan/` 放给 agent 执行的计划,`review/` 放给 agent 看的说明(本文就在这里),`summary/` 放给用户看的总结,`COMMANDS.md` 是命令速查。
- **`/home/franka/Robodojo` 不是 git 仓库**,所以 PROGRESS 里的 commit 一律写"无"。要不要 `git init` 还没问过用户。

## 2. 本机环境

| 项 | 值 |
|---|---|
| OS | Ubuntu 20.04.6,内核 5.15.76-rt53(PREEMPT_RT) |
| glibc / GLIBCXX | 2.31 / 3.4.28(**比 ARX 官方要求的 24.04 老**,任何闭源二进制都要先查 glibc 需求) |
| CPU / 内存 | 32 核 / 62 GB |
| Python | anaconda3;项目环境为 **`arx5`**(Python 3.12,`PYTHONNOUSERSITE=1`) |
| sudo | 需要密码,agent 拿不到。需要 sudo 的命令让用户用 `! sudo ...` 执行 |
| ROS | `/opt/ros` 下有 foxy 和 noetic(本项目未使用) |

`arx5` 环境里的包:numpy 2.5.4、python-can 4.6.1、pin 4.1.0、ruckig 0.19.4、pyrealsense2 2.59.1.11053、pyorbbecsdk2 2.1.2(连带装入 opencv-python、pygame、av、pynput)、pillow 13.0.0、opencv-python-headless 5.0.0.93(另一会话装的)。重建命令见 `CLAUDE.md`。

### 工具层面的坑(本会话实际遇到的)

- **路径映射**:Write/Edit/Read 工具里项目路径是 `/workspace/home/franka/Robodojo/...`,Bash 里是 `/home/franka/Robodojo/...`,两者指向同一个目录。
- **Bash 的 shell 是 `sh`,不是 bash**:不支持 `PIPESTATUS`、`<(...)` 进程替换等写法。需要时用 `bash -c '...'`,或者写成脚本文件。
- **记忆目录** `/root/.claude/projects/-workspace-home-franka-Robodojo/memory/`:Bash 读写会报 Permission denied,要用 Read/Write/Edit 工具。
- **auto mode 分类器**拦截过:直接运行厂商二进制(ARX_CAN_doctor,后来用户手动放行)、运行 `setup_arx_can.sh`(判为"持久化")。被拦截的命令不要换个写法绕过去,交给用户执行。
- 运行 `bimanual` 需要 SDK 目录在 `sys.path` 里(项目脚本已经自己插入了);临时脚本放在 scratchpad 时,要带上 `PYTHONPATH=<ARX5_beta>` 再运行。

## 3. 硬件现状(均已实测)

### 3.1 机械臂

- 两台 **ARX X5 2023 款**,SDK 里 `type: 0`,夹爪范围 0~5(0 为闭合)。**严禁使用 type 2**。
- CAN(slcan,1 Mbit/s),映射按 USB2CAN 序列号固定(拔插确认过):

  | 臂 | USB2CAN 序列号 | udev 软链 | CAN 口 |
  |---|---|---|---|
  | 左 | `001D00224C48570920373330` | `/dev/arxcan1`(当前指向 ttyACM0) | can1 |
  | 右 | `002400354C48570E20353734` | `/dev/arxcan3`(当前指向 ttyACM1) | can3 |

  - udev 规则在 `/etc/udev/rules.d/99-arxcan.rules`,已持久化。**slcand 进程和 can 网卡不会持久化**:重启或重插适配器后要执行 `sudo bash scripts/setup_arx_can.sh --up-only`。交接时 can1/can3 都是 UP,slcand PID 为 29976 和 30011。
  - can 网卡状态显示 `UNKNOWN` 是正常的。被动 `candump` 抓不到流量也是正常的,因为电机只在收到指令后才回报文。
- 零位确认(只读脚本实测,用户手动把 J1 转回之后):

  | 臂 | J1~J6 (°) | 末端 xyz (mm) | 备注 |
  |---|---|---|---|
  | 左 | 1.78 / -0.01 / 0.01 / **-3.29** / -0.89 / -0.01 | (-0.2, 3.5, -5.5) | J4 零位静态偏差约 -3.3° |
  | 右 | 0.40 / 0.01 / -0.03 / **-5.97** / 0.03 / 0.03 | (-0.5, 0.7, -10.2) | J4 零位静态偏差约 -6.0° |

  最初折叠时左臂 J1 是 96°、右臂是 81°。原因是"折叠"状态下 J1 可以自由转动,不是零点丢失:用 FK 交叉验证过,误差 ≤1 mm,而且用户手动转回后读数归零。
- 通信质量:`tx_errors=0`,控制循环 200 Hz,`loop_dt_max` 1.3~2.2 ms(偶发 1 次 overrun,在 5 ms 周期内,可以接受)。

### 3.2 相机

| 用途 | 型号 | 序列号 | USB 端口 | 固件 | 深度有效率(实测) |
|---|---|---|---|---|---|
| 头部 / 第三视角 | Orbbec Gemini 335L | `CP28563000VV` | 2-8 | 1.4.60 | 84% |
| 左腕 | RealSense D405 | `218622274805` | 2-9.2.1 | 5.17.0.10 | 55% |
| 右腕 | RealSense D405 | `218622279615` | 2-9.2.4 | **5.12.14.100(偏旧,未升级)** | 55~64% |

- 左右腕的对应关系由用户在另一会话里确认,已写进 `CLAUDE.md`。335L 在工作台对面,正对双臂,所以**画面左侧是机器人的右侧**。
- 原来 2-8 口接的是 D435 `261922074923`,22:53 拔掉,换成了 335L。`capture_cameras.py` 的 `STREAMS` 里保留了 D435 的配置,不影响使用。
- D405 深度只有一半左右是正常的:它没有红外投射器,白色无纹理桌面测不出来,最佳工作距离是 7~50 cm。
- Orbbec 的 udev 规则已由用户安装(`/etc/udev/rules.d/99-obsensor-libusb.rules`),`/dev/Gemini_335L` 权限为 0666。
- 内核日志里 2-9.2.4 出现过 1 次 `-71`(USB 传输错误),之后没有复现。如果再出现,优先排查 hub 和线缆。

## 4. 闭源 SDK(`bimanual`)的已知行为

全部来自离线反射和真机只读实测,官方 README 里没有写:

- 构造参数:`SingleArm({"can_port": "can1", "type": 0})`。模块级的 `bimanual.forward_kinematics(q, type=0)` 和 `inverse_kinematics(pose, q_init=..., type=0)` **可以离线使用,不需要连硬件**。
- **实例化 `SingleArm` 就会使能电机**:`ArmController.start()` 会读取 q0、调用 `_enable_all`,然后启动 200 Hz 控制循环。初始模式是 **PROTECT(阻尼)**,不抵抗重力。**SDK 里没有纯只读的路径。**
- 控制模式:`MODE_NAMES = {0: IDLE, 1: PROTECT, 2: GRAVITY, 3: JOINT, 4: EE_POSE}`。
- `get_joint_positions()` 返回 **7 个值**,第 7 个是夹爪。
- `set_joint_positions(positions, joint_names=None, duration=0.0)` **不阻塞**(没有 wait 参数),调用方要自己计时等待。`duration=0` 表示用最大速度。
- `go_home(duration=2.0, wait=False, gripper=True)`;`damp(seconds)`;`protect_mode()`;`close()`;`get_status()` 返回 `q / v / tau / gripper / fault / offline / overlimit / mode / can{...}` 等字段。
- `SafetyConfig` 默认值:`limit_margin=0.0, overlimit_fatal=False`,即**不留余量、越限不报错**。安全检查必须自己做。
- IK 无解时抛 `ValueError("IK 无解: 残差 ...")`。**零位折叠时末端平移 1 cm 都无解**,要先展开 J2/J3。
- FK 输出系的原点在"零位时的末端",不在 base_link。比较位置时用位移,不要直接比绝对坐标。
- 官方 `single_arm_demo.py`:启动时执行 `go_home(1)`,Ctrl+C 时执行 `go_home(0.5)`,都是快速运动,**不要直接运行**。
- `ARX_CAN_doctor`(PyInstaller 打包)需要 GLIBC 2.38,**在本机无法运行**,已实际启动验证过。`start_CAN/arx_canN` 和 `01_global_nopasswd_sudo.sh.x` 是 shc 加密脚本;后者会开全局 sudo 免密,**不要执行**。

## 5. 本会话产出的文件

| 文件 | 作用 | 验证状态 |
|---|---|---|
| `ref/repo/ARX5_beta/` | 官方 SDK(`git clone --depth 1`,未修改) | `setup.sh --check` 在 arx5 环境里全部通过 |
| `CLAUDE.md` | 项目约束:硬件清单、环境、安全红线、上机流程 | 另一会话也在编辑,改之前先 Read |
| `scripts/setup_arx_can.sh` | 写 udev 规则 + slcand 拉起 can1/can3,`--up-only` 只拉起 | 用户已执行,成功 |
| `scripts/arx_readonly_check.py` | 单臂只读检查:4 项人工确认 → 连接 → 采样 3 s(漂移超过 0.05 rad 立即阻尼)→ 打印状态和读数合理性 → 阻尼并断开 | **双臂真机已运行**,结果见 §3.1 |
| `scripts/arx_keyboard_teleop.py` | 键盘点动,有关节和末端两种模式(详见下文) | **只做过离线测试,真机未运行** |
| `scripts/test_arx_teleop_offline.py` | 上面那个脚本的离线测试(假臂 + 回放按键,17 组用例) | 交接前重跑过,全部通过 |
| `scripts/capture_cameras.py` | 三台相机取图 + 总览拼图 + 连接检查(按 `EXPECTED` 序列号核对,全部通过才以 0 退出) | 已运行,3/3 通过 |
| `docs/COMMANDS.md` | 命令速查 | 另一会话也追加了内容 |
| `docs/PROGRESS.md` | 变更流水 | 两个会话都在追加 |
| `data/camera_check/<时间戳>/` | 取图结果,最新的一次是 `20261029_231224` | — |

### 5.1 `arx_keyboard_teleop.py` 的设计要点(接手修改前必读)

- 复用 `arx_readonly_check.py` 里的 `confirm()`、`ARM_TYPE`、`ARM_MODELS`、`SingleArm` 和 SDK 路径。
- **所有运动都下发关节目标**:末端模式先离线 IK,再用同一套规则校验。`plan_step(q_now, q_tgt, is_home)` 是纯函数,返回 `(时长, None)` 或 `(None, 拒绝原因)`:
  - FK 算出的末端位移不超过 `EE_STEP_MAX = 5 cm`(用户的硬性要求)。关节模式也按这个检查,因为臂伸展时 J1 转 5° 末端就会走 5.2 cm。
  - 单步任一关节变化不超过 15°,用来挡住 IK 跳到另一组解。
  - 限位在官方表的基础上向内留 5° 余量,规则是**"只拦往限位方向更深的目标"**。原因是零位本身就落在 J2/J3 的余量带里,一刀切的话零位起不了步。
  - 末端 z 不低于 `Z_MIN = -2 cm`(相对零位末端高度,**按台面实际高度调整**),规则同样是只拦往更低处走的目标。
  - 回零(`is_home=True`)不受步长限制,只限速。
- 时长取 `max(1 s, 最大关节变化 / 0.25 rad/s, 末端位移 / 5 cm/s)`;从阻尼切到保持时,原地保持 3 s。
- 一次只执行一步:等待期间只响应空格(以 0.2 s 刹停到当前位置),每个周期检查 `get_status` 里的 fault/offline/overlimit/gripper_offline,有异常就抛 `RuntimeError`,走 finally 里的阻尼。结束时 `tcflush` 丢弃积压按键(防止长按自动重复)。转义序列(方向键)整体丢弃,防止其中的 `[` 被当成步长键。
- 退出:`x` 只在零位附近(所有关节绝对值不超过 8°,覆盖 J4 的静态偏差)时允许;`X` 和 Ctrl+C 强制阻尼退出。finally 里固定执行 `damp(2.0)` → `close()`。
- **未经真机验证的假设**:JOINT 模式下 SDK 会在两步之间保持当前位置;`set_joint_positions` 从 PROTECT 能平滑切换(SDK 里有 `_align_ramp`)。

## 6. 并行线:PhysRSI 真机评测(另一会话负责,非本会话产出)

- 目标:用 `ref/repo/PhysRSI-Eval-code` 的 evaluate(K0)协议,由 Codex(默认 gpt-6-astra / xhigh)通过 4 个工具控制双臂,把吐司放进烤面包机。用户已经确定:双臂并排同向、间距 0.6 m;动作自动执行,空格急停;人工判分;无步数上限;只用 RGB;桌面高 10 mm。
- 代码在 `physrsi_real/`(`config.json`、`task.json`、`hardware.py`、`kinematics.py`、`episode.py`、`__main__.py`、`test_offline.py`),另有 `scripts/rs_snapshot.py` 和 `runs_real/`。详细情况见 PROGRESS 里"PhysRSI-Eval evaluate(K0)接入真机"那一节,以及 `docs/COMMANDS.md`。
- 那边的状态:离线测试 20/20 通过;Codex 握手成功;相机能出图;**真机未执行**。`tip_offset_m = 0.15` 和 `table_z_m = 0.010` 都是保守估计,需要实测。
- 和本会话的交集,接手时要注意:
  1. 两边都会改 `CLAUDE.md`、`docs/COMMANDS.md`、`docs/PROGRESS.md`。**编辑前先 Read,只追加或局部修改,不要整文件覆盖。**
  2. 两边的安全参数不完全一样。点动:每步 ≤5 cm、关节 ≤15°/步、≥1 s。PhysRSI:关节 ≤0.1 rad/步、约 1 s,另有指尖高度和两臂间距检查。两套各自独立,改一边时不要以为另一边会跟着变。
  3. **CAN 口和相机同一时间只能被一个进程占用**:点动脚本、只读脚本、PhysRSI 不能同时连同一只臂。
  4. "Agent 不得自主执行运动代码"这条红线约束的是 coding agent 本身。PhysRSI 让 Codex 自动执行动作,是用户明确做的决定,本会话没有参与讨论。

## 7. 待办(按优先级)

1. **【等用户现场操作】第一次运动测试(左臂)**:
   ```
   conda activate arx5
   python scripts/arx_keyboard_teleop.py --port can1
   ```
   建议顺序:关节模式、1° 步长 → `1` 选 J1 → `=` 一次,确认方向 → `-` 转回 → `2` 选 J2,`=` 几次 → `h`、`y` 回零 → `x` 退出。拿到输出后核对:方向是否符合右手定则、1° 是否对应约 1°、保持期间是否漂移、有没有 fault。通过后再测右臂(can3),然后在展开姿态下测末端模式。
   - 脚本要求真实终端(cbreak 模式读按键),agent 的 Bash 工具运行不了,只能由用户执行。
2. **【等用户决定】opencv 双安装**:opencv-python 和 opencv-python-headless 共用 `cv2/` 目录,目前能用。建议两个都卸载,再只装 opencv-python(pyorbbecsdk2 强制依赖它)。headless 是另一会话装的,先和用户确认。
3. **【等用户决定】右腕 D405 固件偏旧**(5.12.14.100,推荐 5.17.0.10):目前能正常工作,出现掉帧或深度异常时再考虑升级(`rs-fw-update`,会刷写设备固件)。
4. **【建议】`Z_MIN`、`tip_offset_m`、`table_z_m` 实测**:点动脚本和 PhysRSI 都依赖台面高度,最好量一次,两边统一。
5. **【建议】问用户要不要 `git init`**,以便 PROGRESS 能附上真实的 commit ID。
6. **【可选】CAN 开机自动拉起**:目前每次重启都要手动执行 `--up-only`,可以做成 systemd 服务或 udev RUN。属于持久化改动,要先问用户。

## 8. 让 agent 运行涉及上电的脚本时的做法

本会话里用户两次要求"你来读一下",做法如下(符合 `CLAUDE.md` 红线里"每次单独获得用户明确确认"这一条):

1. 用 AskUserQuestion 列出 4 项安全确认(1.5 m 内清空 / 手在急停上 / 臂在零位 / 只连这一台),让用户选"4 项都已确认,你来运行"。
2. 确认后执行 `printf 'y\ny\ny\ny\n' | PYTHONNOUSERSITE=1 timeout 60 <arx5 python> scripts/arx_readonly_check.py --port canN`。
3. **每次运行、每台臂都要单独确认**,上一次的确认不能沿用。**会让臂运动的脚本(点动、PhysRSI)不走这个流程**,一律由用户在现场执行。

## 9. 常用命令

```bash
conda activate arx5
sudo bash scripts/setup_arx_can.sh --up-only          # 重启后拉起 CAN(用户执行)
python scripts/arx_readonly_check.py --port can1      # 只读检查(臂在零位)
python scripts/arx_keyboard_teleop.py --port can1     # 键盘点动(用户执行)
python scripts/test_arx_teleop_offline.py             # 点动逻辑离线测试(agent 可以运行)
python scripts/capture_cameras.py                     # 相机连接检查 + 取图(agent 可以运行)
cd ref/repo/ARX5_beta && bash setup.sh --check        # SDK 自检(agent 可以运行)
```
