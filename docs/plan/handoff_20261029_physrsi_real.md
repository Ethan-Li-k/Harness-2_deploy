# 交接:PhysRSI-Eval evaluate(K0)接入真机 ARX X5 + Codex —— 吐司放入烤面包机

> 面向接手的 coding agent。写于 2026-10-29 23:35 左右。项目根目录 `/home/franka/Robodojo`(不是 git 仓库,所以没有 commit ID)。
> 开始前务必先读:`CLAUDE.md`(硬件、环境、**机械臂安全红线**)、`docs/PROGRESS.md`(历史踩坑,最后一节就是本任务)、`docs/COMMANDS.md`。

---

## 1. 任务描述

用户原话:"读取 `ref/repo/PhysRSI-Eval-code` 目录,接入本机 codex,读取其他会话中 arx x5 SDK,完成将吐司放入烤面包机的任务,任务类型是 evaluate。"

具体含义:
- **PhysRSI-Eval**(论文 arXiv 2610.26848)是一套"LLM 直接当策略"的评测框架。原版由 Codex 在 RoboDojo/Isaac 仿真里控制双臂 ARX X5。
- **evaluate = K0(Context 条件)**:不给系统提示词,用户提示词固定为 `"evaluate task"`,只开放 4 个工具(`robodojo_contract` / `robodojo_start` / `robodojo_act` / `r1_notes`)。跑 3 个独立 episode,分数取平均。没有 workspace,也没有修订环节。
- 本任务要把这套流程**搬到真机上**:由本机 Codex 控制实验室的两台 ARX X5(2023 款),完成"把吐司放进烤面包机",判分由人工完成。

### 当前状态
- ✅ 代码写完:`physrsi_real/` 包。
- ✅ 离线测试 20/20 通过。
- ✅ Codex 握手 / 建线程成功,三路相机 RGB 出图成功。
- ✅ 文档已更新:CLAUDE.md、COMMANDS.md、PROGRESS.md。
- ⏳ **真机未运行**。按安全红线,只能由用户在现场执行。`--fake` 演练(会消耗模型额度)也还没跑。
- ⏳ 有几项配置参数待用户实测核对(见第 6 节)。

---

## 2. 用户已确认的设定(不要再问)

| 项 | 决定 |
|---|---|
| 臂配置 | **双臂,保持原协议**(动作同时给 left/right 两个 EEF 目标) |
| 安装位姿 | 两臂并排、朝向一致、基座等高,**间距 0.6 m**。共享环境系原点在两基座连线中点,x 前、y 左、z 上;左基座 `(0, +0.3, 0)`,右基座 `(0, -0.3, 0)` |
| 放行方式 | **自动执行 + 空格急停**(不逐步人工确认) |
| 判分 | **人工判成功/失败**(二值) |
| 步数上限 | **无**(用户先说 120,后改为不设上限) |
| 桌面高度 | 用户答"10mm ±1mm"(相对基座)。代码按**桌面比基座高 +0.010 m** 理解,这是更保守的方向,符号待确认 |
| 视觉 | **只用 RGB,不能用 depth** |
| 相机 | 头部 `cam_high` = Orbbec Gemini 335L `CP28563000VV`;左腕 = D405 `218622274805`;右腕 = D405 `218622279615`(用户看图确认 9615 是右手) |
| 模型 | 本机 Codex 默认:`gpt-6-astra` / `xhigh`,用 ref 仓库的 `configs/systems/gpt-6-astra.json` |

---

## 3. 硬件 / 环境上下文(详见 CLAUDE.md)

- ARX X5 **2023 款**,SDK 配置 `type: 0`(严禁用 2),夹爪范围 0~5。SDK 在 `ref/repo/ARX5_beta`,是闭源 Cython,绑定 py3.12。
- 左臂 = `can1`,右臂 = `can3`(按 USB2CAN 序列号固定)。CAN 配置不会持久化,重启后执行 `sudo bash scripts/setup_arx_can.sh --up-only`。
- conda 环境 `arx5`(py3.12,`PYTHONNOUSERSITE=1`),里面有 numpy 2.5.4、pillow、pyrealsense2 2.59.1、pyorbbecsdk2 2.1.2、opencv、pin、ruckig。**没有 scipy 和 msgpack**。
- Codex CLI:`/home/franka/.local/bin/codex`,版本 0.165.0(论文用的是 0.156.1),已登录(`~/.codex/auth.json`)。
- SDK 行为(实测 / 反射得到):
  - 实例化 `SingleArm` 会使能电机,并进入 **PROTECT(阻尼)模式**,不抵抗重力。所以**连接前臂必须停在零位**。
  - `get_joint_positions()` 返回 7 个值,第 7 个是夹爪。
  - `set_joint_positions(q6, duration)` 不阻塞,返回 bool。
  - `set_gripper_pos(v, duration=)`。
  - `get_status()` 返回的字典里有 `fault / offline / overlimit / gripper_offline`。
  - 退出顺序:`damp()` → `close()`。
  - SDK 默认 `SafetyConfig(limit_margin=0, overlimit_fatal=False)`,所以限位要自己校验。
  - SDK `forward_kinematics` 的输出系原点**不在 base_link**(零位时输出约为 0)。URDF 零位时 link6 在 base_link 下的位置是 `(0.098, 0, 0.156)`。
- 零位静态偏差:左臂 J4 约 -3.3°,右臂 J4 约 -6.0°。
- 相机画面(`data/camera_check/physrsi_20261029_233118/overview.png`):
  - 335L 在工作台对面,**正对双臂**,所以画面左侧 = 机器人右侧。
  - **烤面包机在机器人右侧**,**吐司(放在盘子上)在机器人左侧**。
  - 截图时烤面包机**插着电源**,工作区里也有人。

### 安全红线(最高优先级)
- **Agent 不得自主执行任何可能使能或运动机械臂的代码**,包括 `python -m physrsi_real k0`(不带 `--fake`)、实例化 `SingleArm`、`go_home` / `set_*` 等。只能写好后交给用户执行,或者每次单独获得用户明确确认。
- Agent 允许做的:离线 FK/IK、离线测试、只读相机取图(`python -m physrsi_real cameras`)、`codex-check`(只握手)。
- `k0 --fake` 不连硬件,但**会真实调用模型、消耗额度**,跑之前先问用户。

---

## 4. PhysRSI-Eval 原仓库要点(`ref/repo/PhysRSI-Eval-code`,未做任何修改)

- `physrsi_eval/agent.py`:`CodexAgent` 启动 `codex app-server --stdio`,走 JSON-RPC。具体流程:
  - 用独立的 `CODEX_HOME`,把 `auth.json` 软链进去,并禁用 shell / web 等全部内置工具。
  - `thread/start` 时带 `dynamicTools`;`run_turn` 收到 `item/tool/call` 后交给 `host.call` 处理。
  - 会校验返回的 model/effort 与 system 配置一致。
  - `ReasoningMeter` 统计模型时间,口径是 turn 墙钟时间减去工具耗时,上限 4200 s。
- `physrsi_eval/tools.py`:`ToolHost` 负责分发工具。`close(reason)` 调用 `episode.finish` 生成 receipt;Context 条件下 episode 关闭后,工具调用一律回复 `CONTEXT_POST_TERMINAL`。
- `physrsi_eval/sim.py`:
  - 仿真版 `Episode`,接口为 `start / act / finish / last_observation / closed / started / client / history / request`。
  - `validate_action`:request_id 必须匹配;reason 非空且不能含中文;`steps` 取 1..5;位置 ≤5 cm、旋转 ≤0.35 rad;四元数为单位四元数;夹爪为 bool。
- `physrsi_eval/sim_server.py`:仿真动作语义是每个 tick 做一次有界 DLS(误差截到 2 cm / 0.1 rad,每个关节 ≤0.05 rad);夹爪 opening = `float(not gripper_closed)`。
- `physrsi_eval/protocol.py`:agent 能看到的全部文本,以及 `public_contract`、`tool_specs`。**这些是实验条件的一部分,不要改。**
- `physrsi_eval/loop.py`:`run_round` / `run_k0` 的流程。真机版照着它写。

---

## 5. 新代码:`physrsi_real/`(合计约 1050 行)

| 文件 | 职责 |
|---|---|
| `__init__.py` | 把 ref 仓库加进 `sys.path`;arx5 里没有 msgpack,就往 `sys.modules` 放一个空的 `msgpack` 模块(只有仿真 RPC 用它,真机不走 RPC)。定义 `ROOT` / `PHYSRSI` / `URDF` |
| `kinematics.py` | 用 numpy 实现旋转换算(与 scipy 约定一致,对比误差 2e-15)。`ArmFK` 负责 URDF 正解、关键点(J2..J6 原点、link6、指尖)和有界 DLS。`DualKinematics` 负责共享坐标系、`plan()`、`check()`、`check_path()`,见下文 |
| `hardware.py` | `Keyboard`:后台线程 + cbreak,空格设 `estop`,`g` 设 `goal`,其余按键交给 `ask()`。`DualArm`:两台 `SingleArm`,提供 `move / hold / check_health / close`。`Cameras`:只开 640x480@30 的 RGB 流。`step_duration()`。离线替身 `FakeArm` / `FakeCameras` |
| `episode.py` | `validate_action`(把原版逐条移植过来,去掉 scipy 依赖)。`RealEpisode`:接口与仿真 Episode 相同。`RealToolHost(ToolHost)`:只覆盖 `contract` 和 `act`。`real_contract()`:真机版 contract 文本 |
| `__main__.py` | 子命令 `cameras` / `codex-check` / `k0 [--fake] [--repeats 3]`。包含安全确认清单、`slow_move()`、`run_episode()`,以及异常时的保持 / 回零逻辑 |
| `config.json` | 臂端口和基座位置、相机序列号、夹爪(开 4.0 / 闭 0.0)、safety 参数、`ready_q`、`slow_move_min_s=6`、`runs_dir=runs_real` |
| `task.json` | `toast_into_toaster`。`native_instruction` = "Put the toast into the toaster.";public 版补了一句"要进槽,不能只放在顶上或旁边";`native_horizon_steps=null` |
| `test_offline.py` | 20 项离线测试 |

### 动作执行链路(`RealEpisode.act`)
1. 如果 `kb.estop` 已置位,以 `operator_stop` 收尾(判失败);如果 `kb.goal` 已置位,以 `native_terminal` 收尾(判成功)。这两个键可能是在模型思考期间按下的。
2. 执行与原版完全相同的 `validate_action`。
3. `kin.plan`:从实测 q 出发,做 `steps` 次有界 DLS(参数与仿真相同)。关节限位按 SDK `doc_limits_deg` 向内收 5°,但**只拦往更深处走的目标**(因为零位本身就贴着 J2/J3 的下限)。整步关节变化再按比例截到 `max_joint_delta_per_action_rad=0.1`。
4. `kin.check`,规则是"每项违规量都不能比当前更大"。检查三项:
   - 关节余量带。
   - 所有关键点(含指尖 = link6 原点沿 link6 +x 方向 `tip_offset_m=0.15`)的高度不低于 `table_z_m + table_clearance_m = 0.020`。
   - 两臂关键点两两距离 ≥0.10 m。
   不通过就抛 `ActionRejected("Safety envelope: ...")`,臂不动,也不计入动作数。
5. 计算时长 `step_duration`:取 max(1 s, dq/0.25 rad/s, 末端位移/0.05 m/s, 夹爪变化时 1 s)。
6. `robot.move`:两臂同时下发,每 20 ms 轮询一次急停和健康状态;结束后等 0.3 s 再拍照。
7. 返回观测包,字段与仿真相同:
   - `step_id` = 已执行动作数;`max_episode_steps` 和 `remaining_steps` 为 null;`robot_profile='arx_x5_real'`。
   - `current_state` 是 14 维:每臂 6 个实测关节角 + 1 个指令开度。
   - `current_eef` 给出环境系下 link6 的位姿。
   - 三张 JPEG 图像。
   - 每一步都会存档:`request_*.json`、`response_*.json`、`history.json`、`observations/<n>/*.png`。

### 收尾 / 判分(`RealEpisode.finish`)
| reason | 触发 | 判分 |
|---|---|---|
| `native_terminal` | 操作员按 `g` | 成功 |
| `operator_stop` | 空格急停 | 失败 |
| `actor_completed` | agent 结束 turn | 终端提示操作员按 y/n |
| `effective_reasoning_time_limit` | 推理时间达到 4200 s | 同上 |

`RealToolHost.act` 用 `episode.outcome['reason']` 关闭,因此 receipt 里能区分出 `operator_stop`。

### `k0` 主流程(`__main__.k0`)
1. 真机模式下逐条确认清单:人员清空、手在急停上、两臂在零位、can 对应关系正确、**烤面包机断电**、`table_z` / `tip_offset` 已核对。
2. 开相机,连接两臂。如果有关节偏离零位超过 8°,直接报错。
3. 原地保持 3 s,从阻尼切到位置保持。
4. 对每个 `r1..r3`:
   - 已有 receipt 就跳过(可续跑);没有 receipt 但目录存在的,改名为 `.void-<ts>`。
   - 提示复位场景,按 `y` 后执行 `slow_move` 到 `ready_q`(先做路径插值校验,再等操作员按 y,用时 ≥6 s)并张开夹爪。
   - `kb.clear()`,然后执行 `run_episode`:新建 CodexAgent 和线程,跑 `run_turn("evaluate task")`;没有关闭的话以 `actor_completed` 收尾。
5. 写出 `summary.json`(mean_score / successes / judge=human)。
6. 慢速回零,回零时 `joint_band=False`(零位是已知安全姿态)。
7. 出现异常(含 Ctrl+C)时:打印 traceback → `hold()` → 让操作员选 `h`(慢速回零)或 `x`(阻尼退出,需先托住臂)。`finally` 里执行 `robot.close()`(即 damp + close)。
8. 输出目录:`runs_real/<system>[-fake]/toast_into_toaster/K0/r<i>/{client,agent}`。

### 准备位
`ready_q = [0, 1.2, 1.0, -0.6, 0, 0]`(两臂相同)。基座系下:link6 在 `(0.243, 0, 0.283)`,俯仰 45.8°(夹爪向下倾斜),指尖在 `(0.347, 0, 0.176)`。从零位过去最大位移 1.2 rad,约 5~6 s。

---

## 6. 已验证 / 未验证 / 风险

**已验证(离线)**
- `PYTHONNOUSERSITE=1 /home/franka/anaconda3/envs/arx5/bin/python -m physrsi_real.test_offline` → 20/20 通过,覆盖:
  - 四元数往返。
  - 自写 URDF FK 与 SDK FK 位移一致,误差 0.00 mm,说明关节方向约定相同。
  - 零位 → 准备位、回零的路径校验。
  - 两臂 J1 内转相撞会被拦。
  - contract 内容;start 返回 3 张图和 14 维状态。
  - 合法动作朝目标移动(左 dz 2.4 cm,右 dx 2.5 cm),单步关节变化 ≤0.1 rad,时长 ≥1 s。
  - 拒绝旧 request_id、超过 5 cm 的目标、reason 含中文。
  - 夹爪开度切换。
  - 一直往下压:最低点停在 z=0.021,下限 0.020。
  - 急停、`g`、actor_completed 三种收尾。
- `python -m physrsi_real codex-check --system gpt-6-astra` → OK(只握手和建线程,不发 turn)。
- `python -m physrsi_real cameras` → 三路 640x480 RGB 均出图。

**未验证 / 待核对**
1. `table_z_m=0.010` 的符号(桌面相对基座是 +10 mm 还是 -10 mm)。
2. `tip_offset_m=0.15` 没有实测。偏大更保守,但吐司平放时可能够不着、抓不起来。
3. 基座间距 0.6 m 是用户选的选项,没有精确测量;两基座是否真的完全同向也没确认。
4. `gripper.open=4.0` 是否足够张开、`closed=0.0` 夹吐司时的力度和电流情况,都没有验证。
5. `--fake` 全流程(真实 Codex turn + 假臂)还没跑,Codex 0.165 与原协议在完整 turn 上是否兼容尚未实测,目前只验证了握手。
6. 真机全流程完全没有跑过。
7. 碰撞模型只覆盖桌面高度和两臂之间,**不包含烤面包机等物体**,要靠空格急停兜底。
8. CLAUDE.md 要求"调试阶段一次只动一个关节",而 Codex 动作是多关节同时运动。已经告知用户;目前每个动作约 0.1 rad/s 的速度。如果用户要求更保守,就调小 `max_joint_delta_per_action_rad`。
9. 机器人起始姿态与仿真不同:仿真从 RoboDojo 的初始姿态开始,真机从准备位开始。
10. 物体布局:吐司在左、烤面包机在右,可能需要单臂长距离移动或双臂交接;可达性尚未评估。

---

## 7. 建议的下一步(按顺序)

1. 请用户核对第 6 节的第 1~4 项,并把结果写进 `physrsi_real/config.json`。如果改了 safety 参数,重跑 `test_offline`。
2. 征得用户同意后,跑一次 `python -m physrsi_real k0 --system gpt-6-astra --fake --repeats 1`。这会消耗额度;需要真实终端(TTY),因为 Keyboard 用了 termios。检查以下几点:
   - Codex 能调用 contract / start / act,`runs_real/gpt-6-astra-fake/...` 下各文件齐全。
   - `agent/events.jsonl` 里没有 `failed`。
   - `reasoning-budget.json` 的数值合理。
3. 用户在现场执行真机:`python -m physrsi_real k0 --system gpt-6-astra`。建议先 `--repeats 1`。第一次可以把 `max_joint_delta_per_action_rad` 调小一些。
4. 每次运行完成后,把结果和问题追加到 `docs/PROGRESS.md`(时间 + 概述、问题、解决、如何避免、commit:无)。

---

## 8. 本会话踩过的坑

- **路径映射**:Write/Edit 工具显示的路径是 `/workspace/home/franka/Robodojo/...`,而 Bash 里实际是 `/home/franka/Robodojo/...`,两者指向同一份文件。Bash 里**不存在** `/workspace`。
- 不要写不带输入的 `cat > file`(heredoc 之前多了一个空的 `cat` 会一直等 stdin),它卡死过一次后台任务。
- `conda run -n arx5 python - <<EOF` 没有输出;请直接用 `/home/franka/anaconda3/envs/arx5/bin/python`,并加 `PYTHONNOUSERSITE=1`。
- 超长工具输出被存到 `/root/.claude/.../tool-results/` 后,Read 工具会被 hook 拦截,无法读取。所以大文件要用 `sed -n` 分段查看。
- 用户曾拒绝过一次"导入 bimanual 做离线 FK"的命令,当时是为了插话说明"只用 RGB",不是禁止离线 FK。之后离线测试照常运行,用户没有反对。
- arx5 里没有 scipy:旋转换算已用 numpy 实现。如需和 scipy 对照,可以用 `/home/franka/anaconda3/envs/h-gpt/bin/python`(py3.12,带 scipy)。
- `capture_cameras.py` 里 `EXPECTED` 的用途描述还是笼统的"腕部 D405",没有更新左右。这不影响 `physrsi_real`,真机评测只读 `physrsi_real/config.json`。

---

## 9. 相关文件索引

- 本任务代码:`physrsi_real/`(`__main__.py`、`episode.py`、`hardware.py`、`kinematics.py`、`config.json`、`task.json`、`test_offline.py`)
- 原框架:`ref/repo/PhysRSI-Eval-code/`(`README.md`、`docs/protocol.md`、`physrsi_eval/*.py`、`configs/systems/gpt-6-astra.json`)
- SDK:`ref/repo/ARX5_beta/`(`bimanual/`、URDF `bimanual/models/X5-2023/urdf/X5-2023.urdf`)
- 本项目已有脚本:`scripts/arx_readonly_check.py`(`confirm` / `ARM_TYPE` / `SingleArm` 的导入来源)、`scripts/arx_keyboard_teleop.py`(安全执行模式的参考实现)、`scripts/capture_cameras.py`、`scripts/setup_arx_can.sh`
- 相机检查图:`data/camera_check/physrsi_20261029_233118/`(含 `overview.png`)
- Codex 握手记录:`runs_real/codex-check/20261029_233117/`
- 记忆:`/root/.claude/projects/-workspace-home-franka-Robodojo/memory/physrsi-real-rgb-only.md`
