# ARX X5 部署审查与代码快照

2026-12-17 · 本机工作区 `/home/franka/arx-x5-teleop` · 存放位置 `/home/franka/pear-arx/origin_arx5`

**结论**　本地部署有运动学零偏、动作缩放和安全裁剪。分阶段任务还会按物体位置和跟踪误差修改动作。全程 π0.5 的本地推理循环没有调用这些分阶段抓取、交接和下垂补偿逻辑。迁移时先确认采用哪条路径，避免重复补偿。

本次只审查本地代码和已有记录，未启动硬件或执行动作。没有发现本地 X5 部署层通过辨识质量、惯量、质心或摩擦参数来生成额外力矩偏置的代码。SDK 控制器是编译库，远端推理服务内部也未审查。这两部分无法据此排除其他补偿。

## 1. 三条路径如何改变动作

| 入口 | 关节与末端处理 | 需要留意的差异 |
|---|---|---|
| [硬件节点](robodojo/run_hardware.sh) | 读取 SDK 原始关节角，将 14 维目标拆为两组，各含 6 个关节和 1 个夹爪。执行限位、过载和堵转处理，再调用 SDK 位置接口 | 外部程序直接发原始关节目标时，节点不会自动套用 π0.5 的坐标变换或分阶段规则 |
| [全程 π0.5](robodojo/zs/kinds/pi05_full.py#L194) | 关节坐标双向换算、夹爪处理、分段缩放、线性插值、逐帧安全检查 | 三个任务共用同一执行循环。模型输出、送入安全检查的目标、最终发布指令需要分开看 |
| 分阶段 [PlugCharger](robodojo/zs/plug/stages.py)、[InsertKey](robodojo/zs/ik/tools.py)、[FillEggHolder](robodojo/zs/egg/flow.py) | 根据阶段修改末端位置、夹爪和接收臂动作。具体开关和参数取决于配置及试验卡 | 评估策略能力时要单独列出这些辅助逻辑，不能直接把整套系统的结果归因于模型 |

[硬件动作处理](examples/hardware/arx_x5/robot.py#L986)最终调用 [SDK 适配器](examples/hardware/arx_x5/sdk.py#L130) 的 `set_joint_positions`。厂商[中文说明第 124 行](_station_ref/Robodojo/ref/repo/ARX5_beta/readme-CN.md#L124)写明关节位置控制带底层重力补偿。下文的末端高度修正发生在其上游。

## 2. 关节零偏的来源与符号

[棋盘格标定文件](robodojo/calib/calibration_v3.1.json)记录了 2026-11-11 的运动学标定。两只腕部相机观测同一块棋盘格，方格边长 15 mm。已逐项核对 [station.py](src/robots/zoo/arx_x5/station.py#L68) 和 [zs/common.py](robodojo/zs/common.py#L46) 的弧度常数与 JSON 一致。下表换算成度，保留三位小数。

| 机械臂 | J1 | J2 | J3 | J4 | J5 | J6 |
|---|---:|---:|---:|---:|---:|---:|
| 左 | −0.228° | +1.248° | +0.145° | +0.234° | +0.277° | 0° |
| 右 | −0.595° | +0.685° | −0.614° | **+4.217°** | +0.381° | 0° |

- 运动学模型采用 `q_true = q_encoder + dq`。J1 包含基座朝向约定。J6 与腕部相机安装角耦合，标定时置零，不能据此认定实际误差为零。
- EVA 在 [URDF 副本](src/robots/zoo/arx_x5/station.py#L99)中写入零偏。ZS 在[正运动学链](robodojo/zs/fk.py#L49)中处理零偏。使用已修正的链时传入原始关节角，避免再次叠加 dq。
- 全程 π0.5 的 12 个机械臂关节按 `q_model = q_raw + dq + J1_OFFSET` 输入，按 `q_raw_target = q_model_target - J1_OFFSET - dq` 输出。左 J1 的 J1_OFFSET 为 −90°，右 J1 为 +90°，其余为零。这是训练坐标约定，独立于标定零偏。
- [工位 HOME](src/robots/zoo/arx_x5/station.py#L30) 使用原始角度。J1 左右分别约为 +90° 和 −90°。模型空间的零点、SDK 全零目标和工位 HOME 要分别处理。

**移植风险**　右臂 J4 的修正最大。换臂或重装后应复核。仅更改标定 JSON 不会同步修改两处 Python 常量。基座模型也有取舍，标定 JSON 的间距约为 598.13 mm，工位模型采用 600 mm。毫米级对齐任务需要明确采用哪组基座参数。

## 3. 全程 π0.5 的动作后处理与历史核对

[配置](robodojo/zs/configs/pi05_full.yaml#L4)和[执行循环](robodojo/zs/kinds/pi05_full.py#L303)默认每次从 50 步中取前 8 步，每步 120 ms，按 30 Hz 线性插值。夹爪状态使用上次指令，限制在实测值 ±0.2 以内。模型夹爪输出以 0.5 为阈值二值化，再随轨迹插值。

[分段缩放](robodojo/zs/plug/student.py#L211)按每臂段末相对实测姿态的指尖位移和末端转角计算比例，以 60 mm 和 0.40 rad 为阈值，相对上次指令缩小整段关节运动。它只看段末，不能保证每个中间点都满足上述阈值。之后还有 [30 Hz 安全检查](robodojo/zs/safety.py#L119)，会按限位余量、速度和目标相对实测角的领先量裁剪。

在源目录的两次历史记录中，从 pi05_blocks.npz 的 q、state、chunk 和 scale 出发，结合上一段最后发布的 cmd，重算坐标换算、夹爪二值化、缩放和插值，逐帧对比 ticks 文件中的 target。按 [recorder.py](robodojo/zs/recorder.py#L25) 的 verdict 统计裁剪。只统计推理动作段，排除结束后的回零。

| 源目录内的试验标识 | 推理段数 | 至少一臂缩放 | 裁剪帧数 | 重算目标与日志的最大绝对差 |
|---|---:|---:|---:|---:|
| 20261124_145518_plug_pi05full_plug_1124_144039 | 200 | 11 | 525 / 5800 | 1.77 × 10⁻⁷ 以内 |
| 20261124_150512_insertkey_pi05full_insertkey_1124_150509 | 200 | 13 | 469 / 5800 | 9.43 × 10⁻⁸ 以内 |

两次记录共 11600 帧，输入关节换算误差也小于 10⁻⁷ rad。复算使用了记录中的缩放比例，验证范围截至安全检查前的目标。结果不能代表电机跟踪精度，也不能推断这些处理对成功率的贡献。复查时需从原工位的 robodojo/zs/trials 读取原始记录，快照仅保留统计。

## 4. 分阶段任务的人工补偿

| 模块 | 默认行为与条件 | 源码 |
|---|---|---|
| PlugCharger 桌高 | 仿真桌面比工位高 10 mm，模型输入抬高 10 mm，输出下移 10 mm，再叠加每臂的额外高度修正。逆解误差过大时保留原目标 | [tablecomp.py](robodojo/zs/plug/tablecomp.py#L38) |
| PlugCharger 下垂 | 各臂独立估计，指尖目标变化小于 8 mm 且高度误差绝对值小于 30 mm 才更新。误差取指令高度减实际反馈关节经 FK 得到的高度，截到 0～15 mm，与上次估计各占 50% | [stages.py](robodojo/zs/plug/stages.py#L141) |
| PlugCharger 交接 | 接收手在递出手局部坐标系对中，Y、Z 修正上限分别为 25、35 mm。合爪后冻结修正，反馈给模型时扣除相应偏移 | [默认参数](robodojo/zs/plug/stages.py#L63) · [seat.py](robodojo/zs/plug/seat.py) |
| InsertKey 抓取 | 触发合爪辅助且具备钥匙轴信息时，向钥匙头移动 10 mm，抓取中心目标高度为工位系 14 mm。抓取时冻结另一臂，合爪后有锁定逻辑 | [T1 参数](robodojo/zs/configs/t1_insertkey.yaml#L51) · [T3 参数](robodojo/zs/configs/t3_insertkey.yaml#L56) · [执行](robodojo/zs/ik/tools.py#L619) |
| InsertKey 交接和搬运 | A2.5 使用 6.5 mm 的 rx_bias，A3 合爪前接收手朝钥匙头渐进偏移 3 mm，搬运前预抬 40 mm | [交接](robodojo/zs/ik/impl_exchange.py#L57) · [接收](robodojo/zs/ik/tools.py#L754) · [配置](robodojo/zs/configs/t1_insertkey.yaml#L60) |
| FillEggHolder | 抓取 TCP 沿 link6 的局部 Y 轴偏移 −4 mm，抓取高度也使用预设蛋高度和配置增量 | [配置](robodojo/zs/configs/fillegg.yaml#L52) · [执行](robodojo/zs/egg/flow.py#L495) |

**实际记录**　20261120_210502_plug_314 的 events.jsonl 第 43 行记录了第 34 段左右臂各使用 +5.2 mm 和 +4.7 mm 的下垂修正。它反映了指令与关节反馈推算的高度差，可能混入接触、伺服跟踪和模型误差，无法单独识别重力的贡献。

**已发现的提示不一致**　[启动提示](robodojo/zs/kinds/plug_stages.py#L14)在未指定 recv_dz_m 时显示 4 cm，[实际默认值](robodojo/zs/plug/stages.py#L65)已经改为 0。交接对中 seat 仍默认开启。判断真实动作时应核对运行参数和实际分支。快照保留原实现，尚未修复这一差异。

## 5. 快照边界与复核

- 源仓库 HEAD 为 `968229b045f1971c86f64daab2370cb3e63c944b`。使用当时工作区内容，含已修改文件、未跟踪的部署脚本、标定文件和修正 URDF。保留原 README、测试、依赖清单及[现场说明](robodojo/ARX_X5_REAL_TEST.md)。原文档中的绝对路径仍指向原工位。
- [工位依赖副本](_station_ref/Robodojo)含 CAN 映射脚本、工位 JSON、实际使用的 ARX5_beta 的 bimanual 运行库和文档。SDK 来自 `/home/franka/Robodojo/ref/repo/ARX5_beta`，提交为 `c0f612fe7c9565b0e8c85871d9cd897334b15d7b`，与主仓库未初始化的 X5 子模块指针不同。二进制适用于 CPython 3.12、Linux x86-64。
- 原始脚本保持不变，默认仍查找 `~/Robodojo`。如需在独立副本中定位上述依赖，预检使用的 ROBODOJO_LAB_DIR 对应本目录下的 `_station_ref/Robodojo`，硬件启动脚本使用的 ARX_SDK_DIR 对应其 `ref/repo/ARX5_beta` 子目录。部分测试仍直接读取用户主目录中的 Robodojo。
- 排除了实验数据、试验队列与状态、录像、日志、历史备份、缓存、构建产物、版本库元数据和本机安全批准凭据。保留 safety.yaml。原有审批检查仍有效。没有打包 Python 环境、远端模型服务或权重。此快照供代码对照和迁移审查，未进行独立真机验收。
- 各文件为独立实体。在快照根目录执行 `sha256sum --quiet -c SHA256SUMS` 可离线复核文件内容，清单不包含自身。执行 `find . -type l -print` 可检查软链接，交付时应无输出。
