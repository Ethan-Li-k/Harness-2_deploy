# 命令速查

所有涉及机械臂的命令都由人在现场执行,执行前请先过一遍 `CLAUDE.md` 里的安全约束。

## CAN

```bash
sudo bash scripts/setup_arx_can.sh            # 首次:装 can-utils + 写 udev 规则 + 拉起 can1/can3
sudo bash scripts/setup_arx_can.sh --up-only  # 重启/重插适配器后:只拉起 CAN
ip -br link | grep can                        # 查看接口(UNKNOWN 状态属正常)
```

左臂 = can1,右臂 = can3(按 USB2CAN 序列号固定)。

零位 = `physrsi_real/config.json` 的 `home_q_deg`:左臂 J1≈+90°、右臂 J1≈-90°,其余关节折叠≈0°。连接前把 J1 转到这个角度。

## 只读检查(连接前臂必须停在零位)

```bash
conda activate arx5
python scripts/arx_readonly_check.py --port can1
```

## 键盘点动(连接前臂必须停在零位)

```bash
conda activate arx5
python scripts/arx_keyboard_teleop.py --port can1
# 离线测试(不连硬件): python scripts/test_arx_teleop_offline.py
```

| 按键 | 作用 |
|---|---|
| `m` | 切换 关节模式 / 末端平移模式 |
| `1`-`6`,`=` / `-` | 关节模式:选关节,正转 / 反转 |
| `w/s` `a/d` `r/f` | 末端模式:前/后、左/右、上/下(工位方向,已按 `base_yaw_deg` 换算) |
| `[` / `]` | 步长减 / 增(关节 1/2/3/5°,末端 0.5/1/2/5 cm) |
| `,` / `.` | 夹爪闭 / 开(每次 0.5,范围 0~5) |
| `p` | 打印状态 |
| `h` → `y` | 慢速回零(路径不做碰撞检查) |
| 空格 | 运动中刹停 |
| `x` / `X` | 退出(需在零位)/ 强制阻尼退出 |
| `Ctrl+C` | 紧急阻尼退出 |

- 零位折叠时末端模式 IK 无解,要先用关节模式把 J2/J3 展开。
- 每步末端位移不超过 5 cm;贴近限位、IK 跳解、末端低于高度下限的目标都会被拒绝。

## 相机快照

```bash
conda activate arx5
python scripts/rs_snapshot.py                          # 所有相机各存 3 帧 + overview.png
python scripts/rs_snapshot.py -n 5 --serial 261922074923
```

输出在 `data/camera_snapshots/<时间戳>/`,每帧对应三个文件:`*_color.png`、`*_depth.png`(伪彩色,0~1 m)、`*_depth_raw.npy`(原始 z16)。

## 相机取图

```bash
conda activate arx5
python scripts/capture_cameras.py            # 连接检查 + 取图(RealSense + Orbbec),输出到 data/camera_check/<时间戳>/,overview.png 为总览图
```

最后会打印"连接检查":按 `EXPECTED` 里登记的 3 个序列号逐一核对是否在线、是否 USB3、能否取图,全部通过才以 0 退出。换相机后要同步更新脚本里的 `EXPECTED`。

## PhysRSI-Eval 真机评测(多任务, evaluate / K0, optimize / chain)

由 Codex(默认 gpt-6-astra / xhigh)通过 PhysRSI 协议的 4 个工具控制双臂,只用三路 640x480 RGB,无步数上限,由人工判定成功或失败。配置文件为 `physrsi_real/config.json`,任务定义为 `physrsi_real/task.json`。

`k0` 和 `chain` 均支持 `--task`，省略时保持吐司任务。新增任务定义在 `physrsi_real/tasks/`：

| `--task` | 任务及现场准备 |
|---|---|
| `toast_into_toaster` | 吐司放进烤面包机槽内；烤面包机不通电 |
| `stack_blocks_by_language` | 蓝、黄、橙积木自下而上堆叠，然后机械臂复位 |
| `cover_blocks` | 从左到右盖住积木，再按红、绿、蓝揭开；杯子保持倒扣、积木不移位，然后机械臂复位 |
| `insert_key` | 钥匙拿起、双手交接、完全插入并转动；锁具需固定 |
| `plug_in_charger` | 插头完全插入插排，然后机械臂复位；插排需固定且断开所有电源 |

```bash
python -m physrsi_real chain --system gpt-6-astra --task stack_blocks_by_language
python -m physrsi_real k0 --system gpt-6-astra --task cover_blocks --repeats 1
# 假臂 + 灰图演练（消耗模型额度）
python -m physrsi_real chain --system gpt-6-astra --task insert_key --fake --horizon 1
```

新增四项保留上游任务指令，采用真机人工二元判分，不使用仿真阶段分数或步数限制。要求复位的任务须在判分前回到本轮起始姿态；判分后的自动回零不计入完成条件。软件接入不代表这些任务已通过真机验证。

结果按 `runs_real/<system>/<task_id>/` 隔离；同一任务、system、chain 和起始方式的命令会续跑，开始新链请更换 `--chain`。每轮复位提示和连接前检查清单会随任务切换。

```bash
conda activate arx5
python -m physrsi_real.test_offline                      # 离线测试(假臂,不连硬件)
python -m physrsi_real cameras                           # 只读:三路 RGB 各存一张,核对相机映射
python -m physrsi_real codex-check --system gpt-6-astra  # 只做 Codex 握手,不发 turn
python -m physrsi_real k0 --system gpt-6-astra --fake    # 演练:假臂 + 灰图,会消耗模型额度
python -m physrsi_real k0 --system gpt-6-astra           # 真机:3 个 episode,连接前两臂必须在零位
python -m physrsi_real chain --system gpt-6-astra        # 真机 optimize:K1..K17,第一次成功即停,中断后同一命令续跑
# k0 / chain 中断后重跑同一命令;若上次是 Ctrl+C 选"其它原因"终止的,开头会问要不要从终止的动作继续
```

| 按键 | 作用 |
|---|---|
| 空格 | 急停:保持当前位置,本 episode 判失败 |
| `g` | 操作员判定当前任务全部成功标准已满足:本 episode 判成功并结束 |
| `Ctrl+C` | Codex 操控期间:臂保持当前位置,再选终止原因(见下)。其它时候:中止,臂保持当前位置,再选 `h` 慢速回零或 `x` 阻尼退出 |

Codex 操控期间按 `Ctrl+C`(2026-11-02 起),臂先原地保持,然后按数字键选原因,选择期间再按 `Ctrl+C` 无效:

- `1` Codex 执行时间过长:本轮以 `operator_timeout` 结束,判失败、0 分,不再问成败。进程不退出:K0 接着跑下一个 episode;chain 照常修订、提交、进下一轮。
- `2` 其它原因:不判分,尝试状态记为 `paused`,写 `pause.json`,然后走 `h` / `x` 复位并退出。

上次选了 `2` 的话,重跑同一条命令时会先问:`1` 从终止的动作继续;`2` 作废(标 `void`),这一轮重新开始。选继续后的流程:

1. 检查清单、连接(两臂必须在零位,和平时一样)。
2. 对照提示里的 `client/observations/<n>/`(Codex 最后看到的画面)恢复场景,按 `y`。吐司如果在夹爪里,这一步先不放。
3. 张开夹爪,慢速回到终止时的实测位姿。路径只校验高度和两臂间距,**不检查与物体碰撞**,清空路径后按 `y`。
4. 如果终止时有夹爪闭合:放回吐司,手离开后按 `y` 闭合。
5. Codex 接回原线程,收到一条续跑说明,调一次 `robodojo_start` 取新观测后继续。旧 `request_id` 作废。

续跑写同一个尝试目录,动作数、`r1_notes`、已用推理时间(4200 s 上限)接着算,运行日志帧号接着数。

- 动作执行到一半被打断时,这个动作在 `history.json` 里记为 `aborted`,也算一个动作;续跑回到的是实际停下的位姿,不是动作目标。
- 暂停时如果 Codex 还没对最新观测做出动作,续跑的第一份观测会覆盖 `request_<n>.json` 和 `observations/<n>/`。旧的那份在 `recording/` 和 Codex 线程里还有。
- 物理动作已关闭后(Codex 在修订或收尾)按 `Ctrl+C` 不问原因,仍走中止流程,这一轮下次标 `void` 重跑。
- 接回线程靠尝试目录里的 `agent/codex-home/`,不要删。接不回来时会报错退出,尝试仍是 `paused`,重跑时选 `2` 作废即可。
- `Ctrl+C` 会连带杀掉 `codex app-server`(它和 Python 在同一个前台进程组),所以模型正在进行的推理会丢失,接回的线程从上一个已完成的步骤继续。

- 右腕相机倒装,`config.json` 里 `cam_right_wrist` 设了 `rotate_180`,取图后转 180° 转正。`cameras` 命令和评测拿到的都是转正后的图;`scripts/capture_cameras.py` 不读这项,仍输出原始朝向。
- 每个 episode 开始前,要求复位场景并按 `y`,之后双臂张开夹爪,用 ≥6 s 慢速移到准备位 `ready_q`(每臂一组,J1 与零位相同:左 +90°、右 -90°)。
- 每个动作的执行方式:先离线做 1～5 次有界 IK（每次迭代每关节变化 ≤0.05 rad，与参考仓库一致，无额外整次动作关节增量上限），然后校验关节余量带 5°、所有关键点与指尖不低于桌面 +1 cm、两臂间距 ≥10 cm;校验不通过就拒绝,臂不动。末端目标仍限制在当前观测位置 5 cm / 0.35 rad 内。执行时长按速度限制计算，至少 1 s。
- 输出目录结构(2026-11-02 起,见 `physrsi_real/attempts.py`):每次 episode 尝试一个目录 `<组>/<YYYYmmdd_HHMMSS>_<标签>/`,建好后不再改名。组为 `K0/`、`K0-home/` 或 chain 目录;标签为 `r<i>`(K0 第 i 个 episode)或 `K<kk>`(chain 第 k 轮)。
  - 尝试目录下:`meta.json`(标签、system、起始姿态、是否假臂、状态及最近一次进入各状态的时间);`pause.json`(最近一次暂停时的 Codex 线程、关节角、夹爪、已用推理时间);`client/`(观测、动作、图像、receipt);`agent/`(Codex 事件日志和 `codex-home`);`recording/`(运行日志,见下)。
  - 状态:`running` → `graded`(K0 到此完成)→ `committed`(chain 已提交);Ctrl+C 选"其它原因"时 `running` → `paused`,选继续后回到 `running`。重跑同一条命令时,除选了继续的尝试外,先把未完成的尝试标为 `void`(目录保留、不计分),再从下一个未完成的标签另开新目录。完成的尝试会跳过。
  - 组下的 `summary.json` 记录平均分,每行的 `attempt` 是对应的目录名。
- 运行日志:`k0` / `chain`(含 `--fake`)从相机打开到退出全程记录,按尝试分段写到各尝试目录的 `recording/` 下,启动时和每次切换时终端都会打印路径。每段从"复位场景"提示开始,到下一次尝试开始或会话结束为止;会话的第一次尝试还包含连接后的切位置保持。续跑的尝试接着上次写。崩溃或中断时已写入的内容不丢。
  - `arm.jsonl`:每行一条,`t` 为 `time.time()`。`move_start`(标签、目标关节角、时长)、`sample`(运动中约 50 Hz 的实测关节角和夹爪)、`move_end`、`hold`、`damp`、`rejected`(被拒动作及原因)、`episode_start` / `episode_resume` / `episode_end`、`pause`、`abort`。回零、准备位这些 episode 之外的运动也在内。`action 012` 对应 `client/response_012.json`。
  - `cam_*/<n>.jpg` + `frames.jsonl`:三路图像,帧号在每次尝试内从 0 起(续跑时接着数),默认每秒 2 组(`config.json` 的 `recording_fps`),约 1 GB/小时。`frames.jsonl` 记每组的取图起止时间,与 `arm.jsonl` 同一时钟。一组三张依次取,不是同一瞬间。三路串行取一组约 0.3 s,上限约 2.7 组/秒,设得再高也不会更快。评测取图和录制共用相机,观测最多多等约 0.3 s。
  - 日志不在 `client/` 下,`m1_development` 读不到,不影响 agent 能看到的信息。agent 也看不到尝试目录名,它只能通过 `H<k>/` 虚拟路径访问。

### chain(optimize,K1..K17)

- 兼容本地参考仓库 `7d71057` 的 workspace 环境绑定和文件读取审计：新轮次清空旧场景绑定，暂停续跑保留本轮场景与 `reset.json` 的 episode ID；读取记录在 `client/workspace-reads.jsonl`，初始文件清单在尝试目录的 `workspace-loaded.json`。环境明确标为 `real`，不复用仿真标定。程序内首次 start 的场景绑定在程序退出后由宿主写入，避免修改运行中的只读 workspace。
- 一条 chain 共用一个持久 workspace(`skills/ tools/ policy/ memory/`)。每轮流程:复位场景 → 一次真机尝试 → 判分 → Codex 在同一线程里修订 workspace 并写 `memory/improvements/K<k>.json` → 提交为 `snapshot/`,作为下一轮的起点。第一次判成功就停,最多跑 `--horizon` 轮(默认 17)。
- 修订期间最长为 system 的 `revision_window_s`，一般为 1800 s。`plug_in_charger` 必须先记录结束位姿、回零卸载再开始修订；其它任务仍原地保持。操作员不要离开。
- Harness 比 K0 多三个工具:`m1_files`(读写自己的 workspace)、`m1_program`(运行 workspace 里的 Python 程序,程序通过 stdio 调用 `robodojo_act`,每个动作同样经过安全校验和急停)、`m1_development`(读取本 chain 之前各轮的证据)。
- **`m1_program` 只在 bwrap 沙箱里运行**(`physrsi_real/sandbox.py`):看不到 CAN 和网络,workspace 只读,看不到 `/home`,不继承宿主的环境变量,解释器为系统 `/usr/bin/python3`(3.8,带 numpy/PIL/cv2)。`chain` 启动时先做沙箱自检,不通过就退出,不会连接机械臂,也没有无沙箱的退路。上游的 `sandbox: auto` 在本机会退回无沙箱运行(bubblewrap 0.4.0 不支持 `--clearenv`,探测命令也没绑定 `/lib64`),所以不能用。
- 输出在 `runs_real/<system>/toast_into_toaster/<chain>/<YYYYmmdd_HHMMSS>_K<kk>/`(`--start home` 时 chain 目录名为 `<chain>-home`)。目录结构同上;每轮尝试目录下另有 `workspace/`、`snapshot/`、`revision.json`。chain 目录下有 `curve.json`(每轮分数和 `attempt` 目录名)和 `summary.json`(`first_success_k`)。已提交的轮次在重跑时跳过;判过分但没提交的轮次标为 `void`,并另开目录重跑。Ctrl+C 选"其它原因"暂停的轮次选继续时沿用自己的 workspace。

### 插头任务的时长、冷却与温度保护（K0 和 chain）

配置位于 `physrsi_real/tasks/plug_in_charger.json` 的 `real_safety`，只对该任务生效，启动命令不变。

- 单轮实际任务用时上限 **1500 s（25分钟）**。从确认场景、准备开始移动时计时，包括准备位/续跑恢复、模型初始化、模型思考、工具及动作耗时；暂停续跑累计已用时间。到时自动停止任务，记 `wall_time_limit`、0分。受监督的安全回零、冷却和策略修订单独计时，不承诺到时瞬间撤去力矩。旧暂停记录没有 `wall_elapsed_s` 时拒绝续跑，需要作废重跑。
- 每轮判分后，先保存 `client/end_pose.json`（实测关节角、EEF 位姿、夹爪、温度、已用时间）。提示操作员取走夹持物并确认回零路径，再慢速回到软件零位，通过到位检查后卸载：SDK `disable()` 切 IDLE，`_ctrl.stop()` 停止控制线程，再由 `_ctrl._disable_all()` 向六个关节和独立夹爪发送失能。**回零取消、失败或卸载失败，均不能开始修订。**结束位姿只作证据保存，修订期间不恢复此姿态。
- 零位卸载后开始至少 **300 s（5分钟）** 冷却；修订耗时计入冷却。计时保存在 `runs_real/.safety/plug_in_charger.json`，重启进程也会等待剩余冷却时间（假臂使用独立的 `-fake.json`）。下一轮先确认零位，再以 SDK 阻尼模式重新连接、获得新鲜温度反馈，全部电机降到 **45°C及以下**后才能切到位置保持；未冷却到位则保持卸载并退出，继续冷却后重启。
- 每秒采集两臂 **J1～J6及夹爪 G** 的温度，任务终端不刷温度；另开终端运行下面的只读显示脚本。**65°C预警，70°C触发保护**；任意电机故障、缺失/异常温度或超过2秒的过期反馈也触发保护。监测独立于模型工具调用及显示脚本，模型思考、运动和等待输入期间均有效。SDK 的温度值取自 `_ctrl.motors[*].feedback` 和独立的 `_ctrl.gripper.feedback`，未使用猜测的 CAN 报文协议。
- 过热自动停止任务并锁止后续动作，保存结束证据，禁止带故障自动回零。**非零位不能自动撤力矩以免坠落**：程序要求操作员支撑两臂、接住夹持物，确认后卸载并退出；紧急情况直接关闭电源。故障处理完成前不开始修订或下一轮。
- 温度读数和保护事件写入本次尝试的 `recording/arm.jsonl`，事件名包括 `temperature`、`safety_trip`、`round_end_pose`、`unloaded`、`cooldown_start`。每秒原子更新 `runs_real/.safety/plug_in_charger-temperature.json`（假臂为 `plug_in_charger-fake-temperature.json`），供独立显示脚本读取。电机卸载后可能不再发送反馈，显示脚本会标注“旧值”；数据流中断或任务结束则标为历史读数。旧值不能用于允许下一轮开始。显示脚本或快照写入失败不关闭温度保护。
- 阈值 65/70/45°C 是操作员指定的软件保护参数，不是厂商额定值。已用假臂、缓存反馈和假模型验证；真实电机温度通道、卸载状态和冷却表现仍需现场核对，不可视为已完成硬件验收。

```bash
python -m unittest physrsi_real.test_safety -v  # 假臂/假模型，不连接硬件
python -m physrsi_real chain --system gpt-6-astra --task plug_in_charger --chain c1
```

在另一个终端（可以先于任务启动）执行：

```bash
cd /home/franka/Robodojo
python3 scripts/watch_motor_temperature.py          # 默认每秒刷新，仅标准库，无需连接 SDK
# python3 scripts/watch_motor_temperature.py --fake # 查看假臂演练
# python3 scripts/watch_motor_temperature.py --once # 只打印一帧
```

该脚本只读取任务进程发布的 JSON，不连接机械臂、不占用 CAN；显示两种温度、反馈年龄、预警/保护及卸载状态。关闭显示终端不影响任务或保护。代码更新后需重启任务进程，运行中的旧进程不会自动停止刷温度或开始发布快照。

## 开机流程

见仓库根目录 `README.md`。一键自检:`bash scripts/boot.sh`(CAN 拉起 + SDK + 相机 + 点动离线测试,不会让臂动)。
