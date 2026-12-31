# arx-x5-stack

ARX X5(2023 款)双臂工位的**遥操作、数据采集与真机部署**全套代码，合并自 franka 工控机上的 7 个目录。
合并时间 2026-12-30。各子目录的代码与原位置**逐字节一致**，没有改过任何逻辑；改动只有删去数据和备份，以及新增本 README、`CLAUDE.md`、`docs/`。

> **安全红线（最高优先级）**：Agent 不得执行任何会让机械臂上电或运动的代码。会动臂的命令只能由站在臂旁、手放在急停上的人执行。
> 完整规则见 [`Robodojo/CLAUDE.md`](Robodojo/CLAUDE.md)，真机注意事项见 [`arx-x5-teleop/robodojo/ARX_X5_真机注意事项.md`](arx-x5-teleop/robodojo/ARX_X5_真机注意事项.md)。

---

## 0. 使用方法

前提：Ubuntu 20.04（RT 内核）、Anaconda 装在 `~/anaconda3`、两台 ARX X5 2023 款、两个 USB2CAN 适配器、三台相机（型号见 [`docs/COMMANDS.md`](docs/COMMANDS.md#硬件)）。
推理服务（学生策略、KPNet、pi05、EXACT、PEAR）运行在远端 GPU 服务器上，不在本仓库，通过 `ssh -L` 隧道连接。

### 0.1 获取代码

```bash
cd ~
git clone https://github.com/Ethan-Li-k/Harness-2_deploy.git
cd Harness-2_deploy
git submodule update --init Robodojo/ref/repo/ARX5_beta Robodojo/ref/repo/PhysRSI-Eval-code   # ARX SDK + PhysRSI-Eval
```

脚本里写的是原来的绝对路径（`~/arx-x5-teleop`、`~/Robodojo`、`~/exact_deploy` …），原因见第 4 节。在新机器上把这些路径软链到本仓库：

```bash
for d in arx-x5-teleop Robodojo exact_deploy robodojo_pages robodojo_pages_srv; do
  [ -e ~/$d ] && echo "跳过：~/$d 已存在" || ln -s ~/Harness-2_deploy/$d ~/$d
done
```

### 0.2 一次性安装

| 步骤 | 命令 | 说明 |
|---|---|---|
| CAN（需要 sudo） | `sudo bash ~/Robodojo/scripts/setup_arx_can.sh` | 安装 can-utils，按适配器序列号写 udev 规则（`/dev/arxcan1` 左、`/dev/arxcan3` 右）。**换了适配器要先改脚本里的序列号** |
| SDK / 相机环境 `arx5` | 见 [`Robodojo/CLAUDE.md`](Robodojo/CLAUDE.md) 里「Python 环境」一节的 4 条命令 | Python 3.12，numpy、pin、ruckig、pyrealsense2、pyorbbecsdk2 |
| 遥操作环境 `eva-teleop` | `bash ~/arx-x5-teleop/robodojo/setup_env.sh` | Python 3.11，按 `requirements-main.lock` 安装 |
| 硬件节点环境 `eva-x5` | `bash ~/arx-x5-teleop/robodojo/setup_hw_env.sh` | Python 3.12（ARX SDK 的 `.so` 只支持 cp312）|
| adb（PICO 头显） | `sudo apt install -y adb` | |

所有环境都设置了 `PYTHONNOUSERSITE=1`，不要往 base 或 `~/.local` 里装包。

### 0.3 离线验证（不连硬件）

```bash
bash ~/arx-x5-teleop/robodojo/verify.sh                         # EVA + 工位适配，约 3 分钟
cd ~/Robodojo && conda activate arx5
python -m unittest physrsi_real.test_safety && python -m physrsi_real.test_offline
bash ~/arx-x5-teleop/robodojo/start_stack.sh fake               # 模拟遥操作：浏览器打开 http://127.0.0.1:8080
```

### 0.4 每次开机（人在现场）

1. 看实物：两臂都在折叠零位、J1 朝前，1.5 m 内无人，急停在手边，然后上电。
2. `bash ~/Robodojo/scripts/boot.sh`：拉起 CAN 并自检，不会让臂动。
3. `bash ~/arx-x5-teleop/robodojo/check_hw.sh`：检查 CAN、相机、硬件节点、EVA、PICO 的连接，失败项会给出处理命令。
4. 第一次使用时，对每只臂执行只读检查：`PYTHONNOUSERSITE=1 ~/anaconda3/envs/eva-x5/bin/python ~/Robodojo/scripts/arx_readonly_check.py --port can1`（can3 同样做一次），并对照实物确认读数。

### 0.5 选择用途

| 用途 | 入口 | 详细文档 |
|---|---|---|
| VR 遥操作 + 数据采集 | `bash robodojo/start_real.sh` → 头显 ENTER MR → EVA 中选 COLLECT | [`arx-x5-teleop/robodojo/README.md`](arx-x5-teleop/robodojo/README.md) |
| 学生策略 + KPNet 插充电器 | `bash robodojo/sim2real_run.sh up / lock / all` | [`STUDENT_REAL_TEST.md`](arx-x5-teleop/robodojo/STUDENT_REAL_TEST.md)、[交接文档](handover/项目进度总结_交接_20261111.md) |
| 固定阶段流水线 | `bash robodojo/pipeline_run.sh --plan / --preflight / 运行` | `arx-x5-teleop/robodojo/pipeline/run.py` 文件头 |
| zs 试验卡（全程 pi05 等） | `bash robodojo/zs/approve_safety.sh` → `go.sh --preflight` → `go.sh` | [`zs/README.md`](arx-x5-teleop/robodojo/zs/README.md) |
| EXACT 策略 | `bash ~/exact_deploy/run_b0.sh tunnel-up / probe / dry / run` | 各 `run_*.sh` 文件头 |
| PEAR（VLM 策略） | 需要上游完整仓库 | [`pear-arx/DEPLOY_TEST.md`](pear-arx/DEPLOY_TEST.md) |

以上命令都在 `~/arx-x5-teleop` 下执行（EXACT 除外）。所有命令汇总在 [`docs/COMMANDS.md`](docs/COMMANDS.md)。注意三点：

- 硬件节点是唯一连接 CAN 的进程。EVA 和各部署客户端都通过它下发指令，**同一时间只能运行一个客户端**，运行部署前先 `bash robodojo/stop_stack.sh` 停掉 EVA。
- 运行 zs 之前，每台机器都要由人执行一次 `approve_safety.sh`，生成本机的 `safety.approved`（这个文件不进版本库）。
- EXACT 的隧道私钥没有放进仓库，要放在 `~/exact_deploy/keys/b0_tunnel_ed25519`（也可以用环境变量 `B0_KEY` 指定）。

结束：先在 EVA 里 HOME，再运行 `bash robodojo/stop_real.sh`。出现异常时**先断电**，再查原因。

---

## 1. 目录与来源

| 目录 | 原位置 | 作用 | 历史 |
|---|---|---|---|
| [`Robodojo/`](Robodojo/) | `~/Robodojo`（`Janzaak/robodojo_rsi`，分支 `real`） | **工位底层**：CAN 拉起（`scripts/setup_arx_can.sh`、`boot.sh`）、只读自检、键盘点动、`physrsi_real` 真机评测框架（零位 / 限位 / 工位几何都在 `physrsi_real/config.json`）、安全约束 | subtree，13 个提交 + 1 个快照提交 |
| [`arx-x5-teleop/`](arx-x5-teleop/) | `~/arx-x5-teleop`（EVA-CLIENT fork，分支 `steady-v3-snapshot`） | **遥操作与部署主仓库**，见下方第 2 节 | subtree，143 个提交 + 1 个快照提交 |
| [`exact_deploy/`](exact_deploy/) | `~/exact_deploy`（无 git） | EXACT 系列策略（B0 / B0EE / B1 / PFR / PFT）的真机 rollout 客户端。每个都复制自 `student_rollout.py`，只改观测和动作约定，安全层直接 import `arx-x5-teleop/robodojo` 里的代码 | 快照 |
| [`pear-arx/`](pear-arx/) | `~/pear-arx`（`VankouF/pear`，分支 `pear_with_arx5_all_logs_deploy`） | PEAR（VLM 作为策略）的 ARX X5 部署：`pear/deploy/station`（本地 station、25 Hz 控制循环、IK、限位）、`examples/deploy/arx_x5`（启动脚本、SSH 隧道）、`station.yaml/env`、部署审查 `origin_arx5/ARX5_DEPLOY_AUDIT.md` | 快照（只取部署部分）|
| [`robodojo_pages/`](robodojo_pages/) + [`robodojo_pages_srv/`](robodojo_pages_srv/) | `~/robodojo_pages(_srv)` | 部署方案和结果的静态页面；`server.py` 在 :8095 提供页面，并只读转发相机查看器（:8090） | 快照 |
| [`handover/`](handover/) | `~/handover` | 交接文档：项目进度总结、迁移交接、KPNet 真机后训练流程（2026-11-10 ~ 11-11） | 快照 |

`pear-arx/` 只复制了部署部分，依赖的 `pear.utils`、`pear.agent_loop`、`pear.models` 等没有复制，**不能在本仓库里直接运行**。
要运行请用上游分支（导入时的提交为 `200c409`）。

### 没有合并进来的内容

| 内容 | 原位置 | 原因 |
|---|---|---|
| 采集数据、试验记录、日志、录像 | `arx-x5-teleop/robodojo/{data,logs,out,zs/trials,zs/queue}`、`agent/galbot_rua_arx/runs`、`Robodojo/{data,runs_real}`、`exact_deploy/runs`、`pear-arx/runs` | 约 240 GB，留在原位置 |
| 备份 | `*.bak*`、`backup_t0xx_*`、`insertkey.bak_*`、`ik_versions/`、`*(backup*)` | 历史版本，已有 git 历史 |
| 密钥和本机批准文件 | `exact_deploy/keys/`（SSH 私钥）、`robodojo/zs/safety.approved*` | 不应进版本库。`safety.approved` 在每台机器上由人执行 `approve_safety.sh` 生成 |
| 外部仓库 | ARX SDK `ARX5_beta`（闭源 Cython `.so`，cp312）、`PhysRSI-Eval-code` | 以 submodule 形式引用，提交号与 franka 上的版本一致（见 [`.gitmodules`](.gitmodules)）：`Robodojo/ref/repo/{ARX5_beta,PhysRSI-Eval-code}` 是 `physrsi_real` 按相对路径 import 的位置；`arx-x5-teleop/examples/hardware/arx_x5/SDK/X5` 是 EVA 的 SDK（r4 版本 `1aa8a7d2`，本工位实际用的是 Robodojo 那份 V2.1.3）。`git submodule update --init` 拉取 |
| Python 环境、第三方源码 | `arx-x5-teleop/agent/.rsi`（venv、sam3、PyRUA-Lean） | 按 `agent/PyRUA_RSI/install.sh` 重建 |
| PEAR 其余部分 | `pear-arx/` 的训练框架、`origin_arx5/`（`arx-x5-teleop` 的旧快照） | 前者不属于部署；后者和本仓库的 `arx-x5-teleop/` 重复 |
| 一次性脚本 | `~/t032`、`~/t041`、`~/omen_tmp`、`~/t0xx_*.sh` | 拷贝 / 传输用的一次性脚本 |
| AI 会话原始记录 | `handover/ai_sessions/` | 原始对话日志 |

---

## 2. `arx-x5-teleop/` 内部结构

上游是 EVA-Client（浏览器里完成遥操作 → 录制 → 部署 → 评测）。本 fork 在 `robodojo/` 下加了这台工位专用的全部内容。

| 路径 | 内容 |
|---|---|
| `src/` | EVA 本体：`core/`（控制台、录制器、控制通道）、`teleop_client/vr`（PICO WebXR 遥操作、重定向）、`robots/zoo/arx_x5/`（**工位参数唯一来源** `station.py`：HOME、零位修正 v3.1、工作空间、间隙检查）、`robots/kinematics/pyroki.py` |
| `examples/hardware/arx_x5/` | ARX X5 硬件节点（`robot.py` → `sdk.py` → SDK `set_joint_positions`），SDK 为 submodule `SDK/X5` |
| `robodojo/` | 本工位的启动脚本与真机部署（见下表）|
| `agent/` | 基于程序的策略在真机上的适配：`pyrua_arx`（PyRUA-Lean）、`PyRUA_RSI`（每个任务一份固定 Python 程序，只加载 SAM3）、`galbot_rua_arx`（vendored `galbot_rua`）。都只连到已运行的硬件节点 |
| `tests/` | 离线测试（假 SDK）。`robodojo/verify.sh` 运行其中与本工位相关的部分 |
| `configs/` | EVA 上游配置（部署 / 采集 / 评测 / RL）|

`robodojo/` 下有三代真机部署框架，**相互独立、并存**：

| 框架 | 入口 | 做什么 |
|---|---|---|
| 学生策略 + KPNet（11-10 ~ 11-11） | `student_test.sh`、`student_rollout.py`、`kp_insert.py`、`sim2real_run.sh` | 仿真蒸馏的 pi05 学生策略做 S1–S3（右手抓充电器 → 交接给左手）；KPNet 关键点视觉闭环做 S4–S6（对准插排并插入）|
| 固定阶段流水线（T022） | `pipeline_run.sh` → `pipeline/` | 插充电器任务的阶段状态机，组件可选：学生策略、KPNet、Astra（Codex agent 用工具完成 S4–S6）、重定位；支持对侧 / 镜像 / 同侧四种摆放 |
| zs 零样本框架（T037 起） | `zs/go.sh`、`zs/pi05_full_run.sh` 等 | 试验卡队列 + 统一安全闸门（`zs/safety.py`，`safety.yaml` 须经人批准、md5 校验）；`zs/world.py` 是唯一下发指令的地方。任务：PlugCharger、InsertKey、FillEggHolder；种类见 `zs/kinds/`（全程 pi05、分阶段、SOTA、PyRUA 等）|

另有 `insertkey/`、`astra_run.py`、`mirror_exec.py`、`sameside_run.py` 等单任务脚本，以及 `remote/`（RTC 推理服务端脚本）、`calib/`（标定 v3.1）、`r4/`（上游 r4 交付包原样）。

---

## 3. 系统架构

```
                 ┌──────────────────────── franka 工控机（Ubuntu 20.04，RT 内核）────────────────────────┐
 PICO 头显 ──adb reverse 43876──▶ WebXR ─▶ EVA 控制台 :8080 ─┐                                            │
                 │                                          ▼                                            │
 Robodojo/scripts/boot.sh ─▶ can1(左) / can3(右) ◀── ARX X5 硬件节点 (robodojo/run_hardware.sh，30 Hz) ◀──┐ │
                 │                                    ▲  Orbbec 335L 头部 + 2×RealSense 腕部            │ │
                 │                                    │                                                  │ │
                 │   部署客户端（一次只能运行一个，且不能与 EVA 同时运行）:                                   │ │
                 │     student_rollout / kp_insert / pipeline / zs / exact_*_rollout / pear station / agent/* ─┘ │
                 └────────────────│──────────────────────────────────────────────────────────────────────┘
                                  │ ssh -L 隧道（推理服务都在远端 GPU 上）
       lzk5090: 学生策略 26520 / RTC 26521、KPNet 26530 等     公网 DSW 10.4.0.28: EXACT 26560–26564
       云端 10.5.9.28: PEAR vLLM :8000 → 本地 18000            sh2 10.1.0.15（经 franka 跳转）: 标定 / 标签 / 训练
```

要点：

- **硬件节点是唯一连 CAN 的进程**。所有客户端（EVA、各 rollout）都通过节点下发关节指令，所以客户端之间互斥：跑部署前先停 EVA。
- **franka 上不做数值计算**（曾 OOM）：标定、标签、训练放在 sh2，推理服务放在 lzk5090 / DSW / 云端，通过 `ssh -L` 隧道访问。
- **零位修正**：`q_true = q_encoder + dq`（标定 v3.1，`robodojo/calib/calibration_v3.1.json`）。qpos、下发指令、HOME 都保持编码器原值；EVA 用修正后的 URDF 副本，zs 在 FK 链上加 dq。不要重复补偿。
- **坐标**：工位系 x 前 y 左 z 上，原点在两底座连线中点（两底座相距 0.6 m）。HOME：左 J1=+90°，右 J1=−90°（`Robodojo/physrsi_real/config.json`）。pi05 系列模型的关节约定另加 J1 ∓90°，见 `pear-arx/origin_arx5/ARX5_DEPLOY_AUDIT.md`。
- **安全层**（各框架都有，形式相同）：关节限位留 5° 余量、速度上限、指令领先量上限、桌面 ≥ 10 mm、两臂间隙、夹爪锁定与交接互锁、观测过期 / 硬件故障即停。

机器、端口、相机序列号的完整列表见 [`docs/COMMANDS.md`](docs/COMMANDS.md#机器与端口)。

---

## 4. 路径依赖（重要）

代码没有改动，脚本里仍然写着原来的绝对路径，例如 `~/Robodojo/...`、`$HOME/exact_deploy`、`$HOME/pear-arx`、`ARX_ROBODOJO=~/arx-x5-teleop/robodojo`，以及 conda 环境 `eva-teleop` / `eva-x5` / `arx5`。
本仓库的一级目录名与原目录名相同。在另一台机器上使用时，按 0.1 节把 `~/<目录名>` 软链到本仓库对应子目录；在 franka 上原目录仍然有效，不需要改动。

`arx-x5-teleop/.gitmodules` 是原仓库的文件，原样保留；本仓库根目录的 [`.gitmodules`](.gitmodules) 是加上前缀后实际生效的版本，另外加了 `Robodojo/ref/repo/` 下的两个外部仓库。

原仓库的 git 标签（如 `arx-x5-teleop` 的 `robodojo-*` 版本标签）没有导入，需要时在原仓库里查看。

## 6. 验证（2026-12-30，合并后在本仓库里运行）

| 检查 | 结果 |
|---|---|
| 逐文件比对（本仓库文件 vs 原目录） | 2 270 个文件全部一致（另有 2 个 SDK submodule 目录不参与比对） |
| 原仓库状态 | 未改动：`arx-x5-teleop` 仍为 `968229b` + 133 项未提交改动，`Robodojo` 仍为 `1f99efa` + 17 项 |
| 密钥扫描（全部历史 + 文件） | 未发现私钥、token、`auth.json`、`safety.approved*` |
| `arx-x5-teleop/robodojo/verify.sh`（离线，假 SDK） | 842 passed，2 skipped |
| `Robodojo`：`python -m unittest physrsi_real.test_safety` | 18/18 OK |
| `Robodojo`：`python -m physrsi_real.test_offline` | 123/124。失败项为“右腕相机倒装：grab 后转 180°”：右腕 2026-11-05 已换成正装的 D435i，测试没有跟着更新。原目录里是同一份文件，不是合并造成的 |

---

## 5. 文档索引

| 文档 | 内容 |
|---|---|
| [`docs/COMMANDS.md`](docs/COMMANDS.md) | 命令速查：开机、遥操作、各部署框架、机器与端口 |
| [`docs/PROGRESS.md`](docs/PROGRESS.md) | 本仓库的变更记录 |
| [`Robodojo/README.md`](Robodojo/README.md)、[`Robodojo/docs/`](Robodojo/docs/) | 开机流程、CAN、physrsi_real；`PROGRESS.md` 记录工位底层的历史问题 |
| [`arx-x5-teleop/robodojo/README.md`](arx-x5-teleop/robodojo/README.md) | PICO 遥操作：安装、模拟、真机一键启动、断电恢复、跟随调参、版本回退 |
| [`arx-x5-teleop/robodojo/STUDENT_REAL_TEST.md`](arx-x5-teleop/robodojo/STUDENT_REAL_TEST.md) | 学生策略真机 runbook |
| [`arx-x5-teleop/robodojo/zs/README.md`](arx-x5-teleop/robodojo/zs/README.md) | zs 框架：安全批准、试验卡、文件说明 |
| [`handover/项目进度总结_交接_20261111.md`](handover/项目进度总结_交接_20261111.md) | 标定 v3.1、KPNet、真机脚本、数据集、待办（截至 11-11）|
| [`pear-arx/DEPLOY_TEST.md`](pear-arx/DEPLOY_TEST.md)、[`pear-arx/examples/deploy/arx_x5/README.md`](pear-arx/examples/deploy/arx_x5/README.md) | PEAR 云端模型 + 本地 station 部署 |
| [`pear-arx/origin_arx5/ARX5_DEPLOY_AUDIT.md`](pear-arx/origin_arx5/ARX5_DEPLOY_AUDIT.md) | 三条动作路径的零偏、缩放、裁剪审查（12-17）。其中的链接指向旧快照的路径，对应本仓库的 `arx-x5-teleop/` |
