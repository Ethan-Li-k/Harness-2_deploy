# 命令速查

下面的命令都在 franka 工控机上、在**原目录**里执行（`~/Robodojo`、`~/arx-x5-teleop`、`~/exact_deploy`、`~/pear-arx`），原因见 README 第 4 节。
标 **[动臂]** 的命令只能由站在臂旁、手放在急停上的人执行，Agent 不得运行。其余命令只读或离线。
各命令的完整说明以子目录文档为准，这里只做汇总。

## 开机与自检

```bash
bash ~/Robodojo/scripts/boot.sh             # 拉起 CAN（can1 左 / can3 右）+ 自检，不动臂；--no-cam 跳过相机
cd ~/arx-x5-teleop
bash robodojo/check_hw.sh                   # 连接诊断：其他控制程序、CAN、相机、硬件节点、WebXR/EVA、PICO
bash robodojo/verify.sh                     # 离线测试（假 SDK），conda 环境 eva-teleop
~/anaconda3/envs/eva-teleop/bin/python robodojo/cam_view.py   # 相机查看器 http://127.0.0.1:8090
cd ~/robodojo_pages && python3 ~/robodojo_pages_srv/server.py # 结果页面 http://127.0.0.1:8095
```

## 遥操作与数据采集（EVA + PICO）

```bash
cd ~/arx-x5-teleop
bash robodojo/start_stack.sh fake           # 模拟：假 X5 + WebXR + EVA，浏览器打开 http://127.0.0.1:8080
bash robodojo/start_real.sh                 # [动臂] 自检 → 硬件节点（自动慢速回零）→ WebXR + EVA → 控制台 → PICO
bash robodojo/start_real.sh slow            # [动臂] 降速版
bash robodojo/connect_pico.sh               # 头显经 adb reverse 43876 连接
bash robodojo/stop_real.sh                  # 停止（先在 EVA 里 HOME；--force 跳过零位检查，先托住两臂）
bash robodojo/stop_stack.sh                 # 停 EVA（挪动 / 重编号数据条目前必须先停）
```

数据：`robodojo/data/collection/x5_vr/<数据集>/raw`，raw 是唯一原始来源。跟随参数在 `robodojo/configs/x5_vr.py`。

## 部署框架

所有部署客户端都连到已运行的硬件节点，**跑之前先停 EVA**，一次只运行一个。

### 学生策略 + KPNet（PlugCharger）

```bash
bash robodojo/sim2real_run.sh up            # 硬件节点 + 学生服务 + KPNet 服务 + 隧道 + 检查
bash robodojo/sim2real_run.sh lock          # 不动臂：两臂在 HOME 时锁定插排位姿
bash robodojo/sim2real_run.sh all           # [动臂] S1–S3 → 右臂回 HOME → 左手对准 / 插入 / 松手 → 两臂回 HOME
bash robodojo/sim2real_run.sh s13 | kp [--stop-after approach|align|insert] | home    # [动臂] 分步
bash robodojo/student_test.sh check | dry   # 只读
bash robodojo/student_test.sh s1 | s2 | s3 | back | direct-home   # [动臂]
bash robodojo/sim2real_run.sh down          # 两臂须在 HOME
```

### 固定阶段流水线

```bash
bash robodojo/pipeline_run.sh --plan [--layout L]     # 不连机器人，打印阶段
bash robodojo/pipeline_run.sh --preflight             # 只读
bash robodojo/pipeline_run.sh [--layout L] [--insert astra|kp_insert]   # [动臂]
# L = opposite / mirror / same_left / same_right
```

### zs 零样本框架

```bash
bash robodojo/zs/approve_safety.sh          # 人批准 safety.yaml（首次和每次修改后），生成本机 safety.approved
bash robodojo/zs/go.sh --preflight | --list # 只读
bash robodojo/zs/go.sh                      # [动臂] 运行下一张试验卡
bash robodojo/zs/pi05_full_up.sh <plug|insertkey|fillegg>          # 起模型服务 / 隧道
bash robodojo/zs/pi05_full_run.sh <plug|insertkey|fillegg> [摆放]  # [动臂] 全程 pi05 一局
```

运行中：空格暂停，q 结束（两臂保持原位），物理急停随时可用。

### EXACT（`~/exact_deploy`）

```bash
bash ~/exact_deploy/run_b0.sh tunnel-up | server | probe | dry     # 隧道与只读检查
bash ~/exact_deploy/run_b0.sh run [opts]    # [动臂] 一次 rollout；back = 沿原路退回起点
# 同样的子命令：run_b0ee.sh / run_b1.sh / run_pfr.sh / run_pft.sh（端口见下表）
```

隧道私钥 `~/exact_deploy/keys/b0_tunnel_ed25519` 没有放进本仓库。

### PEAR（`~/pear-arx`，需上游完整仓库）

```bash
cd ~/pear-arx && source ./station.env
bash examples/deploy/arx_x5/ssh_tunnel.sh        # 本地 18000 → 云端 vLLM 8000
bash examples/deploy/arx_x5/run_controllers.sh   # ARX SDK 控制器
bash examples/deploy/arx_x5/run_station.sh       # [动臂] 本地 station
```

### 程序化策略（`arx-x5-teleop/agent/`）

```bash
bash agent/pyrua_arx/run.sh --check | --verify   # 只读；--official [动臂] 只能在交互终端启动
bash agent/galbot_rua_arx/run.sh [--live]        # --live [动臂]
```

## 机器与端口

| 机器 | 访问 | 用途 |
|---|---|---|
| franka | `franka@192.168.94.217` | 硬件节点、EVA、相机、部署客户端。不做数值计算 |
| shanghai_2 (sh2) | `root@10.1.0.15`，经 franka 跳转 | 标定、标签、训练，`/mnt/home/lizekai/physrsi_real` |
| shanghai_1 | `root@10.1.0.16`，与 sh2 共享 CPFS | 备用 |
| lzk5090 | 在 franka 上 `ssh lzk5090` | 推理：学生策略、KPNet、pi05 等 |
| 公网 DSW | `root@10.4.0.28` | EXACT 推理服务 |
| 云端 | `root@10.5.9.28` | PEAR vLLM |

| 端口（franka 本地） | 服务 |
|---|---|
| 8080 | EVA 控制台 |
| 8090 | 相机查看器 `cam_view.py` |
| 8095 | 结果页面 `robodojo_pages_srv/server.py` |
| 43876 | WebXR（`adb reverse` 到头显） |
| 26520 / 26521 / 26522 | 学生策略 / RTC（lzk5090 隧道） |
| 26530–26532 | KPNet 等（lzk5090 隧道） |
| 26540–26543、26565、26570、26571 | 其他任务的模型服务（见 `robodojo/*.sh`、`robodojo/zs/*_up.sh` 里的默认值） |
| 26560 / 26562 / 26563 / 26564 | EXACT B0（B0EE 同端口）/ B1 / PFR / PFT（DSW 隧道） |
| 18000 | PEAR vLLM（云端 8000 的隧道） |

端口以各脚本里的默认值为准，可用环境变量覆盖。

## 硬件

| 部件 | 型号 / 序列号 |
|---|---|
| 机械臂 | 2 × ARX X5 2023 款，SDK `type: 0`，夹爪 0~5（严禁 `type: 2`） |
| CAN | 左 can1（`/dev/arxcan1`），右 can3（`/dev/arxcan3`），按 USB2CAN 序列号固定 |
| 头部相机 | Orbbec Gemini 335L `CP28563000VV` |
| 左腕 | RealSense D435 `261922074923` |
| 右腕 | RealSense D435i `243522074886` |
