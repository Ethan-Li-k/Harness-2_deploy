# Harness-2_deploy

ARX X5 双臂工位的遥操作、数据采集和真机部署代码。

> **安全**：会让机械臂上电或运动的命令，只能由站在臂旁、手放在急停上的人执行。出现异常时先按急停或断电。
> 详细规则见 [`Robodojo/CLAUDE.md`](Robodojo/CLAUDE.md) 和 [`ARX_X5_真机注意事项.md`](arx-x5-teleop/robodojo/ARX_X5_真机注意事项.md)。

## 1. 设备与摆放

### 设备清单

| 设备 | 型号 / 序列号 | 位置 | 连接 |
|---|---|---|---|
| 左臂 | ARX X5 2023 款（单轨二指夹爪） | 底座在 (0, +0.30, 0) m | USB2CAN `001D00224C48570920373330` → `/dev/arxcan1` → `can1` |
| 右臂 | ARX X5 2023 款 | 底座在 (0, −0.30, 0) m | USB2CAN `002400354C48570E20353734` → `/dev/arxcan3` → `can3` |
| 头部相机 `cam_high` | Orbbec Gemini 335L `CP28563000VV` | 两底座中点上方，朝前下方俯视 | USB 3 |
| 左腕相机 `cam_left_wrist` | RealSense D435 `261922074923` | 左臂末端 link6，正装 | USB 3 |
| 右腕相机 `cam_right_wrist` | RealSense D435i `243522074886` | 右臂末端 link6，正装 | USB 3 |
| VR 头显 | PICO（WebXR） | 操作者佩戴，面朝工位正前方 | USB 数据线，adb |
| 工控机 | Ubuntu 20.04，RT 内核 | — | — |

- SDK 必须配置为 `type: 0`，夹爪的 SDK 取值范围是 0 ~ 5，本工位用 0 表示闭合、4 表示张开。**不能用 `type: 2`**：那是 2025 款的配置，会加载错误的 URDF 和夹爪范围。
- CAN 口和左右臂的对应关系由适配器序列号决定，与 USB 插口无关。CAN 速率为 1 Mbit/s。换适配器后要修改 `Robodojo/scripts/setup_arx_can.sh` 里的序列号。
- 两只腕部相机的 USB 序列号与机身序列号不一样，程序按 USB 产品号区分左右（D435 为 `8086:0b07`，D435i 为 `8086:0b3a`）。

### 坐标系与摆放（俯视）

```
                          +x 前方
                           ▲
         物体摆放区：x ≈ 0.23 ~ 0.33 m，|y| ≤ 0.30 m
                           │
 +y 左 ◀── ●左臂底座 ────── ◎头部相机 ────── ●右臂底座 ──▶ −y 右
          (0, +0.30)    (0.004, +0.032)     (0, −0.30)

 原点：两底座连线中点（底座高度），z 轴向上
```

| 项目 | 数值 |
|---|---|
| 两底座间距 | 0.600 m（标定值 598.1 mm） |
| 桌面 | 比底座低 10 mm |
| 头部相机 | 位于 (4.0, 31.8, 595.6) mm，即中点上方约 0.60 m、偏左 3 cm。向下俯视 61.7°，偏航 −5.5°（略偏右）。画面左侧对应机器人左侧 |
| 腕部相机（link6 系） | 左 (76.4, −2.8, 41.4) mm，右 (80.5, −2.5, 45.0) mm |
| 指尖 | 沿夹爪方向距 link6 原点 13 cm |
| HOME（折叠零位） | 左臂 J1 = +90°，右臂 J1 = −90°，此时两臂都朝前。**不是全零关节角** |
| 关节限位（度） | J1 −150~180，J2 0~210，J3 0~180，J4 −90~90，J5 −90~90，J6 −120~120；软件另留 5° 余量 |

- 以上数值来自 v3.1 标定（2026-11-11，[`calibration_v3.1.json`](arx-x5-teleop/robodojo/calib/calibration_v3.1.json)）。移动头部相机后要重新标定。
- 工位参数只在 [`station.py`](arx-x5-teleop/src/robots/zoo/arx_x5/station.py) 和 [`physrsi_real/config.json`](Robodojo/physrsi_real/config.json) 两处定义。
- 各任务的具体摆放：插充电器见 [`official_layouts.json`](arx-x5-teleop/robodojo/configs/official_layouts.json)，插钥匙见 [`insertkey_placements.yaml`](arx-x5-teleop/robodojo/configs/insertkey_placements.yaml)，可视化见页面 `robodojo_pages/placement/`。

## 2. 快速开始

### 安装（一次性）

```bash
cd ~ && git clone https://github.com/Ethan-Li-k/Harness-2_deploy.git && cd Harness-2_deploy
git submodule update --init Robodojo/ref/repo/ARX5_beta Robodojo/ref/repo/PhysRSI-Eval-code

# 脚本里写的是 ~/arx-x5-teleop、~/Robodojo 等绝对路径，需要软链到本仓库
for d in arx-x5-teleop Robodojo exact_deploy robodojo_pages robodojo_pages_srv; do
  [ -e ~/$d ] || ln -s ~/Harness-2_deploy/$d ~/$d; done

sudo bash ~/Robodojo/scripts/setup_arx_can.sh        # can-utils + udev 规则 + 拉起 CAN
bash ~/arx-x5-teleop/robodojo/setup_env.sh           # conda 环境 eva-teleop（Python 3.11，EVA / 遥操作）
bash ~/arx-x5-teleop/robodojo/setup_hw_env.sh        # conda 环境 eva-x5（Python 3.12，硬件节点）
sudo apt install -y adb
```

另外还需要 conda 环境 `arx5`（ARX SDK 和相机用），命令见 [`Robodojo/CLAUDE.md`](Robodojo/CLAUDE.md) 的「Python 环境」一节。

### 离线验证（不连硬件）

```bash
bash ~/arx-x5-teleop/robodojo/verify.sh                 # 约 3 分钟
bash ~/arx-x5-teleop/robodojo/start_stack.sh fake       # 模拟遥操作，浏览器打开 http://127.0.0.1:8080
```

### 每次开机

1. 确认两臂在折叠零位、J1 朝前，1.5 m 内无人，急停在手边，然后上电。
2. 运行 `bash ~/Robodojo/scripts/boot.sh`：拉起 CAN 并自检，不会让臂动。
3. 运行 `bash ~/arx-x5-teleop/robodojo/check_hw.sh`：检查 CAN、相机、节点和 PICO，失败项会给出修复命令。

### 按用途启动（在 `~/arx-x5-teleop` 下）

| 用途 | 命令 | 文档 |
|---|---|---|
| VR 遥操作与采集 | `bash robodojo/start_real.sh`，结束 `stop_real.sh` | [robodojo/README.md](arx-x5-teleop/robodojo/README.md) |
| 学生策略 + KPNet 插充电器 | `bash robodojo/sim2real_run.sh up \| lock \| all` | [STUDENT_REAL_TEST.md](arx-x5-teleop/robodojo/STUDENT_REAL_TEST.md) |
| 固定阶段流水线 | `bash robodojo/pipeline_run.sh --plan \| --preflight` | `robodojo/pipeline/run.py` 文件头 |
| zs 试验卡（全程 pi05 等） | `bash robodojo/zs/approve_safety.sh`，然后 `go.sh` | [zs/README.md](arx-x5-teleop/robodojo/zs/README.md) |
| EXACT 策略 | `bash ~/exact_deploy/run_b0.sh tunnel-up \| probe \| dry \| run` | `run_*.sh` 文件头 |
| PEAR（VLM 策略） | 需要上游完整仓库 | [DEPLOY_TEST.md](pear-arx/DEPLOY_TEST.md) |

全部命令、远端服务器和端口见 [`docs/COMMANDS.md`](docs/COMMANDS.md)。

**规则**
- 硬件节点是唯一连接 CAN 的进程，同一时间只能运行一个客户端：运行部署前先执行 `bash robodojo/stop_stack.sh` 停掉 EVA。
- 推理服务在远端 GPU 上，通过 `ssh -L` 隧道访问，不包含在本仓库中。
- 零位修正 `q_true = q_encoder + dq` 只能加一次：EVA 在修正后的 URDF 里加，zs 在 FK 链上加。

## 3. 目录

| 目录 | 内容 |
|---|---|
| `Robodojo/` | 工位底层：CAN、开机自检、只读检查、`physrsi_real` 真机评测 |
| `arx-x5-teleop/` | EVA-Client fork。`src/` 为遥操作和录制；`examples/hardware/arx_x5/` 为硬件节点；`robodojo/` 为本工位的启动脚本和三代部署框架（学生策略 + KPNet、流水线、zs）；`agent/` 为程序化策略 |
| `exact_deploy/` | EXACT 系列（B0 / B0EE / B1 / PFR / PFT）的 rollout 客户端 |
| `pear-arx/` | PEAR 的 ARX 部署部分（参考用，不能单独运行） |
| `robodojo_pages/`、`robodojo_pages_srv/` | 结果页面，端口 :8095 |
| `handover/` | 交接文档（标定、KPNet、待办） |

不在仓库中：数据、日志、录像、备份、SSH 私钥（EXACT 的私钥放在 `exact_deploy/keys/`）、本机安全批准文件 `safety.approved`。外部 SDK 以 submodule 引用。变更记录见 [`docs/PROGRESS.md`](docs/PROGRESS.md)。
