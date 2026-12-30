| 云端服务器 | 机械臂电脑 |
|---|---|
| 加载 BF16 或 NVFP4 模型 | 运行 ARX 驱动、相机和 station |
| 接收状态、任务指令和观测图像 | 采集观测并发送请求 |
| 返回包含 JSON action 的模型回答 | 解析 action、执行 IK、检查限位并控制机械臂 |
| 不需要机器人资产或机械臂/相机 SDK | 需要 URDF 和标定配置，不需要运行仿真 |

通信过程是：

机械臂电脑 → SSH 隧道 → 云端模型
          ← 同一连接返回 action ←

本地的 25 Hz 控制循环留在机械臂电脑上；模型按“观测 → 推理 → 执行动作”逐轮调用。图像直接上传，不需要共享文件系统。

在云端仓库根目录运行：

# GPU 编号是示例，需要先确认这四张卡空闲
export CUDA_VISIBLE_DEVICES=0,1,2,3
export MODEL=/mnt/fanke/embodied/VLM_as_policy/pear/models/Qwen3.8-27B-PEAR

bash examples/models/qwen3_8_27b_pear/deploy/run_server_4gpu.sh

换成量化版只需修改 MODEL：

export MODEL=/mnt/fanke/embodied/VLM_as_policy/pear/models/Qwen3.8-27B-PEAR-NVFP4

在机械臂电脑建立 SSH 隧道：

ssh -N -T \
  -L 127.0.0.1:18000:127.0.0.1:8000 \
  用户名@云端服务器地址

然后本地 station 连接：

base_url: http://127.0.0.1:18000/v1
model: qwen3_8_27b

新配置已默认使用这个地址。可以先在本地执行 curl http://127.0.0.1:18000/v1/models 检查连接。完整步骤在 部署说明 (examples/deploy/arx_x5/README.md)。

**验证范围：**两种权重的启动参数检查、SSH 参数检查及 47 项客户端/适配测试通过；尚未实际加载这两个模型或完成跨机器真机联调。刚才检查时 0–3 卡已有任务占用，因此我没有启动模型服务。

---

## 双臂 ARX X5 真机部署：从拷贝代码到运行任务

以下按当前代码执行。**云端**负责模型和归档；**机器人电脑**负责机械臂 SDK、相机、控制和网页。命令中的账号、路径、CAN 绑定和标定值必须替换为现场实际值。

前提：**不需要 ROS。**机器人电脑已有 ARX 官方 Python SDK 目录 `ARX5_beta`（其中 `bimanual` 为 CPython 3.12 编译模块），两路 USB-CAN 已按厂商说明拉起为 SocketCAN（建议左臂 `can1`、右臂 `can3`），RealSense / Orbbec 相机已装好 udev 规则，并有一个 **Python 3.12** 解释器（可用 conda 环境，例如装有 `pyrealsense2`、`pyorbbecsdk2` 的 `arx5`）。station 直接通过 ARX SDK 控制机械臂、通过相机 SDK 取图；不能直接复制云端虚拟环境。

### 1. 机器人电脑：拷贝源码

在机器人电脑执行，通过 SSH 从云端取代码。先配置好 SSH 登录；非默认端口/密钥建议写进 `~/.ssh/config`，下面使用同一个 Host 别名。

```bash
export CLOUD_SSH='user@cloud-host'  # 改成实际 SSH 地址或 Host 别名
mkdir -p "$HOME/pear-arx"
set -o pipefail
ssh "$CLOUD_SSH" 'cd /mnt/fanke/embodied/VLM_as_policy/pear && tar --exclude=__pycache__ --exclude="*.pyc" -czf - pyproject.toml README.md LICENSE DEPLOY_TEST.md pear examples/deploy/arx_x5' \
  | tar -xzf - -C "$HOME/pear-arx"
cd "$HOME/pear-arx"
```

必须拷贝整个 `pear/`，其中包含控制逻辑、prompt、上传线程和网页静态文件；只拷贝 `examples/deploy/arx_x5` 不够。上面不会复制模型、云端 Python 环境、数据集和训练记录。首次复制使用新目录；后续同步不要覆盖自己修改的 `station.yaml`。

### 2. 机器人电脑：保存环境配置并安装依赖

在 `~/pear-arx/station.env` 保存下面内容，先改好 SSH 地址和 ARX SDK 路径：

```bash
export STATION_ROOT="$HOME/pear-arx"
export STATION_PYTHON="$STATION_ROOT/.venv-arx/bin/python"
export STATION_CONFIG="$STATION_ROOT/station.yaml"
export RUN="$STATION_ROOT/runs/arx_x5"
export ARX_SDK_ROOT=/path/to/ARX5_beta   # 含 bimanual/ 的 ARX SDK 目录
export CLOUD_SSH='user@cloud-host'
export SERVER='127.0.0.1:18000'
export NAME='qwen3_8_27b'
export PYTHONNOUSERSITE=1                # 不加载 ~/.local 里其他 Python 3.12 包
```

然后执行（`BASE_PYTHON` 换成本机 Python 3.12，例如 `~/anaconda3/envs/arx5/bin/python`）：

```bash
cd "$HOME/pear-arx"
source ./station.env
BASE_PYTHON=/path/to/python3.12
"$BASE_PYTHON" -c 'import sys; assert sys.version_info[:2] == (3, 12), "the ARX SDK is built for CPython 3.12"; print(sys.version)'
"$BASE_PYTHON" -m venv --system-site-packages .venv-arx
"$STATION_PYTHON" -m pip install -e '.[station_arx_x5]'
PYTHONPATH="$ARX_SDK_ROOT" "$STATION_PYTHON" -c 'import bimanual, pyrealsense2, pyorbbecsdk; print("SDK imports OK")'
mkdir -p "$RUN" "$STATION_ROOT/assets/x5"
cp -n examples/deploy/arx_x5/station.example.yaml "$STATION_CONFIG"
```

`--system-site-packages` 让虚拟环境复用基础解释器里已装好的相机 SDK；`import bimanual` 只加载模块，不连接机械臂。

**检查点：**版本检查和所有 import 成功。之后每个机器人终端都先执行：

```bash
cd "$HOME/pear-arx"
source ./station.env
```

### 3. 机器人电脑：准备 URDF，填写 station.yaml

把实际评测使用且与硬件几何核对过的 `X5A.urdf` 放到 `~/pear-arx/assets/x5/X5A.urdf`。当前云端 RoboDojo checkout 缺少 `Assets/Robots/x5`，上述源码拷贝不会带来这个文件；需另外取得完整资产。不要使用 `tests/deploy/fixtures` 的测试 URDF。真机运行不需要安装 Isaac Sim。

编辑 `station.yaml`：

| 字段 | 如何填写 |
| --- | --- |
| `run_dir` | 保留 `${oc.env:RUN}`，目录由 `station.env` 指定 |
| `robot.geometry.urdf` | 改为 `${oc.env:STATION_ROOT}/assets/x5/X5A.urdf`，不再依赖 `ROBODOJO_ROOT` |
| `models.served.client.base_url` | 默认经 SSH 连接 `http://127.0.0.1:18000/v1` |
| `models.served.client.model` | 保持 `qwen3_8_27b`；BF16/NVFP4 默认均使用此 API 名称 |
| `models.served.client.cloud_recording` | 保持 `true` |
| `robot.controller.sdk_root` / `arm_type` | 保留 `${oc.env:ARX_SDK_ROOT}`；`arm_type` 旧版 X5（2023，单轨夹爪）为 `0`，2025 款为 `2`，按实物选择 |
| `robot.arms.left/right.can_port` | 左右臂各自的 SocketCAN 接口（默认 `can1` / `can3`），必须与实物左右对应 |
| `robot.cameras.head/left_wrist/right_wrist` | 每台相机的 `kind`（`orbbec` / `realsense`）与 `serial`（把 `"???"` 换成序列号，RealSense 可用 `rs-enumerate-devices -s` 查看）；倒装设 `rotate_180: true` |
| `robot.arms.left/right.gripper_readings` | 分别填写 `[关闭反馈值, 全开反馈值]`，来自各自 SDK `get_joint_positions()[6]`（第 8 步 `--read` 输出的 `gripper`） |
| `robot.arms.left/right.gripper_commands` | 分别填写 `[关闭命令值, 全开命令值]`，即 `set_gripper_pos` 的参数（2023 款范围 0..5），不能照抄反馈量程 |
| `robot.arms.left/right.joint_offsets` | 六个关节零位修正，单位 rad；模型角度 = SDK 读数 + offset。仅实际对齐时保留默认全零 |
| `robot.arms.left/right.limits` | 用下方结构替换 `null`，左右臂分别填写 |
| `robot.home.left_pose/right_pose` | 分别核对七维 Home：六个模型关节角 + 归一化夹爪开度；默认六关节为零、夹爪为 1，不应未经核对直接使用 |
| `robot.commissioned` | 暂时保持 `false`，完成第 9 步核对后才设为 `true` |

每条臂的 `limits` 结构如下。`"???"` 是待填写占位符，**必须连同引号一起换成真实硬件允许的数值**：

```yaml
limits:
  lower_bounds: ["???", "???", "???", "???", "???", "???", 0.0]
  upper_bounds: ["???", "???", "???", "???", "???", "???", 1.0]
  velocity: ["???", "???", "???", "???", "???", "???", "???"]
  acceleration: ["???", "???", "???", "???", "???", "???", "???"]
  jerk: ["???", "???", "???", "???", "???", "???", "???"]
  tracking_error: ["???", "???", "???", "???", "???", "???", "???"]
```

每个数组依次为 `joint1…joint6, gripper`。关节用 rad、rad/s、rad/s²、rad/s³；夹爪用归一化开度及对应时间导数。限位来自厂商参数及现场标定，不使用仿真的宽松限位。零位、夹爪量程等按厂商流程测量，本仓库没有自动标定命令。

模板未显示的字段会合并代码默认值。需核对：基座间距 `robot.geometry.base_spacing_m=0.6` 米、TCP 局部偏移 `tool_offset_m=[0.155,0,0]` 米，以及相机安装方向。不同则按实测配置；此适配器仍假设双臂基座朝向和公共坐标系与 RoboDojo 一致。

执行离线检查（不打开机械臂或相机）：

```bash
"$STATION_PYTHON" -m pear.deploy.station.cli arx_x5 check --config "$STATION_CONFIG"
```

**检查点：**URDF 能解析、字段类型及长度正确，`camera_blockers` 为 `[]`，`can_ports` 与实物一致。此时 `commissioned=false` 的阻止提示是预期的；其他缺失项先补齐。

### 4. 云端：启动四卡模型与归档服务

云端单独终端执行，并保持运行：

```bash
cd /mnt/fanke/embodied/VLM_as_policy/pear
nvidia-smi  # 确认哪些卡空闲；下面编号仅为示例
export WORK_DIR="$PWD"
export SERVER_PYTHON="$WORK_DIR/envs/verl/bin/python"
export CUDA_VISIBLE_DEVICES=0,1,2,3  # 替换为四张空闲卡
export MODEL="$WORK_DIR/models/Qwen3.8-27B-PEAR"
# 使用量化版时改为：
# export MODEL="$WORK_DIR/models/Qwen3.8-27B-PEAR-NVFP4"
export CLOUD_RECORD_DIR="$WORK_DIR/runs/cloud_records"
bash examples/models/qwen3_8_27b_pear/deploy/run_server_4gpu.sh --dry-run
bash examples/models/qwen3_8_27b_pear/deploy/run_server_4gpu.sh
```

默认使用现有 `envs/verl` 和其中的 **CUDA 13.0 / cu13**。脚本同时启动归档代理 `127.0.0.1:8000` 和 vLLM `127.0.0.1:8001`，无需另开归档进程。`--dry-run` 只检查参数，实际启动后才加载模型。

云端另开终端检查，模型加载完再继续：

```bash
curl --fail http://127.0.0.1:8000/v1/models
curl --fail http://127.0.0.1:8000/v1/pear/health
```

**检查点：**模型列表含 `qwen3_8_27b`，归档健康结果中 `recording`、`execution_upload` 均为 `true`。如果调整云端 `MAX_MODEL_LEN` 或 `MAX_IMAGES`，同步修改 station 的 `context_limit`、`max_images`。

### 5. 机器人电脑：建立 SSH 隧道

独立终端先加载第 2 步的 `station.env`，执行并保持运行：

```bash
bash examples/deploy/arx_x5/ssh_tunnel.sh
```

机器人电脑另开终端检查：

```bash
curl --fail http://127.0.0.1:18000/v1/models
curl --fail http://127.0.0.1:18000/v1/pear/health
```

**检查点：**结果与云端一致。隧道方向为机器人本地 `18000` → 云端 `8000`；不要把它指向后端 `8001`，否则绕过归档。

### 6. 机器人电脑：检查三路相机图片

不需要单独启动相机驱动：station 按 `station.yaml` 中 `robot.cameras` 的序列号，直接用 RealSense / Orbbec SDK 打开头部、左腕、右腕相机，取 **640×480 RGB**。某台相机不支持 640×480 彩色时，给它设 `capture_resolution: [848, 480]`，会整幅缩放到 640×480。曝光使用相机自动曝光。

相机同一时间只能被一个进程打开：网页 station 运行时不要再运行 snapshot。加载 `station.env` 后执行：

```bash
"$STATION_PYTHON" -m pear.deploy.station.cli arx_x5 snapshot --config "$STATION_CONFIG"
```

**检查点：**打开命令输出目录中的 `head.png`、`left_wrist.png`、`right_wrist.png`，确认三路内容、左右绑定和方向正确。这个命令不发送机械臂动作。

### 7. 机器人电脑：先做一次三图云端推理，不执行动作

机械臂控制器此时仍可保持未启动。下面读取最新快照，经 SSH 请求云端，只打印模型回答，不连接机械臂执行接口：

```bash
"$STATION_PYTHON" - <<'PY'
import base64
import os
from pathlib import Path
from openai import OpenAI

folder = max((Path(os.environ["RUN"]) / "snapshots").iterdir(), key=lambda p: p.stat().st_mtime_ns)
content = [{"type": "text", "text": "Briefly describe these head, left-wrist and right-wrist camera views."}]
for name in ("head", "left_wrist", "right_wrist"):
    data = base64.b64encode((folder / f"{name}.png").read_bytes()).decode()
    content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}})
with OpenAI(base_url="http://127.0.0.1:18000/v1", api_key="unused", timeout=300) as client:
    reply = client.chat.completions.create(
        model="qwen3_8_27b", messages=[{"role": "user", "content": content}], max_tokens=256,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    print(reply.model_dump_json(indent=2))
PY
```

**检查点：**能收到模型响应及 token 用量，云端出现 `tasks/untracked-.../` 测试记录。该步骤验证图像推理和链路，不验证动作质量；正式任务的 prompt 由 station 自动加载。

### 8. 机器人电脑：启动 ARX SDK 控制进程

**从这一步开始涉及真实硬件初始化或运动。**清空运动范围，让两臂停在静止姿态（例如折叠零位）或用手托住，并准备可操作的硬件急停。当前实现没有双臂碰撞规划。控制进程一连接就使能电机：SDK 先进入**不抗重力的阻尼模式**，控制进程随即以当前关节角保持位置（约 1 s 插补）。`commissioned=false` 只限制 PEAR 的运动，不限制控制进程的使能和保持。

确认两路 CAN 已拉起，且 `station.yaml` 中 `robot.arms.left/right.can_port` 与实物左右一致。独立终端加载 `station.env` 后执行：

```bash
ip -details link show can1   # 换成 station.yaml 中的实际接口
ip -details link show can3
bash examples/deploy/arx_x5/run_controllers.sh
```

控制进程读取 `station.yaml`（CAN 接口、`arm_type`、`sdk_root`），在 `$RUN/arx_x5_controller.sock` 上等待 station 连接，保持该终端运行。它负责：只允许一个 station 或 smoke 同时连接；station 退出或网页 Disable 后继续保持最后目标；SDK 报告故障、离线关节、电机错误码或电机温度 ≥ 70 °C 时拒绝新目标。**第一次 Ctrl+C 只提示，10 秒内再按一次才切到阻尼并断开，机械臂会下沉，先托住。**

另一个已加载 `station.env` 的终端检查：

```bash
"$STATION_PYTHON" -m pear.deploy.station.control.robots.arx_x5.sdk_controller --config "$STATION_CONFIG" --read
```

**检查点：**两臂 `problems` 为 `[]`，`feedback_age_s` 很小（几毫秒）且多次执行持续更新，`joints_deg` 与现场姿态对应（单位为度），`velocity` 有 7 项。夹爪量程标定：手动或按厂商流程让夹爪全闭、全开，分别记录 `gripper` 读数填入 `gripper_readings`。不要同时运行另一套连接这两路 CAN 的程序（例如 Robodojo 的点动脚本、PhysRSI 或遥操作节点）。

### 9. 机器人电脑：确认标定，分别做小幅运动测试

根据厂商流程完成第 3 步中的实际标定，核对零位、夹爪量程、限位、基座、TCP、Home 路径和相机。确认后把 `robot.commissioned` 改为 `true`，重新检查：

```bash
"$STATION_PYTHON" -m pear.deploy.station.cli arx_x5 check --config "$STATION_CONFIG"
```

**检查点：**`motion_blockers` 为 `[]`；这代表配置检查通过，不替代现场核对。

先左臂，观察完成后再单独测试右臂；此时不要启动 station 网页服务：

```bash
"$STATION_PYTHON" -m pear.deploy.station.cli arx_x5 smoke --side left --config "$STATION_CONFIG" --yes
# 左臂正常完成后，再运行下面一条：
"$STATION_PYTHON" -m pear.deploy.station.cli arx_x5 smoke --side right --config "$STATION_CONFIG" --yes
```

命令默认让指定臂关节 1 移动 `0.02 rad` 后返回。方向、幅度或反馈异常就停止并修正配置，不进入模型控制。命令退出后控制进程继续保持，电机并未断电。

### 10. 机器人电脑：启动网页并运行第一条任务

确认云端服务、SSH 隧道和 ARX SDK 控制进程均保持运行，且没有其他进程占用相机（station 自己打开相机）。新终端加载 `station.env` 后执行：

```bash
bash examples/deploy/arx_x5/run_station.sh
```

在机器人电脑浏览器打开终端打印的**完整登录 URL**，默认服务端口 `18800`。首次按下面顺序操作：

1. 确认三路预览正常，选择 `PEAR`，执行模型连接检查。
2. 点击 `Enable Motors`，等待稳定保持状态。
3. 点击 `Home`，先查看规划和目标，确认路径无障碍后点击 `Workspace clear — Begin Home`。
4. 在网页任务框输入任务，例如“将左臂末端向上移动 1 厘米，右臂和夹爪保持不动”。这个示例同样需要现场确认运动空间。
5. 点击 `Send and start` 或按 Enter。任务在网页输入，不在终端输入；Shift+Enter 换行。
6. 观察第一轮的图像、模型输出和实际动作，先点击 Pause 检查结果，再决定是否 Resume。

启动后会逐轮“观测 → 推理 → 本地检查/执行 → 再观测”，不是只执行一轮。任务完成需操作员暂停/结束；模型输出 action 不代表已执行成功。异常时用页面 `STOP MOTION`，紧急情况使用硬件急停。

任务文本会自动填入 `pear/deploy/station/agent_loop/system_prompt.md`，结合 ARX 的环境说明发送云端；日常换任务无需修改 prompt 文件。网页终端默认保持运行；不要同时再启动 smoke 或另一实例控制机械臂。

### 11. 检查云端记录与本地补传

云端默认记录位置：

```text
/mnt/fanke/embodied/VLM_as_policy/pear/runs/cloud_records/tasks/<task_id>/
  images/                                      发送给模型的图片
  attempts/<attempt_id>/requests/<request_id>/
    request.json                               prompt、状态、模型参数、图片引用
    response.raw                               原始模型响应
    output.json                                reasoning、answer、候选 action、完整性
  attempts/<attempt_id>/execution.json          本地实际执行回执
```

机器人本地记录在 `$RUN/tasks/<task_id>/`。执行回执通常在本地保存后约 5 秒内开始上传；`cloud-upload-state.json` 记录确认状态和错误。没有 `execution.json` 就不能认定动作执行成功。连续视频留在本地，云端不重复接收视频和所有预览帧。

断网时回执保留，恢复隧道后自动重试；重启 station 使用相同 `RUN` 也会补传。需要手动补传时，先退出 station、保持隧道和云端服务可用，再运行：

```bash
"$STATION_PYTHON" -m pear.deploy.station.records.cloud_upload --tasks-dir "$RUN/tasks" --once
```

### 12. 正常结束与下次启动

先在网页 Pause，等机械臂稳定，点击 `Disable Motors`，再在 station 终端 Ctrl+C。让机械臂回到静止姿态或用手托住，在 SDK 控制进程终端连按两次 Ctrl+C（切到阻尼并断开），按厂商流程断电，随后关闭 SSH 隧道；云端服务不再使用时也可 Ctrl+C。**网页 Disable、退出脚本都不等于真实电机已经断电。**

下次不必重新拷贝、安装或标定；硬件配置未变化时，按 **4 → 5 → 6 → 8 → 10** 启动。换硬件、零位或安装位置后，重新核对配置和小幅测试。

| 现象 | 优先检查 |
| --- | --- |
| 云端模型服务启动失败 | 实际空闲 GPU、服务终端错误、模型路径；dry-run 成功不代表显存或实际推理已通过 |
| 本地 18000 端口连接失败 | SSH 终端是否存活；云端 8000 是否已就绪 |
| 模型连接检查失败、归档接口返回 404 | 是否绕过代理连到了 8001；两端是否已同步新代码 |
| snapshot 超时或报错 | `robot.cameras` 序列号与 `kind`、相机 USB3 连接、相机是否被其他进程占用（网页 station、Robodojo 脚本）、是否支持 640×480（否则设 `capture_resolution`） |
| `motion_blockers` 非空 | URDF、左右臂限位、夹爪量程、Home 和 commissioned |
| 两臂状态缺失或过期 | SDK 控制进程是否在运行、`--read` 中的 `problems` 和 `feedback_age_s`、CAN 是否 UP 及左右绑定，不通过放宽超时掩盖问题 |
| station 提示 No ARX SDK controller / already connected | 先启动第 8 步控制进程；同一时间只能有一个 station 或 smoke 连接 |
| 推理成功但不运动 | 本地记录中的动作解析、IK、限位或跟踪错误；查看执行回执 |
| 云端归档返回 503 | 云端磁盘空间/权限及服务错误；修复后重启云端服务 |

验证边界：目前已完成 CPU 模拟测试和 BF16/NVFP4 启动参数检查，尚未完成这两台实际电脑与真实 X5 的整机联调。现场未知的标定值、SDK 路径、CAN 接口和相机序列号需填写后才能完成上述流程。
