# ARX X5 双臂真机部署

此适配器使用 RoboDojo 的双臂观测/动作协议，通过 ARX 官方 Python SDK（`bimanual`，ARX5_beta）
连接机械臂、通过 RealSense/Orbbec 官方 Python SDK 读取相机，复用 PEAR 网页、模型客户端、记录、控制循环和回零流程。
不需要 ROS。
目前完成 CPU 离线验证，未连接真实 X5 验证；这是需要现场标定的适配实现。

## 云端 4 卡 5090 + 本地机器人电脑 + SSH

这两台电脑分开运行，云端不需要机械臂 SDK、相机驱动、机器人 URDF 或 RoboDojo 仿真资产：

```text
机器人电脑：相机 SDK + ARX SDK 控制进程 + station + URDF/标定
    状态文本、任务指令、JPEG 图像 → SSH 隧道 → 云端归档代理 → vLLM
    本地解析 action、IK、限位检查 ← SSH 隧道 ← 模型最终回答（含 JSON action）
    本地实际执行结果 → 同一 SSH 隧道 → 云端归档代理
```

25 Hz 是本地机器人控制循环频率，模型按“观测—推理—执行—新观测”逐轮调用。
整个控制循环不经过 SSH。HTTP 请求在 SSH 隧道内传输，模型响应通过同一连接返回，
不需要云端主动 SSH 到机器人电脑。

云端，在仓库根目录选择四张可用 GPU 并运行：

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3  # 替换为四张已经空出的卡，不要与训练任务共用
export MODEL=/mnt/fanke/embodied/VLM_as_policy/pear/models/Qwen3.8-27B-PEAR
# 或：export MODEL=/mnt/fanke/embodied/VLM_as_policy/pear/models/Qwen3.8-27B-PEAR-NVFP4
export CLOUD_RECORD_DIR=/mnt/fanke/embodied/VLM_as_policy/pear/runs/cloud_records
bash examples/models/qwen3_8_27b_pear/deploy/run_server_4gpu.sh --dry-run
bash examples/models/qwen3_8_27b_pear/deploy/run_server_4gpu.sh
```

该脚本默认使用现有 `envs/verl/bin/python`（可用 `SERVER_PYTHON` 覆盖），TP=4，
归档代理监听 `127.0.0.1:8000`，vLLM 只监听 `127.0.0.1:8001`，API 模型名为 `qwen3_8_27b`。
脚本一并启动并管理两个进程；任一进程退出时会停止另一个。代理使用 server 环境中的 `aiohttp`。
两种权重共用同一入口，vLLM 从 checkpoint 自动识别量化；本仓库 NVFP4 checkpoint
实际是 ModelOpt 的 NVFP4/FP8 混合精度，不手动强制改成另一种量化格式。
不需要 DFlash draft，也不启用原单卡部署的 megakernel。
启用 `qwen3` reasoning parser，将思考文本与最终动作回答分开；保留 checkpoint 自带 chat template。

默认上下文为 65536 tokens，最多 128 张历史图片，并发一条请求；
`MAX_MODEL_LEN`、`MAX_IMAGES` 改动时同步更新本地 client 配置。
这些是启动配置，BF16/NVFP4 两种模式的实际显存、延迟和图像推理需要分别启动实测。

机器人电脑，在独立终端建立隧道并保持运行：

```bash
export CLOUD_SSH=用户名@云端地址  # 也可使用 ~/.ssh/config 中的 Host 别名
bash examples/deploy/arx_x5/ssh_tunnel.sh
# 非默认 SSH 端口/密钥：
# bash examples/deploy/arx_x5/ssh_tunnel.sh -p 2222 -i ~/.ssh/id_ed25519
```

等价命令：

```bash
ssh -N -T -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
  -L 127.0.0.1:18000:127.0.0.1:8000 用户名@云端地址
```

在机器人电脑另一个终端验证转发后的接口：

```bash
curl --fail http://127.0.0.1:18000/v1/models
curl --fail http://127.0.0.1:18000/v1/pear/health
```

应看到模型名 `qwen3_8_27b`。本地 station 使用：

```yaml
models:
  served:
    label: PEAR
    client_class: pear.deploy.station.agent_loop.clients.vllm.VLLMClient
    client:
      base_url: http://127.0.0.1:18000/v1
      model: qwen3_8_27b
      cloud_recording: true
      context_limit: 65536
      max_images: 128
      max_output_tokens: 16384
    timeout_s: 300
```

新导出的 station.yaml 已使用这些默认值。`station.example.yaml` 也默认连接隧道端口。
已有 station.yaml 需在 `models.served.client` 下添加 `cloud_recording: true`。
开启后，模型连接检查还会验证归档接口；直接连接未带代理的 vLLM 时应关闭此项。
模型回答如果超时或被 token 限制截断，本地不会执行其中不完整的动作。
图像作为 JPEG base64 上传，状态作为文本上传，不需要共享文件系统或把本地图片复制到云端目录。
只有模型服务在云端运行，以下硬件安装、相机配置与 station 启动步骤均在机器人电脑进行。
机器人电脑运行时只需要指定 URDF 和标定配置，不需要运行 Isaac Sim 或加载场景/物体资产。

## 云端记录与执行结果补传

云端直接保存推理接口已经收到的输入，以及 vLLM 生成的响应。
机器人电脑只额外上传实际执行回执，不为归档重复上传图片、prompt 或模型回答。
任务指令在请求的 system prompt 中，观测状态在 user message 中，均保留实际发送的文本。
新增的任务、轮次和会话 ID 通过 HTTP 请求头传递，不进入模型 prompt。

默认目录为云端仓库下的 `runs/cloud_records`，可通过 `CLOUD_RECORD_DIR` 修改：

```text
cloud_records/
  tasks/<task_id>/
    images/<sha256>.jpg                  # 同一任务内按图片内容去重
    image_index.json                     # 图片 UUID 与保存路径的对应关系
    attempts/<attempt_id>/
      requests/<request_id>/
        request.json                    # 模型名、采样参数、prompt、状态、历史、图片引用
        response.raw                    # 原始流式响应（非流式时为原始 JSON）
        output.json                     # reasoning、answer、候选 action、token 用量、完整性
        status.json                     # 当前请求状态
      execution.json                    # 最近一版本地实际执行回执
      executions/<sha256>.json           # 各版本回执，重复上传不重复保存
```

`output.json` 的 `choices["0"]` 中有 `reasoning`、`answer`、`suggested_action`；
后者仅提取回答中的 JSON，不表示通过本地动作检查或已经执行。
`execution.json` 的 `result` 中有 `dispatched`、`status`、`settled`、`reached`、
测量关节位置/状态、跟踪误差、夹爪结果和错误信息，来源是 station 已保存的执行记录。
如果没有收到执行回执，云端的执行结果就是未知，不能用模型生成成功代替。
动作完成也不等于整个任务成功，真机任务仍由操作员判定和结束。

同一轮推理发生缓存重试时使用不同的 `request_id`，保留每次响应；
历史中的 UUID 图片引用会关联到之前已保存的图片，存档中的 `archive_image` 相对于任务目录。
不会归档 HTTP 的 Authorization 头。

本地上传线程默认每 5 秒扫描一次已保存的 `*-result.json`，单次网络超时为 3 秒。
云端确认对应文件内容后，本地才写入 `cloud-upload-state.json`；网络失败会保留待上传状态。
重启 station 并使用相同的 `run_dir` 后会自动补传，也可以在 station 退出后手动补传：

```bash
"$STATION_PYTHON" -m pear.deploy.station.records.cloud_upload \
  --tasks-dir /path/to/local/run_dir/tasks --once
```

补传时需要原来的 SSH 隧道地址可用。每个任务的目标地址保存于本地 `cloud-upload.json`；
确认状态文件中的 `error` 可用于排查补传失败。一个本地任务目录只允许一个上传进程。
本地记录仍保留；连续视频、GUI 预览帧等没有发给模型的图像不会自动上传，
云端保存的是模型实际收到的观测帧和参考图片。

磁盘写入放在独立工作线程中；请求输入写入成功后才交给模型，输出流使用有界写入队列。
磁盘过慢会增加推理延迟，磁盘写入失败会使归档健康检查及新推理请求返回 503，修复后需重启服务。
这不会让本地上传线程进入 25 Hz 控制循环。正常断连会保留已收到的输出并标记不完整；
强制杀进程或掉电可能遗留 `receiving` 状态和未写出的尾部，不应视为完整记录。
记录目录没有自动清理策略，需按实验周期管理磁盘空间。

## 配置来源与边界

核对的本机 RoboDojo 源码版本为 `09bd5f5e762b949f5858ece31347ce62057b3a5e`。
它的 `XPolicyLab/utils/run_real_env_client.sh` 明确提示开源版不支持真机评测；仿真使用
Isaac 的关节驱动，没有可直接复用的真机 CAN、相机序列号或标定文件。

真机通信由独立的 SDK 控制进程 `sdk_controller.py`（`run_controllers.sh` 启动）负责：它用
`bimanual.SingleArm({"can_port", "type"})` 连接两臂，连接后立即以当前关节角保持位置（SDK 连接即进入
不抗重力的阻尼模式），之后 station 每个控制周期经本机 Unix socket 发送关节目标，控制进程调用
`set_joint_positions(q, duration=控制周期)` 与 `set_gripper_pos`，由 SDK 自己的 200 Hz 循环插补。
station 退出或网页 Disable 后控制进程继续保持最后目标；同一时间只接受一个 station 或 smoke 连接。
不调用 SDK 的末端控制或 `go_home`，FK/IK 使用配置指定的 RoboDojo URDF。
SDK 自带 URDF 与 RoboDojo 参考 URDF 在若干连杆偏移上不同，必须核对实际硬件。

| 内容 | 对齐目标 | 来源 |
| --- | --- | --- |
| 左/右基座世界位置 | `[-0.3,-0.45,0.765]` / `[0.3,-0.45,0.765]` m | `env_cfg/robot/dual_x5.yml` |
| 基座世界四元数 wxyz | `[0.707,0,0,0.707]` | 同上 |
| 公共坐标系 | 基座中点，x 前、y 左、z 上 | PEAR RoboDojo controller |
| 控制/观测频率 | 25 Hz | `env_cfg/arx_x5.yml`、PEAR controller |
| TCP | `link6` 的局部 +x 偏移 0.155 m | PEAR RoboDojo controller |
| 头部相机 | Gemini_345Lg，640×480；世界位置 `[0,-0.41,1.308]`，配置欧拉角 `[30,0,0]` | `env_cfg/camera/camera_config.yml` |
| 腕部相机 | D435，640×480，随腕部运动 | X5 `robot_config.yml` |
| 模型相机顺序 | `head, left_wrist, right_wrist` | PEAR RoboDojo env |
| 动作 | 位置增量 cm；固定轴 XYZ RPY 增量 rad；夹爪正开、负闭、零保持 | PEAR RoboDojo controller |

头部相机模板为 focal_length=10、horizontal_aperture=22.212、vertical_aperture=14.266；
D435 模板为 13、20.955、15.71625。它们是仿真的投影参数，不能当作真实相机的测量标定。
本机参考 X5 腕部配置为 camera link 局部 `pos=[0,0,0.001]`、`ori=[0,-80,-90]`，
camera link 到 link6 的安装变换在 URDF 中。以实际资产导出的报告为准。

当前机器上的 RoboDojo checkout **缺少 `Assets/Robots/x5`**，只有第三方目录内的参考模型。
下面的导出命令遇到缺失资产会报错，不会悄悄改用参考模型。

## 安装

机器人电脑需要：已用 ARX 工具或 `slcand` 拉起两路 SocketCAN（官方建议左臂 can1、右臂 can3）；
ARX5_beta SDK 目录（`bimanual` 为 CPython 3.12 编译模块，因此 station 必须用 **Python 3.12**）；
RealSense / Orbbec 相机的 udev 规则。不需要 ROS。

```bash
# 在本仓库根目录；python3.12 可来自 conda 环境
python3.12 -m venv --system-site-packages .venv-arx
.venv-arx/bin/python -m pip install -e '.[station_arx_x5]'
export STATION_PYTHON=$PWD/.venv-arx/bin/python
export ARX_SDK_ROOT=/path/to/ARX5_beta
PYTHONPATH="$ARX_SDK_ROOT" "$STATION_PYTHON" -c 'import bimanual, pyrealsense2, pyorbbecsdk; print("SDK imports OK")'
```

## 从实际仿真资产生成配置

```bash
export ROBODOJO_ROOT=/path/to/complete/RoboDojo
"$STATION_PYTHON" -m pear.deploy.station.control.robots.arx_x5.prepare \
  --robodojo-root "$ROBODOJO_ROOT" --output /path/to/x5-station
export STATION_CONFIG=/path/to/x5-station/station.yaml
```

生成的 `robodojo_alignment.json` 记录相机、双臂、资产路径及 SHA256，可与实际评测的 checkout 比对。
导出不会覆盖已有配置。修改生成的 `models.served.client.base_url` 与 `model`，连接现有模型服务器。
也可从 `station.example.yaml` 手工建立配置；云端四卡方案使用上面的 `run_server_4gpu.sh`。

## 真机必填参数

在 station.yaml 的 `robot.arms.left` 和 `right` 下各自填写以下字段。它们不能从仿真得出：

- `can_port`：该臂的 SocketCAN 接口（默认左 can1、右 can3），必须与实物左右对应。
- `gripper_readings: [关闭时读数, 全开时读数]`，读数为 SDK `get_joint_positions()[6]`。
- `gripper_commands: [关闭的 set_gripper_pos 命令, 全开的命令]`（X5 2023 款 SDK 范围 0..5）。不要假设与反馈范围相同。
- `joint_offsets: [六个关节的零位修正，rad]`，模型关节角 = SDK 读数 + offset。

另在 `robot.controller` 填 `sdk_root`（ARX5_beta 路径）与 `arm_type`（2023 款 0，2025 款 2），
在 `robot.cameras` 填三台相机的 `kind`（realsense/orbbec）和 `serial`。
- `limits`：`lower_bounds`、`upper_bounds`、`velocity`、`acceleration`、`jerk`、`tracking_error`，
  每项七个数，前六个为关节 rad 及其时间导数，最后一个为归一化夹爪开度 0..1。

不能使用仿真 URDF 中的 ±10 rad、1000 rad/s 限制作为真机限制。
核对 TCP、双臂基座、零位、Home 姿态和真实相机视角后才设置 `robot.commissioned: true`。
未填完整时适配器拒绝发运动命令。默认 Home 为六关节零位、夹爪全开，允许按现场修改。

先运行不打开设备的检查：

```bash
"$STATION_PYTHON" -m pear.deploy.station.cli arx_x5 check --config "$STATION_CONFIG"
```

## 相机与运行

station 直接用厂商 SDK 打开三台相机（`robot.cameras.head/left_wrist/right_wrist`，按序列号区分），
取 640×480 RGB 彩色流。某台相机不支持 640×480 彩色时设 `capture_resolution: [848, 480]`，
会整幅缩放到 640×480；倒装的相机设 `rotate_180: true`。相机同一时间只能被一个进程打开，
网页 station 运行时不要再运行 snapshot。相机安装、内参和曝光需要现场对齐。

```bash
"$STATION_PYTHON" -m pear.deploy.station.cli arx_x5 snapshot --config "$STATION_CONFIG"
```

确认工作区清空、机械臂处于静止姿态或已托住、并可操作硬件急停后，在独立终端启动 SDK 控制进程；
此步骤会使能电机，并在当前位置保持：

```bash
ip -details link show can1; ip -details link show can3  # 核对 station.yaml 中左右臂的 can_port
bash examples/deploy/arx_x5/run_controllers.sh
```

控制进程保持运行。第一次 Ctrl+C 只提示；10 秒内再按一次 Ctrl+C 才会切到阻尼并断开，**此时机械臂会下沉，
先托住或让其停在静止姿态**。

标定完成后先执行有监督的小幅动作，再启动网页。网页内先核对 Home 路径，再运行任务。

```bash
"$STATION_PYTHON" -m pear.deploy.station.cli arx_x5 smoke --side left --config "$STATION_CONFIG" --yes
# 再单独验证 right
bash examples/deploy/arx_x5/run_station.sh
```

## 当前实现限制

- IK 是有界的局部数值求解，限制单次关节变化为 0.3 rad；无法求解时整条动作被拒绝。
  真机执行使用受速度/加速度/jerk 限制的关节轨迹，与仿真内部逐步 IK 轨迹不完全相同。
  尚无场景、自碰撞或双臂碰撞规划。
- 夹爪关闭后静止只能报告阻挡，不能证明抓取成功。SDK 负责夹爪力限制。
- 控制进程以七个电机（六关节 + 夹爪）中最旧一条 CAN 反馈的时间戳判断新鲜度；SDK 报告 fault、
  离线关节、电机错误码，或电机温度达到 70 °C 时，station 进入 FAULT，控制进程拒绝新目标。
  故障恢复要求检查机械臂、重启控制进程后重新打开 station。
- station 停止、关闭或进程退出不等于电机断电；独立 SDK 控制进程保持最后目标。软件不替代硬件急停。
- 真机任务由操作员结束，仿真的自动成功判定不适用于真实场景。

## 离线测试

```bash
python -m pytest tests/deploy/test_arx_x5_on_cpu.py tests/envs/test_robodojo_controller_on_cpu.py -q
python -m pytest tests/deploy/test_cloud_recording_on_cpu.py -q
```

测试使用独立几何夹具和模拟 SDK，不打开 CAN、相机或真实机械臂。
云端归档测试使用本机 HTTP 模拟模型，覆盖输入/输出归档、缓存重试、连接中断、
执行回执断线补传、去重和 ARX 任务中的本地动作拒绝，不加载 GPU 模型。
