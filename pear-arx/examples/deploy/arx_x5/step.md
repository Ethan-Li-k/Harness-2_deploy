# ARX X5 双臂 PEAR：启动、关闭、故障处理命令清单

本文只写**每天实际要敲的命令**和**出问题时按什么顺序处理**。安装、标定、配置字段的说明见同目录 `README.md` 和
`~/pear-arx/DEPLOY_TEST.md`。

---

## 0. 终端分工和每个终端都要先做的事

建议开 5 个终端，**机器人电脑上的每个终端都要先执行**：

```bash
cd ~/pear-arx && source ./station.env
```

| 终端 | 在哪台机器 | 运行什么 | 是否一直开着 |
| --- | --- | --- | --- |
| C | 云端服务器 | 模型服务 `run_server_4gpu.sh` | 一直开着 |
| B | 机器人电脑 | SSH 隧道 `ssh_tunnel.sh` | 一直开着 |
| A | 机器人电脑 | 机械臂控制进程 `run_controllers.sh` | 一直开着（**它负责锁住机械臂**） |
| D | 机器人电脑 | 网页 station `run_station.sh` | 一直开着 |
| E | 机器人电脑 | 临时检查命令（curl、`--read`、看日志） | 随用随开 |

> 云端终端 C 不需要 `source station.env`。

### 三条安全规则

1. **硬件急停**放在手边。真正危险时直接拍下急停，机械臂会掉，尽量扶住。
2. **同一时间只能有一个程序控制这两路 CAN。** 朋友的 `bash robodojo/zs/ik_real.sh home`、EVA `node.py`、
   ARX 官方 demo 都会占用 can1/can3，**不能和终端 A 同时运行**。
3. **相机同一时间只能被一个进程打开。** 网页 station（终端 D）运行时，不要再运行 `snapshot`。

---

## 1. 启动流程（每天按顺序执行）

### 第 1 步｜云端：启动模型服务（终端 C）

```bash
cd /mnt/fanke/embodied/VLM_as_policy/pear
git pull                                   # 有新代码时
nvidia-smi                                 # 找四张空闲的卡
export WORK_DIR="$PWD"
export SERVER_PYTHON="$WORK_DIR/envs/verl/bin/python"
export CUDA_VISIBLE_DEVICES=0,1,2,3        # 换成真正空闲的四张卡
export MODEL="$WORK_DIR/models/Qwen3.8-27B-PEAR"
# 量化版：export MODEL="$WORK_DIR/models/Qwen3.8-27B-PEAR-NVFP4"
export CLOUD_RECORD_DIR="$WORK_DIR/runs/cloud_records"
bash examples/models/qwen3_8_27b_pear/deploy/run_server_4gpu.sh
```

等模型加载完成（几分钟），在云端另开终端检查：

```bash
curl --fail http://127.0.0.1:8000/v1/models        # 应看到 qwen3_8_27b
curl --fail http://127.0.0.1:8000/v1/pear/health   # recording、execution_upload 都是 true
```

### 第 2 步｜机器人电脑：SSH 隧道（终端 B）

```bash
cd ~/pear-arx && source ./station.env
bash examples/deploy/arx_x5/ssh_tunnel.sh
```

终端没有输出、停在那里不动，说明隧道已建立。在终端 E 检查：

```bash
cd ~/pear-arx && source ./station.env
curl --fail http://127.0.0.1:18000/v1/models
curl --fail http://127.0.0.1:18000/v1/pear/health
```

✅ 结果和云端一致才继续。

### 第 3 步｜机器人电脑：检查 CAN（终端 E）

```bash
ip -details link show can1     # 左臂
ip -details link show can3     # 右臂
```

✅ 两条都应包含 `state UP`（或 `UP,LOWER_UP`）。

❌ 如果提示 `Device "can1" does not exist`，或状态不是 UP：按厂商方式重新拉起 CAN，任选一种：

```bash
cd ~/Robodojo/ref/repo/ARX5_beta/start_CAN && ./arx_can1 && ./arx_can3
# 或者双击 ~/Robodojo/ref/repo/ARX5_beta/ARX_CAN_doctor，点 can1、can3 旁边的配置按钮
```

然后重新执行上面两条 `ip` 命令确认。

### 第 4 步｜机器人电脑：确认没有别的程序占用 CAN 或相机（终端 E）

```bash
pgrep -af "sdk_controller|arx_x5/node.py|ik_real|dual_arm_demo|single_arm_demo|pear.deploy.station"
```

✅ 没有任何输出才继续。有输出就先关掉那些程序（到它自己的终端按 Ctrl+C）。

### 第 5 步（可选）｜检查三路相机图像（终端 E）

只在换过相机、插拔过 USB 或怀疑相机有问题时做。**终端 D 的网页没有运行时才能做。**

```bash
"$STATION_PYTHON" -m pear.deploy.station.cli arx_x5 snapshot --config "$STATION_CONFIG"
```

打开输出目录（`$RUN/snapshots/` 下最新的文件夹）里的 `head.png`、`left_wrist.png`、`right_wrist.png`，确认画面和左右没有搞反。

### 第 6 步｜启动机械臂控制进程（终端 A）⚠️ 机械臂会使能

**执行前：** 两只手臂停在折叠零位（或用手托住），运动范围内没有人和杂物，急停在手边。

```bash
cd ~/pear-arx && source ./station.env
bash examples/deploy/arx_x5/run_controllers.sh
```

✅ 正常输出大致如下（夹爪边界的 warning 可以忽略）：

```text
[controller] listening on /home/franka/pear-arx/runs/arx_x5/arx_x5_controller.sock
[controller] connecting left arm on can1 (type 0)
[controller] left holds at [92.2, ...] deg, gripper ...
[controller] connecting right arm on can3 (type 0)
[controller] right holds at [-88.2, ...] deg, gripper ...
```

左臂 J1 约 +90°、右臂 J1 约 −90° 是正常的（模型坐标里两臂都朝前）。

**这个终端不要关，也不要随手按 Ctrl+C。** 第一次 Ctrl+C 只打印提示；10 秒内再按一次，机械臂才会切到阻尼并断开（手臂会下沉）。

### 第 7 步｜读一次机械臂状态（终端 E，只读，不会动）

```bash
"$STATION_PYTHON" -m pear.deploy.station.control.robots.arx_x5.sdk_controller --config "$STATION_CONFIG" --read
```

✅ 检查点：

- 左右两臂的 `problems` 都是 `[]`；
- `feedback_age_s` 只有几毫秒，多执行几次会变；
- 温度远低于 65 °C。

> 网页 station（终端 D）已经连上控制进程时，`--read` 会因为“只允许一个连接”而报错，属于正常现象，只在启动网页之前用它。

### 第 8 步（可选）｜配置检查和小幅动作测试（终端 E）

只在改过 `station.yaml`（限位、零位、Home、CAN、相机）之后做。

```bash
"$STATION_PYTHON" -m pear.deploy.station.cli arx_x5 check --config "$STATION_CONFIG"
# ✅ motion_blockers: []

"$STATION_PYTHON" -m pear.deploy.station.cli arx_x5 smoke --side left  --config "$STATION_CONFIG" --yes
# 左臂 J1 小幅转动 0.02 rad 再转回来；确认正常后再测右臂：
"$STATION_PYTHON" -m pear.deploy.station.cli arx_x5 smoke --side right --config "$STATION_CONFIG" --yes
```

方向或幅度不对就**停下来**，不要继续往下启动网页。

### 第 9 步｜启动网页 station（终端 D）

```bash
cd ~/pear-arx && source ./station.env
bash examples/deploy/arx_x5/run_station.sh
```

终端会打印一个**完整的登录 URL**（端口 18800），复制到本机浏览器打开。

> 每次改过 `station.yaml` 或 `station.env`，都要先在终端 D 按 Ctrl+C，重新 `source ./station.env`，再重新运行这条命令，新配置才会生效。

### 第 10 步｜网页里的操作顺序

1. 看三路相机预览是否正常；模型选择 `PEAR`，执行模型连接检查。
2. 点 **Enable Motors**，等状态变为稳定保持。
3. 点 **Home**：先看规划的路径和目标，确认路上不会碰到东西，再点 **Workspace clear — Begin Home**。等到显示 Home complete。
4. 在任务框输入任务（例如 `put this power strip into the basket.`），点 **Send and start** 或按 Enter。
5. 看第一轮的图像、模型输出和实际动作。需要检查时点 **Pause**，没问题再点 **Resume**。
6. 任务完成由你判断：完成后点 Pause，然后结束任务或点 Home 回到零位。

---

## 2. 停止和关机

### 2.1 马上让机械臂停下（机械臂正在动）

| 情况 | 操作 | 结果 |
| --- | --- | --- |
| 动作不对，但没有危险 | 网页点 **STOP MOTION** | 减速停在空中并保持 |
| 只想让模型暂停思考/出动作 | 网页点 **Pause** | 当前动作执行完后不再继续 |
| 要撞人、撞物，来不及 | 拍**硬件急停** | 断电，机械臂会掉，尽量扶住；之后按 3.5「拍了硬件急停之后」恢复 |

STOP MOTION 之后，机械臂停在空中是正常的。要回零就点 **Home**（同样先看路径）。

### 2.2 今天用完，完整关机（按顺序）

1. 网页点 **Pause**，等机械臂稳定。
2. 网页点 **Home** → 看路径 → **Workspace clear — Begin Home**，等 Home complete。
   回不去的话，用手托住两只手臂。
3. 网页点 **Disable Motors**。⚠️ 这时电机**仍然锁住**，不是断电。
4. 终端 D（网页）按 **Ctrl+C**。
5. 终端 A（控制进程）**10 秒内连按两次 Ctrl+C**。机械臂切到阻尼并断开，会轻微下沉；在折叠零位时没有问题。
6. 终端 B（SSH 隧道）按 **Ctrl+C**。
7. 按厂商流程给机械臂断电。
8. 云端终端 C 按 **Ctrl+C**，释放 GPU（不用模型时）。

### 2.3 下次启动

硬件、零位、相机没变时，不需要重新安装或标定，只需：

```text
第 1 步（云端模型）→ 第 2 步（隧道）→ 第 3 步（CAN）→ 第 4 步（查占用）
→ 第 6 步（控制进程）→ 第 7 步（--read）→ 第 9 步（网页）→ 第 10 步（Enable → Home → 任务）
```

---

## 3. 故障处理（按现象查）

**处理任何故障前，先做这两件事：**

1. 机械臂在动 → 先点 **STOP MOTION**（危险时拍急停）。
2. 记下网页和终端里的**原文报错**，再对照下面各节。

### 3.1 网页里出现的提示

#### `Rejected · out of reach` / `IK rejected before motion` / `Requesting a fresh action (1/5)`

- **含义**：模型给的动作在本地 IK 下够不到，**机械臂没有动**，系统会自动让模型重新给一个动作（最多 5 次）。
- **处理**：一般不用管。如果连续 5 次都被拒绝：
  1. 点 **Pause**；
  2. 点 **Home** 回到零位；
  3. 换个说法重新发任务，或者把目标物体放到离机械臂更近的位置。

#### `Home failed`（同时显示 `Motors enabled. Holding between actions.`）

机械臂这时仍锁在原地，没有危险。

1. 在终端 E 查看失败原因：

   ```bash
   cd ~/pear-arx && source ./station.env
   cat "$(ls -t $RUN/tasks/home-failed-*.json | head -1)" | jq .
   ```

2. 看 `error` 字段：
   - `outside commissioned bounds: joint N=..., bounds=[...]`：某个关节当前读数稍微超出了 `station.yaml` 里的限位。
     把这份报错发给 Claude 或维护的人，改 `robot.arms.<left|right>.limits.lower_bounds/upper_bounds` 对应的那一项，
     然后**重启网页**（终端 D：Ctrl+C → `source ./station.env` → `bash examples/deploy/arx_x5/run_station.sh`），
     重新 **Enable Motors → Home**。
   - `timed out` / `tracking error`：关节被卡住或撞到东西。检查有没有碰到桌面、篮子、另一只手臂；
     清掉障碍后再点 Home。
3. 实在回不去：用手托住手臂 → **Disable Motors** → 按 2.2 的第 4、5 步关闭（手臂会下沉，一定要托住）。

#### 模型请求超时（`timed out`）或很久没有输出

1. 终端 E 检查链路：

   ```bash
   curl --fail http://127.0.0.1:18000/v1/pear/health
   ```

2. 不通 → 看终端 B（隧道）是否已经退出，退出了就重新运行 `bash examples/deploy/arx_x5/ssh_tunnel.sh`；
   隧道正常但还是不通 → 看云端终端 C 有没有报错或进程已退出，必要时重做第 1 步。
3. 链路通，只是推理太慢（xhigh 推理可能要几分钟）：`station.env` 里已设 `MODEL_TIMEOUT_S=900`。
   改过它之后要重启网页（终端 D）才生效。

#### `No ARX SDK controller listens on ...; start examples/deploy/arx_x5/run_controllers.sh`

终端 A 的控制进程没有运行。按**第 6 步**启动它，再重启网页（终端 D）。

#### `Another station or smoke test is already connected`

控制进程同一时间只接受一个连接。

```bash
pgrep -af "pear.deploy.station"
```

关掉多余的那个（另一个网页、smoke 测试或 `--read`），只保留一个网页 station。

#### `stale X5 motor feedback` / `X5 hardware fault` / 网页进入 FAULT

可能原因：CAN 断开、电机掉电、电机报错、某关节离线、温度 ≥ 70 °C（达到后会锁定，直到重启控制进程）。

1. 先点 **Recover control** 试一次。如果提示
   `X5 fault recovery requires checking the arms, restarting the SDK controller and the station`，继续往下。
2. **用手托住两只手臂。**
3. 终端 D（网页）按 Ctrl+C。
4. 终端 A（控制进程）10 秒内连按两次 Ctrl+C。
5. 检查硬件：
   - 机械臂电源是否正常、急停是否被拍下；
   - `ip -details link show can1`、`ip -details link show can3` 是否都是 UP（不是就按第 3 步重新拉起）；
   - 温度过高就断电，等 10–20 分钟让电机冷却。
6. 从**第 6 步**重新开始：控制进程 → `--read` → 网页 → Enable Motors → Home。

### 3.2 终端 A（控制进程）里的问题

| 现象 | 处理 |
| --- | --- |
| 启动时报错、连接机械臂失败 | ① 机械臂是否上电、急停是否松开；② 第 3 步 CAN 是否 UP；③ 第 4 步是否有朋友的 `ik_real.sh` / `node.py` 或官方 demo 占着 CAN。处理完再运行一次 `run_controllers.sh` |
| `socket path ... too long` 或 `socket server failed ...; the arms keep holding` | 机械臂仍然锁着。托住手臂，连按两次 Ctrl+C，确认 `$RUN` 路径正常后重新启动 |
| 打印 `motor temperatures (max, C): {...}` | 温度超过 65 °C 的提醒。尽快结束当前任务，Home，按 2.2 关机冷却；到 70 °C 会锁定并拒绝新动作 |
| 不小心按了一次 Ctrl+C | 只是提示，不会有任何动作。**10 秒内不要再按**，等提示过去即可 |
| 打印 `station disconnected; the arms hold their last target` | 网页退出了，机械臂仍锁在最后位置，正常。重新启动网页即可继续 |

### 3.3 网页（终端 D）意外退出或卡死

控制进程仍然锁着机械臂，**手臂不会掉**。

```bash
cd ~/pear-arx && source ./station.env
bash examples/deploy/arx_x5/run_station.sh
```

重新打开新打印的 URL → **Enable Motors** → **Home**（先看路径）→ 继续。

### 3.4 相机问题（预览黑屏、`No fresh camera image`、snapshot 超时）

1. 终端 D 按 Ctrl+C 关闭网页（网页会占用相机）。
2. 确认没有其他程序在用相机：`pgrep -af "realsense|orbbec|snapshot|pear.deploy.station"`。
3. 检查相机 USB 线（必须插在 USB3 口）；必要时拔插一次。
4. 运行第 5 步的 `snapshot`，看是哪一路出问题；序列号写在 `station.yaml` 的 `robot.cameras` 下。
5. 正常后重新运行第 9 步。

### 3.5 拍了硬件急停之后

1. 扶住机械臂，让它停在安全位置。
2. 终端 D（网页）按 Ctrl+C。
3. 终端 A（控制进程）10 秒内连按两次 Ctrl+C。
4. 确认现场安全后松开急停，按厂商流程重新上电。
5. 从**第 3 步（CAN）**重新开始：CAN → 查占用 → 控制进程 → `--read` → 网页 → Enable Motors → Home。

### 3.6 想用朋友的 `ik_real.sh home` 回零

它和 PEAR 使用同一套 CAN，**必须先完全关掉 PEAR 的控制进程**：

1. 托住机械臂，网页 **Disable Motors**，终端 D 按 Ctrl+C。
2. 终端 A 连按两次 Ctrl+C。
3. 运行 `pgrep -af sdk_controller`，确认没有输出。
4. 再按朋友的方法运行 `bash robodojo/zs/ik_real.sh home`。
5. 回到 PEAR 前，先把朋友的程序完全关掉，再从**第 4 步**开始。

---

## 4. 日志和记录在哪里

| 内容 | 路径 |
| --- | --- |
| 每个任务的本地记录 | `~/pear-arx/runs/arx_x5/tasks/<task_id>/` |
| 模型的推理过程、动作、执行结果 | 上面目录里的 `events.jsonl`（`reasoning_delta`、`model_output`、`action`、`execution`） |
| 每一轮的输入图像、状态、模型输出、执行结果 | `<轮次>-head.jpg`、`-left_wrist.jpg`、`-right_wrist.jpg`、`-observation.json`、`-output.json`、`-result.json` |
| Home 的规划、成功、失败记录 | `~/pear-arx/runs/arx_x5/tasks/home-plan-*.json`、`home-*.json`、`home-failed-*.json` |
| 相机快照 | `~/pear-arx/runs/arx_x5/snapshots/` |
| 云端记录 | `/mnt/fanke/embodied/VLM_as_policy/pear/runs/cloud_records/tasks/<task_id>/` |

常用查看命令（终端 E）：

```bash
cd ~/pear-arx && source ./station.env
ls -td $RUN/tasks/*/ | head -3                                     # 最近 3 个任务目录
cat "$(ls -t $RUN/tasks/home-failed-*.json | head -1)" | jq .      # 最近一次 Home 失败原因
grep execution "$(ls -td $RUN/tasks/*/ | head -1)events.jsonl" | tail -3   # 最近任务最后几次执行结果
```

如果断网导致执行回执没有传到云端，退出网页后保持隧道和云端服务可用，手动补传：

```bash
"$STATION_PYTHON" -m pear.deploy.station.records.cloud_upload --tasks-dir "$RUN/tasks" --once
```
