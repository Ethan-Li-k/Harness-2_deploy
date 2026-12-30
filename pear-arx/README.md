<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/pear_logo_dark.png">
    <img alt="PEAR" src="docs/assets/pear_logo_light.png" width="360">
  </picture>
</p>

<h3 align="center">
a Post-training Engine for Agentic Robotics
</h3>

<p align="center">
| <a href="https://mit-han-lab.github.io/pear-blog/"><b>Blog</b></a> | <a href="https://mit-han-lab.github.io/pear-blog/paper.pdf"><b>Paper</b></a> | <a href="https://huggingface.co/collections/mit-han-lab/pear"><b>Model</b></a> | <a href="docs/README.md"><b>Documentation</b></a> |
</p>

---

## 本分支能做什么

本仓库基于上游 PEAR，增加了独立 LIBERO rollout、Qwen3-VL 实验入口、逐步轨迹日志和 PEAR Long2Short RL。
源码、配置、任务清单和测试随 Git 保存；模型权重、数据集、安装环境和运行结果需要另行准备。
下载入口见 [LIBERO 数据及模型下载](docs/getting_started/rollout.md#下载-libero-与模型)，
27B 的三个思考档位及关闭思考脚本见[思考强度对照](experiments/model_rl/README.md#27b-思考强度对照)。

| 需求 | 当前入口与范围 |
| --- | --- |
| 查看 ARX X5 真机运行记录 | [克隆项目并下载 Release](#克隆项目并下载-release) · [真机部署指南](examples/deploy/arx_x5/README.md) |
| 原始 Qwen3.8-27B 测 LIBERO | `scripts/exps/run_rollout_qwen3_8_27b_4gpu.sh`；4×RTX 5090、TP4，已有真实 episode 记录 |
| Qwen3-VL-8B / RoboBrain2.5-8B-NV 测 LIBERO | `experiments/model_rl/scripts/rollout.sh`；单卡起步，另有 8 卡和提示词对照脚本 |
| 查看模型思考、答案、观察图像和任务成败 | 独立评测默认保存逐 episode / 逐决策日志，见 [LOGGING.md](experiments/model_rl/LOGGING.md) |
| RL 训练、恢复、导出与比较 | 已有 Stage 1 实验入口；硬件配置、采样约束和验证范围见[实验说明](experiments/model_rl/README.md) |
| 已训练 PEAR 27B 的 CoT 压缩 | [下方训练启动指南](#pear-long2short-rl训练启动与路径配置)：原生训练、固定100条评测、JSONL/CSV/TensorBoard；GPU smoke 尚待执行 |
| API rollout、按轮切换思考强度与轨迹回放 | [API评测](experiments/model_rl/API_ROLLOUT.md)、[思考强度消融](experiments/model_rl/THINKING_ABLATION.md)、[日志与回放](experiments/model_rl/LOGGING.md) |
| RoboDojo / 其他新模型 | 已有核心仿真接口及候选模型说明；需要额外运行时或模型适配，详见[兼容性指南](docs/getting_started/rollout.md) |

### ARX X5 真机运行记录

2026 年 12 月 1 日至 2 日的备份包含 12 次任务、52 个视频，以及各轮相机图像、模型输出和动作回执。
这些数据单独存放在 [GitHub Release](https://github.com/VankouF/pear/releases/tag/arx-x5-runs-20261201-20261202)，
克隆仓库不会下载。离线查看无需启动 Station、连接机械臂或加载模型。

#### 克隆项目并下载 Release

`git clone` 只获取代码和版本历史。下面的命令会先克隆 ARX X5 部署分支，再用 [GitHub CLI](https://cli.github.com/manual/gh_release_download)
下载指定 Release 的 3 个分卷和 2 个校验文件。需要安装 Git 和 `gh`，并有 `VankouF/pear` 私有仓库的读取权限。
备份下载量约 5.16 GB，保留分卷、合并后的 TAR 和解压目录共需约 16 GB 空间。

**首次克隆**时，在希望存放项目的父目录执行整段命令。请确保 `pear-arx-replay` 目录尚不存在。
如果 `gh` 未登录，命令会在子 Shell 内复用本次 HTTPS 克隆的 [Git 凭据](https://git-scm.com/docs/git-credential)，
通过 [`GH_TOKEN`](https://cli.github.com/manual/gh_help_environment) 传给 `gh`，无需另开浏览器。

```bash
(
  set +x
  set -eu
  unset GIT_DIR GIT_WORK_TREE
  command -v gh >/dev/null || { echo "请先安装 GitHub CLI（gh）"; exit 1; }
  git -c credential.helper='cache --timeout=3600' clone --single-branch \
    --branch pear_with_arx5_all_logs_deploy https://github.com/VankouF/pear.git pear-arx-replay
  cd pear-arx-replay
  mkdir -p runs/backups/arx-x5-20261202
  if ! gh auth status --hostname github.com >/dev/null 2>&1; then
    GH_TOKEN=$(printf 'url=https://github.com/VankouF/pear.git\n\n' |
      GIT_TERMINAL_PROMPT=0 git -c credential.helper=cache credential fill |
      sed -n 's/^password=//p')
    : "${GH_TOKEN:?未找到 HTTPS 凭据，请登录 gh 后按下方步骤单独下载}"
    export GH_TOKEN
  fi
  gh release download arx-x5-runs-20261201-20261202 --repo VankouF/pear \
    --dir runs/backups/arx-x5-20261202 --skip-existing
)
```

下载成功后执行 `cd pear-arx-replay`，直接跳到[校验并解压](#校验并解压)。
如果仅需代码，执行上面的 `git clone` 命令即可。

**已有仓库或下载中断**时，无需再次克隆。进入部署分支的仓库根目录，用已登录的 `gh` 补齐缺少的附件。

```bash
mkdir -p runs/backups/arx-x5-20261202
gh release download arx-x5-runs-20261201-20261202 --repo VankouF/pear \
  --dir runs/backups/arx-x5-20261202 --skip-existing
```

也可以从 Release 页的 **Assets** 下载 `.tar.part-00`、`.tar.part-01`、`.tar.part-02`、`SHA256SUMS` 和 `.tar.sha256`，
保留原文件名并放到同一目录 `runs/backups/arx-x5-20261202/`。跳过 GitHub 自动生成的两个 Source code 压缩包。

#### 校验并解压

在仓库根目录用 Bash 执行整段命令。先校验三个分卷，再按编号合并，并用仓库中的
[SHA-256 文件](arx_x5_runs_2026-12-01_2026-12-02.tar.sha256) 复核整包。数据解压到备份目录内，保留现有的 `runs/arx_x5/`。

```bash
(
  set -eu
  root="$PWD"
  archive=arx_x5_runs_2026-12-01_2026-12-02.tar
  cd runs/backups/arx-x5-20261202
  sha256sum -c SHA256SUMS
  cat "$archive".part-00 "$archive".part-01 "$archive".part-02 > "$archive"
  cmp "$archive.sha256" "$root/$archive.sha256"
  sha256sum -c "$root/$archive.sha256"
  tar --no-same-owner --keep-old-files -xf "$archive"
)
```

校验失败时命令会停止。移走报错的附件后重新下载，`--skip-existing` 会跳过已存在的文件。
若已解压过，直接查看已有记录即可，`--keep-old-files` 会拒绝覆盖同名文件。

#### 查看回放

以插钥匙任务为例，在仓库根目录执行以下命令，先读任务指令，再用视频播放器打开列出的 MP4。

```bash
tasks=runs/backups/arx-x5-20261202/runs/arx_x5/tasks
task="$tasks/11dd37b2eb9e4f00bade06902e39e921"
cat "$task/task.json"
ls "$task/recordings/001/"*.mp4
python3 -m json.tool "$task/e03c8e4c8917-result.json"
```

- `full.mp4` 是综合回放，`head.mp4`、`left_wrist.mp4` 和 `right_wrist.mp4` 分别对应头部、左腕和右腕相机。
- 按 `events.jsonl` 中的 `turn_number` 和 `attempt` 查找各轮记录。例如第 2 轮的文件前缀为 `e03c8e4c8917`，
  对照 `-observation.json`、`-output.json` 和 `-result.json` 即可比较观测、模型指令和实际反馈。中断的轮次可能缺少输出或回执。
- 回执中的 `reached` 仅表示该轮控制目标是否到达。判断钥匙是否插入等任务结果，还需查看视频。

### 拿到仓库后，先测 LIBERO

从本仓库根目录执行。新机器需要 Linux、支持 CUDA 13 的 NVIDIA 驱动以及安装所需网络；
27B 的以下入口需要分配四张 GPU。`WORK_DIR` 存放下载和安装产物，可以设为仓库目录或外部数据盘。
不要在已有实验正在使用环境时重装；当前机器已经安装完成时直接从第二步开始。

```bash
export WORK_DIR="${WORK_DIR:-$PWD}"

# 1. 仅首次安装：模型、LIBERO 资产/状态、Mesa、Python 环境、patched veRL/vLLM 与检查。
bash scripts/install.sh libero_run

# 可选的离线 demonstration（在线 rollout 不需要；场景资产已由上面的安装准备）。
# bash scripts/download_libero_datasets.sh all

# 2. 检查依赖与模型，打印运行目录。查看其中 preflight.json 的 errors 是否为空。
# dry-run 本身不启动推理，退出码为 0 也不表示预检无错误。
bash scripts/exps/run_rollout_qwen3_8_27b_4gpu.sh --dry-run

# 3. 一条完整 episode。脚本使用分配的 GPU，并自动启动本地 Ray。
PEAR_SAVE_TRAJECTORIES=1 \
EPISODES_FILE="$PWD/experiments/model_rl/episodes/libero_smoke.json" \
RUN_DIR="$PWD/runs/model_rollout/smoke_$(date -u +%Y%m%dT%H%M%S)" \
  bash scripts/exps/run_rollout_qwen3_8_27b_4gpu.sh

# 4. 单任务闭环通过后，全量四套件、2000 条 episode。
PEAR_SAVE_TRAJECTORIES=1 \
RUN_DIR="$PWD/runs/model_rollout/libero_all_$(date -u +%Y%m%dT%H%M%S)" \
  bash scripts/exps/run_rollout_qwen3_8_27b_4gpu.sh
```

如需手动选卡，在第 2–4 步的命令前设置 `CUDA_VISIBLE_DEVICES`，以实际分配为准。
模型默认在 `$WORK_DIR/models/Qwen3.8-27B`，可以通过 `MODEL_DIR` 指定其他本地位置。
单任务仍保留完整思考预算，可能耗时较长；任务失败也可以是一条正常完成的测量。

运行目录记为 `RUN`：先看 `status.json`、`summary.json` 是否完整，再看 `results.csv` 的成功率。
逐任务结果在 `$RUN/sim/episodes.csv`；每步的图像、思考、答案和动作在 `$RUN/sim/episodes/<uid>/`。
克隆仓库不会带回这些结果；已有任务也不会自动加载更新后的日志代码。

## PEAR Long2Short RL：训练启动与路径配置

入口是 `bash experiments/long2short/train.sh`。本实验从**已经训练好的 PEAR checkpoint**继续RL，按整个episode的CoT token总数施加成功条件长度奖励。默认从 **LIBERO＋RoboDojo 混训后的 `models/Qwen3.8-27B-PEAR`** 开始，继续联合效率训练。固定评测 **LIBERO 60＋RoboDojo 40，共100条**，每次复用。

代码和CPU/真实TransferQueue测试已完成，**尚未验证真实GPU actor更新的端到端运行**。现有训练硬件配方为 `GPU=h100`（每节点8卡）或 `GPU=gb300`（每节点4卡），trainer与rollout使用分开的资源池。RTX 5090已有推理/评测入口，但本版尚无5090训练配方及单机分卡配置；不能把 `GPU=gb300` 当作5090适配。

### 模型、数据、环境放在哪里

从仓库根目录操作，区分两种路径：仓库保存源码和固定case清单；`WORK_DIR`保存安装环境、模型及仿真资产。它们可以是同一目录，也可以分开。在多机训练时，各节点须能按相同绝对路径访问源码、WORK_DIR、模型和RUN；GPU/JIT缓存放各节点自己的 `LOCAL_DIR`。

例如，本地已有布局如下：

```text
/mnt/fanke/embodied/VLM_as_policy/pear/           # 仓库；本例同时作为 WORK_DIR
  models/Qwen3.8-27B-PEAR/                     # 已训练 PEAR 的 HF 格式权重
  envs/verl/                                   # RL / Ray / vLLM Python 环境
  envs/libero/                                 # LIBERO Python 环境
  envs/libero/etc/libero/config.yaml            # 场景、初始状态、资产路径配置
  envs/robodojo/                               # 仿真节点 Ray 环境
  robodojo_runtime/RoboDojo/                   # RoboDojo checkout、XPolicyLab、任务配置及资产
  robodojo_runtime/kit_exts/                   # 匹配 Isaac 运行时的扩展
  envs/mesa/                                   # LIBERO CPU 渲染依赖
  src/LIBERO/libero/libero/
    assets/                                   # 仿真资产
    bddl_files/                               # 任务定义
    init_files/                               # 初始状态
  datasets/libero/                             # 可选 HDF5 demonstrations；本次在线 RL 不依赖
  pear/envs/libero/configs/libero_all.json      # 全量2000个训练case
  pear/envs/robodojo/configs/pickup_align_all.json # 全量328个训练case，训练读取6次
  experiments/long2short/episodes/
    joint_eval_libero60.json                  # LIBERO固定60条
    joint_eval_robodojo40.json                # RoboDojo固定40条
    joint_eval100_manifest.json              # 两类环境身份、历史分层与来源哈希
  runs/long2short/<实验名>/                     # 输出，不进 Git
```

模型默认读取 `$WORK_DIR/models/Qwen3.8-27B-PEAR`，可通过 **`MODEL`** 覆盖，脚本将其传给 `actor_rollout_ref.model.path`。Long2Short不使用其他rollout脚本的 `MODEL_DIR` 变量，也不会自动寻找最新权重：

```bash
export WORK_DIR=/mnt/fanke/embodied/VLM_as_policy/pear
export MODEL="$WORK_DIR/models/Qwen3.8-27B-PEAR"
```

`MODEL`可以指向其他位置，但必须是**未量化的、完整Hugging Face格式PEAR模型目录**，包括实际权重分片、`config.json`、`tokenizer.json`、`tokenizer_config.json`、`chat_template.jinja`及该模型的processor配置。目录名不决定模型身份；应核对其中实际权重。不要将veRL的 `global_step_*/actor` 分片目录直接当作MODEL。若只有训练checkpoint，先导出：

```bash
# 替换父实验路径和具体 step，目标目录使用新路径。
bash scripts/export_checkpoint.sh \
  /absolute/path/to/parent_run/ckpt/global_step_225 \
  "$WORK_DIR/models/PEAR-parent-export"
export MODEL="$WORK_DIR/models/PEAR-parent-export"
```

已有导出权重也可复制到 `models/` 后直接指定。`scripts/download_model.sh`默认下载的是基础 **Qwen3.8-27B**，不是PEAR混训模型；运行安装脚本不能代替准备本实验的父模型。

新机器首次安装可执行 `WORK_DIR=... bash scripts/install.sh libero_run`（详见[安装说明](docs/getting_started/installation.md)），它准备基础模型、环境、LIBERO场景/状态和Mesa。已有可用环境时不用重装。安装器生成的 `$WORK_DIR/envs/libero/etc/libero/config.yaml` 包含 `assets`、`bddl_files`、`init_states` 等绝对路径；移动安装目录后须核对这些路径。只有离线模仿学习等任务才需要另外下载HDF5 demonstrations。

训练/评测清单默认读取仓库中的JSON，不需要复制到 `datasets/`：

| 用途 | 文件 | 内容 |
| --- | --- | --- |
| LIBERO训练 | `pear/envs/libero/configs/libero_all.json` | 四套40 tasks × trials 0–49，共2000 cases，包含Long |
| RoboDojo训练 | `pear/envs/robodojo/configs/pickup_align_all.json` | pickup/align共328 cases，重复6次形成1968行 |
| 周期验证 | `joint_eval_libero60.json` / `joint_eval_robodojo40.json`（`experiments/long2short/episodes/`目录） | LIBERO每suite15条、覆盖全部40 tasks；RoboDojo每task20条 |
| 验证来源与分层 | `joint_eval100_manifest.json`（同目录） | 历史42＋28成功、18＋12失败；不能当作混训父模型实测基线 |

按用户决定直接恢复Stage3全量训练：2000条LIBERO＋328条RoboDojo重复6次，共3968行、2328个唯一case，名义比例2000:1968（50.4%:49.6%）。DAPO、环境并发和轨迹耗时会改变实际入训占比，日志分别记录sampled/judged/consumed。原LIBERO100清单保留作存档。

固定100条全部属于训练候选，是训练场景上的能力保持与压缩诊断，不是独立留出集。每次评测复用原来的60＋40及历史分层，不按新模型结果重选。旧 `train_libero/train_robodojo/test_libero/test_robodojo.json` 仅存档，不被当前入口读取；旧测试case也已包含在全量训练中。

本版数据协议为 `stage3_full_train_eval_overlap_v1`，run manifest与dry-run会显示 `train_eval_overlap_cases=100`。如果已经启动过旧留出方案，需使用新RUN开始，不能在原RUN中混入全量数据。

### 先做配置检查，再启动 Ray

以下是 **三台H100机器、每台8卡** 的配置示例：一台trainer、一台rollout、一台专用RoboDojo simulator；不适用于单机5090直接照搬。GB300对应每节点4卡，需按实际集群选择。H100配方默认每个replica使用700 GB LMCache host tier，主机内存和依赖须匹配。

在仓库根目录，先设置实际路径：

```bash
export WORK_DIR="${WORK_DIR:-$PWD}"
export MODEL="$WORK_DIR/models/Qwen3.8-27B-PEAR"
export GPU=h100
export TRAINER_NNODES=1
export ROLLOUT_NNODES=1
export SIM_NNODES=1
export RUN="$WORK_DIR/runs/long2short/smoke_b4_n8"

# 只检查配置/数据身份，不启动Ray、模型或仿真，也不验证GPU显存是否够用。
DRY_RUN=1 BATCH=4 N=8 STEPS=2 EVAL_EVERY=1 \
  bash experiments/long2short/train.sh
```

如果尚无匹配的Ray集群，在各节点分别启动；已有集群时不要重复启动。这三个进程常驻各自终端：

```bash
# trainer 节点，终端A：先 cd 到仓库根目录，设置相同的 WORK_DIR。
export WORK_DIR=/absolute/path/to/work_dir
bash scripts/start_ray_node.sh trainer
```

```bash
# rollout 节点，终端B：设置相同的 WORK_DIR，替换实际 head 地址。
export WORK_DIR=/absolute/path/to/work_dir
bash scripts/start_ray_node.sh rollout <HEAD_IP>:6379
```

```bash
# RoboDojo 节点，终端C：在已准备好的 Isaac 容器/运行环境中执行。
export WORK_DIR=/absolute/path/to/work_dir
export SIM_RUNTIME_DIR="$WORK_DIR/robodojo_runtime"
bash scripts/start_ray_node.sh robodojo <HEAD_IP>:6379
```

`SIM_NNODES`是额外仿真节点数；脚本按节点GPU数设置 `ROBODOJO_SERVER_N`，每GPU一个server，H100默认8 Apps、GB300默认24 Apps，可用 `ROBODOJO_APPS_PER_GPU`覆盖。沿用Stage3的 `ROBODOJO_RESPONSE_BUDGET=160000`，LIBERO为256000。三类GPU都计入分配GPU-hours。仿真资产与Isaac运行时需要预先准备，`scripts/install.sh robodojo`不会自动安装完整Isaac/RoboDojo，细节见 [运行环境说明](docs/getting_started/rollout.md#robodojo资产之外的准备)。

节点脚本登记 `trainer` / `rollout` GPU资源、`libero` CPU仿真资源和 `robodojo` GPU仿真资源。模型运行环境默认是 `$WORK_DIR/envs/verl`，可通过 `VERL_ENV` 覆盖；LIBERO/Mesa仍使用上述WORK_DIR布局。

### GPU smoke 与正式训练

在head的另一个终端保留前面设置的路径和硬件变量，确认RUN为新的smoke目录：

```bash
export RAY_ADDRESS=auto
BATCH=4 N=8 STEPS=2 EVAL_EVERY=1 ALPHA=0.05 \
  bash experiments/long2short/train.sh
```

smoke执行2次更新、64个过滤后入训episode；在step0/1/2各评测固定100条，共300个评测episode。DAPO淘汰和重试会增加实际生成量；smoke仍保留原始长上下文预算，因此不是几秒钟的空跑。应确认两次非零有限梯度更新、三次完整评测的 `commit.json`、checkpoint保存及权重版本/token计数校验通过，再开始正式实验。

正式训练换新RUN，从相同父模型重新开始；不要把smoke的优化器状态接到正式对照中：

```bash
export RUN="$WORK_DIR/runs/long2short/C_alpha005"
BATCH=128 N=8 STEPS=500 UPDATE_CAP=500 EVAL_EVERY=10 ALPHA=0.05 \
  bash experiments/long2short/train.sh
```

`ALPHA=0`是继续成功奖励RL的对照B，`.05`为C，`.1`为D，各用独立RUN。默认上限500个actor update，可观察曲线手动停训；50/100步作为阶段观察点。每个update实际入训128×8条episode，每10步复用固定100条验证，step0及正常结束的最后一步也评测。三组对比应使用相同步数或相同入训量。

还有独立成本上限：48小时、512,000次训练session派发、10B个已记录训练生成tokens；任何一项先触发都可能提前结束。512,000仅相当于500步的最低入训量，存在DAPO过滤时通常不能跑满500步。若需更长运行，须在**首次启动前**按资源预算追加Hydra覆盖，例如 `long2short.budget.max_wall_seconds=604800` 将时间设为7天；attempt/token上限也需相应规划。不要在既有RUN中修改冻结的协议预算。

### 查看结果、停止与恢复

```bash
tail -f "$RUN/summary.log"
"$WORK_DIR/envs/verl/bin/tensorboard" --logdir "$RUN/tensorboard"

# 从已提交的评测数字重建CSV和独立TensorBoard；使用新的输出目录。
PYTHONPATH=.:3rdparty/verl/src "$WORK_DIR/envs/verl/bin/python" \
  -m pear.experiments.long2short.report \
  --run "$RUN" --output "$RUN/reports/rebuilt" --tensorboard
```

重点分别看LIBERO/RoboDojo、suite/task成功率、episode CoT均值/P95、每轮CoT、交互轮数，以及相对step0的共同成功案例长度变化。原始数字在 `raw/*.jsonl`，每步统计在 `metrics/`，固定评测在 `evaluations/step_*/`；JSONL、CSV、TensorBoard共用聚合口径。完整字段见 [Long2Short运行文档](experiments/long2short/README.md)。

best需同时满足整体、LIBERO和RoboDojo成功率各自不低于新测step0超过2个百分点，再比较整体平均CoT。RoboDojo40条中一次失败就占2.5个百分点，因此这个规则对RoboDojo实际要求成功数不下降。它只是描述性选模规则，不能证明统计非劣。

每步保存checkpoint，保留最近2个、当前best及25/50/100里程碑。人工停止前尽量等待当前评测发布和checkpoint保存完成；当前没有“完成本步后退出”的专用停止按钮，中断不会额外保存半步更新。恢复时以相同环境、模型、配置和RUN重新执行同一启动命令，默认从最近完整checkpoint续训；已完成的同step评测校验后复用，未完成的补缺case。**恢复已有RUN时，加载该RUN最新checkpoint；新RUN才从MODEL指定的父模型开始。**

模型、数据、代码、依赖或重要配置变化会拒绝混写，应新建RUN。Git不携带权重、安装环境、checkpoint和运行输出；`docs/model_compare_analysis/`仅保存分析说明及小型case清单，逐轮图片/原始轨迹附件保留本地，克隆后其附件链接可能不可用。

### 应该读哪些文件

1. 本 README：能力范围和首次 LIBERO 测试顺序。
2. [安装说明](docs/getting_started/installation.md)：新机器的依赖、安装目标与故障排查起点。
3. [rollout 指南](docs/getting_started/rollout.md)：代码分层、模型版本、LIBERO / RoboDojo 和 Git 保存范围。
4. [日志指南](experiments/model_rl/LOGGING.md)：27B / 8B 命令、输出目录及每个字段的含义。
5. [实验说明](experiments/model_rl/README.md)：8B、8 卡、提示词对照和后续 RL；首次跑 27B 可暂时跳过。
6. [Long2Short运行文档](experiments/long2short/README.md)：固定100条评测、reward/日志实现、成本预算、恢复与测试。

## About

PEAR is a post-training engine for agentic robotics: it trains reasoning models to natively use robots, with
reinforcement learning in simulation.

PEAR is the training infrastructure behind
[Training Reasoning Models in Simulation to Natively Use Real Robots](https://mit-han-lab.github.io/pear-blog/), where
an open 27B reasoning model learns to use real robots entirely in simulation, with zero demonstrations.

PEAR trains with:

- Fully asynchronous RL on [veRL](https://github.com/volcengine/verl)
- GRPO, dynamic sampling, and Score Centering
- FSDP and sequence parallelism for long-context training
- Memory-efficient training with gradient checkpointing and activation offloading
- Prefix caching across rounds, with [LMCache](https://github.com/LMCache/LMCache) offloading the KV cache to CPU
  memory
- Optimized kernels for H100, H200 and GB300
- Simulators on the same Ray cluster: MuJoCo on CPUs, Isaac Sim on GPUs

PEAR evaluates with:

- Robotic benchmarks: LIBERO, LIBERO-Plus, LIBERO-Pro, RoboDojo and RoboLab-120
- General benchmarks: nine reasoning, coding and vision benchmarks through [EvalScope](https://github.com/modelscope/evalscope)

PEAR deploys with:

- A [model server](examples/models/qwen3_8_27b_pear/deploy/README.md): vLLM server on one RTX 5090 or GB300, with decode megakernels
- A [robot station](examples/models/qwen3_8_27b_pear/deploy/README.md#drive-a-robot): the agent loop that drives a YAM or an SO-101 robot

## Getting Started

For ARX X5 recordings, follow [克隆项目并下载 Release](#克隆项目并下载-release) to clone the deployment branch and fetch the backup.

Install PEAR and everything a LIBERO run needs, on a GPU node:

```bash
git clone https://github.com/VankouF/pear.git && cd pear
export WORK_DIR=<a directory every node sees>   # the model, the environments and the runs go here
bash scripts/install.sh libero_run              # installs the model, LIBERO and the training environment
```

Then start a Ray cluster and launch your first run:

- [Installation](docs/getting_started/installation.md)
- [Quick Start](docs/getting_started/quickstart.md)
- [Standalone rollout and model compatibility](docs/getting_started/rollout.md)
- [Rollout commands and logs: reasoning, answers, camera images and task outcomes](experiments/model_rl/LOGGING.md)
- [Single-checkpoint rollout and RL experiments](experiments/model_rl/README.md)
- [Recipes](examples/README.md)

## Supported Models

| Model | Recipes |
| --- | --- |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | [train](examples/models/qwen3_8_27b_pear/train), [deploy](examples/models/qwen3_8_27b_pear/deploy) |

## Supported Environments

| Environment | Robot | Simulator | Used for |
| --- | --- | --- | --- |
| [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) | Franka | MuJoCo | training, evaluation |
| [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) | Franka | MuJoCo | evaluation |
| [LIBERO-Pro](https://github.com/Zxy-MLlab/LIBERO-PRO) | Franka | MuJoCo | evaluation |
| [RoboDojo](https://arxiv.org/abs/2607.04434) | dual-arm ARX | Isaac Sim | training, evaluation |
| [RoboLab-120](https://github.com/NVlabs/RoboLab) | Franka with a Robotiq gripper | Isaac Sim | evaluation |

## Supported Embodiments for Deployment

| Robot | Arms | Used for |
| --- | --- | --- |
| [YAM](https://github.com/i2rt-robotics/i2rt) | two, with grippers | deployment |
| [SO-101](https://github.com/TheRobotStudio/SO-ARM100) | one, with a gripper | deployment |

## Supported Hardware

| Platform | Hardware |
| --- | --- |
| NVIDIA Blackwell | GB300, RTX 5090 (the model server) |
| NVIDIA Hopper | H100, H200 |

## Acknowledgment

PEAR is built upon [veRL](https://github.com/volcengine/verl) and [LMCache](https://github.com/LMCache/LMCache), and
uses [vLLM](https://github.com/vllm-project/vllm), and [Ray](https://github.com/ray-project/ray).
