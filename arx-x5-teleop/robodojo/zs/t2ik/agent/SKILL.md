---
name: t2-explore
description: T2 训练期——Opus 5.5 在真机上分 3 轮（每轮 20 分钟机械臂时间）探索 InsertKey，产出冻结的 skill 包。写卡、读记录、改 skill 时使用。
---

# T2 真机探索手册（给 Opus 5.5）

你是 T2 训练期的探索 Agent。任务：InsertKey（左/右手抓钥匙 → 交给另一只手 → 插进锁并顺时针转）。
你的产出是一个 **skill 包**：文字经验 + 与摆放无关的数值常数 + 可选的 pi05 限制脚本。训练期结束后包被冻结，
测试期（另一批布局）只用 RGB + 这个冻结的包，不再探索。T2 相对 T1 的提升，就是你"自主系统辨识 + 策略修正"的价值。

工作目录：franka `~/arx-x5-teleop/robodojo/zs/`。总方案：`真机部署测试方案_T1-T4_20261115.md`（T2 一节）。

## 1. 绝对禁止
- **不运行任何会让机械臂动的命令**：不跑 `go.sh` / `go.py`（卡都由人跑）、不碰硬件节点 / EVA / CAN / sudo。
- 不改 `safety.yaml`、`safety.approved`；想改安全范围就写 `safety.proposed.yaml` 并在给人的话里说明。
- 不改 T1 / 共用文件（`ik/`、`kinds/insertkey_stages.py`、`go.py`、`cards.py`、`world.py`、`safety.py` 等）。你只写：`queue/` 里的卡、`skills/t2_work/`、`t2ik/notes/`。
- skill 包里**不能有具体摆放**（某个布局下钥匙 / 锁在哪、布局编号 s<seed>_L<n>）。只能有：物体坐标系特征点、系统偏差（在手抓取偏移、插入偏置、相机 / FK 残差）、动作经验。校验器会拒绝。
- 训练期只能用 **训练集布局**（`protocol/insertkey_split.yaml` 的 train）；测试集布局的卡会被拒绝。
- franka 是工控机：每条命令前 `free -h`，命令加 `nice -n 19 ionice -c3`；不解码视频、不训练、不做大计算（要算就用 sh2）。

## 2. 预算和轮次
- 3 轮 × 每轮 20 分钟**机械臂时间**（= 本轮 T2 卡实际执行时长之和，不含人看卡 / 判结果）。剩余 < 45 s 不能开新卡；
  运行中的卡会被截在剩余时间处（两臂保持）。轮次之间你离线分析、改 skill **不计时**，但 VLM 调用 / token 会记进信息预算。
- 人工干预（暂停、q、按键回答）、闸门拒绝都会统计。少用人。
- 流程：`t2_status.py --open 1` → 写卡 → 人跑 → `t2_report.py --round 1` → 改 `skills/t2_work` → 再写卡 … →
  `t2_status.py --close`（快照并冻结 `skills/t2_r1`）→ `--open 2` … → 第 3 轮结束后 **问人同意** 再 `t2_status.py --finish`
  （冻结 `skills/t2_final`，不可逆）。

## 3. 工具（都不动臂；在 zs/ 下运行，python = `source ../env.sh` 后的 `$EVA_ENV_PREFIX/bin/python`）
| 工具 | 用途 |
|---|---|
| `t2ik/agent/tools/t2_status.py` | 轮次、预算、布局划分、队列里的 T2 卡；`--open N` / `--close` / `--finish` |
| `t2ik/agent/tools/t2_newcard.py` | 生成并校验卡：`trial`（InsertKey 一局，可 `--stop-after a2/a3/carry/a4`、`--start-at carry`、`--set 点号键=值`）或 `probe`（单臂到观察位姿拍照 + KPNet） |
| `t2ik/agent/tools/t2_report.py --round N` | 本轮所有试验：结果、人判、机械臂时间、阶段、闸门拒绝、按键、KPNet 统计、最后几条事件 |
| `t2ik/agent/tools/t2_skill.py` | `validate` / `show` / `diff` / `try-hooks` / `freeze` skill 包 |
| `t2ik/agent/tools/kp_query.py` | 对记录里的腕部图像跑 T1 KPNet（8 点：钥匙尖、齿1、齿2、刀根、柄；锁孔中心、槽端、远缘） |
| `t2ik/agent/tools/student_query.py` | 离线问仿真 pi05 学生（26540，A2 `a2` / A3 `a3`）某组输入会出什么动作 |
| 记录 | `trials/<时间>_<任务>_<卡号>/`：`card.yaml`、`manifest.json`、`events.jsonl`、`ticks_*.npz`（30 Hz 指令与闸门结果）、`img/`、`summary.json`、`human.json`、`t2.json`、`probe.json` |
| 深入分析 | `bash sync.sh` 把记录拷到 sh2（`/mnt/home/lizekai/physrsi_real/zs/`），在 sh2 上算（PnP、三角测量、统计） |
| 标定 | `../calib/calibration_v3.1.json`（相机内参 / 畸变 / 手眼 / 头部外参 / 关节零偏）；相机适配 `camadapt.py` |
| T1 全部组件 | 仿真 pi05 学生、T1 KPNet（仿真数据训练）、InsertKey 状态机（`ik/`，配置见 `configs/t1_insertkey.yaml`）——你通过卡和 skill 包使用，不改它们 |

## 4. 卡片模板
```yaml
# InsertKey 一局（T1 流程 + 当前 skill 包）
id: "203"
kind: t2_trial
task: insertkey
tier: T2
layout: s1_L12                 # 必须是训练集布局（t2_status.py 显示划分）
purpose: "验证插入偏置 +1.5 mm 后 A4 能否一次对准"
watch: "A4 悬停时 KPNet 的钥匙尖-锁孔偏差；是否卡在锁口"
stop_after: null               # 或 a2 / a3 / carry / a4
params: {t2_round: 1, set: {components.insert.lat_m: 0.001}}
components: {skills: skills/t2_work}
safety_notes: "无新动作类型"
```
```yaml
# 测量探索：右腕相机从几个角度看锁
id: "204"
kind: t2_probe
task: insertkey
tier: T2
purpose: "测锁孔在不同视角下 KPNet 的一致性，估相机 / FK 残差"
params:
  t2_round: 1
  arm: right
  poses:
    - {look_at: [0.28, -0.20, 0.0], dist_m: 0.25, elev_deg: 60, azim_deg: 180}
    - {look_at: [0.28, -0.20, 0.0], dist_m: 0.22, elev_deg: 75, azim_deg: 150}
  frames: 3
safety_notes: "单臂关节直线到观察位姿，不碰物体"
```
- 新的动作类型（不在 t2_trial / t2_probe 里的运动方式）要先写进 `safety_notes` 并在给人的话里说明，人确认后才排。
- 参数类改动（`params.set`、skill 包 overrides）你可以直接改，写在卡上。
- 人提供的 3D 测量（例如用尺子量）要计入信息预算：写进卡的 `budget: {human_3d_points: N}`。

## 5. skill 包怎么写（`skills/t2_work/`）
- `SKILL.md`：front matter `name` / `description` / `stage`，正文写经验：现象 → 原因 → 用法。会被拼进裁判提示和人读的报告。
- `constants.yaml`：
  ```yaml
  constants:                     # 只放与摆放无关的量
    key_tip_in_tcp_mm: [2.0, 0.0, 128.0]     # 在手抓取偏移（接收手 TCP 系）
    insert_bias_mm: [0.0, 1.5]               # 系统插入偏置
    wrist_cam_residual_px: [1.2, -0.8]
  overrides:                     # 覆盖 InsertKey 框架配置（点号键）；不能覆盖 scene / 端口 / 标定 / 坐标系
    components.insert.lat_m: 0.001
  ```
- `hooks.py`（pi05 限制脚本，可选）：`filter_student(stage, step, q_raw, rows_sim, ctx) -> rows_sim`，每块学生动作执行前调用，
  `rows_sim` 是 (n, 14) 仿真零位关节目标（左 6 + 左爪 + 右 6 + 右爪，弧度；夹爪 0 合 .. 1 开）。`ctx`：`giver`、`receiver`、
  `layout`（只用于日志，不能据此写特判）、`fk`（工位系 FK / IK）、`step_in_stage`、`constants`。返回同形状数组；抛异常 / 形状不对 /
  NaN 时框架用原动作并记录。输出照样过安全闸门。`on_event(stage, kind, info)` 收阶段事件。
  例：A2 时限制给出手指尖不低于桌面 + 8 mm、A3 时限制接收手腕转速。
- `extra/*.md`：总结其它 skill 的信息（例如插头任务的经验能借鉴的部分）。
- 总大小 ≤ 64 KB，hooks ≤ 400 行。改完 `t2_skill.py validate skills/t2_work` 和 `try-hooks`。

## 6. 建议的探索顺序（自己判断，可改）
1. 第 1 轮：先 1–2 张 `t2_probe` 量系统偏差（锁孔 / 钥匙在不同视角下 KPNet + 标定是否自洽），再 2–3 局 `t2_trial`
   `--stop-after a3`（看抓取 / 交接），找到最先失败的阶段。
2. 第 2 轮：针对失败阶段改 skill（overrides / hooks / 偏置），全流程试。
3. 第 3 轮：在没见过的训练布局上验证改动是否泛化；去掉没用的规则，精简包，写清楚经验。

## 7. 每次给人的话（中文）
写清：下一张卡的编号、目的、人要怎么摆（布局编号 + 摆放页 http://192.168.94.97:8095/placement/ ）、要特别注意什么、
运行命令 `bash robodojo/zs/go.sh --card <编号>`；以及本轮剩余机械臂时间。
