# zs/t2：T2 训练期（Opus 5.5 真机探索）→ 冻结 skill 包 → 测试期只读（T039）

方案：`真机部署测试方案_T1-T4_20261115.md` 第 2 节 T2。训练期 **3 轮 × 每轮 20 分钟**（`t2.yaml` 的 `rounds` / `minutes`）。
Opus 5.5 在轮内可调用 T1 的全部工具（仿真 pi05 学生分阶段、KPNet 测量、观测、标定 / 三角测量、指尖小步移动、夹爪、回零、T1 记录），把和摆放无关的系统偏差、动作经验写成 skill；训练期结束后由人冻结，测试期只读。

## 人怎么用
| 步骤 | 命令 | 动臂 |
|---|---|---|
| 0. 批准安全范围（T037，第一次 / 每次修改后） | `bash robodojo/zs/approve_safety.sh` | 否 |
| 1. 第一次用：在 franka 上登录 claude CLI（只要一次；不要把任何 key 写进文件） | `~/.local/bin/claude`，输入 `/login`，完成后 `/exit` | 否 |
| 2. 摆好训练期布局（和测试期布局不重叠），站到急停旁 | — | — |
| 3. 跑第 1 / 2 / 3 轮（试验卡 201 / 202 / 203） | `bash robodojo/zs/go.sh --card 201`（看卡 → y） | **是** |
| 4. 三轮结束后冻结 skill 包 | `bash robodojo/zs/t2/freeze.sh`（检查 → y），记下打印的 `pack_md5` | 否 |
| 看冻结的包 | `bash robodojo/zs/t2/freeze.sh show` | 否 |

运行中：**空格 = 暂停**（两臂保持，Opus 的工具调用排队等待），**q = 结束本轮**（两臂保持），**物理急停**随时可用。每 60 s 打印一次剩余时间、工具调用数、机械臂时间。20 分钟到点：两臂保持，所有动臂工具拒绝，Opus 有 90 s 宽限写总结。

### claude 没登录时（外部模式）
把卡的 `params.agent` 改成 `external` 再跑：runner 只开工具服务，并打印 `PROMPT.md` 路径；在别的机器（例如 Windows）的 Claude Code（模型 `claude-opus-5-5`）里把 PROMPT.md 的内容交给它，它用 `ssh fr python3 ~/arx-x5-teleop/robodojo/zs/t2/tool.py <cmd> ...` 调工具（端点在 `zs/t2/run/current.json`，本轮结束自动删除）。

## 安全
- 所有动臂都只经 `zs/world.py` → 安全闸门（`zs/safety.yaml`，人批准），和其他 zs 卡完全相同；本目录不能放宽它。
- `move_tip` 每次 ≤ 3 cm、≤ 10°（`t2.yaml`），经 IK（关节余量 2°）再过闸门；学生阶段 ≤ 130 步；skill 限制脚本单次改动关节目标 ≤ 0.35 rad，之后仍过闸门。
- `safety.yaml` 的 `max_trial_s`（5 分钟）在 T2 里按"每次连续动臂"计（每个动臂工具开始时重新计时）；整轮 20 分钟由 runner 的计时管。人若希望整轮也受 `max_trial_s` 约束，请在 `safety.yaml` 里调整。
- 闸门连续拒绝 4 次（`max_refusals_in_a_row`）→ 问人 c 继续 / q 结束本轮。安全停止（故障、观测过期）或操作员停止后，本轮不再允许动臂。
- Opus 的权限（`claude -p --permission-mode dontAsk`）：只允许 `Bash(python3 …/zs/t2/tool.py …)`、读本轮工作目录 / `zs/trials` / `zs/t2/*.md`、写 `<本轮>/t2/drafts/`；禁用 WebFetch / WebSearch / Agent。
- 构建期的 agent 从不在真机上运行会动臂的东西；离线测试只用假机器人（sh2 `zs/tests/test_t2.py`）。

## skill 包
- 位置：训练期 `zs/t2/packs/work/<skill>/`（3 轮共用），冻结后 `zs/t2/packs/frozen_<时间>/` + `run/frozen.json`。
- 每个 skill：`SKILL.md`（必需，文字经验 + 证据）、`params.yaml`（可选，键以 `plug.` 开头）、`constraint.py`（可选，`filter(stage, chunk, ctx) -> chunk`，给 pi05 学生加限制）。
- 只允许和摆放无关的量（物体系特征点、系统偏差、动作经验）。检查器拒绝疑似"某次摆放下物体在哪"、布局编号、工位系绝对坐标；人确认无误时可接受某条：`cd robodojo && python -m zs.t2.skillpack allow zs/t2/packs/work <skill> <条目>`（写 `overrides.yaml`，只有人能写）。
- 限制脚本：AST 白名单（只能 import numpy / math，不能 IO / 网络 / 子进程 / exec / 下划线属性 / class / try / lambda），受限 builtins，每次调用 ≤ 0.2 s、输出同形状、有限值、改动 ≤ 0.35 rad；出错的 skill 在运行中被停用并记事件。
- 冻结：全部 skill 通过检查、总大小 ≤ 64 KB、写 `MANIFEST.json`（每个文件 md5 + pack_md5）、文件只读。之后 `t2_explore` 卡一律拒绝。

## 测试期（A 线 / T1 运行时）
```python
from zs.t2 import testtime
pack = testtime.load_for_card(card)        # card.components: {skillpack: frozen, skillpack_md5: <pack_md5>}
pack.params["plug.insert_bias_mm"]; pack.text   # 参数 / 给 VLM 的文字
run_student_stage(world, client, "S1", n, chunk_filter=pack.filter_chunk)   # (stage, chunk_sim, ctx) -> chunk_sim
```
md5 和冻结记录或试验卡不一致 → `SkillPackError`，这张卡不能跑。

## 每轮的记录（`zs/trials/<时间>_plug_<卡号>/`）
- `t2/`：`PROMPT_system.md` / `PROMPT_user.md`、`img/`（每次 observe 的三路图像）、`calls.jsonl`（每次工具调用的参数和完整返回）、`notes.md`、`drafts/`、`round_summary.md`（下一轮的输入）、`pack_before/`、`pack_after/`。
- `opus_round<N>.jsonl`：Opus 的完整对话（stream-json），`.stderr.txt`、`.cmd.txt`（启动命令，长参数省略）。
- `t2_round.json`：结果、机械臂秒数、工具调用次数、VLM 轮数 / 费用、skill 包 md5。`events.jsonl` 里每次工具调用一条 `t2_tool`。
- 汇总：`zs/t2/run/rounds.json`（每轮的总结、预算）。

## 文件
| 文件 | 内容 |
|---|---|
| `t2.yaml` | 轮数、时长、步长上限、学生 / KPNet 地址、agent 模式 |
| `runner.py` | `run_t2_explore(link, gate, trial, card, keys)`：预检（轮次、是否已冻结）→ World → 工具服务 → Opus → 主循环（执行工具、按键、计时）→ 记录 |
| `toolbox.py` | 工具实现（全部在主线程执行；动臂工具经 World / 闸门） |
| `service.py` / `tool.py` | 127.0.0.1 HTTP + 每轮随机 token / 命令行客户端（Opus 用 Bash 调） |
| `agent.py` | 提示词、`claude -p` 启动（headless）、外部模式、测试用脚本化 agent |
| `skillpack.py` | skill 检查器、限制脚本沙箱、冻结 / 加载（`python -m zs.t2.skillpack check|freeze|show|allow`） |
| `testtime.py` / `freeze.sh` | 冻结训练期 skill 包；测试期按试验卡加载并核对 md5 |
