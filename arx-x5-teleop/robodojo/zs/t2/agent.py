"""T2 agent launcher (T039): builds the round prompt and starts Opus 5.5.

mode claude    franka: headless `claude -p --model claude-opus-5-5`, permission mode dontAsk; allowed tools are only
               Bash(python3 <zs>/t2/tool.py ...), Read of the round workspace / zs trials / zs/t2 docs, Write / Edit in
               <workspace>/drafts. Full stream-json transcript goes into the trial (opus_round<N>.jsonl).
               No key / token is written anywhere: the CLI uses its own login (run `~/.local/bin/claude` once and /login).
mode external  the runner only serves the tools; any Claude Code session (e.g. on the Windows machine) reads
               <workspace>/PROMPT.md and calls `ssh fr python3 ~/arx-x5-teleop/robodojo/zs/t2/tool.py ...`.
mode scripted  offline tests: a python callable(endpoint, ws) runs in a thread.
"""
from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import threading
import time
from pathlib import Path

from .toolbox import TOOL_DOC

SYSTEM_TMPL = """你是 Opus 5.5，在双臂 ARX X5 真机工位上做 RoboDojo PlugCharger 任务的 **T2 训练期探索**（第 {round} / {rounds} 轮，本轮 {minutes} 分钟）。

## 任务和你的角色
- 任务：右手抓起充电器（S1）→ 搬到交接位（S2）→ 交给左手（S3）→ 左手把充电器插进插排右数第二个插孔（S4–S6 对准、插入），两臂回 HOME。物体是仿真资产的 3D 打印件，CAD 与仿真一致。
- 测试期（T2 档）的流程 = T1 的组件（仿真 pi05 学生 s13s-1600 做 S1–S3；仿真数据训练的 KPNet + PnP 测插头到插孔的偏差，脚本对准插入）+ **你在训练期写下、随后冻结的 skill 包**。测试期你只能看 RGB 和 skill 包。
- 你现在的工作：在真机上探索、测量，找出系统偏差（在手抓取偏移、插入偏置、相机 / FK 残差、学生在真机上的系统性问题）和动作经验，把它们写成 skill。T2 相对 T1 的提升就体现你"自主系统辨识和策略修正"的作用。

## 规则（必须遵守）
1. 每一个动作都经过安全闸门（关节限位余量、速度、桌面 / 两臂间隙、指尖工作区、观测新鲜度）。被拒绝时两臂保持：读拒绝原因，换一个更保守的动作，**不要反复撞同一条规则**；连续被拒 {max_ref} 次会叫人。人随时可以暂停、结束、拍急停。
2. move_tip 每次 ≤ {max_m_cm:.0f} cm、≤ {max_yaw:.0f}°；靠近桌面、插排或另一只手时用 1 cm 以下的小步，每几步 observe 一次。
3. 本轮到点后所有动臂工具都会被拒绝。剩约 {wrap_min:.0f} 分钟时停止动臂：把结论写进 skill，写 drafts/round_summary.md，调用 end_round。
4. skill 里只允许**和具体摆放无关**的量：物体坐标系里的特征点、系统偏差（抓取偏移、插入偏置、相机 / FK 残差）、动作经验。**不允许**"某次摆放下充电器 / 插排在哪"、布局编号、工位系绝对坐标。检查器会拒绝疑似内容。
5. 只用下面的工具（`python3 {tool} <cmd> --参数 值`），不要尝试别的方式控制机械臂或读写工作目录以外的文件。

## 工具（JSON 输出；【动臂】的会让机械臂动）
{tools}

## skill 包格式（先在 {ws}/drafts/<name>/ 里写，再 `skill_write --src drafts/<name>`）
- `SKILL.md`（必需）：做什么、什么时候用、为什么、证据（哪一轮哪几次测量，数值和离散度）。测试期它会原样进入 VLM 提示。
- `params.yaml`（可选）：数值常数，键以 `plug.` 开头，例如 `plug.insert_bias_mm: [dx, dy, dz]`（KPNet 偏差读数的修正，工位系）、`plug.hover_h_m`、`plug.grasp_offset_mm`、`plug.kp_yaw_bias_deg`。说明每个量的坐标系和符号。T1 运行时会读取这些参数。
- `constraint.py`（可选）：给 pi05 学生加的限制脚本，纯函数：
  ```python
  import numpy as np
  def filter(stage, chunk, ctx):
      # stage: "S1"|"S2"|"S3"；chunk: (N, 14) 仿真零位关节目标（左臂 0-5、左夹爪 6、右臂 7-12、右夹爪 13，夹爪 1 = 张开）
      # ctx: q_raw (14,) 当前关节（原始零位）、tips_station (2, 3) 两臂指尖（工位系 m）、stage、step
      return chunk   # 同形状、有限值；单个关节一次改动 ≤ 0.35 rad
  ```
  只能 import numpy / math；不能有文件 / 网络 / 子进程 / exec / 下划线属性 / class / try / lambda。出错、超时或输出不合法的 skill 会在运行中被停用。
- 整个包 ≤ {max_kb} KB。
- 已有 skill：{skills}

## 预算和记录
- 本轮时间 {minutes} 分钟（机械臂时间、工具调用、你的对话全部记录）。人给出的 3D 测量计入信息预算，尽量不用。
- 记录：本轮工作目录 {ws}（img/ 有每次 observe 的图像，calls.jsonl 有每次工具返回）；T1 的试验记录在 {trials}（可读，用来找真机和仿真的差异）。
- 先 `python3 {tool} help` 和 `observe`，看清现场再动。
"""

USER_TMPL = """第 {round} 轮开始（{minutes} 分钟）。
{prev}
本轮建议重点：{focus}
开始吧：先 help、observe、skill_list，然后按你的计划探索。结束前一定写 drafts/round_summary.md（做了什么、测到的数、写了哪些 skill、下一轮该做什么）并 end_round。"""


def build_prompts(cfg: dict, round_no: int, ws: Path, tool_path: Path, trials_dir: Path, prev_summaries: list[str],
                  pack_names: list[str], focus: str, gate_cfg: dict) -> tuple[str, str]:
    tools = "\n".join(f"- `{k}`：{v}" for k, v in TOOL_DOC.items())
    sys_txt = SYSTEM_TMPL.format(round=round_no, rounds=cfg["rounds"], minutes=cfg["minutes"], tool=tool_path, tools=tools,
                                 ws=ws, trials=trials_dir, max_ref=gate_cfg.get("max_refusals_in_a_row", 4),
                                 max_m_cm=cfg["move_tip_max_m"] * 100, max_yaw=cfg["move_tip_max_yaw_deg"],
                                 wrap_min=cfg.get("wrap_up_s", 120) / 60, max_kb=cfg["max_pack_bytes"] // 1024,
                                 skills=", ".join(pack_names) or "（空）")
    if prev_summaries:
        prev = "前几轮的总结：\n" + "\n\n".join(f"### 第 {i + 1} 轮\n{s.strip()}" for i, s in enumerate(prev_summaries))
    else:
        prev = "这是第一轮，还没有总结。"
    user = USER_TMPL.format(round=round_no, minutes=cfg["minutes"], prev=prev, focus=focus or "由你决定")
    return sys_txt, user


class AgentProc:
    """Uniform handle: alive(), stop(), result()."""

    def __init__(self):
        self.started = time.monotonic()

    def alive(self) -> bool:
        return False

    def stop(self):
        pass

    def result(self) -> dict:
        return {}


class ClaudeProc(AgentProc):
    def __init__(self, cfg: dict, sys_txt: str, user_txt: str, ws: Path, zs_dir: Path, trial_dir: Path, endpoint: dict,
                 round_no: int):
        super().__init__()
        a = cfg["agent"]
        exe = os.path.expanduser(a.get("bin", "claude"))
        tool = zs_dir / "t2" / "tool.py"
        allowed = [f"Bash(python3 {tool}:*)", f"Bash(python3 {tool} *)",
                   f"Read(/{ws}/**)", f"Read(/{zs_dir / 'trials'}/**)", f"Read(/{zs_dir / 't2'}/*.md)",
                   f"Write(/{ws}/drafts/**)", f"Edit(/{ws}/drafts/**)", "Glob", "Grep"]
        self.cmd = [exe, "-p", user_txt, "--model", a.get("model", "claude-opus-5-5"), "--append-system-prompt", sys_txt,
                    "--permission-mode", "dontAsk", "--allowedTools", *allowed,
                    "--disallowedTools", "WebFetch", "WebSearch", "Agent", "Task",
                    "--add-dir", str(zs_dir / "trials"), "--output-format", "stream-json", "--verbose"]
        if a.get("effort"):
            self.cmd += ["--effort", str(a["effort"])]
        self.out_path = Path(trial_dir) / f"opus_round{round_no}.jsonl"
        self.err_path = Path(trial_dir) / f"opus_round{round_no}.stderr.txt"
        (Path(trial_dir) / f"opus_round{round_no}.cmd.txt").write_text(
            " ".join(shlex.quote(c) if len(c) < 200 else f"<{len(c)} 字>" for c in self.cmd), encoding="utf-8")
        env = dict(os.environ, ZS_T2_ENDPOINT=json.dumps(endpoint))
        self.out = open(self.out_path, "w", encoding="utf-8")
        self.err = open(self.err_path, "w", encoding="utf-8")
        self.p = subprocess.Popen(self.cmd, cwd=str(ws), stdin=subprocess.DEVNULL, stdout=self.out, stderr=self.err,
                                  env=env, start_new_session=True)

    def alive(self) -> bool:
        return self.p.poll() is None

    def stop(self, grace_s: float = 10.0):
        if self.p.poll() is None:
            try:
                os.killpg(self.p.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.p.wait(grace_s)
            except subprocess.TimeoutExpired:
                os.killpg(self.p.pid, signal.SIGKILL)
                self.p.wait(5)
        self.out.close()
        self.err.close()

    def result(self) -> dict:
        """Last 'result' message of the stream (cost, turns, usage) + login problems."""
        res = {"exit_code": self.p.poll()}
        try:
            for line in open(self.out_path, encoding="utf-8"):
                try:
                    m = json.loads(line)
                except ValueError:
                    continue
                if m.get("type") == "result":
                    res.update({k: m.get(k) for k in ("subtype", "is_error", "num_turns", "total_cost_usd", "usage", "duration_ms")})
                    r = str(m.get("result") or "")
                    res["final_text"] = r[:2000]
                    if "Not logged in" in r or "/login" in r:
                        res["login_problem"] = True
        except OSError:
            pass
        return res


class ExternalProc(AgentProc):
    """Nothing to start: print how to drive the round from another Claude Code session."""

    def __init__(self, ws: Path, zs_dir: Path, sys_txt: str, user_txt: str):
        super().__init__()
        p = Path(ws) / "PROMPT.md"
        p.write_text(sys_txt + "\n\n---\n\n" + user_txt, encoding="utf-8")
        tool = zs_dir / "t2" / "tool.py"
        self.msg = (f"外部模式：在另一台机器的 Claude Code（模型 claude-opus-5-5）里，把 franka 上 {p} 的内容作为任务交给它；\n"
                    f"它调用工具的方式：ssh fr python3 {tool} <cmd> ...（端点写在 {zs_dir / 't2' / 'run' / 'current.json'}）。\n"
                    f"本轮到点或它调用 end_round 时结束。")
        print(self.msg, flush=True)

    def alive(self) -> bool:
        return True


class ScriptedProc(AgentProc):
    def __init__(self, fn, endpoint: dict, ws: Path):
        super().__init__()
        self.err = None
        self.th = threading.Thread(target=self._run, args=(fn, endpoint, ws), daemon=True)
        self.th.start()

    def _run(self, fn, endpoint, ws):
        try:
            fn(endpoint, ws)
        except Exception as e:  # noqa: BLE001
            self.err = repr(e)

    def alive(self) -> bool:
        return self.th.is_alive()

    def result(self) -> dict:
        return {"scripted": True, "error": self.err}
