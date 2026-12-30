"""Optional Opus 5.5 judge for the T2 test phase (T040). OFF by default.

The test phase may only use RGB images + the frozen skill pack: ask() gets image paths, the question, the options and the
pack notes, runs `claude -p` (Claude Code CLI, model claude-opus-5-5, only the Read tool so it can look at the images),
and returns one of the options. Every call is appended to t2ik/vlm_calls.jsonl (time, question, choice, cost) for the
information budget. Needs a logged-in claude CLI on the machine (franka 11-15: installed, NOT logged in -> the user runs
`claude` once and logs in). On any error ask() returns None and the caller falls back to the human.

    from zs.t2ik.judge_opus import OpusJudge
    j = OpusJudge(notes=pack.notes())
    j.ask("钥匙插进去了吗？", {"s": "成功", "f": "失败"}, ["/path/a.jpg"])   # -> "s" / "f" / None
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path

from .. import common as C

CLAUDE = os.path.expanduser("~/.local/bin/claude")
MODEL = "claude-opus-5-5"


class OpusJudge:
    def __init__(self, notes: str = "", timeout_s: float = 120.0, log: Path | None = None, enabled: bool = False):
        self.notes, self.timeout, self.enabled = notes, float(timeout_s), bool(enabled)
        self.log = Path(log or C.ZS_DIR / "t2ik" / "vlm_calls.jsonl")

    def status(self) -> dict:
        if not self.enabled:
            return {"ok": False, "why": "judge_opus 默认关闭（enabled=False）"}
        if not Path(CLAUDE).exists():
            return {"ok": False, "why": f"找不到 {CLAUDE}"}
        return {"ok": True}

    def prompt(self, question: str, options: dict, images: list) -> str:
        opts = "\n".join(f"  {k}: {v}" for k, v in options.items())
        imgs = "\n".join(f"  {p}" for p in images)
        return (f"你是双臂机器人 InsertKey 任务的裁判，只根据图像和下面的 skill 包经验判断，不要做任何别的事。\n\n"
                f"{self.notes}\n\n先用 Read 工具看这些图像：\n{imgs}\n\n问题：{question}\n选项：\n{opts}\n\n"
                f"最后一行只写：CHOICE: <选项键>")

    def ask(self, question: str, options: dict, images: list) -> str | None:
        st = self.status()
        if not st["ok"]:
            return None
        t0 = time.time()
        rec = {"wall": t0, "question": question, "options": options, "images": [str(p) for p in images]}
        choice = None
        try:
            out = subprocess.run([CLAUDE, "-p", self.prompt(question, options, images), "--model", MODEL,
                                  "--allowedTools", "Read", "--output-format", "json"],
                                 capture_output=True, text=True, timeout=self.timeout, stdin=subprocess.DEVNULL)
            d = json.loads(out.stdout or "{}")
            rec.update(is_error=d.get("is_error"), cost_usd=d.get("total_cost_usd"), usage=d.get("usage"))
            if not d.get("is_error"):
                m = re.findall(r"CHOICE:\s*(\S+)", str(d.get("result", "")))
                if m and m[-1].strip() in options:
                    choice = m[-1].strip()
            else:
                rec["error"] = str(d.get("result"))[:200]
        except Exception as e:  # noqa: BLE001
            rec["error"] = repr(e)[:200]
        rec.update(choice=choice, seconds=round(time.time() - t0, 1))
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        return choice
