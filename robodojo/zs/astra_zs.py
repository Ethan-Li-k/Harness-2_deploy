"""T029（2026-11-13，win/claude/3a270389）：Astra 当真机测试的裁判。

两个真机框架（insertkey/、pipeline/ 以及它调用的 kp_insert*.py）照旧由状态机脚本做全部动作。原来停下来问人的地方
（进行下一步吗？成功了吗？张开夹爪归零吗？）改为调用 Judge.ask()：一个很短的 gpt-6-astra 回合，给它相机画面和脚本
已知的事实，它只能调用一次工具 decide(choice, reason) 作答。

人始终能接管：
  * Astra 思考时选项就显示在屏幕上：按其中任一键 = 人直接回答（Astra 的回答作废）；空格 = 不等 Astra，人来答；
    框架原有的急停键在它们原来生效的地方照常生效；
  * 会动臂的回答（重试、继续、归零、张爪……）先倒数 veto_s 秒再执行，期间按任意键 = 取消，改由人回答；
  * Astra 改不了的硬规则：夹爪夹着东西且任务没判成功时，"张爪归零"只作为建议，由人确认（home_drop: ask）；
    同一处重试最多 max_retry 次；安全类提问（工位间隙、关节限位、行程限制、插排锁定过期、把东西放进手里、
    夹爪刻度标定）一律问人；
  * Astra 超时、出错、答非所问 -> 回到原来的提问，由人回答。

记录：每次决定一个目录 <out>/NNN_<kind>/（question.json、缩小后的图、answer.json）；robodojo/logs/astra_judge.jsonl
每次一行（kind、选择、谁答的 astra / operator_override / operator_fallback / operator、Astra 用时），用来统计 Astra
答了多少、多快、人推翻了多少。

配置 robodojo/configs/astra_judge.yaml；命令行 --judge astra|human 优先。
子进程（kp_insert*.py）经环境变量 ROBODOJO_JUDGE（一个 json 文件）拿到同一份配置，自己起一个 Codex 连接。

自检（不动臂、不连硬件节点）：python3 robodojo/astra_judge.py --selftest <图片> [--question ...]
"""
from __future__ import annotations

import base64
import glob
import io
import json
import os
import queue
import re
import select
import subprocess
import sys
import threading
import time
from pathlib import Path

# T040 (2026-11-15, win/claude/c6f804ba): zs copy of robodojo/astra_judge.py (md5 86df0273e344c7a98a02721f05a5d5ca),
# not imported from there (zs rule). Changes: paths under zs/, InsertKey stage-result kinds (a2_result ... a4_result),
# KeysAdapter / timed_key for the zs keyboard (zs.link.Keys has no .keys queue).
HERE = Path(__file__).resolve().parent                 # robodojo/zs
EVAL_REPO = Path.home() / "Robodojo" / "ref" / "repo" / "PhysRSI-Eval-code"
CFG_FILE = HERE / "configs" / "astra_zs.yaml"
RUNS = HERE / "logs" / "astra_zs.jsonl"
ENV = "ROBODOJO_JUDGE"

KINDS = {
    # 插头框架 pipeline
    "stage_failed": "阶段没完成：重试 / 继续 / 结束",
    "grade": "判分",
    "home": "收尾：张开夹爪归零",
    "home_start": "开局时两臂不在 HOME：归零后开始",
    "ready": "开局：场景是否摆好、可以开始下一次全程（auto_start 打开时）",
    # kp_insert*.py（插头脚本插入）
    "kp_insert_check": "插好了吗（y / 再压 2 mm / 抬起重插 / 结束）",
    "kp_parallel": "充电器和夹爪平行吗",
    "kp_retry": "重试 / 继续等 / 再试几个周期",
    "kp_home": "插入后张开插入手、抬起、回 HOME",
    "kp_reach": "按 KPNet 解算插排目标超出关节限位：照样继续 / 停止（T031：不再翻转 180°）",
    # 插头 pipeline，Astra 执行 S4-S6 之后（T031）
    "insert_result": "S4-S6 Astra 回合结束后：充电器插好了吗",
    "insert_next": "没插好：重新插入 / 场景 reset 重新开始",
    # InsertKey 框架
    "next_stage": "开始下一阶段吗（run.confirm_each_stage 打开时）",
    "a2_holding": "A2 抬起后刻度判空夹：手里有没有钥匙",
    "release": "回撤要张开闭合着的夹爪",
    # T040 zs InsertKey：每个阶段结束由 Astra 判定（取代脚本的步数预算 / 夹爪刻度判定）
    "a2_result": "A2 学生抓取后：抓起了 / 继续抓 / 回撤重抓 / 停",
    "a25_result": "A2.5 交接位脚本没走完：接着交接 / 再走 / 停",
    "a3_result": "A3 交接后：接收手拿稳了 / 继续 / 张开给出手 / 重抓 / 停",
    "carry_result": "搬运后：钥匙在锁孔上方 / 继续搬运 / 停",
    "a4_result": "A4 插入转动后：成功 / 再插一次 / 失败",
    "scene_check": "开跑前：桌上钥匙 / 锁和输入的布局一致吗（不一致不开始）",
    # T042 zs FillEggHolder（of3 路线）
    "egg_scene_check": "开跑前：篮子 / 蛋托 / 蛋摆好了吗、头部 KPNet 找到的位置对吗（不对不开始）",
    "egg_locate": "腕部 KPNet 没测到蛋：再找 / 跳过 / 停",
    "egg_grasp_result": "抓蛋后：抓起了 / 重抓 / 停",
    "egg_place_result": "放蛋后：坐进杯里了 / 没进（跳过）/ 停",
    "egg_lid_go": "没放满 4 个：关盖 / 不关",
    "egg_lid_result": "关盖后：盖上了吗",
    "egg_result": "全程结束：成功 / 失败",
}


class KeysAdapter:
    """zs.link.Keys (chars in _q under _lock; quit / pause events; ask) seen as the student_rollout Keys this module
    expects (.keys queue). Everything else is passed through, so a world can use it as its keyboard."""

    class _Q:
        def __init__(self, k):
            self.k = k

        def _pop(self):
            lk = getattr(self.k, "_lock", None)
            q = getattr(self.k, "_q", None)
            if q is None or lk is None:
                return None
            with lk:
                return q.pop(0) if q else None

        def empty(self):
            q = getattr(self.k, "_q", None)
            return not q

        def get_nowait(self):
            c = self._pop()
            if c is None:
                raise queue.Empty
            return c

        def get(self, timeout=0.1):
            end = time.monotonic() + timeout
            while True:
                c = self._pop()
                if c is not None:
                    return c
                if time.monotonic() >= end:
                    raise queue.Empty
                time.sleep(0.02)

    def __init__(self, keys):
        self._k = keys
        self.keys = KeysAdapter._Q(keys)

    def __getattr__(self, name):
        return getattr(self._k, name)
DEFAULTS = {
    "mode": "astra",
    "system": "~/Robodojo/ref/repo/PhysRSI-Eval-code/configs/systems/gpt-6-astra.json",
    "effort": "low",
    "codex_binary": None,
    "timeout_s": 45.0,
    "veto_s": 3.0,
    "image_width": 512,
    "max_retry": 1,
    "home_drop": "ask",
    "regrade": True,
    "auto_start": False,
    "auto_record": True,
    "start_poll_s": 5.0,
    "kinds": {k: True for k in KINDS},
}
TASKS = {
    "plug": ("plug_in_charger. One arm picks a phone charger up from the table and hands it to the other arm; that arm "
             "inserts the charger's two prongs into the second socket from the right of a power strip on the table, "
             "releases it, and both arms go back to their home pose."),
    "insertkey": ("insert_key. One arm picks a key up from the table and hands it to the other arm; that arm inserts the "
                  "key's blade into the keyhole of a lock on the table and turns it clockwise by about 30 degrees."),
    "fillegg": ("fill_egg_holder. One arm picks the eggs lying in a woven basket one by one and puts each into a cup of a "
                "2 x 2 egg holder (a grey square tray with 4 round cups) on the table; then both arms go back to their home "
                "pose. The real holder has no lid (the simulator version also closes a lid)."),
}
PROMPT = """You are the referee of a real-robot test on two ARX X5 arms (left arm = robot's left). Task: {task}
A fixed state-machine script moves the arms. You never move anything: you only answer the operator's question below, \
quickly, from the camera images and the facts. Call the tool `decide` exactly once with one option key and a one-sentence \
reason in Chinese, then stop. Do not deliberate at length.
If the images do not let you decide, or a person's hand or body is inside the arms' work area, choose "{safe}".

Question ({kind}): {question}
Options:
{options}
Facts from the robot's sensors and the script (JSON): {facts}
Cameras: cam_high = head camera looking down at the table; cam_left_wrist / cam_right_wrist = cameras on the left / right \
wrist, looking past the fingers.{extra}"""


class ConfigError(ValueError):
    pass


def load_cfg(path: Path | str | None = None, mode: str | None = None) -> dict:
    cfg = json.loads(json.dumps(DEFAULTS))
    p = Path(path) if path else CFG_FILE
    if p.is_file():
        import yaml
        raw = (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("judge", {}) or {}
        bad = [k for k in raw if k not in DEFAULTS]
        if bad:
            raise ConfigError(f"{p}: judge 下不认识的键 {bad}（可用: {sorted(DEFAULTS)}）")
        kinds = raw.pop("kinds", None) or {}
        badk = [k for k in kinds if k not in KINDS]
        if badk:
            raise ConfigError(f"{p}: judge.kinds 下不认识的决定 {badk}（可用: {sorted(KINDS)}）")
        cfg.update(raw)
        cfg["kinds"].update({k: bool(v) for k, v in kinds.items()})
    if mode:
        cfg["mode"] = mode
    if cfg["mode"] not in ("astra", "human"):
        raise ConfigError(f"judge.mode 只能是 astra / human，不是 {cfg['mode']!r}")
    if cfg["home_drop"] not in ("ask", "veto"):
        raise ConfigError(f"judge.home_drop 只能是 ask / veto，不是 {cfg['home_drop']!r}")
    return cfg


def jpeg_url(rgb, width: int) -> tuple[str, bytes]:
    from PIL import Image
    im = Image.fromarray(rgb)
    if width and im.width > width:
        im = im.resize((width, max(1, round(im.height * width / im.width))))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    raw = buf.getvalue()
    return "data:image/jpeg;base64," + base64.b64encode(raw).decode(), raw


def parse_options(prompt: str, choices: str) -> list[tuple[str, str]]:
    """'... y = 插好了 / p = 再往下压 2 mm 再看 / r = ...' -> [(y, 插好了), ...]; only keys in ``choices``."""
    out = []
    for m in re.finditer(r"(?:^|[\s/?？:：。，,.!！])([a-z]) = (.+?)(?=\s*/\s*[a-z] = |$)", prompt.strip()):
        k, t = m.group(1), m.group(2).strip()
        if k in choices and k not in dict(out):
            out.append((k, t))
    return out


def _json(v):
    try:
        import numpy as np
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, np.generic):
            return v.item()
    except Exception:  # noqa: BLE001
        pass
    return str(v)


# ----------------------------------------------------------------------------- key readers

class _StdinKeys:
    """cbreak reader for the stretches where the framework has none running (pipeline between stages)."""

    def __init__(self):
        self.q: queue.Queue = queue.Queue()
        self.fd = None

    def __enter__(self):
        try:
            import termios
            import tty
            if not sys.stdin.isatty():
                return self
            self.fd = sys.stdin.fileno()
            self.old = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)
        except Exception:  # noqa: BLE001
            self.fd = None
        return self

    def get(self, timeout: float):
        if self.fd is None:
            time.sleep(timeout)
            return None
        if not select.select([self.fd], [], [], timeout)[0]:
            return None
        return os.read(self.fd, 1).decode(errors="ignore") or None

    def __exit__(self, *exc):
        if self.fd is not None:
            import termios
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)


class _QueueKeys:
    """The framework's running student_rollout.Keys (or AstraKeys): queued keys; q / space become 'q' / ' '."""

    def __init__(self, keys):
        self.k = keys
        while not keys.keys.empty():
            keys.keys.get_nowait()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def get(self, timeout: float):
        quit_ = getattr(self.k, "quit", None)
        if quit_ is not None and quit_.is_set():
            return "q"
        pause = getattr(self.k, "pause", None)
        if pause is not None and pause.is_set():
            pause.clear()
            return " "
        try:
            return self.k.keys.get(timeout=timeout)
        except queue.Empty:
            return None


# ----------------------------------------------------------------------------- the judge

class Judge:
    def __init__(self, cfg: dict | None = None, out: Path | str | None = None, task: str = "plug", tag: str = "",
                 mode: str | None = None):
        self.cfg = load_cfg(mode=mode) if cfg is None else dict(cfg)
        if mode:
            self.cfg["mode"] = mode
        self.task, self.tag = task, tag
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.out = Path(out) if out else HERE / "data" / "astra_judge" / f"{stamp}_{task}{('_' + tag) if tag else ''}"
        self.codex_dir = HERE / "data" / "astra_judge" / f"codex_{stamp}_{task}{('_' + tag) if tag else ''}_{os.getpid()}"
        self.grab = None                       # callable -> {camera: rgb}; set by the framework
        self.state: dict = {}                  # e.g. inserted=True after an Astra / operator 'seated'
        self._retries: dict = {}
        self._n = 0
        self._agent = None
        self._system = None
        self._err = None
        self._ready = threading.Event()
        self._warm = False
        self._lock = threading.Lock()
        self.stats = dict(n=0, astra=0, override=0, fallback=0, operator=0, astra_s=[])

    # ---- setup
    @property
    def active(self) -> bool:
        return self.cfg["mode"] == "astra"

    def enabled(self, kind: str) -> bool:
        return self.active and bool(self.cfg["kinds"].get(kind, False))

    def warm(self):
        """Start the Codex app-server in the background (the first decision waits for it, bounded by timeout_s)."""
        if not self.active or self._warm:
            return self
        self._warm = True
        threading.Thread(target=self._start_agent, daemon=True).start()
        return self

    def _start_agent(self):
        try:
            self._agent = self._new_agent()
        except Exception as e:  # noqa: BLE001
            self._err = f"{type(e).__name__}: {e}"
        finally:
            self._ready.set()

    def _new_agent(self):
        if str(EVAL_REPO) not in sys.path:
            sys.path.insert(0, str(EVAL_REPO))
        from physrsi_eval.agent import CodexAgent
        if self._system is None:
            system = json.loads(Path(os.path.expanduser(self.cfg["system"])).read_text())
            system["effort"] = self.cfg["effort"]
            b = self.cfg.get("codex_binary")
            if b:
                system["codex_binary"] = os.path.expanduser(b)
            elif not os.path.isabs(system.get("codex_binary", "codex")):
                rel = sorted(glob.glob(str(Path.home() / ".codex/packages/app-server-daemon/releases/*/bin/codex")))
                if rel:
                    system["codex_binary"] = rel[-1]
            self._system = system
        self.codex_dir.mkdir(parents=True, exist_ok=True)
        return CodexAgent(self._system, self.codex_dir)

    def status(self, wait: float = 0.0) -> str:
        if not self.active:
            return "关（全部问人）"
        self._ready.wait(wait)
        if not self._ready.is_set():
            return "Codex 启动中"
        if self._agent is None:
            return f"没起来（{self._err}），全部改为问人"
        return f"就绪（{self._system.get('model')} / effort {self._system.get('effort')}）"

    def cams(self, names=None) -> dict:
        if self.grab is None:
            return {}
        try:
            imgs = self.grab() or {}
        except Exception as e:  # noqa: BLE001
            print(f"  (取相机画面失败: {e})", flush=True)
            return {}
        return {k: v for k, v in imgs.items() if v is not None and (names is None or k in names)}

    def child_env(self, sub: str) -> dict:
        """Environment for a subprocess (kp_insert*.py) to build its own Judge with the same settings."""
        if not self.active:
            return {}
        self.out.mkdir(parents=True, exist_ok=True)
        p = self.out / f"child_{sub}_{time.strftime('%H%M%S')}.json"
        p.write_text(json.dumps(dict(cfg=self.cfg, out=str(self.out / f"{sub}_{time.strftime('%H%M%S')}"),
                                     task=self.task, tag=sub), ensure_ascii=False))
        return {ENV: str(p)}

    def close(self):
        if self._agent is not None:
            try:
                self._agent.close()
            except Exception:  # noqa: BLE001
                pass
            self._agent = None

    def summary(self) -> str:
        s = self.stats
        if not s["n"]:
            return "Astra 裁判：本次没有决定"
        lat = sorted(s["astra_s"])
        med = f"，Astra 用时中位 {lat[len(lat) // 2]:.1f} s / 最长 {lat[-1]:.1f} s" if lat else ""
        return (f"Astra 裁判：{s['n']} 次决定，Astra 作答 {s['astra']}，人推翻 / 抢答 {s['override']}，"
                f"Astra 没答上改问人 {s['fallback']}，规则要求人答 {s['operator']}{med}")

    # ---- one decision
    def ask(self, kind: str, question: str, options: list[tuple[str, str]], *, images: dict | None = None,
            facts: dict | None = None, moves: str = "", safe: str | None = None, keys=None, human=None,
            operator_only: list[tuple[str, str]] = (), cap: tuple[str, str] | None = None, need_operator: str = "",
            note: str = "") -> str:
        """Returns the chosen option key.

        options        [(key, label)] Astra may choose; operator_only = extra keys only a person may press;
        moves          keys whose execution moves the arms (shown with the veto countdown);
        safe           the conservative key (the prompt tells Astra to pick it when unsure);
        keys           the framework's running key reader (student_rollout.Keys); None = read stdin here;
        human          the original question (callable -> key); None = ask on the terminal here;
        cap            (retry key, scope): Astra may choose the retry key at most max_retry times per scope;
        need_operator  keys that Astra may only suggest: a person confirms them (hard rule, e.g. dropping a held object);
        note           extra text for Astra (what counts as success, ...)."""
        opts = list(options)
        allopts = opts + [o for o in operator_only if o[0] not in dict(opts)]
        if human is None:
            human = lambda: self._terminal(question, allopts, keys)  # noqa: E731
        if not self.enabled(kind):
            return human()
        safe = safe if safe in dict(opts) else opts[-1][0]
        if cap is not None and self._retries.get(cap, 0) >= int(self.cfg["max_retry"]):
            opts = [o for o in opts if o[0] != cap[0]] or opts
        self._n += 1
        self.stats["n"] += 1
        folder = self.out / f"{self._n:03d}_{kind}"
        folder.mkdir(parents=True, exist_ok=True)
        imgs = images if images is not None else self.cams()
        urls = {}
        for c, rgb in imgs.items():
            try:
                url, raw = jpeg_url(rgb, int(self.cfg["image_width"]))
                (folder / f"{c}.jpg").write_bytes(raw)
                urls[c] = url
            except Exception as e:  # noqa: BLE001
                print(f"  (图 {c} 编码失败: {e})", flush=True)
        facts = dict(facts or {})
        rec = dict(t=time.strftime("%F %H:%M:%S"), kind=kind, question=question, options=opts, operator_only=list(operator_only),
                   moves=moves, safe=safe, need_operator=need_operator, facts=facts, cameras=sorted(urls), dir=str(folder))
        (folder / "question.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1, default=_json))

        print(f"\n\033[1;33m{question}\033[0m", flush=True)
        for k, t in allopts:
            print(f"   {k} = {t}" + ("（只能人选）" if k not in dict(opts) else ""), flush=True)
        print(f"\033[36m   Astra 判断中 …（按上面的键 = 你直接回答；空格 = 不等 Astra，你来答）\033[0m", flush=True)

        res: dict = {}
        cancel = threading.Event()
        th = threading.Thread(target=self._astra_into, args=(res, cancel, kind, question, opts, urls, facts, safe, moves, note),
                              daemon=True)
        t0 = time.monotonic()
        th.start()
        choice, by = None, None
        reader = _QueueKeys(keys) if keys is not None and hasattr(keys, "keys") else _StdinKeys()
        with reader as rd:
            while True:
                k = rd.get(0.1)
                if k is not None and k in dict(allopts):
                    choice, by = k, "operator_override"
                    break
                if k in (" ", "q"):                  # q not among the options: also "I answer"
                    by = "operator_takeover"
                    break
                if not th.is_alive():
                    break
                if time.monotonic() - t0 > float(self.cfg["timeout_s"]):
                    res.setdefault("error", f"超时 {self.cfg['timeout_s']:.0f} s")
                    break
            cancel.set()
            dt = round(time.monotonic() - t0, 1)
            a_choice, a_reason = res.get("choice"), res.get("reason", "")
            if choice is None and by is None:
                if a_choice in dict(opts):
                    label = dict(opts)[a_choice]
                    print(f"\033[1;35m   Astra（{dt} s）：{a_choice} = {label}。理由：{a_reason}\033[0m", flush=True)
                    if a_choice in need_operator:
                        print("\033[1;31m   这个选择要人确认（规则：夹着的东西会掉 / 安全相关），请你回答。\033[0m", flush=True)
                        by = "operator_rule"
                    elif a_choice in moves and float(self.cfg["veto_s"]) > 0:
                        v = self._veto(rd, float(self.cfg["veto_s"]), dict(allopts))
                        if v is None:
                            choice, by = a_choice, "astra"
                        elif v in dict(allopts):
                            choice, by = v, "operator_override"
                        else:
                            by = "operator_takeover"
                    else:
                        choice, by = a_choice, "astra"
                else:
                    why = res.get("error") or (f"答了不在选项里的 {a_choice!r}" if a_choice else "没有作答")
                    print(f"\033[1;31m   Astra 没答上（{why}），请你回答。\033[0m", flush=True)
                    by = "operator_fallback"
        if choice is None:
            choice = human()
        if by == "astra":
            self.stats["astra"] += 1
            if cap is not None and choice == cap[0]:
                self._retries[cap] = self._retries.get(cap, 0) + 1
        elif by == "operator_override" or by == "operator_takeover":
            self.stats["override"] += 1
        elif by == "operator_fallback":
            self.stats["fallback"] += 1
        else:
            self.stats["operator"] += 1
        if res.get("seconds") is not None:
            self.stats["astra_s"].append(res["seconds"])
        ans = dict(choice=choice, by=by, astra_choice=a_choice, astra_reason=a_reason, astra_s=res.get("seconds"),
                   astra_error=res.get("error"), wait_s=dt)
        (folder / "answer.json").write_text(json.dumps(ans, ensure_ascii=False, indent=1, default=_json))
        try:
            RUNS.parent.mkdir(parents=True, exist_ok=True)
            with open(RUNS, "a", encoding="utf-8") as f:
                f.write(json.dumps(dict(t=rec["t"], task=self.task, tag=self.tag, kind=kind, choice=choice, by=by,
                                        astra_choice=a_choice, astra_s=res.get("seconds"), wait_s=dt, dir=str(folder),
                                        reason=a_reason, error=res.get("error")), ensure_ascii=False, default=_json) + "\n")
        except OSError:
            pass
        return choice

    def _veto(self, rd, sec: float, allk: dict):
        """Countdown before a moving decision; None = not vetoed, else the key the person pressed."""
        end = time.monotonic() + sec
        last = None
        while time.monotonic() < end:
            left = int(end - time.monotonic()) + 1
            if left != last:
                print(f"\r\033[1;35m   {left} s 后执行（会动臂）；按任意键取消、改为你来答 \033[0m", end="", flush=True)
                last = left
            k = rd.get(0.1)
            if k is not None:
                print("", flush=True)
                return k
        print("", flush=True)
        return None

    def _terminal(self, question, opts, keys):
        """Plain operator question (no framework prompt given)."""
        ks = [k for k, _ in opts]
        if keys is not None and hasattr(keys, "ask"):
            return keys.ask(f"{question} [{'/'.join(ks)}]", "".join(ks))
        print(f"\n\033[1;33m{question}\033[0m")
        for k, t in opts:
            print(f"   {k} = {t}")
        while True:
            try:
                a = input("> ").strip().lower()
            except EOFError:
                a = opts[-1][0]
            if a in ks:
                return a
            print(f"   请输入 {' / '.join(ks)}")

    # ---- the Codex turn
    def _prompt(self, kind, question, opts, facts, safe, moves, note) -> str:
        lines = "\n".join(f"- {k}: {t}" + ("  [the script then moves the arms]" if k in moves else "") for k, t in opts)
        return PROMPT.format(task=TASKS.get(self.task, self.task), safe=safe, kind=kind, question=question, options=lines,
                             facts=json.dumps(facts, ensure_ascii=False, default=_json),
                             extra=("\n" + note) if note else "")

    def _astra_into(self, res, cancel, kind, question, opts, urls, facts, safe, moves, note):
        t0 = time.monotonic()
        try:
            if not self._warm:
                self.warm()
            if not self._ready.wait(float(self.cfg["timeout_s"])):
                raise TimeoutError("Codex 还没起来")
            with self._lock:
                if self._agent is None or self._agent.proc.poll() is not None:
                    if self._agent is not None:
                        self._agent = None
                    self._agent = self._new_agent()
                c, r = self._turn(self._agent, self._prompt(kind, question, opts, facts, safe, moves, note), opts, urls, cancel)
            res.update(choice=c, reason=r)
        except Exception as e:  # noqa: BLE001
            res["error"] = f"{type(e).__name__}: {e}"
        finally:
            res["seconds"] = round(time.monotonic() - t0, 1)

    def _turn(self, ag, prompt, opts, urls, cancel):
        keys = [k for k, _ in opts]
        tool = dict(type="function", name="decide",
                    description="Give your answer to the referee question: one option key and a one-sentence reason.",
                    inputSchema=dict(type="object", additionalProperties=False, required=["choice", "reason"],
                                     properties=dict(choice=dict(type="string", enum=keys,
                                                                 description="; ".join(f"{k} = {t}" for k, t in opts)),
                                                     reason=dict(type="string"))))
        ag.start_thread([tool])
        while True:                                   # leftovers of an interrupted earlier turn
            try:
                ag.inbox.get_nowait()
            except queue.Empty:
                break
        inputs = [dict(type="text", text=prompt)]
        for c, u in urls.items():
            inputs += [dict(type="text", text=f"camera_id={c}"), dict(type="image", url=u)]
        turn = ag.request("turn/start", dict(threadId=ag.thread_id, model=self._system["model"], effort=self._system["effort"],
                                             input=inputs), timeout=60)
        turn_id = turn["turn"]["id"]
        choice = reason = None
        texts = []
        try:
            while True:
                if cancel.is_set():
                    break
                try:
                    m = ag.inbox.get(timeout=0.2)
                except queue.Empty:
                    continue
                method, params = m.get("method"), m.get("params", {}) or {}
                if method == "transport/closed":
                    raise RuntimeError("Codex app-server 退出了")
                if method == "item/tool/call" and "id" in m:
                    args = params.get("arguments")
                    args = json.loads(args) if isinstance(args, str) else (args or {})
                    c = str(args.get("choice", "")).strip()
                    if params.get("tool") == "decide" and c in keys:
                        choice, reason = c, str(args.get("reason", ""))
                        ag._send(dict(id=m["id"], result=dict(success=True, contentItems=[dict(type="inputText", text="recorded")])))
                        break
                    ag._send(dict(id=m["id"], result=dict(success=False, contentItems=[dict(
                        type="inputText", text=f"choice must be one of {keys}")])))
                elif "id" in m and method:
                    ag._send(dict(id=m["id"], error=dict(code=-32601, message="not available")))
                elif method == "item/completed":
                    it = params.get("item") or {}
                    if it.get("type") == "agentMessage" and it.get("text"):
                        texts.append(it["text"])
                elif method == "turn/completed" and (params.get("turn") or {}).get("id") == turn_id:
                    turn_id = None
                    break
        finally:
            if turn_id is not None:
                try:
                    ag.request("turn/interrupt", dict(threadId=ag.thread_id, turnId=turn_id), timeout=10)
                except Exception:  # noqa: BLE001
                    pass
        if choice is None:
            for t in reversed(texts):                  # answered in text instead of the tool
                mm = re.search(r'"?choice"?\s*[:=]\s*"?([a-z])"?', t)
                if mm and mm.group(1) in keys:
                    choice, reason = mm.group(1), t.strip()[:200]
                    break
        return choice, reason


# ----------------------------------------------------------------------------- subprocess side (kp_insert*.py)

def from_env(task: str = "plug"):
    """Judge for a subprocess when the framework set ROBODOJO_JUDGE; None otherwise (= operator, as before)."""
    p = os.environ.get(ENV)
    if not p or not Path(p).is_file():
        return None
    d = json.loads(Path(p).read_text())
    if d.get("cfg", {}).get("mode") != "astra":
        return None
    j = Judge(d["cfg"], d.get("out"), d.get("task", task), d.get("tag", "child"))
    return j.warm()


# prompt substring -> (kind, keys that move the arms, conservative key); anything else stays with the operator
KP_RULES = (
    ("插好了吗", "kp_insert_check", "pr", "n"),
    ("张开夹爪并归零", "kp_home", "y", "n"),
    ("平行吗", "kp_parallel", "pk", "q"),
    ("已重试", "kp_retry", "r", "q"),
    ("继续等", "kp_retry", "w", "q"),
    ("个周期", "kp_retry", "c", "q"),
    ("可达性", "kp_reach", "c", "q"),            # T031
)
KP_NOTES = {
    "kp_insert_check": ("Inserted (y) = both prongs are inside the socket holes and the charger sits on the strip, not "
                        "resting on the strip's top or tilted at a hole's edge. If the prongs touch the top beside the holes "
                        "choose r; if they look just at the hole entrance choose p."),
    "kp_home": ("y opens the inserting gripper, lifts it and sends both arms home. Choose y when the charger is inserted "
                "(opening is the normal end) or when the run is over anyway and nothing would fall dangerously."),
    "kp_reach": ("facts.kpnet_reach is KPNet's solution for the held charger (tilt of the prongs vs the gripper axis, "
                 "offset of the prong tips from the seated pose, keypoints seen) and the joint-limited IK result for the "
                 "hover / align / seated targets (reachable, the joints an unlimited solution would need, the allowed "
                 "joint bounds). After the handover the charger is almost always flush with the fingers and the target is "
                 "normally reachable, so a small excess at one joint is usually a measurement or margin effect: choose c "
                 "(the arm stops at the limit and works from the nearest pose) unless the wrist images show the charger "
                 "clearly twisted or tilted in the hand or the excess is large. The charger is never turned 180 degrees."),
}


def kp_ask(judge, prompt: str, choices: str, keys, images, facts: dict, human):
    """kp_insert*.py's ask(): known questions go to Astra (judge.ask), everything else to the operator."""
    for sub, kind, moves, safe in KP_RULES:
        if sub in prompt:
            break
    else:
        return human()
    opts = parse_options(prompt, choices)
    if len(opts) < 2:
        return human()
    need = ""
    if kind == "kp_home" and not judge.state.get("inserted"):
        need = "y" if judge.cfg["home_drop"] == "ask" else ""          # opening drops the charger it still holds
    retry_key = {"kp_retry": moves}.get(kind)
    k = judge.ask(kind, prompt.strip(), opts, images=images() if callable(images) else images, facts=facts, moves=moves,
                  safe=safe, keys=keys, human=human, cap=(retry_key, prompt.split("=")[0]) if retry_key else None,
                  need_operator=need, note=KP_NOTES.get(kind, ""))
    if kind == "kp_insert_check" and k == "y":
        judge.state["inserted"] = True
    return k


# ----------------------------------------------------------------------------- self test (no robot)

def _selftest(argv) -> int:
    import argparse

    import numpy as np
    from PIL import Image
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", nargs="+", required=True, help="image files (camera_id = file stem)")
    ap.add_argument("--question", default="判分：充电器完全插好（不是歪在孔口）且两臂已复位？")
    ap.add_argument("--task", default="plug")
    ap.add_argument("--effort", default=None)
    ap.add_argument("--n", type=int, default=1)
    a = ap.parse_args(argv)
    cfg = load_cfg()
    if a.effort:
        cfg["effort"] = a.effort
    j = Judge(cfg, task=a.task, tag="selftest").warm()
    imgs = {Path(p).stem: np.asarray(Image.open(p).convert("RGB")) for p in a.selftest}
    t0 = time.monotonic()
    print("Codex:", j.status(wait=float(cfg["timeout_s"])), f"（{time.monotonic() - t0:.1f} s）")
    for _ in range(a.n):
        k = j.ask("grade", a.question, [("y", "成功"), ("n", "失败")], images=imgs, facts={"selftest": True}, safe="n",
                  human=lambda: "n")
        print("答案:", k)
    print(j.summary())
    j.close()
    return 0


if __name__ == "__main__":
    sys.exit(_selftest(sys.argv[1:]))
