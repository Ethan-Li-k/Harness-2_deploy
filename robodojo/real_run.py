"""全程真机测试（T017 重构，2026-11-11，omen/claude/fbbff244）：右手抓充电器 -> 交给左手 -> 左手插插排 -> 回 HOME。

决定权全在人：脚本只显示状态和建议，每一步先问，回答什么就执行什么；不替人判断"够不够得到""能不能回零"。
从任何状态都能接着做（例如 S3 完成、左手悬空）：每轮重新读机械臂状态，菜单里任选下一步。
会让机械臂运动的步骤只能由站在机械臂旁、手放在急停上的人执行。

    bash robodojo/real_run.sh          （= 下面这行，带上 env.sh 的环境）
    ~/anaconda3/envs/eva-teleop/bin/python robodojo/real_run.py

三台相机：启动时在后台打开只读查看器 cam_view.py（不连动作端口），有桌面就自动开浏览器 http://127.0.0.1:8090；
  菜单 c 重新打开；ssh 登录时按提示做端口转发；CAM_HOST=0.0.0.0 让局域网其他电脑也能看；--no-cams 不开。
可调参数：robodojo/configs/real_run.yaml（插入偏置、各阶段高度/精度/速度、学生策略参数、回零速度、相机）。
  每一步开始前重新读，改完保存下一步就生效；菜单 e 直接打开它编辑。文件写错时会显示错在哪，S1-S3/KP/回零不会启动。
菜单回车 = 采用"建议"那一项。动臂过程中：space 暂停，c 继续，q 停止（臂保持在原地）。Ctrl-C 回到菜单 / 退出。
各步调用的程序（都在 robodojo/）：
  S1-S3   student_rollout.py --stop-after S1|S2|S3 --hold-at-end（S1 中线约束 T016、交接防重叠 T001 默认开；
          它启动后会打印约束状态，再问一次是否开始）
  KP      kp_insert.py --human：预检、倾斜模型、限位、避障、行程、卡住、看不到 都改成问人
  张开夹爪 open_gripper.py；回零 force_home.py --yes（不做规划/夹爪/避障检查）；锁定插排 kp_insert.py --lock-strip
记录：每次问答、执行的命令和退出码写到 robodojo/logs/real_run_<时间>.txt；状态写在 robodojo/run/real_run_state.json。
"""
from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import termios
import time
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for _p in (str(REPO), str(REPO / "src"), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_config  # noqa: E402

PY = sys.executable
ROLLOUT, KPI = HERE / "student_rollout.py", HERE / "kp_insert.py"
STRIP, STATE = HERE / "run" / "kp_strip.json", HERE / "run" / "real_run_state.json"
LOGF = HERE / "logs" / f"real_run_{time.strftime('%Y%m%d_%H%M%S')}.txt"
# 学生策略默认参数（与 sim2real_run.sh / student_test.sh 相同，2026-11-10 21:36 验证，11-11 T001 收紧 hold band）；
# 配置文件 student 一节里写了的项覆盖这些
STUDENT_DEFAULTS = dict(anchor="command", anchor_tol_deg=3, grip_min_closed=15, grip_open_confirm=3,
                        handover_zone_m=0.15, hold_band=[0.3, 0.5])
S13_OPTS, KP_OPTS = shlex.split(os.environ.get("S13_OPTS", "")), shlex.split(os.environ.get("KP_OPTS", ""))
HOLD = (0.08, 0.75)     # 夹爪开度在这个范围内 = 看起来夹着东西（只用于显示和建议）
# 下面这些每一步前从配置文件刷新（reload_cfg）
CFG: dict = {}
CFG_ERR: str | None = None
HOME_TOL = 5.0          # 度：只用于显示和建议
STRIP_MAX_MIN = 120.0   # kp_insert 认可的锁定时长（超过时问人）
STUDENT_OPTS: list[str] = []
CAM_PORT, CAM_HOST = 8090, "127.0.0.1"
CAM_URL = f"http://127.0.0.1:{CAM_PORT}"


def student_opts(sec: dict) -> list[str]:
    """配置文件 student 一节 -> student_rollout.py 参数"""
    sec = {**STUDENT_DEFAULTS, **sec}
    sec.pop("upright_grasp_default", None)
    extra = [str(x) for x in (sec.pop("extra_args", None) or [])]
    out = [] if sec.pop("s1_midline", True) else ["--no-s1-midline"]
    for k, v in sec.items():
        flag = "--" + k.replace("_", "-")
        if isinstance(v, bool):
            out += [flag] if v else []
        elif isinstance(v, (list, tuple)):
            out += [flag, *map(str, v)]
        else:
            out += [flag, str(v)]
    return out + extra


def reload_cfg() -> bool:
    """重读配置文件。写错时保留上一次读到的值，记下错误（依赖它的步骤不启动）。"""
    global CFG, CFG_ERR, HOME_TOL, STRIP_MAX_MIN, STUDENT_OPTS
    try:
        CFG, CFG_ERR = run_config.load(), None
        run_config.xyz((CFG.get("kp_insert") or {}).get("target_shift_mm", [0, 0, 0]), "kp_insert.target_shift_mm")
    except run_config.ConfigError as e:
        CFG_ERR = str(e)
    HOME_TOL = float((CFG.get("real_run") or {}).get("home_tol_deg", 5.0))
    STRIP_MAX_MIN = float((CFG.get("kp_insert") or {}).get("strip_max_age_min", 120.0))
    STUDENT_OPTS = student_opts(CFG.get("student") or {})
    return CFG_ERR is None


def cfg_ok() -> bool:
    if reload_cfg():
        return True
    print(f"\n\033[1;31m{CFG_ERR}\033[0m\n先改好配置文件（菜单 e），这一步没有执行。")
    return False


def cfg_line() -> str:
    if CFG_ERR:
        return f"\033[1;31m配置文件有错（S1-S3/KP/回零不会启动，菜单 e 修改）: {CFG_ERR}\033[0m"
    kp = CFG.get("kp_insert") or {}
    try:
        x, y, z = run_config.xyz(kp.get("target_shift_mm", [0, 0, 0]), "")
    except run_config.ConfigError:
        x = y = z = float("nan")
    return (f"配置: {run_config.PATH} | 插入偏置 x {x:+.1f} y {y:+.1f} z {z:+.1f} mm | "
            f"平行转轴 {kp.get('straight_pivot', 'charger')}")


def cam_settings():
    global CAM_PORT, CAM_HOST, CAM_URL
    rr = CFG.get("real_run") or {}
    CAM_PORT = int(os.environ.get("CAM_PORT") or rr.get("cam_port", 8090))
    CAM_HOST = os.environ.get("CAM_HOST") or str(rr.get("cam_host", "127.0.0.1"))
    CAM_URL = f"http://127.0.0.1:{CAM_PORT}"


# ----------------------------------------------------------------------------- 记录 / 提问

def log(msg: str, echo: bool = True):
    if echo:
        print(msg, flush=True)
    LOGF.parent.mkdir(parents=True, exist_ok=True)
    with open(LOGF, "a") as f:
        f.write(f"{time.strftime('%H:%M:%S')} {msg}\n")


def flush_tty():
    """丢掉之前多按的回车，免得它们被当成对下一个问题的回答。"""
    try:
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    except (termios.error, OSError, ValueError):
        pass


def ask(question: str, options: list[tuple[str, str]], default: str | None = None, list_options: bool = True) -> str:
    """一行问题 + 选项；回车 = default（None 时必须明确回答）。返回选项键。"""
    keys = [k for k, _ in options]
    flush_tty()
    print(f"\n\033[1;33m{question}\033[0m")
    for k, t in options if list_options else ():
        print(f"   {k} = {t}" + ("   ← 回车" if k == default else ""))
    while True:
        try:
            ans = input("> ").strip().lower()
        except EOFError:
            ans = "q" if "q" in keys else ""
        if not ans and default is not None:
            ans = default
        if ans in keys:
            log(f"问: {question} | 答: {ans} ({dict(options)[ans]})", echo=False)
            return ans
        print(f"   请输入 {' / '.join(keys)}")


def run(cmd: list, what: str) -> int:
    """执行一个步骤（子进程继承终端：它自己的按键/提问照常可用）。Ctrl-C 交给子进程处理，等它退出。"""
    log(f"执行: {what}: {' '.join(shlex.quote(str(c)) for c in cmd)}")
    p = subprocess.Popen([str(c) for c in cmd], cwd=REPO)
    while True:
        try:
            rc = p.wait()
            break
        except KeyboardInterrupt:
            print("\n(Ctrl-C 已交给正在运行的程序，等它停下 ...)", flush=True)
    log(f"结束: {what}: 退出码 {rc}")
    return rc


# ----------------------------------------------------------------------------- 相机画面

_cam_proc: subprocess.Popen | None = None


def cams_up() -> bool:
    try:
        with urllib.request.urlopen(CAM_URL + "/state", timeout=1) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


def start_cams(open_page: bool = True):
    """后台起只读查看器（独立进程组：Ctrl-C 不会关掉它；本脚本退出时关掉）；有桌面就打开浏览器。"""
    global _cam_proc
    cam_settings()
    if not cams_up():
        out = HERE / "logs" / "cam_view.txt"
        out.parent.mkdir(parents=True, exist_ok=True)
        rr = CFG.get("real_run") or {}
        _cam_proc = subprocess.Popen(["nice", "-n", "19", PY, str(HERE / "cam_view.py"), "--host", CAM_HOST, "--port", str(CAM_PORT),
                                      "--fps", str(rr.get("cam_fps", 10)), "--quality", str(rr.get("cam_quality", 75))],
                                     cwd=REPO, stdin=subprocess.DEVNULL, stdout=open(out, "a"), stderr=subprocess.STDOUT,
                                     start_new_session=True)
        for _ in range(40):
            if cams_up() or _cam_proc.poll() is not None:
                break
            time.sleep(0.25)
        if not cams_up():
            log(f"相机查看器没起来，看 {out}")
            return
        log(f"相机画面: {CAM_URL}（只读查看器 pid {_cam_proc.pid}）")
    if not open_page:
        return
    if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
        try:
            subprocess.Popen(["xdg-open", CAM_URL], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, start_new_session=True)
            print(f"已让浏览器打开 {CAM_URL}（没弹出来就手动打开这个地址）")
            return
        except OSError:
            pass
    print(f"这个终端没有桌面（ssh 登录？）。在你面前那台电脑上另开一个终端运行\n"
          f"    ssh -N -L {CAM_PORT}:127.0.0.1:{CAM_PORT} franka@<franka 的地址>\n"
          f"  然后浏览器打开 {CAM_URL}。或者用 CAM_HOST=0.0.0.0 bash robodojo/real_run.sh 启动，"
          f"直接打开 http://<franka 的地址>:{CAM_PORT}")


def stop_cams():
    if _cam_proc is not None and _cam_proc.poll() is None:
        _cam_proc.terminate()
        try:
            _cam_proc.wait(3)
        except subprocess.TimeoutExpired:
            _cam_proc.kill()


# ----------------------------------------------------------------------------- 状态

def load_state() -> dict:
    try:
        return json.loads(STATE.read_text())
    except (OSError, ValueError):
        return {}


def save_state(st: dict):
    st["t"] = time.time()
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(st, ensure_ascii=False, indent=1))


def robot() -> dict | None:
    """只读：一帧关节/夹爪/故障（不连动作端口）。节点不在时返回 None。"""
    try:
        from student_rollout import GRIPS, NodeLink, eva_running, home_pose
    except Exception as e:  # noqa: BLE001
        print(f"(读不到机械臂状态: {e})")
        return None
    out = dict(eva=eva_running())
    node = NodeLink("tcp://127.0.0.1:5555", None)
    try:
        node.wait_ready(3.0)
        q, _, fault, _, _ = node.snapshot()
    except Exception:  # noqa: BLE001
        return dict(out, node=False)
    finally:
        node.close()
    home = home_pose()
    err = lambda idx: float(np.degrees(np.abs(q[idx] - home[idx]).max()))
    return dict(out, node=True, fault=fault, q=q, left_err=err(np.arange(0, 6)), right_err=err(np.arange(7, 13)),
                grip_l=float(q[GRIPS[0]]), grip_r=float(q[GRIPS[1]]))


def service(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2) as r:
            return '"ready": true' in r.read().decode(errors="ignore")
    except Exception:  # noqa: BLE001
        return False


def strip_info() -> dict | None:
    try:
        s = json.loads(STRIP.read_text())
    except (OSError, ValueError):
        return None
    return dict(age_min=(time.time() - s["t"]) / 60, x=s["T"][0][3], y=s["T"][1][3])


def newest(sub: str) -> Path | None:
    ds = sorted(p for p in (HERE / "data" / sub).glob("[0-9]*_[0-9]*") if p.is_dir())
    return ds[-1] if ds else None


def events(d: Path) -> list[dict]:
    try:
        return [json.loads(l) for l in (d / "events.jsonl").read_text().splitlines() if l.strip()]
    except (OSError, ValueError):
        return []


def holding(g: float) -> bool:
    return HOLD[0] < g < HOLD[1]


# ----------------------------------------------------------------------------- 菜单

MENU = [("1", "S1-S3 学生策略：右手抓起 -> 搬运 -> 交给左手（含 S1 中线约束、交接防重叠）"),
        ("2", "KP 接近：左手把充电器移到插孔上方 35 mm 后停"),
        ("3", "KP 精对准：插孔上方 10 mm 对准后停（之后请目视确认插脚竖直、正对插孔）"),
        ("4", "KP 插入 -> 松手 -> 抬起 6 cm"),
        ("5", "张开夹爪"),
        ("6", "两臂回 HOME（强制，不做规划检查）"),
        ("7", "锁定插排（左腕相机要能看到插排，一般两臂在 HOME）"),
        ("8", "启动服务：硬件节点 + 学生 + KPNet + 隧道"),
        ("9", "停 EVA（它会和本脚本抢指令）"),
        ("r", "看最近一次 S1-S3 / KP 的摘要"),
        ("c", "三台相机画面（只读网页；没在运行就打开）"),
        ("e", "编辑配置文件（插入偏置等参数；保存后下一步生效）"),
        ("q", "退出（机械臂保持当前位置）")]


def show(rb: dict | None, st: dict) -> str:
    print("\n" + "=" * 78)
    if rb is None or not rb.get("node"):
        print("机械臂: 读不到硬件节点（没启动？）")
    else:
        print(f"机械臂: 左臂离 HOME {rb['left_err']:.1f} 度，右臂 {rb['right_err']:.1f} 度 | 夹爪开度 左 {rb['grip_l']:.2f}"
              f"{'（像是夹着东西）' if holding(rb['grip_l']) else ''} / 右 {rb['grip_r']:.2f}"
              f"{'（像是夹着东西）' if holding(rb['grip_r']) else ''} | 硬件故障: {rb['fault'] or '无'}")
    if rb is not None:
        print(f"EVA: {'在运行（会抢指令）' if rb.get('eva') else '已停'} | 学生服务: {'就绪' if service(26520) else '连不上'}"
              f" | KPNet: {'就绪' if service(26530) else '连不上'}")
    print(f"相机画面: {CAM_URL + '（运行中）' if cams_up() else '没有运行（选 c 打开）'}")
    print(cfg_line())
    si = strip_info()
    print("插排锁定: " + ("没有" if si is None else f"{si['age_min']:.0f} 分钟前，插孔 x {si['x']:.3f} y {si['y']:.3f} m"
                        + (f"（超过 {STRIP_MAX_MIN:.0f} 分钟，KP 前会问你照用还是重锁）" if si['age_min'] > STRIP_MAX_MIN else "")))
    if st.get("last"):
        print(f"上一步: {st['last']}，结果 {st.get('result')}（{time.strftime('%H:%M', time.localtime(st.get('t', 0)))}）"
              + (f"；倾斜模型: {'按平行' if st.get('tilt') == 'straight' else '按 KPNet'}" if st.get("tilt") else ""))
    # 建议（只是建议）
    sug = "q"
    if rb is None or not rb.get("node"):
        sug = "8"
    elif rb.get("fault"):
        sug = "q"
    elif rb.get("eva"):
        sug = "9"
    elif holding(rb["grip_l"]) and not holding(rb["grip_r"]):
        nxt = {("kp_approach", "approach"): "3", ("kp_align", "align"): "4"}
        sug = nxt.get((st.get("last"), st.get("result")), "2")
        if st.get("last") == "kp_full" and st.get("result") in ("released", "seated"):
            sug = "6"
    elif max(rb["left_err"], rb["right_err"]) <= HOME_TOL:
        si = strip_info()
        sug = "7" if si is None or si["age_min"] > STRIP_MAX_MIN - 30 else "1"
    else:
        sug = "6"
    print("-" * 78)
    for k, t in MENU:
        print(f" {k}  {t}" + ("   ← 建议" if k == sug else ""))
    return sug


# ----------------------------------------------------------------------------- 各步骤

def need_eva_stopped(rb) -> bool:
    if rb is None or not rb.get("eva"):
        return True
    k = ask("EVA 在运行，会和本步骤抢着给机械臂发指令。", [("s", "先停 EVA 再继续"), ("g", "不停，照样继续"), ("b", "返回菜单")], "s")
    if k == "b":
        return False
    if k == "s":
        run(["bash", HERE / "stop_stack.sh"], "停 EVA")
    return True


def step_s13(rb, st):
    if not cfg_ok() or not need_eva_stopped(rb):
        return
    opts = list(STUDENT_OPTS)
    if rb and rb.get("node") and max(rb["left_err"], rb["right_err"]) > HOME_TOL:
        k = ask(f"两臂离 HOME 左 {rb['left_err']:.1f} / 右 {rb['right_err']:.1f} 度（学生策略是从 HOME 开始训练的；"
                f"student_rollout 默认只在 {HOME_TOL:.0f} 度内启动）。",
                [("h", "先回 HOME（回菜单后选 6）"), ("g", "就从这里开始"), ("b", "返回菜单")], "h")
        if k != "g":
            return
        opts += ["--home-tol-deg", "360"]
    stage = ask("跑到哪一段停?", [("3", "S3 交接完成（全程）"), ("2", "S2 搬到交接位置"), ("1", "S1 抓起抬高"), ("b", "返回菜单")], "3")
    if stage == "b":
        return
    up = ask("交接时把充电器夹正（T002 --upright-grasp）？它依赖 KPNet 的倾斜读数，20:19 实测充电器平行时该读数为 12 度，"
             "打开可能反而把充电器转歪。", [("n", "关"), ("y", "开")],
             "y" if (CFG.get("student") or {}).get("upright_grasp_default") else "n")
    if up == "y":
        opts += ["--upright-grasp"]
    print("\n启动后先看它打印的约束状态（应有 'S1 midline guard on' 和 'handover guard on'），再回答它的 'start the student?'。")
    before = newest("student_rollout")
    rc = run([PY, ROLLOUT, "--stop-after", f"S{stage}", "--hold-at-end", *opts, *S13_OPTS], f"S1-S{stage}")
    d = newest("student_rollout")
    d = d if d != before else None
    res = next((e for e in reversed(events(d)) if e.get("kind") == "result"), {}) if d else {}
    st.update(last=f"s1-s{stage}", result=res.get("result", f"rc {rc}"), rollout=str(d), tilt=None)
    save_state(st)
    if d:
        run([PY, HERE / "full_test_report.py", "--rollout", d], "摘要")


def step_kp(rb, st, stop_after: str):
    if not cfg_ok() or not need_eva_stopped(rb):
        return
    opts = ["--human", "--stop-after", stop_after]
    si = strip_info()
    if si is None:
        print("还没有插排锁定：先选 7。")
        return
    if si["age_min"] > STRIP_MAX_MIN:
        k = ask(f"插排锁定是 {si['age_min']:.0f} 分钟前的（插孔 x {si['x']:.3f} y {si['y']:.3f}）。插排之后挪过吗？",
                [("u", "没挪过，照用"), ("b", "返回菜单（重锁选 7，要两臂在 HOME）")], "u")
        if k == "b":
            return
        opts += ["--strip-max-age-min", "100000"]
    if rb and rb.get("node"):
        if rb["right_err"] > HOME_TOL or rb["grip_r"] < 0.9:
            k = ask(f"右臂离 HOME {rb['right_err']:.1f} 度、右夹爪开度 {rb['grip_r']:.2f}。KP 开始前右手怎么办？",
                    [("y", "先张开右夹爪并把右臂移回 HOME（交接后通常要这样）"), ("n", "不动右臂"), ("b", "返回菜单")], "y")
            if k == "b":
                return
            if k == "y":
                opts += ["--right-away"]
        if not holding(rb["grip_l"]):
            k = ask(f"左夹爪开度 {rb['grip_l']:.2f}，看起来没有夹住充电器（夹住约 0.42）。",
                    [("c", "照样继续"), ("b", "返回菜单")], "b")
            if k == "b":
                return
            opts += ["--no-grip-check"]
    tilt = st.get("tilt")
    choices = [("a", "先看 KPNet 的倾斜读数和可达性，再由我决定"), ("p", "按插脚平行于夹爪处理"), ("k", "按 KPNet 读数")]
    if tilt:
        choices.insert(0, ("s", f"和上一步一样（{'按平行' if tilt == 'straight' else '按 KPNet'}）"))
    k = ask("充电器在左夹爪里的倾斜按什么算？（左腕相机看充电器尾部，KPNet 的倾斜读数可能偏十几度）", choices,
            "s" if tilt else "a")
    mode = {"a": "ask", "p": "straight", "k": "kpnet", "s": tilt}[k]
    opts += ["--tilt", mode]
    before = newest("kp_insert")
    rc = run([PY, KPI, *opts, *KP_OPTS], f"KP 到 {stop_after}")
    d = newest("kp_insert")
    d = d if d != before else None
    ev = events(d) if d else []
    end = next((e for e in reversed(ev) if e.get("kind") == "end"), {})
    chosen = next((e["mode"] for e in reversed(ev) if e.get("kind") == "tilt_choice"), None) or (mode if mode != "ask" else None)
    name = {"approach": "kp_approach", "align": "kp_align"}.get(stop_after, "kp_full")
    st.update(last=name, result=end.get("result", f"rc {rc}"), kp=str(d), tilt=chosen or st.get("tilt"))
    save_state(st)
    if d:
        run([PY, HERE / "full_test_report.py", "--kp", d], "摘要")
    if stop_after == "align" and end.get("result") == "align":
        print("\n请目视确认：插脚竖直、正对右数第二片插孔。确认后选 4 插入；不对就选 2/3 重新对准或 6 回零。")


def step_open(rb, st):
    k = ask("张开哪个夹爪？手里有充电器的话它会掉，先用手托住。", [("l", "左"), ("r", "右"), ("2", "两个"), ("b", "返回菜单")], None)
    if k == "b" or not need_eva_stopped(rb):
        return
    rc = run([PY, HERE / "open_gripper.py", {"l": "left", "r": "right", "2": "both"}[k]], "张开夹爪")
    st.update(last=f"open_{k}", result=f"rc {rc}")
    save_state(st)


def step_home(rb, st):
    if rb and rb.get("node"):
        print(f"\n左臂离 HOME {rb['left_err']:.1f} 度，右臂 {rb['right_err']:.1f} 度；夹爪 左 {rb['grip_l']:.2f} / 右 {rb['grip_r']:.2f}")
    if not reload_cfg():   # 回零不因配置文件写错而拒绝：用上一次读到的值（或默认 0.3）
        print(f"\033[1;31m{CFG_ERR}\033[0m\n（回零照常可用，速度用上一次读到的值）")
    vel = float((CFG.get("force_home") or {}).get("vel", 0.3))
    k = ask(f"两臂回 HOME（关节直线，{vel:.2f} rad/s，不做规划/避障检查）。先动哪只？",
            [("l", "先左臂、再右臂"), ("r", "先右臂、再左臂"), ("t", "两臂同时"), ("b", "返回菜单")], None)
    if k == "b" or not need_eva_stopped(rb):
        return
    g = ask("夹爪怎么办？", [("o", "先张开两个夹爪（手里的东西会掉，先取下或托住）"), ("k", "保持（夹着的继续夹紧）")], "o")
    rc = run([PY, HERE / "force_home.py", "--yes", "--order", {"l": "left-first", "r": "right-first", "t": "together"}[k],
              "--grippers", {"o": "open", "k": "keep"}[g], "--vel", str(vel)], "回 HOME")
    st.update(last="home", result=f"rc {rc}", tilt=None)
    save_state(st)


def step_lock(rb, st):
    if rb and rb.get("node") and max(rb["left_err"], rb["right_err"]) > HOME_TOL:
        k = ask(f"两臂不在 HOME（左 {rb['left_err']:.1f} / 右 {rb['right_err']:.1f} 度），左腕相机可能看不到插排。",
                [("c", "照样锁定"), ("b", "返回菜单")], "b")
        if k == "b":
            return
    if not service(26530):
        print("KPNet 服务连不上：先选 8。")
        return
    print("锁定插排（不动臂）：左腕相机要看到至少两片插座。挪过插排就要重新锁定。")
    rc = run([PY, KPI, "--lock-strip"], "锁定插排")
    si = strip_info()
    if si:
        print(f"插排: 插孔 x {si['x']:.3f} y {si['y']:.3f} m（{si['age_min']:.0f} 分钟前）")
    st.update(last="lock", result=f"rc {rc}")
    save_state(st)


def step_up(rb, st):
    k = ask("启动服务。注意：硬件节点没在运行时会被启动，启动时不在零位的臂会自动慢速回零（人站在急停旁）。",
            [("y", "启动"), ("b", "返回菜单")], "y")
    if k == "y":
        run(["bash", HERE / "sim2real_run.sh", "up"], "启动服务")


def step_edit(rb, st):
    path = run_config.PATH
    if not path.is_file():
        print(f"配置文件不存在: {path}（所有参数用默认值）")
        return
    ed = os.environ.get("EDITOR") or shutil.which("nano") or shutil.which("vim") or shutil.which("vi")
    if ed:
        print(f"用 {ed} 打开 {path}；改完保存退出（nano: Ctrl-O 回车保存，Ctrl-X 退出）。")
        run([ed, str(path)], "编辑配置")
    else:
        print(f"没找到编辑器，请用别的方式编辑: {path}")
    print(cfg_line() if reload_cfg() else f"\033[1;31m{CFG_ERR}\033[0m")


def step_report(rb, st):
    r = Path(st["rollout"]) if st.get("rollout") else newest("student_rollout")
    kp = Path(st["kp"]) if st.get("kp") else newest("kp_insert")
    run([PY, HERE / "full_test_report.py", "--strip", *(["--rollout", r] if r else []), *(["--kp", kp] if kp else [])], "摘要")


def main() -> int:
    os.chdir(REPO)
    st = load_state()
    log(f"real_run 开始，记录 {LOGF}")
    reload_cfg()
    log(cfg_line())
    if "--no-cams" not in sys.argv and (CFG.get("real_run") or {}).get("cams", True):
        start_cams()
    try:
        return loop(st)
    finally:
        stop_cams()


def loop(st) -> int:
    while True:
        try:
            reload_cfg()
            rb = robot()
            sug = show(rb, st)
            k = ask(f"下一步？（输入编号；回车 = 建议的 {sug}）", MENU, sug, list_options=False)
            if k == "q":
                log("退出（机械臂保持当前位置）")
                return 0
            {"1": step_s13, "2": lambda r, s: step_kp(r, s, "approach"), "3": lambda r, s: step_kp(r, s, "align"),
             "4": lambda r, s: step_kp(r, s, "release"), "5": step_open, "6": step_home, "7": step_lock,
             "8": step_up, "9": lambda r, s: run(["bash", HERE / "stop_stack.sh"], "停 EVA"), "r": step_report,
             "c": lambda r, s: start_cams(), "e": step_edit}[k](rb, st)
        except KeyboardInterrupt:
            print("\n(Ctrl-C) 回到菜单；再按一次 Ctrl-C 退出。")
            try:
                time.sleep(1.5)
            except KeyboardInterrupt:
                log("退出（机械臂保持当前位置）")
                return 0


if __name__ == "__main__":
    sys.exit(main())
