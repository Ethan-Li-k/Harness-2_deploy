"""全程自动真机测试（T017，2026-11-11，omen/claude/fbbff244）：右手抓充电器 -> 交给左手 -> 左手插插排 -> 回 HOME。

只有这几处要人输入，其余全按默认自动做：
  开工 / 退出   服务（硬件节点、学生、KPNet、隧道）没起来时问要不要拉起；EVA 在运行时问要不要停；退出时问要不要停服务
  每次全程前    r = 录制并开始 / s = 开始（不录）/ q = 退出；两臂不在 HOME 时问要不要先张开夹爪回零
  插入时        碰到东西或到了设定深度：插好了吗（y 插好 / p 再压 2 mm / r 抬起重插 / n 没插进）
  结束时        张开夹爪并归零吗（y = 张开左夹爪、抬起 6 cm、两臂回 HOME / n = 不动）
异常情况（避障检查不过、超出最大行程、连续看不到充电器）仍会停下来问你；硬件故障直接停住。
自动部分（参数都在 robodojo/configs/real_run.yaml）：每次开始前在 HOME 重新锁定插排；S1-S3 学生策略（S1 中线约束、
交接防重叠开，交接夹正 T002 关）；交接后一律按"插脚平行于夹爪"处理（绕实测充电器点转正）；KPNet 预检不可达也照样往下做
（只有转 180 度才够得到时用转 180 度）；IK 到关节限位用最接近的位姿；限位上对不准就按最接近的位姿进入下一阶段；
KP 开始时右臂张开回 HOME；结束回零先左后右、夹爪张开。
动臂过程中：space 暂停，c 继续，q 停止（臂保持）。需要逐步手动调试时仍用 real_run.sh（菜单式）。

    bash robodojo/auto_run.sh
相机画面：启动时自动打开只读网页 http://127.0.0.1:8090（同 real_run）。
录像：robodojo/data/videos/<时间>_run<N>/3cams.mp4（三路并排，和网页同样的排列）+ 每台相机各一个 mp4，原分辨率 30 fps。
记录：robodojo/logs/auto_run_<时间>.txt（问答、命令、退出码）；每次全程一行汇总追加到 robodojo/logs/auto_run_runs.jsonl。
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import real_run as rr  # noqa: E402  (log / ask / run / robot / service / strip_info / newest / events / config / cameras)

rr.LOGF = HERE / "logs" / f"auto_run_{time.strftime('%Y%m%d_%H%M%S')}.txt"
RUNS = HERE / "logs" / "auto_run_runs.jsonl"
PY = rr.PY
# student_rollout.py asks these through its own key reader; auto_run answers them (in a pseudo-terminal, so your
# space / q still reach it)
STUDENT_ANSWERS = {"open both grippers": "y", "start the student": "y"}


def cfg(sec: str) -> dict:
    return rr.CFG.get(sec) or {}


def banner(t: str):
    print(f"\n\033[1;36m===== {t} =====\033[0m", flush=True)
    rr.log(f"== {t}", echo=False)


def run_pty(cmd: list, what: str, answers: dict[str, str]) -> int:
    """rr.run() in a pseudo-terminal: each prompt in `answers` is answered once with its key when it shows up."""
    import pty
    rr.log(f"执行: {what}: {' '.join(str(c) for c in cmd)}")
    pending, buf = dict(answers), b""

    def master_read(fd):
        nonlocal buf
        data = os.read(fd, 4096)
        buf = (buf + data)[-8192:]
        for pat in list(pending):
            if pat.encode() in buf:
                key = pending.pop(pat)
                os.write(fd, key.encode())
                rr.log(f"自动回答 '{pat} ...' -> {key}", echo=False)
                buf = b""
        return data

    rr.flush_tty()
    rc = os.waitstatus_to_exitcode(pty.spawn([str(c) for c in cmd], master_read))
    rr.log(f"结束: {what}: 退出码 {rc}")
    return rc


def services(rb) -> dict:
    return {"硬件节点": bool(rb and rb.get("node")), "学生服务": rr.service(26520), "KPNet": rr.service(26530)}


def bring_up() -> bool:
    while True:
        rr.reload_cfg()
        rb = rr.robot()
        sv = services(rb)
        if all(sv.values()):
            break
        print("服务: " + "，".join(f"{k} {'就绪' if v else '没起来'}" for k, v in sv.items()))
        k = rr.ask("要拉起服务吗？硬件节点没在运行时会被启动，启动时不在零位的臂会自动慢速回零（人站在急停旁）。",
                   [("y", "拉起服务（sim2real_run.sh up）"), ("q", "退出")], None)
        if k == "q":
            return False
        rr.run(["bash", HERE / "sim2real_run.sh", "up"], "拉起服务")
    if rb.get("eva"):
        k = rr.ask("EVA 在运行，会和测试抢着给机械臂发指令。", [("s", "停掉 EVA"), ("q", "退出")], None)
        if k == "q":
            return False
        rr.run(["bash", HERE / "stop_stack.sh"], "停 EVA")
    return True


def go_home(grippers: str = "open") -> int:
    vel = float(cfg("force_home").get("vel", 0.3))
    order = str(cfg("auto_run").get("home_order", "left-first"))
    banner("两臂回 HOME")
    return rr.run([PY, HERE / "force_home.py", "--yes", "--order", order, "--grippers", grippers, "--vel", str(vel)], "两臂回 HOME")


def end_question(why: str) -> str:
    k = rr.ask(f"{why}。张开夹爪并归零？", [("y", "张开两个夹爪 -> 两臂回 HOME（手里的东西会掉，先托住）"),
                                          ("n", "不动（臂保持在原地）")], None)
    if k == "y":
        go_home("open")
    return k


def start_recording(n: int):
    rc = cfg("recording")
    d = HERE / str(rc.get("dir", "data/videos")) / f"{time.strftime('%Y%m%d_%H%M%S')}_run{n}"
    cmd = ["nice", "-n", "10", PY, str(HERE / "cam_record.py"), "--out", str(d),
           "--crf", str(rc.get("crf", 14)), "--preset", str(rc.get("preset", "faster"))]
    if not rc.get("separate", True):
        cmd.append("--no-separate")
    (HERE / "logs").mkdir(exist_ok=True)
    p = subprocess.Popen(cmd, cwd=rr.REPO, stdin=subprocess.DEVNULL, stdout=open(HERE / "logs" / "cam_record.txt", "a"),
                         stderr=subprocess.STDOUT, start_new_session=True)   # own session: Ctrl-C stays with the arms
    for _ in range(60):
        if (d / "3cams.mp4").exists() or p.poll() is not None:
            break
        time.sleep(0.1)
    if p.poll() is not None:
        print(f"\033[1;31m录像没起来（退出码 {p.returncode}，看 robodojo/logs/cam_record.txt），这次不录。\033[0m")
        return None
    rr.log(f"录像中: {d}")
    return p, d


def stop_recording(rec) -> dict:
    p, d = rec
    p.send_signal(signal.SIGINT)
    try:
        p.wait(90)
    except subprocess.TimeoutExpired:
        p.terminate()
        p.wait(10)
    try:
        info = json.loads((d / "info.json").read_text())
    except (OSError, ValueError):
        info = {}
    rr.log(f"录像已保存: {d / '3cams.mp4'}（{info.get('duration_s')} s，补帧 {info.get('filled_frames')}，"
           f"{info.get('sizes_mb', {}).get('3cams')} MB）" + ("" if p.returncode == 0 else f"，录像程序退出码 {p.returncode}"))
    return dict(dir=str(d), duration_s=info.get("duration_s"), ok=p.returncode == 0)


def relock() -> bool:
    if not cfg("auto_run").get("relock_each_run", True):
        return rr.strip_info() is not None
    banner("锁定插排（不动臂）")
    rc = rr.run([PY, rr.KPI, "--lock-strip"], "锁定插排")
    si = rr.strip_info()
    if si is None:
        print("\033[1;31m锁定插排失败，也没有旧的锁定：这次不做。左腕相机要看到插排（两臂在 HOME）。\033[0m")
        return False
    if rc != 0 or si["age_min"] > 1.0:
        print(f"\033[1;33m重新锁定失败（退出码 {rc}），用 {si['age_min']:.0f} 分钟前的锁定。\033[0m")
    return True


def body(n: int, rb: dict, at_home: bool) -> dict:
    out: dict = {}
    # ---- S1-S3
    banner(f"第 {n} 次  S1-S3 学生策略：右手抓起 -> 搬运 -> 交给左手")
    opts = list(rr.STUDENT_OPTS)
    if not at_home:
        opts += ["--home-tol-deg", "360"]
    if cfg("student").get("upright_grasp_default"):
        opts += ["--upright-grasp"]
    before = rr.newest("student_rollout")
    rc = run_pty([PY, rr.ROLLOUT, "--stop-after", "S3", "--hold-at-end", *opts, *rr.S13_OPTS], "S1-S3", STUDENT_ANSWERS)
    d = rr.newest("student_rollout")
    d = d if d != before else None
    res = next((e for e in reversed(rr.events(d)) if e.get("kind") == "result"), {}) if d else {}
    out.update(s13=res.get("result", f"rc {rc}"), s13_ok=rc == 0, rollout=str(d) if d else None)
    if rc != 0:
        out["home"] = end_question(f"S1-S3 没有完成交接（{out['s13']}，退出码 {rc}）")
        return out
    rb = rr.robot() or {}
    if not rb.get("node") or not rr.holding(rb.get("grip_l", 1.0)):
        out["home"] = end_question(f"左夹爪开度 {rb.get('grip_l', float('nan')):.2f}，看起来没接住充电器，不做插入")
        return out
    # ---- KP
    banner(f"第 {n} 次  KP：右臂回 HOME -> 左手接近 -> 精对准 -> 插入（按插脚平行于夹爪）")
    kopts = ["--auto", "--tilt", "straight", "--stop-after", "insert", "--strip-max-age-min", "100000", "--no-grip-check"]
    if rb["right_err"] > rr.HOME_TOL or rb["grip_r"] < 0.9:
        kopts.append("--right-away")
    before = rr.newest("kp_insert")
    rc = rr.run([PY, rr.KPI, *kopts, *rr.KP_OPTS], "KP")
    d = rr.newest("kp_insert")
    d = d if d != before else None
    ev = rr.events(d) if d else []
    last = lambda kind: next((e for e in reversed(ev) if e.get("kind") == kind), None)  # noqa: E731
    verdict, endq, home = last("verdict"), last("end_question"), last("home_requested")
    out.update(kp=str(d) if d else None, kp_result=(last("end") or {}).get("result", f"rc {rc}"),
               inserted=None if verdict is None else verdict.get("inserted"))
    if home is not None:
        out["home"] = "y"
        go_home("open")
    elif endq is not None:
        out["home"] = endq.get("answer")
        print("臂保持在原地。下一次开始前会问你要不要回零。")
    else:   # kp_insert ended before its end question (aborted / fault)
        out["home"] = end_question(f"KP 中途结束（{out['kp_result']}）")
    return out


def one_run(n: int, record: bool) -> dict | None:
    rr.reload_cfg()
    rb = rr.robot()
    if not rb or not rb.get("node"):
        print("读不到硬件节点。")
        return None
    if rb.get("fault"):
        print(f"\033[1;31m硬件故障: {rb['fault']}，不动。\033[0m")
        return None
    if rb.get("eva") and not bring_up():
        return None
    at_home = max(rb["left_err"], rb["right_err"]) <= rr.HOME_TOL
    if not at_home:
        k = rr.ask(f"两臂不在 HOME（左 {rb['left_err']:.1f} / 右 {rb['right_err']:.1f} 度）。",
                   [("h", "张开夹爪并归零，然后开始"), ("g", "就从这里开始"), ("b", "取消这次")], None)
        if k == "b":
            return None
        if k == "h":
            if go_home("open") != 0:
                return None
            rb = rr.robot() or rb
            at_home = rb.get("node") and max(rb["left_err"], rb["right_err"]) <= rr.HOME_TOL
    if at_home and not relock():
        return None
    summary = dict(t=time.strftime("%F %H:%M:%S"), run=n)
    rec = start_recording(n) if record else None
    try:
        summary.update(body(n, rb, at_home))
    finally:
        if rec:
            summary["video"] = stop_recording(rec)
    RUNS.parent.mkdir(exist_ok=True)
    with open(RUNS, "a") as f:
        f.write(json.dumps(summary, ensure_ascii=False) + "\n")
    ins = {True: "插好了", False: "没插进", None: "没到插入判断"}[summary.get("inserted")]
    rr.log(f"第 {n} 次结果: S1-S3 {summary.get('s13')} | KP {summary.get('kp_result', '-')} | {ins}"
           + (f" | 录像 {summary['video']['dir']}" if summary.get("video") else ""))
    return summary


def show(n: int, done: list):
    rb = rr.robot()
    print("\n" + "=" * 78)
    if rb and rb.get("node"):
        print(f"机械臂: 离 HOME 左 {rb['left_err']:.1f} / 右 {rb['right_err']:.1f} 度 | 夹爪 左 {rb['grip_l']:.2f} / "
              f"右 {rb['grip_r']:.2f} | 硬件故障: {rb['fault'] or '无'} | EVA: {'在运行' if rb.get('eva') else '已停'}")
    else:
        print("机械臂: 读不到硬件节点")
    print(f"相机画面: {rr.CAM_URL + '（运行中）' if rr.cams_up() else '没有运行'} | " +
          "，".join(f"{k} {'就绪' if v else '没起来'}" for k, v in services(rb).items() if k != "硬件节点"))
    print(rr.cfg_line())
    if done:
        ok = sum(1 for s in done if s.get("inserted"))
        print(f"本次会话: {len(done)} 次全程，插好 {ok} 次")
    return rb


def main() -> int:
    os.chdir(rr.REPO)
    rr.reload_cfg()
    rr.log(f"auto_run 开始，记录 {rr.LOGF}")
    if not bring_up():
        return 0
    if "--no-cams" not in sys.argv and cfg("real_run").get("cams", True):
        rr.start_cams()
    done: list[dict] = []
    n = 0
    try:
        while True:
            try:
                rr.reload_cfg()
                show(n + 1, done)
                k = rr.ask(f"第 {n + 1} 次全程", [("r", "录制并开始"), ("s", "开始（不录制）"), ("q", "退出")], None)
                if k == "q":
                    break
                n += 1
                s = one_run(n, record=k == "r")
                if s:
                    done.append(s)
            except KeyboardInterrupt:
                print("\n(Ctrl-C) 回到开始提示；再按一次 Ctrl-C 退出。")
                try:
                    time.sleep(1.5)
                except KeyboardInterrupt:
                    break
        rb = rr.robot()
        if rb and rb.get("node"):
            print(f"两臂离 HOME 左 {rb['left_err']:.1f} / 右 {rb['right_err']:.1f} 度。")
        k = rr.ask("退出前要停服务吗？", [("n", "不停，保持运行"), ("y", "停掉：隧道、学生/KPNet 服务、硬件节点（sim2real_run.sh down，两臂应在 HOME）")],
                   None)
        if k == "y":
            rr.run(["bash", HERE / "sim2real_run.sh", "down"], "停服务")
    finally:
        rr.stop_cams()
        rr.log(f"auto_run 退出：{n} 次全程，插好 {sum(1 for s in done if s.get('inserted'))} 次")
    return 0


if __name__ == "__main__":
    sys.exit(main())
