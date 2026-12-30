"""镜像全程自动真机测试（T020，2026-11-12，win/claude/1fb48433）：充电器在左、插排在右。
左手抓起充电器 -> 交给右手 -> 右手插进插排"右数第二片"（和原来同一个插座）-> 回 HOME。照 auto_run.py（11-12 00:27
插好那一版）镜像。

做法：现有脚本一个不改，让它们在"镜像世界"里照常跑"右抓左插"——
  mirror_shim.py   在真实硬件节点和脚本之间做左右镜像（关节、夹爪、三路图像、指令），本脚本在后台起停它；
  KPNet 镜像实例    lzk5090 tmux real-kp-mirror-26531（同一个 v3A 权重，虚拟标定 = 真实右腕的镜像），mirror_kp.sh 起停；
  student_rollout  学生 s13s-1600 + S1 中线约束 + 交接防重叠，参数和 auto_run 完全相同（读 real_run.yaml student 一节），
                   只是观测 / 指令走中转，S1 中线约束用虚拟标定 calib/calibration_mirror.json；
  kp_insert        经 mirror_exec.py 运行，参数和 auto_run 相同（--auto --tilt straight --stop-after insert ...）。
录像、相机网页、结束回 HOME、张开夹爪都直接用真实节点（录的是真实画面，不带线框）。
每次开始前两臂先从真实 HOME 慢慢挪到"镜像 HOME"（mirror_exec.py home，最多约 5 度，J6 为主）：两臂编码器零位不对称，
这样学生在镜像世界里看到的起始状态和原来右抓时的标准 HOME 一样（差 <= 0.5 度），插排也在这个姿态锁定（= 原来锁定视角的镜像）。

只有这几处要人输入（和 auto_run 一样）：
  开工 / 退出   服务没起来时问要不要拉起；EVA 在运行时问要不要停；退出时问要不要停服务
  每次全程前    r = 录制并开始 / s = 开始（不录）/ q = 退出；两臂不在 HOME 时问要不要先张开夹爪回零
  插入时        碰到东西或到了设定深度：插好了吗（y 插好 / p 再压 2 mm / r 抬起重插 / n 没插进）
  结束时        张开夹爪并归零吗（y = 张开右夹爪、抬起 6 cm、两臂回 HOME / n = 不动）
动臂过程中：space 暂停，c 继续，q 停止（臂保持）。

    bash robodojo/mirror_run.sh            # 正式运行
    bash robodojo/mirror_run.sh --check    # 不动臂：摆好插排后确认右腕看到全部 4 片、打印目标插座的真实坐标
摆放（真实世界）：插排平移到右侧，方向不变（不要转 180 度），目标插座 = 右数第二片（configs/mirror_run.yaml
  target_socket: right2；left2 = 严格镜像的左数第二片），目标插座约在 x 0.33 / y -0.29 m（原来 x 0.328 / y +0.294 的镜像）；
  充电器放左侧，约 x 0.29-0.41 / y +0.31（原来右侧位置的镜像）。两臂在 HOME 时右腕要能看到全部 4 片插座。
镜像专有参数：robodojo/configs/mirror_run.yaml（插入偏置用真实工位系写）；其余参数照旧读 configs/real_run.yaml。
记录：logs/mirror_run_<时间>.txt；每次一行汇总 logs/mirror_run_runs.jsonl；学生 / KP 记录在 data/mirror/ 下。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import auto_run as ar  # noqa: E402  (run_pty / start_recording / stop_recording / banner)
import real_run as rr  # noqa: E402

rr.LOGF = HERE / "logs" / f"mirror_run_{time.strftime('%Y%m%d_%H%M%S')}.txt"
RUNS = HERE / "logs" / "mirror_run_runs.jsonl"
PY = rr.PY
MCFG_PATH = HERE / "configs" / "mirror_run.yaml"
CALIB_REAL = HERE / "calib" / "calibration_v3.1.json"
CALIB_MIRROR = HERE / "calib" / "calibration_mirror.json"
SHIM_STATUS = HERE / "run" / "mirror_shim.json"
KP_MIRROR_PORT = 26531
OBS, ACT = "tcp://127.0.0.1:5565", "tcp://127.0.0.1:5566"
DATA = HERE / "data" / "mirror"
MDEF = dict(target_socket="right2", target_shift_real_mm=[0.0, -3.5, 0.0], plane_z_m=0.03, home_order="right-first",
            align_vel=0.1, wrist_gray_world=True)
_shim: subprocess.Popen | None = None


def mcfg() -> dict:
    """configs/mirror_run.yaml 的 mirror 一节（缺的项用 MDEF）。写错了抛 rr.run_config.ConfigError。"""
    out = dict(MDEF)
    if MCFG_PATH.is_file():
        import yaml
        try:
            c = (yaml.safe_load(MCFG_PATH.read_text(encoding="utf-8")) or {}).get("mirror") or {}
        except yaml.YAMLError as e:
            raise rr.run_config.ConfigError(f"{MCFG_PATH} 格式错误: {e}") from None
        bad = set(c) - set(MDEF)
        if bad:
            raise rr.run_config.ConfigError(f"{MCFG_PATH}: 不认识的参数 {sorted(bad)}")
        out.update(c)
    out["target_shift_real_mm"] = rr.run_config.xyz(out["target_shift_real_mm"], "mirror.target_shift_real_mm")
    if out["target_socket"] not in ("right2", "left2"):
        raise rr.run_config.ConfigError(f"{MCFG_PATH}: target_socket 只能是 right2 / left2，现在是 {out['target_socket']!r}")
    return out


def home_errors(rb: dict) -> dict:
    """两臂离真实 HOME 和离"镜像 HOME"（真实关节，= 镜像世界的标准 HOME）各多少度。"""
    import numpy as np
    from mirror_geom import Mirror
    from student_rollout import home_pose
    q = np.asarray(rb["q"], float)
    mh = Mirror(CALIB_REAL).joints(home_pose())
    err = lambda ref, idx: float(np.degrees(np.abs(q[idx] - ref[idx]).max()))  # noqa: E731
    L_, R_ = np.arange(0, 6), np.arange(7, 13)
    return dict(real=max(err(home_pose(), L_), err(home_pose(), R_)), mirror=max(err(mh, L_), err(mh, R_)))


def align_mirror_home() -> bool:
    """真实 HOME -> 镜像 HOME（镜像世界里的 force_home，两臂同时，慢速，夹爪张开）。"""
    ar.banner("两臂挪到镜像 HOME（最多约 5 度）")
    vel = float(mcfg().get("align_vel", 0.1))
    rc = rr.run([PY, HERE / "mirror_exec.py", "home", "--yes", "--order", "together", "--grippers", "open", "--vel", str(vel)],
                "两臂到镜像 HOME")
    return rc == 0


def virtual_shift(real_mm) -> list[float]:
    """真实工位系的偏置 -> 镜像世界（kp_insert 用）：y 取反。"""
    x, y, z = real_mm
    return [x, -y, z]


# ------------------------------------------------------------------ services
def shim_up() -> bool:
    try:
        s = json.loads(SHIM_STATUS.read_text())
    except (OSError, ValueError):
        return False
    return (not s.get("stopped") and time.time() - s.get("t", 0) < 3 and _shim is not None and _shim.poll() is None
            and s.get("obs_out", 0) > 0)


def start_shim(plane_z: float, gray_world: bool = True) -> bool:
    global _shim
    if _shim is not None and _shim.poll() is None:
        return shim_up()
    if not CALIB_MIRROR.is_file():     # 部署时已放好；万一没有，按真实标定现生成（内容是确定的）
        from mirror_geom import Mirror
        CALIB_MIRROR.write_text(json.dumps(Mirror(CALIB_REAL).calibration_json(), indent=1))
    # 上一次 mirror_run 非正常退出时可能留下中转进程（它在自己的会话里），占着 5565 / 5566：先停掉
    subprocess.run(["pkill", "-f", str(HERE / "mirror_shim.py")], check=False)
    time.sleep(0.3)
    SHIM_STATUS.unlink(missing_ok=True)
    out = HERE / "logs" / "mirror_shim.txt"
    out.parent.mkdir(exist_ok=True)
    _shim = subprocess.Popen([PY, str(HERE / "mirror_shim.py"), "--calib", str(CALIB_REAL), "--plane-z", str(plane_z),
                              "--gray-world", "cam_left_wrist" if gray_world else ""],
                             cwd=rr.REPO, stdin=subprocess.DEVNULL, stdout=open(out, "a"), stderr=subprocess.STDOUT,
                             start_new_session=True)            # 自己的会话：Ctrl-C 不会打断中转
    for _ in range(100):
        if shim_up() or _shim.poll() is not None:
            break
        time.sleep(0.1)
    ok = shim_up()
    rr.log(f"镜像中转 {'已启动' if ok else '没起来（看 robodojo/logs/mirror_shim.txt）'}，pid {_shim.pid}")
    return ok


def stop_shim():
    if _shim is not None and _shim.poll() is None:
        _shim.terminate()
        try:
            _shim.wait(5)
        except subprocess.TimeoutExpired:
            _shim.kill()
        rr.log("镜像中转已停", echo=False)


def services(rb) -> dict:
    return {"硬件节点": bool(rb and rb.get("node")), "学生服务": rr.service(26520),
            "KPNet 镜像实例": rr.service(KP_MIRROR_PORT), "镜像中转": shim_up()}


def bring_up() -> bool:
    while True:
        rr.reload_cfg()
        rb = rr.robot()
        sv = services(rb)
        if sv["硬件节点"] and sv["学生服务"] and sv["KPNet 镜像实例"]:
            break
        print("服务: " + "，".join(f"{k} {'就绪' if v else '没起来'}" for k, v in sv.items() if k != "镜像中转"))
        k = rr.ask("要拉起服务吗？硬件节点没在运行时会被启动，启动时不在零位的臂会自动慢速回零（人站在急停旁）。",
                   [("y", "拉起服务（sim2real_run.sh up + mirror_kp.sh up）"), ("q", "退出")], None)
        if k == "q":
            return False
        if not (sv["硬件节点"] and sv["学生服务"]):
            rr.run(["bash", HERE / "sim2real_run.sh", "up"], "拉起服务")
        if not rr.service(KP_MIRROR_PORT):
            rr.run(["bash", HERE / "mirror_kp.sh", "up"], "拉起 KPNet 镜像实例")
    if rb.get("eva"):
        k = rr.ask("EVA 在运行，会和测试抢着给机械臂发指令。", [("s", "停掉 EVA"), ("q", "退出")], None)
        if k == "q":
            return False
        rr.run(["bash", HERE / "stop_stack.sh"], "停 EVA")
    try:
        mc = mcfg()
    except rr.run_config.ConfigError as e:
        print(f"\033[1;31m{e}\033[0m")
        return False
    if not start_shim(float(mc["plane_z_m"]), bool(mc["wrist_gray_world"])):
        print("\033[1;31m镜像中转没起来，不能开始（看 robodojo/logs/mirror_shim.txt）。\033[0m")
        return False
    return True


# ------------------------------------------------------------------ steps
def newest(d: Path) -> Path | None:
    ds = sorted(p for p in d.glob("[0-9]*_[0-9]*") if p.is_dir())
    return ds[-1] if ds else None


def go_home(grippers: str = "open") -> int:
    """真实节点上回 HOME（不经过镜像）：先右后左 = 原来"先左后右"的镜像（先撤插入手）。"""
    vel = float(ar.cfg("force_home").get("vel", 0.3))
    order = str(mcfg().get("home_order", "right-first"))
    ar.banner("两臂回 HOME")
    return rr.run([PY, HERE / "force_home.py", "--yes", "--order", order, "--grippers", grippers, "--vel", str(vel)], "两臂回 HOME")


def end_question(why: str) -> str:
    k = rr.ask(f"{why}。张开夹爪并归零？", [("y", "张开两个夹爪 -> 两臂回 HOME（手里的东西会掉，先托住）"),
                                          ("n", "不动（臂保持在原地）")], None)
    if k == "y":
        go_home("open")
    return k


def relock() -> bool:
    ar.banner("锁定插排（不动臂；右腕看插排，要看到全部 4 片）")
    rc = rr.run([PY, HERE / "mirror_exec.py", "lock"], "锁定插排（镜像）")
    if rc != 0:
        print("\033[1;31m锁定插排失败：这次不做（不沿用旧的锁定，免得插错片）。\033[0m")
        return False
    return True


def body(n: int, rb: dict, at_home: bool, mc: dict) -> dict:
    out: dict = {"mirror": True}
    # ---- S1-S3（镜像世界里"右手抓、交给左手" = 真实世界里左手抓、交给右手）
    ar.banner(f"第 {n} 次  S1-S3 学生策略：左手抓起 -> 搬运 -> 交给右手")
    opts = list(rr.STUDENT_OPTS)          # 两臂已在镜像 HOME：学生按默认 5 度检查起步姿态，和 auto_run 一样
    if ar.cfg("student").get("upright_grasp_default"):
        print("（交接夹正 T002 在镜像模式下不支持，这次不开。）")
    opts += ["--obs-endpoint", OBS, "--action-endpoint", ACT, "--calib", str(CALIB_MIRROR), "--out", str(DATA / "student_rollout")]
    before = newest(DATA / "student_rollout")
    rc = ar.run_pty([PY, rr.ROLLOUT, "--stop-after", "S3", "--hold-at-end", *opts, *rr.S13_OPTS], "S1-S3（镜像）",
                    ar.STUDENT_ANSWERS)
    d = newest(DATA / "student_rollout")
    d = d if d != before else None
    res = next((e for e in reversed(rr.events(d)) if e.get("kind") == "result"), {}) if d else {}
    out.update(s13=res.get("result", f"rc {rc}"), s13_ok=rc == 0, rollout=str(d) if d else None)
    if rc != 0:
        out["home"] = end_question(f"S1-S3 没有完成交接（{out['s13']}，退出码 {rc}）")
        return out
    rb = rr.robot() or {}                                   # 真实节点：接物手 = 真实右手
    if not rb.get("node") or not rr.holding(rb.get("grip_r", 1.0)):
        out["home"] = end_question(f"右夹爪开度 {rb.get('grip_r', float('nan')):.2f}，看起来没接住充电器，不做插入")
        return out
    # ---- KP（镜像世界里左手插 = 真实右手插）
    ar.banner(f"第 {n} 次  KP：左臂回 HOME -> 右手接近 -> 精对准 -> 插入（按插脚平行于夹爪）")
    import mirror_exec as mx
    sock = mx.socket_shift_mm(mc["target_socket"])          # 换插座：沿锁定的插排长轴挪整片（right2 = 42 mm）
    sh = [a + b for a, b in zip(virtual_shift(mc["target_shift_real_mm"]), sock)]
    out.update(target_socket=mc["target_socket"], kp_shift_virtual_mm=[round(v, 2) for v in sh])
    rr.log(f"目标插座 {'右数第二片' if mc['target_socket'] == 'right2' else '左数第二片'}；镜像世界目标偏置 "
           f"{sh[0]:+.1f} / {sh[1]:+.1f} / {sh[2]:+.1f} mm（含换插座 {sock[0]:+.1f} / {sock[1]:+.1f} / {sock[2]:+.1f}）")
    kopts = ["--auto", "--tilt", "straight", "--stop-after", "insert", "--strip-max-age-min", "100000", "--no-grip-check",
             "--target-shift-mm", *[f"{v:g}" for v in sh]]
    if rb["left_err"] > rr.HOME_TOL or rb["grip_l"] < 0.9:  # 真实左臂（给出手）不在 HOME / 没张开 -> 先张开回 HOME
        kopts.append("--right-away")
    before = newest(DATA / "data" / "kp_insert")
    rc = rr.run([PY, HERE / "mirror_exec.py", "kp", *kopts, *rr.KP_OPTS], "KP（镜像）")
    d = newest(DATA / "data" / "kp_insert")
    d = d if d != before else None
    ev = rr.events(d) if d else []
    last = lambda kind: next((e for e in reversed(ev) if e.get("kind") == kind), None)  # noqa: E731
    verdict, endq, home = last("verdict"), last("end_question"), last("home_requested")
    out.update(kp=str(d) if d else None, kp_result=(last("end") or {}).get("result", f"rc {rc}"),
               inserted=None if verdict is None else verdict.get("inserted"), target_shift_real_mm=mc["target_shift_real_mm"])
    if home is not None:
        out["home"] = "y"
        go_home("open")
    elif endq is not None:
        out["home"] = endq.get("answer")
        print("臂保持在原地。下一次开始前会问你要不要回零。")
    else:
        out["home"] = end_question(f"KP 中途结束（{out['kp_result']}）")
    return out


def one_run(n: int, record: bool) -> dict | None:
    rr.reload_cfg()
    try:
        mc = mcfg()
    except rr.run_config.ConfigError as e:
        print(f"\033[1;31m{e}\033[0m")
        return None
    if rr.CFG_ERR:
        print(f"\033[1;31m配置文件有错，不开始: {rr.CFG_ERR}\033[0m")
        return None
    rb = rr.robot()
    if not rb or not rb.get("node"):
        print("读不到硬件节点。")
        return None
    if rb.get("fault"):
        print(f"\033[1;31m硬件故障: {rb['fault']}，不动。\033[0m")
        return None
    if rb.get("eva") and not bring_up():
        return None
    if not shim_up() and not start_shim(float(mc["plane_z_m"]), bool(mc["wrist_gray_world"])):
        print("\033[1;31m镜像中转没在运行，不开始。\033[0m")
        return None
    he = home_errors(rb)
    at_home = min(he["real"], he["mirror"]) <= rr.HOME_TOL
    if not at_home:
        k = rr.ask(f"两臂不在 HOME（左 {rb['left_err']:.1f} / 右 {rb['right_err']:.1f} 度）。",
                   [("h", "张开夹爪并归零，然后开始"), ("b", "取消这次")], None)
        if k == "b":
            return None
        if go_home("open") != 0:
            return None
        rb = rr.robot() or rb
        he = home_errors(rb) if rb.get("node") else dict(real=999.0, mirror=999.0)
        at_home = min(he["real"], he["mirror"]) <= rr.HOME_TOL
    if not at_home:
        print("\033[1;31m两臂不在 HOME，没法锁定插排（右腕要在 HOME 看插排）。镜像模式不沿用旧锁定，这次不做。\033[0m")
        return None
    if he["mirror"] > 1.0 and not align_mirror_home():
        print("\033[1;31m没挪到镜像 HOME，这次不做。\033[0m")
        return None
    if not relock():
        return None
    summary = dict(t=time.strftime("%F %H:%M:%S"), run=n)
    rec = ar.start_recording(n) if record else None
    try:
        summary.update(body(n, rb, at_home, mc))
    finally:
        if rec:
            summary["video"] = ar.stop_recording(rec)
    RUNS.parent.mkdir(exist_ok=True)
    with open(RUNS, "a") as f:
        f.write(json.dumps(summary, ensure_ascii=False) + "\n")
    ins = {True: "插好了", False: "没插进", None: "没到插入判断"}[summary.get("inserted")]
    rr.log(f"第 {n} 次结果（镜像）: S1-S3 {summary.get('s13')} | KP {summary.get('kp_result', '-')} | {ins}"
           + (f" | 录像 {summary['video']['dir']}" if summary.get("video") else ""))
    return summary


def show(done: list):
    rb = rr.robot()
    print("\n" + "=" * 78)
    print("\033[1;35m镜像模式：充电器在左、插排在右（左手抓 -> 交给右手 -> 右手插）\033[0m")
    if rb and rb.get("node"):
        print(f"机械臂: 离 HOME 左 {rb['left_err']:.1f} / 右 {rb['right_err']:.1f} 度 | 夹爪 左 {rb['grip_l']:.2f} / "
              f"右 {rb['grip_r']:.2f} | 硬件故障: {rb['fault'] or '无'} | EVA: {'在运行' if rb.get('eva') else '已停'}")
    else:
        print("机械臂: 读不到硬件节点")
    print(f"相机画面: {rr.CAM_URL + '（运行中，真实画面）' if rr.cams_up() else '没有运行'} | " +
          "，".join(f"{k} {'就绪' if v else '没起来'}" for k, v in services(rb).items() if k != "硬件节点"))
    try:
        mc = mcfg()
        x, y, z = mc["target_shift_real_mm"]
        print(f"镜像配置: {MCFG_PATH} | 目标 {'右数第二片' if mc['target_socket'] == 'right2' else '左数第二片'} | "
              f"插入偏置（真实工位系）x {x:+.1f} y {y:+.1f} z {z:+.1f} mm | 回零 {mc['home_order']}")
    except rr.run_config.ConfigError as e:
        print(f"\033[1;31m{e}\033[0m")
    if done:
        print(f"本次会话: {len(done)} 次全程，插好 {sum(1 for s in done if s.get('inserted'))} 次")
    return rb


def main() -> int:
    os.chdir(rr.REPO)
    rr.reload_cfg()
    rr.log(f"mirror_run 开始，记录 {rr.LOGF}")
    try:
        if not bring_up():
            return 0
        if "--check" in sys.argv:
            # 不动臂：摆插排时用。拉起中转 -> 镜像锁定插排（要看到 4 片）-> 打印目标插座的真实坐标，然后退出
            rb = rr.robot() or {}
            if rb.get("node"):
                he = home_errors(rb)
                print(f"两臂离真实 HOME {he['real']:.1f} 度，离镜像 HOME {he['mirror']:.1f} 度（正式开始时会先挪到镜像 HOME）")
            ok = relock()
            if ok:
                mc = mcfg()
                print(f"这次会插: {'右数第二片' if mc['target_socket'] == 'right2' else '左数第二片'}"
                      f"（configs/mirror_run.yaml target_socket）。目标插座最好在 x 0.33 / y -0.29 m 附近（原来插的位置的镜像）。")
            return 0 if ok else 1
        if "--no-cams" not in sys.argv and ar.cfg("real_run").get("cams", True):
            rr.start_cams()
        done: list[dict] = []
        n = 0
        while True:
            try:
                rr.reload_cfg()
                show(done)
                k = rr.ask(f"第 {n + 1} 次全程（镜像）", [("r", "录制并开始"), ("s", "开始（不录制）"), ("q", "退出")], None)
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
        k = rr.ask("退出前要停服务吗？", [("n", "不停，保持运行"),
                                     ("y", "停掉：KPNet 镜像实例 + 隧道、学生/KPNet 服务、硬件节点（两臂应在 HOME）")], None)
        if k == "y":
            rr.run(["bash", HERE / "mirror_kp.sh", "down"], "停 KPNet 镜像实例")
            rr.run(["bash", HERE / "sim2real_run.sh", "down"], "停服务")
        rr.log(f"mirror_run 退出：{n} 次全程，插好 {sum(1 for s in done if s.get('inserted'))} 次")
    finally:
        stop_shim()
        rr.stop_cams()
    return 0


if __name__ == "__main__":
    sys.exit(main())
