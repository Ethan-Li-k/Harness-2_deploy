"""同侧全程自动真机测试（T021，2026-11-12，win/claude/1fb48433）：充电器和插排在同一侧。

    bash robodojo/sameside_run.sh left     # 充电器和插排都在左
    bash robodojo/sameside_run.sh right    # 充电器和插排都在右
    bash robodojo/sameside_run.sh left --check / right --check   # 不动臂：锁定插排、打印目标插座坐标

做法 = 仿真里同侧的成熟方案（/mnt/lizekai/PLUG-PIPELINE-20261106.md 10.x"同侧复用异侧 checkpoint"，官方同侧 57/58）：
先把充电器搬到另一侧桌面，再原样跑异侧全流程。
  left  : 锁定插排（原方向，左腕看）-> [录像开始] -> 两臂到镜像 HOME -> 左手 S1 抓起（镜像世界里的学生，带 S1 中线约束）
          -> 左手把充电器搬到右侧放下、回 HOME（relocate.py）-> 两臂回 HOME -> auto_run 的整条链
          （右手抓 -> 交给左手 -> 左手插"右数第二片"，参数全读 configs/real_run.yaml，和 auto_run 完全相同）
  right : 两臂到镜像 HOME -> 锁定插排（镜像世界，右腕看）-> 两臂回 HOME -> [录像开始] -> 右手 S1 抓起（原方向学生，带 S1 中线约束）
          -> 右手把充电器搬到左侧放下、回 HOME -> 两臂到镜像 HOME -> mirror_run 的整条链
          （左手抓 -> 交给右手 -> 右手插，目标插座 / 偏置读 configs/mirror_run.yaml）
要人输入的地方和 auto_run / mirror_run 一样：开始（r 录像 / s / q）、插好了吗（y / p / r / n）、张开夹爪并归零（y / n）、拉起 / 停服务。
动臂过程中：space 暂停，c 继续，q 停止（臂保持）。

摆放（真实工位系）：
  left  : 插排在左，和原来一样（右数第二片约 x 0.33 / y +0.29）；充电器在左侧、插排前面或旁边、左手够得到的地方
          （镜像过来相当于原来右手抓的位置：约 x 0.29-0.41 / y +0.25..+0.31，别压在插排上）。
  right : 插排平移到右侧、方向不变（右数第二片约 x 0.33 / y -0.29）；充电器在右侧，约 x 0.29-0.41 / y -0.25..-0.31。
  两种情况插排都要整条在锁定那只手的腕部相机里（右侧时要看到全部 4 片）。
可调参数：
  configs/sameside_run.yaml   搬运放下的位置、高度、速度（本流程专有）
  configs/real_run.yaml       学生、KP、录像、回零（left 的后半段 = auto_run；两侧的 S1 学生参数）
  configs/mirror_run.yaml     right 的后半段 = mirror_run（target_socket、插入偏置、回零顺序）
记录：logs/sameside_run_<时间>.txt；每次一行汇总 logs/sameside_run_runs.jsonl；S1 / 搬运记录在 data/sameside/、data/relocate/。
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import mirror_run as mrn  # noqa: E402  (imports auto_run as ar, real_run as rr)

ar, rr = mrn.ar, mrn.rr
rr.LOGF = HERE / "logs" / f"sameside_run_{time.strftime('%Y%m%d_%H%M%S')}.txt"
RUNS = HERE / "logs" / "sameside_run_runs.jsonl"
PY = rr.PY
SCFG_PATH = HERE / "configs" / "sameside_run.yaml"
DATA = HERE / "data" / "sameside"
SDEF = dict(place_left_side_xy_m=[0.30, 0.15], place_right_side_xy_m=[0.30, -0.15], place_up_mm=5.0, carry_up_m=0.08,
            lin_vel=0.05, max_vel=0.3, contact_mm=6.0, release_lift_mm=60.0)
SIDE_TXT = {"left": "充电器和插排都在左", "right": "充电器和插排都在右"}


def scfg() -> dict:
    out = dict(SDEF)
    if SCFG_PATH.is_file():
        import yaml
        try:
            c = (yaml.safe_load(SCFG_PATH.read_text(encoding="utf-8")) or {}).get("sameside") or {}
        except yaml.YAMLError as e:
            raise rr.run_config.ConfigError(f"{SCFG_PATH} 格式错误: {e}") from None
        bad = set(c) - set(SDEF)
        if bad:
            raise rr.run_config.ConfigError(f"{SCFG_PATH}: 不认识的参数 {sorted(bad)}")
        out.update(c)
    for k in ("place_left_side_xy_m", "place_right_side_xy_m"):
        v = out[k]
        if not (isinstance(v, (list, tuple)) and len(v) == 2):
            raise rr.run_config.ConfigError(f"{SCFG_PATH}: {k} 应该写成 [x, y]，现在是 {v!r}")
        out[k] = [float(v[0]), float(v[1])]
    return out


# ------------------------------------------------------------------ services
def bring_up() -> bool:
    while True:
        rr.reload_cfg()
        rb = rr.robot()
        sv = {"硬件节点": bool(rb and rb.get("node")), "学生服务": rr.service(26520), "KPNet": rr.service(26530),
              "KPNet 镜像实例": rr.service(mrn.KP_MIRROR_PORT)}
        if all(sv.values()):
            break
        print("服务: " + "，".join(f"{k} {'就绪' if v else '没起来'}" for k, v in sv.items()))
        k = rr.ask("要拉起服务吗？硬件节点没在运行时会被启动，启动时不在零位的臂会自动慢速回零（人站在急停旁）。",
                   [("y", "拉起服务（sim2real_run.sh up + mirror_kp.sh up）"), ("q", "退出")], None)
        if k == "q":
            return False
        if not (sv["硬件节点"] and sv["学生服务"] and sv["KPNet"]):
            rr.run(["bash", HERE / "sim2real_run.sh", "up"], "拉起服务")
        if not rr.service(mrn.KP_MIRROR_PORT):
            rr.run(["bash", HERE / "mirror_kp.sh", "up"], "拉起 KPNet 镜像实例")
    if rb.get("eva"):
        k = rr.ask("EVA 在运行，会和测试抢着给机械臂发指令。", [("s", "停掉 EVA"), ("q", "退出")], None)
        if k == "q":
            return False
        rr.run(["bash", HERE / "stop_stack.sh"], "停 EVA")
    try:
        mc = mrn.mcfg(); scfg()
    except rr.run_config.ConfigError as e:
        print(f"\033[1;31m{e}\033[0m")
        return False
    if not mrn.start_shim(float(mc["plane_z_m"]), bool(mc["wrist_gray_world"])):
        print("\033[1;31m镜像中转没起来，不能开始（看 robodojo/logs/mirror_shim.txt）。\033[0m")
        return False
    return True


# ------------------------------------------------------------------ steps
def real_home() -> int:
    """两臂直线回真实 HOME（两臂同时、夹爪张开；只在两臂都空手、离 HOME 不远时用）。"""
    vel = float(ar.cfg("force_home").get("vel", 0.3))
    return rr.run([PY, HERE / "force_home.py", "--yes", "--order", "together", "--grippers", "open", "--vel", str(vel)],
                  "两臂回真实 HOME")


def s1(side: str, n: int) -> tuple[int, Path | None]:
    """抓起手（= 充电器那一侧的手）跑学生 S1，抓起后保持。left 在镜像世界里跑（= 原来右手 S1 + 中线约束的镜像）。"""
    hand = "左手" if side == "left" else "右手"
    ar.banner(f"第 {n} 次  S1 学生策略：{hand}抓起充电器（之后搬到另一侧）")
    opts = list(rr.STUDENT_OPTS)
    out_dir = DATA / ("student_rollout_mirror" if side == "left" else "student_rollout")
    if side == "left":
        opts += ["--obs-endpoint", mrn.OBS, "--action-endpoint", mrn.ACT, "--calib", str(mrn.CALIB_MIRROR)]
    opts += ["--out", str(out_dir)]
    before = mrn.newest(out_dir)
    rc = ar.run_pty([PY, rr.ROLLOUT, "--stop-after", "S1", "--hold-at-end", *opts, *rr.S13_OPTS], f"S1（{hand}）",
                    ar.STUDENT_ANSWERS)
    d = mrn.newest(out_dir)
    return rc, (d if d != before else None)


def relocate(side: str, rollout: Path | None, sc: dict) -> int:
    arm = side                                   # 抓起手 = 充电器那一侧的手
    to = sc["place_right_side_xy_m"] if side == "left" else sc["place_left_side_xy_m"]
    ar.banner(f"{'左手' if arm == 'left' else '右手'}把充电器搬到{'右' if side == 'left' else '左'}侧 "
              f"x {to[0]:.2f} / y {to[1]:+.2f} 放下，回 HOME")
    cmd = [PY, HERE / "relocate.py", "--arm", arm, "--to", f"{to[0]:g}", f"{to[1]:g}",
           "--place-up-mm", f"{sc['place_up_mm']:g}", "--carry-up-m", f"{sc['carry_up_m']:g}", "--lin-vel", f"{sc['lin_vel']:g}",
           "--max-vel", f"{sc['max_vel']:g}", "--contact-mm", f"{sc['contact_mm']:g}", "--release-lift-mm", f"{sc['release_lift_mm']:g}"]
    if rollout is not None:
        cmd += ["--rollout", str(rollout)] + (["--rollout-mirror"] if side == "left" else [])
    return rr.run(cmd, "搬运放下")


def one_run(side: str, n: int, record: bool) -> dict | None:
    rr.reload_cfg()
    try:
        mc, sc = mrn.mcfg(), scfg()
    except rr.run_config.ConfigError as e:
        print(f"\033[1;31m{e}\033[0m"); return None
    if rr.CFG_ERR:
        print(f"\033[1;31m配置文件有错，不开始: {rr.CFG_ERR}\033[0m"); return None
    rb = rr.robot()
    if not rb or not rb.get("node"):
        print("读不到硬件节点。"); return None
    if rb.get("fault"):
        print(f"\033[1;31m硬件故障: {rb['fault']}，不动。\033[0m"); return None
    if rb.get("eva") and not bring_up():
        return None
    if not mrn.shim_up() and not mrn.start_shim(float(mc["plane_z_m"]), bool(mc["wrist_gray_world"])):
        print("\033[1;31m镜像中转没在运行，不开始。\033[0m"); return None
    he = mrn.home_errors(rb)
    if min(he["real"], he["mirror"]) > rr.HOME_TOL:
        k = rr.ask(f"两臂不在 HOME（左 {rb['left_err']:.1f} / 右 {rb['right_err']:.1f} 度）。",
                   [("h", "张开夹爪并归零，然后开始"), ("b", "取消这次")], None)
        if k == "b" or mrn.go_home("open") != 0:
            return None
        rb = rr.robot() or rb
        he = mrn.home_errors(rb)
        if min(he["real"], he["mirror"]) > rr.HOME_TOL:
            print("\033[1;31m两臂没回到 HOME，这次不做。\033[0m"); return None
    # ---- 锁定插排（不动臂，录像前）
    if side == "left":
        if he["real"] > 1.0 and real_home() != 0:
            return None
        if not ar.relock():
            return None
    else:
        if he["mirror"] > 1.0 and not mrn.align_mirror_home():
            return None
        if not mrn.relock():
            return None
        if real_home() != 0:
            return None
    summary = dict(t=time.strftime("%F %H:%M:%S"), run=n, layout=f"same_{side}")
    rec = ar.start_recording(n) if record else None
    try:
        summary.update(body(side, n, sc))
    finally:
        if rec:
            summary["video"] = ar.stop_recording(rec)
    RUNS.parent.mkdir(exist_ok=True)
    with open(RUNS, "a") as f:
        f.write(json.dumps(summary, ensure_ascii=False) + "\n")
    ins = {True: "插好了", False: "没插进", None: "没到插入判断"}[summary.get("inserted")]
    rr.log(f"第 {n} 次结果（{SIDE_TXT[side]}）: S1 {summary.get('s1')} | 搬运 {summary.get('relocate')} | "
           f"S1-S3 {summary.get('s13', '-')} | KP {summary.get('kp_result', '-')} | {ins}"
           + (f" | 录像 {summary['video']['dir']}" if summary.get("video") else ""))
    return summary


def body(side: str, n: int, sc: dict) -> dict:
    out: dict = {}
    # ---- 1. 抓起手 S1
    if side == "left" and not mrn.align_mirror_home():
        out["s1"] = "align_failed"; return out
    rc, d = s1(side, n)
    res = next((e for e in reversed(rr.events(d)) if e.get("kind") == "result"), {}) if d else {}
    out.update(s1=res.get("result", f"rc {rc}"), s1_rollout=str(d) if d else None)
    rb = rr.robot() or {}
    grip = rb.get("grip_l" if side == "left" else "grip_r", 1.0)
    if rc != 0 or not rr.holding(grip):
        out["home"] = mrn.end_question(f"S1 没有抓起充电器（{out['s1']}，夹爪开度 {grip:.2f}）")
        return out
    # ---- 2. 搬到另一侧放下，抓起手回 HOME
    rc = relocate(side, d, sc)
    out["relocate"] = "ok" if rc == 0 else f"rc {rc}"
    if rc != 0:
        out["home"] = mrn.end_question(f"搬运没有完成（退出码 {rc}）")
        return out
    # ---- 3. 异侧整条链
    if side == "left":
        if real_home() != 0:
            out["home"] = mrn.end_question("两臂没回到 HOME"); return out
        out.update(ar.body(n, rr.robot() or {}, True))
    else:
        if not mrn.align_mirror_home():
            out["home"] = mrn.end_question("两臂没挪到镜像 HOME"); return out
        out.update(mrn.body(n, rr.robot() or {}, True, mrn.mcfg()))
    return out


def show(side: str, done: list):
    rb = rr.robot()
    print("\n" + "=" * 78)
    print(f"\033[1;35m同侧模式：{SIDE_TXT[side]}（{'左手抓 -> 搬到右侧 -> 右手抓 -> 交给左手 -> 左手插' if side == 'left' else '右手抓 -> 搬到左侧 -> 左手抓 -> 交给右手 -> 右手插'}）\033[0m")
    if rb and rb.get("node"):
        print(f"机械臂: 离 HOME 左 {rb['left_err']:.1f} / 右 {rb['right_err']:.1f} 度 | 夹爪 左 {rb['grip_l']:.2f} / "
              f"右 {rb['grip_r']:.2f} | 硬件故障: {rb['fault'] or '无'} | EVA: {'在运行' if rb.get('eva') else '已停'}")
    try:
        sc = scfg()
        to = sc["place_right_side_xy_m"] if side == "left" else sc["place_left_side_xy_m"]
        print(f"搬运放下位置: x {to[0]:.2f} / y {to[1]:+.2f}（{SCFG_PATH.name}）| " + (rr.cfg_line() if side == "left" else
              f"镜像后半段: 目标 {'右数第二片' if mrn.mcfg()['target_socket'] == 'right2' else '左数第二片'}（{mrn.MCFG_PATH.name}）"))
    except rr.run_config.ConfigError as e:
        print(f"\033[1;31m{e}\033[0m")
    if done:
        print(f"本次会话: {len(done)} 次全程，插好 {sum(1 for s in done if s.get('inserted'))} 次")


def main() -> int:
    side = next((s for s in sys.argv[1:] if s in ("left", "right")), None)
    if side is None:
        print(__doc__); return 2
    os.chdir(rr.REPO)
    rr.reload_cfg()
    rr.log(f"sameside_run {side} 开始，记录 {rr.LOGF}")
    try:
        if not bring_up():
            return 0
        if "--check" in sys.argv:
            rb = rr.robot() or {}
            if side == "left":
                print("锁定插排（原方向，左腕看；两臂应在真实 HOME）"); ok = ar.relock()
                if ok:
                    T = json.loads(rr.STRIP.read_text())["T"]       # 插排位姿；目标片中心 = 插排系 (+21 mm, 0, 0)
                    print(f"右数第二片中心约在 x {T[0][3] + 0.021 * T[0][0]:.3f} / y {T[1][3] + 0.021 * T[1][0]:+.3f} m")
            else:
                if rb.get("node"):
                    he = mrn.home_errors(rb)
                    print(f"两臂离真实 HOME {he['real']:.1f} 度，离镜像 HOME {he['mirror']:.1f} 度（锁定在镜像 HOME 做更准）")
                ok = mrn.relock()
            return 0 if ok else 1
        if "--no-cams" not in sys.argv and ar.cfg("real_run").get("cams", True):
            rr.start_cams()
        done: list[dict] = []
        n = 0
        while True:
            try:
                rr.reload_cfg()
                show(side, done)
                k = rr.ask(f"第 {n + 1} 次全程（{SIDE_TXT[side]}）", [("r", "录制并开始"), ("s", "开始（不录制）"), ("q", "退出")], None)
                if k == "q":
                    break
                n += 1
                s = one_run(side, n, record=k == "r")
                if s:
                    done.append(s)
            except KeyboardInterrupt:
                print("\n(Ctrl-C) 回到开始提示；再按一次 Ctrl-C 退出。")
                try:
                    time.sleep(1.5)
                except KeyboardInterrupt:
                    break
        k = rr.ask("退出前要停服务吗？", [("n", "不停，保持运行"),
                                     ("y", "停掉：KPNet 镜像实例 + 隧道、学生/KPNet 服务、硬件节点（两臂应在 HOME）")], None)
        if k == "y":
            rr.run(["bash", HERE / "mirror_kp.sh", "down"], "停 KPNet 镜像实例")
            rr.run(["bash", HERE / "sim2real_run.sh", "down"], "停服务")
        rr.log(f"sameside_run 退出：{n} 次全程，插好 {sum(1 for s in done if s.get('inserted'))} 次")
    finally:
        mrn.stop_shim()
        rr.stop_cams()
    return 0


if __name__ == "__main__":
    sys.exit(main())
