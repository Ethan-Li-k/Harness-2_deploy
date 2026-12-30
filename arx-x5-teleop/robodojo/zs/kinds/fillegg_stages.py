"""T042: FillEggHolder (of3 route, zero-shot: sim-only KPNets) on the zs chain (go.sh card kind fillegg_stages).

Card fields:
  layout          placement id from zs/configs/egg_placements.yaml (official 195: s<seed>_L<n>); used for the scene check
  stop_after      scene | grasp | place  (default: full run = 4 eggs + lid)
  params.n_eggs   1..4 (default 4)
  params.set      {dotted.config.key: value} on top of zs/configs/fillegg.yaml
  params.record   set by go.py's r / y choice (three-camera mp4)
  params.judge    astra (default) | human
Flow: zs/egg/flow.py (EggFlow). Every 30 Hz command goes through the zs gate; Astra judges every grasp / place / the lid;
the run ends with the arms opening and going back to HOME (a held egg drops)."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from zs.kinds.insertkey_stages import record_wanted, start_recording, stop_recording

MOVES_ARM = True
DESCRIPTION = "FillEggHolder（of3 路线零样本）：头部 KPNet 定蛋托 / 篮子，腕部 KPNet 测蛋，脚本抓 / 放 / 关盖，Astra 判定"
RECORD_CHOICE = True
AUTO_HOME_MAX_DEG = 20.0
STOPS = ("scene", "grasp", "place")


def load_config(zs_dir: Path, card: dict) -> dict:
    import yaml
    cfg = yaml.safe_load((Path(zs_dir) / "configs" / "fillegg.yaml").read_text(encoding="utf-8"))
    for k, v in ((card.get("params") or {}).get("set") or {}).items():
        d = cfg
        ks = k.split(".")
        for kk in ks[:-1]:
            d = d[kk]
        if ks[-1] not in d:
            raise KeyError(f"params.set: 没有这个配置项 {k}")
        d[ks[-1]] = v
    return cfg


def placement(zs_dir: Path, layout):
    import yaml
    if not layout:
        return None
    t = yaml.safe_load((Path(zs_dir) / "configs" / "egg_placements.yaml").read_text(encoding="utf-8"))["placements"]
    return t.get(str(layout))


def consent_text(card) -> str:
    from zs import common as ZC
    p = card.get("params") or {}
    stop = card.get("stop_after")
    n = int(p.get("n_eggs", 4))
    e = None
    try:
        e = placement(ZC.ZS_DIR, card.get("layout"))
    except Exception:  # noqa: BLE001
        pass
    lid = False
    try:
        lid = bool(load_config(ZC.ZS_DIR, card)["egg"].get("lid", False))
    except Exception:  # noqa: BLE001
        pass
    hand = "右手" if (e or {}).get("arm", "right") == "right" else "左手"
    lay = "" if e is None else (f"：篮子中心 x {e['basket'][0] * 100:.1f} / y {e['basket'][1] * 100:+.1f} cm，"
                                f"蛋托中心 x {e['holder'][0] * 100:.1f} / y {e['holder'][1] * 100:+.1f} cm")
    flow = ["头部相机 KPNet 找蛋托 4 个杯和篮子中心（不动臂）",
            f"{hand}依次抓 {n} 个蛋：悬停在篮子上方 10 cm（前倾 10°）→ 腕部相机 KPNet 测蛋 → 下降、合爪 → 抬起",
            "搬到蛋托上方 → 前倾 50° 放进杯里（右手顺序：远右、近右、远左、近左）→ 张爪 → 后退抬起"]
    flow += ["全部放好后按演示轨迹合上蛋托的盖子"] if lid else ["（真机蛋托没有盖子：不做关盖）"]
    if stop == "scene":
        flow = flow[:1]
    elif stop == "grasp":
        flow = flow[:2] + ["（只抓第 1 个蛋，抬起后结束）"]
    elif stop == "place":
        flow = flow[:3] + ["（只放第 1 个蛋）"]
    astra = p.get("judge", "astra") == "astra"
    lines = ["", "══════════ 本局会做的全部事情（按一次 y = 同意以下全部，中途不再问你）══════════",
             f"布局 {card.get('layout') or '（没给，按头部相机看到的摆放）'}{lay}；{hand}做全程（篮子在哪一侧就用哪只手）",
             "开跑前 Astra 先看头部相机：篮子、蛋托、蛋都在、KPNet 找到的位置对，才开始（不动臂）。" if astra else "",
             f"开始前：两臂若不在 HOME（偏 5°–{AUTO_HOME_MAX_DEG:.0f}°），先张爪、两臂回 HOME（偏更多就不开始）。",
             "流程：" + " → ".join(flow)]
    if astra:
        lines += ["判定：每次抓完（抓起了没有）、每次放完（进杯了没有）" + ("、关盖后" if lid else "") + "由 Astra（gpt-6-astra，看三路相机 + 脚本数据）决定："
                  "继续 / 重抓 / 跳过这个蛋 / 结束；它 45 s 内答不上来才会问你。"]
    if (card.get("params") or {}).get("set", {}).get("egg.clear_view", True):
        lines += ["找不到蛋或空夹时：先张爪、抬起、两臂回 HOME（腾开头部相机视野），再判定、再从 HOME 出发重新找蛋。"]
    lines += ["结束：自动张爪（夹着的蛋会掉）、抬起、两臂回 HOME。",
              "安全：每条 30 Hz 指令都过 zs 安全闸门（已批准的 safety.yaml：关节余量、速度、桌面 / 两臂间隙、工作区、单局时长）。",
              "你随时可以：空格 = 暂停（之后 c 继续 / h 归零 / q 结束）；q = 立刻停住两臂保持；物理急停。",
              "录像（开始时选）：r = 录像并开始（三路相机 mp4，存 robodojo/data/videos/<时间>_zsegg_<布局>/）；y = 不录像直接开始。",
              "═" * 60]
    return "\n".join(x for x in lines if x)


def marked_head(rgb, calib_path, table_z, scene=None, e=None):
    """head image with the expected layout (thin: yellow basket, cyan holder) and what the head KPNet found (thick)."""
    import cv2
    from zs.camadapt import load_real
    c = load_real(calib_path)["cam_high"]
    T = np.linalg.inv(c["T_parent_cam"])
    rv, _ = cv2.Rodrigues(T[:3, :3])

    def proj(P):
        p, _ = cv2.projectPoints(np.asarray(P, float).reshape(-1, 1, 3), rv, T[:3, 3], c["K"], c["dist"])
        return np.round(p.reshape(-1, 2)).astype(np.int32)

    def ring(xy, r, z, n=40):
        return [[xy[0] + r * math.cos(a), xy[1] + r * math.sin(a), z] for a in np.linspace(0, 2 * math.pi, n, endpoint=False)]

    out = rgb.copy()
    if e is not None:
        cv2.polylines(out, [proj(ring(e["basket"], 0.11, table_z + 0.087))], True, (255, 200, 0), 1)
        hx, hy = e["holder"]
        cv2.polylines(out, [proj([[hx - 0.046, hy - 0.045, table_z], [hx - 0.046, hy + 0.045, table_z], [hx + 0.075, hy + 0.045, table_z],
                                  [hx + 0.075, hy - 0.045, table_z]])], True, (0, 230, 230), 1)
    if scene is not None:
        for k, (x, y) in enumerate(scene["cups"]):
            u = proj([[x, y, table_z + 0.04]])[0]
            cv2.circle(out, tuple(int(v) for v in u), 7, (0, 255, 255), 2)
            cv2.putText(out, str(k), (int(u[0]) + 8, int(u[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.polylines(out, [proj(ring(scene["basket_xy"], 0.11, table_z + 0.087))], True, (255, 160, 0), 2)
        u = proj([[*scene["basket_xy"], table_z + 0.03]])[0]
        cv2.drawMarker(out, tuple(int(v) for v in u), (255, 160, 0), cv2.MARKER_CROSS, 16, 2)
    return out


def run(ctx):
    from zs import common as ZC
    from zs.astra_zs import KeysAdapter
    from zs.egg.flow import EggFlow, Perception, StageStop, Unreachable
    from zs.ik.session import HardwareFault, HomeRequest, OperatorStop, SafetyStop
    from zs.ik.world_zs import ZsIkWorld
    card, trial, keys = ctx.card, ctx.trial, ctx.keys
    p = card.get("params") or {}
    stop = card.get("stop_after")
    if stop and stop not in STOPS:
        return "invalid", {"why": f"stop_after 必须是 {STOPS}"}
    cfg = load_config(ctx.zs_dir, card)
    e = placement(ctx.zs_dir, card.get("layout"))
    if card.get("layout") and e is None:
        return "invalid", {"why": f"egg_placements.yaml 里没有布局 {card.get('layout')}"}
    judge = None
    if p.get("judge", "astra") == "astra":
        import importlib
        import os
        from zs.astra_zs import Judge, load_cfg as astra_cfg
        fac = os.environ.get("ZS_JUDGE_FACTORY")
        if fac:
            m_, f_ = fac.split(":")
            judge = getattr(importlib.import_module(m_), f_)()
        else:
            judge = Judge(astra_cfg(), out=trial.dir / "astra", task="fillegg").warm()
        judge.zs_consent = True
        judge.grab = lambda: {c: ctx.link.image_obs(c)[0] for c in ZC.CAMS}
        judge._keys_adapter = KeysAdapter(keys) if keys is not None else None
        print(f"Astra 裁判：{judge.status(wait=0.5)}（Codex 后台启动中，第一次判定会等它）", flush=True)
    trial.save_json("egg_config.json", cfg)
    perc = Perception(cfg["egg"]["server"], timeout=float(cfg["egg"]["server_timeout_s"]))
    info = perc.ready()
    trial.event("services", egg_server=info)
    if not info.get("ready"):
        judge is not None and judge.close()
        return "refused", {"why": f"蛋感知服务没就绪：{info.get('why')}（bash robodojo/zs/egg_up.sh）"}
    zw = ctx.make_world(slow=float(cfg["run"]["slow"]))
    world = ZsIkWorld(cfg, KeysAdapter(keys) if keys is not None else None, ctx.link, ctx.gate, trial, ctx.calib, max_trial_s=zw.max_trial_s)
    q0 = world.observe().q
    home_err = float(np.degrees(np.abs((q0 - ZC.home_raw())[np.r_[0:6, 7:13]]).max()))
    need_home = home_err > float(cfg["run"]["home_tol_deg"])
    if need_home and home_err > AUTO_HOME_MAX_DEG:
        judge is not None and judge.close()
        return "refused", {"why": f"两臂离 HOME {home_err:.1f}°（> {AUTO_HOME_MAX_DEG:.0f}°）：先用 EVA 回 HOME"}
    table_z = float(cfg["robot"]["table_z_m"])

    # ---- scene: head KPNet (no motion); the arm = the basket side (of3)
    rgb = ctx.link.image_obs("cam_high")[0]
    tmp = EggFlow(world, cfg, perc, judge, trial, 1)
    try:
        scene = tmp.perceive_scene(rgb)
    except Exception as ex:  # noqa: BLE001
        judge is not None and judge.close()
        return "refused", {"why": f"头部感知失败：{ex}"}
    arm = 1 if scene["basket_xy"][1] < 0 else 0
    if p.get("arm") in ("left", "right"):
        arm = ("left", "right").index(p["arm"])
    flow = EggFlow(world, cfg, perc, judge, trial, arm, layout=card.get("layout"))
    flow.holder, flow.basket = tmp.holder, tmp.basket
    img = marked_head(rgb, ctx.calib, table_z, scene, e) if ctx.calib else rgb
    trial.image("scene_head", img)
    facts = dict(arm=("left", "right")[arm], holder_xy_cm=np.round(np.asarray(scene["holder_xy"]) * 100, 1).tolist(),
                 holder_yaw_deg=round(math.degrees(scene["holder_yaw"]), 1), basket_xy_cm=np.round(np.asarray(scene["basket_xy"]) * 100, 1).tolist(),
                 cups_seen=scene["n_cups_vis"], basket_seen=round(scene["basket_vis"], 2), cup_fit_rms_mm=scene["fit_rms_mm"])
    why_bad = []
    if scene["n_cups_vis"] < 3:
        why_bad.append(f"头部 KPNet 只看到 {scene['n_cups_vis']} 个杯")
    if scene["basket_vis"] < 0.5:
        why_bad.append("头部 KPNet 没看到篮子")
    if e is not None:
        db = float(np.linalg.norm(np.asarray(scene["basket_xy"]) - e["basket"]))
        dh = float(np.linalg.norm(np.asarray(scene["holder_xy"]) - e["holder"]))
        facts.update(layout=card.get("layout"), basket_off_layout_cm=round(db * 100, 1), holder_off_layout_cm=round(dh * 100, 1))
        if db > float(cfg["egg"]["layout_tol_m"]) or dh > float(cfg["egg"]["layout_tol_m"]):
            why_bad.append(f"KPNet 找到的位置离布局 {card.get('layout')} 太远（篮子 {db * 100:.0f} cm、蛋托 {dh * 100:.0f} cm）")
    print(f"头部感知：蛋托 ({facts['holder_xy_cm'][0]:.1f}, {facts['holder_xy_cm'][1]:+.1f}) cm 转角 {facts['holder_yaw_deg']:+.0f}°，"
          f"篮子 ({facts['basket_xy_cm'][0]:.1f}, {facts['basket_xy_cm'][1]:+.1f}) cm，看到 {scene['n_cups_vis']}/4 杯；{('右手' if arm else '左手')}做全程", flush=True)
    if why_bad:
        judge is not None and judge.close()
        why = "；".join(why_bad) + f"（见 {trial.dir / 'img' / 'scene_head.jpg'}）。没有动臂。"
        print(f"✗ {why}", flush=True)
        return "refused_scene", {"why": why, "verdict": None, "verdict_by": "none"}
    if judge is not None:
        k = judge.ask("egg_scene_check", "开跑前核对（头部相机，画了 KPNet 找到的位置：粗青圈 = 4 个杯、粗橙圈 = 篮子；细线 = 布局要求的位置）：可以开始吗？",
                      [("y", "yes: the basket with eggs and the 2 x 2 egg holder (empty cups) are on the table, and the thick "
                             "cyan circles sit on the 4 holder cups and the thick orange circle on the basket"),
                       ("n", "no: something is missing (no eggs, lid closed, holder / basket absent) or the thick circles are clearly not on the cups / basket")],
                      images={"cam_high": img}, facts=facts, safe="n", keys=judge._keys_adapter,
                      note="A few centimetres off is fine. Answer n only if the scene is not ready or the detection is clearly wrong.")
        trial.event("egg_scene_check", choice=k, **facts)
        if k != "y":
            judge.close()
            why = f"Astra：场景没摆好或头部 KPNet 找错了（见 {trial.dir / 'img' / 'scene_head.jpg'}）。没有动臂。"
            print(f"✗ {why}", flush=True)
            return "refused_scene", {"why": why, "verdict": None, "verdict_by": "none"}
    if stop == "scene":
        judge is not None and judge.close()
        return "ok", {"outcome": "stopped_after_scene", **facts}

    if need_home:
        print(f"两臂离 HOME {home_err:.1f}°：先张爪、两臂回 HOME（已在开局同意）", flush=True)
        try:
            flow.home(lift=0.0)
        except Exception as ex:  # noqa: BLE001
            judge is not None and judge.close()
            return "stopped", {"why": f"开局回 HOME 时停止：{type(ex).__name__}: {ex}"}
    rec = None
    if record_wanted(card) and not ctx.fake:
        rec = start_recording(ctx.zs_dir.parent, f"egg_{card.get('layout') or 'nolayout'}")
    res, how_end = {}, "home"
    try:
        try:
            res = flow.run(stop_after=stop, n_eggs=int(p.get("n_eggs", 4)))
        except (StageStop, Unreachable) as ex:
            res = dict(outcome="stopped", why=f"{type(ex).__name__}: {ex}")
        except HomeRequest as ex:
            res = dict(outcome="stopped_home", why=str(ex))
        except HardwareFault as ex:
            res, how_end = dict(outcome="fault", why=str(ex)), "hold"
        except (OperatorStop, SafetyStop) as ex:
            res = dict(outcome="stopped", why=f"{type(ex).__name__}: {ex}")
            k = world.ask(f"已停止（{ex}），两臂保持。h = 张爪、抬起、两臂回 HOME / n = 保持不动（之后 bash robodojo/zs/ik_real.sh home）", "hn")
            how_end = "home" if k == "h" else "hold"
        res["eggs"] = flow.eggs
        res.setdefault("seated", len(flow.done_cups))
        print(f"结果：{res.get('outcome')}" + (f"（{res.get('why')}）" if res.get("why") else ""), flush=True)
        # T042 11-16 (user): the final verdict comes AFTER the arms are back at HOME (15:38 run: judged before homing, the
        # working arm hid two cups from the head camera -> "failure" although all 4 eggs were seated)
        if how_end == "home":
            keys is not None and keys.quit.clear()
            keys is not None and keys.pause.clear()
            try:
                res["home"] = flow.home()
                print(f"已回 HOME（离 HOME {res['home'].get('err_deg')}°）", flush=True)
            except Exception as ex:  # noqa: BLE001
                res["home"] = dict(error=f"{type(ex).__name__}: {ex}")
                print(f"回 HOME 停止：{ex}（两臂保持；之后 bash robodojo/zs/ik_real.sh home）", flush=True)
        verdict = None
        if judge is not None and res.get("outcome") not in ("fault",):
            t0 = time.monotonic()
            lid_ = bool(cfg["egg"].get("lid", False))
            nwant = int(p.get("n_eggs", 4))
            at_home = "home" in res and "error" not in (res.get("home") or {})
            k = judge.ask("egg_result", f"全程结束{'（两臂已回 HOME）' if at_home else '（两臂没回 HOME，可能挡住部分杯）'}：蛋托里有几个蛋坐好了"
                          f"{'、盖子关上了吗' if lid_ else ''}？判这一局成功还是失败（这一局要放 {nwant} 个）。",
                          [("g", f"success: {nwant} egg(s) sit in the holder cups" + (" and the lid is closed" if lid_ else "")),
                           ("p", "partial: some eggs are in the cups, but fewer than asked" + (" or the lid is open" if lid_ else "")),
                           ("f", "failure: no egg in the holder")], images=judge.grab(), safe="f",
                          facts=dict(outcome=res.get("outcome"), seated_by_script=res.get("seated"), lid=res.get("lid"), arms_at_home=at_home),
                          keys=judge._keys_adapter,
                          note="The arms are back at their home pose, so the head camera sees all 4 cups. Count only eggs resting in the cups.")
            world.judge_wait(time.monotonic() - t0)
            verdict = {"g": "success", "p": "partial", "f": "failure"}[k]
        res["verdict"] = verdict
    finally:
        if rec is not None:
            res["video"] = stop_recording(rec)
        res.update(layout=card.get("layout"), arm=("left", "right")[arm], scene=facts, log_tail=flow.log[-40:])
        trial.save_json("egg_result.json", res)
        judge is not None and print(judge.summary(), flush=True)
        judge is not None and judge.close()
    out = res.get("outcome", "error")
    det = {k: res.get(k) for k in ("outcome", "why", "seated", "lid", "verdict", "home", "eggs")}
    det.update(verdict_by="astra" if judge is not None else "none")
    return ("ok" if out == "completed" or str(out).startswith("stopped_after") else out), det
