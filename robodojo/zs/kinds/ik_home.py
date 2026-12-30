"""T040: bring both arms back to HOME from wherever a run left them (bash robodojo/zs/ik_real.sh home).

Same homing as the end of an InsertKey run (zs.ik.router.go_start): open both grippers, move each hand 6 cm up / back
along its fingers (whichever the safety gate accepts), then one arm after the other a joint line to HOME (home speed,
no limit margin so HOME itself is reachable). Every 30 Hz command goes through the zs gate and is recorded.
"""
from __future__ import annotations

import numpy as np

MOVES_ARM = True
DESCRIPTION = "两臂回 HOME（张爪 → 两手各自抬起 / 后退 6 cm → 一只一只关节直线回 HOME）"


def consent_text(card) -> str:
    return "\n".join(["", "══════════ 回 HOME（按一次 y = 同意以下全部）══════════",
                      "1) 两爪张开（手里夹着的钥匙会掉）；2) 两只手各自先抬起或沿手指后退 6 cm（安全闸门放行的那个方向）；",
                      "3) 一只一只关节直线回 HOME（回零速度）。每条指令过 zs 安全闸门。",
                      "随时：空格 = 暂停（c / h 继续，q 停在这里），q = 停住，物理急停。", "═" * 50])


def run(ctx):
    from zs import common as ZC
    from zs.astra_zs import KeysAdapter
    from zs.ik import components as CP
    from zs.ik import frames as F
    from zs.ik.router import go_start
    from zs.ik.session import HardwareFault, OperatorStop, RunLog, SafetyStop, Session
    from zs.ik.world_zs import ZsIkWorld
    from zs.kinds.insertkey_stages import load_config
    card, trial = ctx.card, ctx.trial
    cfg = load_config(ctx.zs_dir, dict(card, layout=None, params={}))
    zw = ctx.make_world(slow=float(cfg["run"]["slow"]))
    world = ZsIkWorld(cfg, KeysAdapter(ctx.keys) if ctx.keys is not None else None, ctx.link, ctx.gate, trial, ctx.calib,
                      max_trial_s=zw.max_trial_s)
    q0 = world.observe().q
    err0 = float(np.degrees(np.abs((q0 - ZC.home_raw())[np.r_[0:6, 7:13]]).max()))
    run = RunLog(trial.dir / "ik", "home")
    cctx = CP.Ctx(cfg=cfg, fk=world.fk, ss=F.SimStation(cfg["frames"]["sim_to_station_b"]), out=run.dir)
    comps = {s: CP.build(s, sp, cctx) for s, sp in cfg["components"].items()}
    sess = Session(world, cfg, comps, cctx, run)
    sess.home_q_raw = ZC.home_raw()
    sess.unlimited, sess.limit = True, 10 ** 9
    print(f"两臂离 HOME {err0:.1f}°，开始回 HOME", flush=True)
    try:
        r = go_start(sess)
    except (OperatorStop, SafetyStop, HardwareFault) as e:
        run.close()
        return "stopped", {"why": f"{type(e).__name__}: {e}", "start_err_deg": round(err0, 1)}
    q1 = world.observe().q
    err1 = float(np.degrees(np.abs((q1 - ZC.home_raw())[np.r_[0:6, 7:13]]).max()))
    run.write_json("RESULT.json", dict(start_err_deg=err0, end_err_deg=err1, home=r))
    run.close()
    print(f"已回 HOME：离 HOME {err1:.1f}°（开始时 {err0:.1f}°）", flush=True)
    return ("ok" if err1 <= 5.0 else "fail"), {"start_err_deg": round(err0, 1), "end_err_deg": round(err1, 1), "home": r}
