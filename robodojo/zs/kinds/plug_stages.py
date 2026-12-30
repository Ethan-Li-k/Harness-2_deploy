"""PlugCharger T1 trial (T039, win/claude/bcd30546): sim pi05 student S1-S3 + T1 KPNet S4-S6, see zs/plug/task.py."""
MOVES_ARM = True
DESCRIPTION = "插头 T1：仿真 pi05 学生 S1–S3 + 仿真数据 KPNet 的 S4–S6 对准插入 + 回零，可 stop_after S1..S6（T039）"


def consent_text(card) -> str:
    """T045 (as InsertKey / FillEggHolder, user 11-15): the whole run, one y = consent to all of it."""
    sp = (card.get("params") or {}).get("student") or {}
    judge = (card.get("params") or {}).get("judge", "astra")
    return "\n".join([
        "", "══════════ 插头全流程（按一次 y = 同意以下全部）══════════",
        "0) 插入手的腕部相机锁插排（HOME 看不到时先到插排上方观察位姿再回 HOME）；",
        "1) S1–S2：仿真学生抓起充电器并抬起（右手不越过充电器中线；桌面补偿 10 mm；重力下垂前馈）；",
        f"2) S3 交接：接收手沿 z 向充电器偏 {float(sp.get('recv_dz_m', 0.04)) * 100:.0f} cm，交接间距 ≥ 2 cm；"
        + ("每 100 步和脚本判定交接完成时由 Astra 看三路相机判断：拿住了 → 继续 / 没完成 → 学生继续；" if judge != "off" else ""),
        "3) 递出手张开、沿手指退出、回 HOME；4) S4–S6 KPNet 对准、插入、松手、抬起；",
        "5) 两臂回 HOME（张爪；每只手先抬起 / 后退 6 cm，再一只一只关节直线回 HOME）。",
        "每条指令过 zs 安全闸门；随时：空格 = 暂停，q = 停住（之后选 h 归零 / o 张爪归零 / s 保持），物理急停。",
        "═" * 50])


RECORD_CHOICE = True   # T045 (user 11-16): go.py asks r = record + start / y = start without recording / n


def run(ctx):
    """Recording (r at the start): zs/cam_record_zs.py via the InsertKey helpers, three cameras -> mp4 in
    robodojo/data/videos/<stamp>_zsik_plug<card>/ (= 8095/videos/), the paths in the trial's 'video' event."""
    from ..plug.task import run_plug_stages
    from .insertkey_stages import record_wanted, start_recording, stop_recording
    rec = None
    if record_wanted(ctx.card) and not ctx.fake:
        rec = start_recording(ctx.zs_dir.parent, f"plug{ctx.card.get('id')}")
    try:
        return run_plug_stages(ctx.link, ctx.gate, ctx.trial, ctx.card, ctx.keys)
    finally:
        if rec is not None:
            v = stop_recording(rec)
            ctx.trial.event("video", **v)
            print(f"录像网页：http://192.168.94.97:8095/videos/{v['dir'].rstrip('/').split('/')[-1]}/3cams.mp4", flush=True)
