"""zs human entry (T037). The ONLY way to run a trial card; the agent never runs this for cards that move the arm.

    bash robodojo/zs/go.sh                 next pending card (shows it, asks y, runs, asks your verdict)
    bash robodojo/zs/go.sh --list          the queue
    bash robodojo/zs/go.sh --card 003      a given card
    bash robodojo/zs/go.sh --preflight     read-only checks only (approval, other programs, station constants, FK vs EVA, node)
    python robodojo/zs/go.py --fake ...    fake robot (offline tests)

Before a card that moves the arm: safety.yaml approved and unchanged, no other robot program, zs copies of the station
constants = EVA, zs FK = EVA FK (< 1 mm), node observations fresh, no hardware fault. Read-only cards use a read-only link.
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent          # robodojo/zs
for p in (str(HERE.parent.parent), str(HERE.parent.parent / "src"), str(HERE.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402

from zs import cards as K  # noqa: E402
from zs import common as C  # noqa: E402
from zs import runner  # noqa: E402
from zs.recorder import Trial  # noqa: E402
from zs.safety import Gate, approval_status, load_config  # noqa: E402
from zs.world import World, ZsStop  # noqa: E402

CALIB = C.ROBODOJO / "calib" / "calibration_v3.1.json"
OBS_EP, ACT_EP = "tcp://127.0.0.1:5555", "tcp://127.0.0.1:5556"


class PluginCtx:
    """T039: what go.py hands to zs/kinds/<kind>.py run(ctx): link, gate, trial, keys, card, fake, zs_dir, calib,
    make_world(**World kwargs). A plugin that moves the arm must do it through make_world() (gate + record + keys)."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


def eva_fk_error(fk) -> float:
    """Largest fingertip difference (m) between zs FK and EVA's FK at HOME and 20 random poses (franka only)."""
    import robots  # noqa: F401
    from core.app.handlers.clearance import StationClearance
    from core.config import load_config as eva_load
    from core.registry import ROBOT_REGISTRY
    from robots.zoo.arx_x5 import station
    cfg = eva_load(str(C.ROBODOJO / "configs" / "x5_vr.py"))
    clr = StationClearance.from_config(cfg.collection.teleop.safety.clearance, C.ARM_NAMES)
    solver = ROBOT_REGISTRY.build("arx_x5").build_kinematics(
        dt=1 / C.PUBLISH_HZ, initial_qpos_groups=[[*station.home_qpos(g), 0.0] for g in C.ARM_NAMES])
    rng = np.random.default_rng(0)
    samples = [C.home_raw()] + [C.home_raw() + np.r_[rng.uniform(-0.4, 0.4, 6), 0, rng.uniform(-0.4, 0.4, 6), 0] for _ in range(20)]
    return fk.check_against_eva(lambda q: np.stack([clr.arm_points(solver, a, q)[5] for a in (0, 1)]), samples)


def preflight(fake: bool, zs_dir: Path, need_motion: bool, link=None) -> list[str]:
    """Problems that forbid running (empty = ok). Prints what it checked."""
    probs = []
    ok, msg = approval_status(zs_dir)
    print(("  ✓ " if ok else "  ✗ ") + msg)
    if need_motion and not ok:
        probs.append(msg)
    if not fake:
        others = C.other_robot_programs()
        if others:
            print("  ✗ 有别的机器人程序在跑：\n      " + "\n      ".join(others))
            if need_motion:
                probs.append("有别的机器人程序在跑")
        else:
            print("  ✓ 没有别的机器人程序在跑")
        diffs = C.station_consistency()
        print("  ✓ 站点常数与 EVA 一致" if not diffs else "  ✗ 站点常数与 EVA 不一致：" + "; ".join(diffs))
        probs += diffs
        from zs.fk import ArmFK
        err = eva_fk_error(ArmFK())
        print(f"  {'✓' if err < 0.001 else '✗'} zs FK 与 EVA FK 指尖最大差 {err * 1000:.2f} mm")
        if err >= 0.001:
            probs.append(f"zs FK 与 EVA FK 相差 {err * 1000:.1f} mm")
    if link is not None:
        q, t, fault, images, _ = link.snapshot()
        age = time.monotonic() - t
        print(f"  {'✓' if q is not None and age < 0.5 else '✗'} 节点观测（{age * 1000:.0f} ms 前），相机 {sorted(images)}")
        if q is None or age >= 0.5:
            probs.append("节点观测不新鲜")
        if fault:
            print(f"  ✗ 硬件故障：{fault}")
            probs.append(f"硬件故障 {fault}")
    return probs


def make_link(fake: bool, read_only: bool):
    if fake:
        from zs.fake import FakeLink
        return FakeLink(read_only=read_only)
    from zs.link import NodeLink
    link = NodeLink(OBS_EP, None if read_only else ACT_EP)
    link.wait_ready()
    return link


def run_card(card_path: Path, fake: bool, keys, zs_dir: Path = C.ZS_DIR, link=None) -> dict:
    card = K.load(card_path)
    errs = K.validate(card)
    print("\n" + K.describe(card))
    if errs:
        print("✗ 试验卡有问题：" + "；".join(errs))
        return {"outcome": "invalid", "errors": errs}
    motion = K.moves_arm(card)
    if motion and not fake and not sys.stdin.isatty():
        # T040: a card that moves the arm needs a person at a real terminal (an agent's command runner has no tty, so
        # `echo y | go.sh` from an agent cannot start the arms)
        print("✗ 会动臂的卡只能由人在终端里运行（标准输入不是终端）")
        return {"outcome": "refused_no_tty"}
    own_link = link is None
    link = link or make_link(fake, read_only=not motion)
    try:
        print("\n预检：")
        probs = preflight(fake, zs_dir, motion, link)
        if probs:
            print("✗ 不能开始：" + "；".join(probs))
            return {"outcome": "refused_preflight", "problems": probs}
        cfg = load_config(Path(zs_dir) / "safety.yaml")
        gate = Gate(cfg)
        consent, rec_choice = None, False
        if K.plugin_path(card["kind"], zs_dir).is_file():
            # T040 (user 11-15): the kind lists everything the run will do; one key = consent to all of it
            try:
                import importlib
                mod_ = importlib.import_module(f"zs.kinds.{card['kind']}")
                fn = getattr(mod_, "consent_text", None)
                consent = fn(card) if fn else None
                rec_choice = bool(getattr(mod_, "RECORD_CHOICE", False))
            except Exception as e:  # noqa: BLE001
                consent = f"（读取流程说明失败：{e}）"
        if consent:
            print(consent)
        if motion:
            print("\n这张卡会让机械臂动。请站在机械臂旁、手放在急停上。运行中：空格 = 暂停，q = 结束（两臂保持）。")
        if rec_choice:
            # T040 (user 11-15): choose the recording before the start, still one key (r / y = consent + start)
            k = keys.ask("同意以上全部流程并开始？r 录像并开始（三路相机 mp4）/ y 开始（不录像）/ n 取消", "ryn")
            card.setdefault("params", {})["record"] = (k == "r")
            if k == "r":
                k = "y"
        else:
            k = keys.ask("同意以上全部流程并开始？y 开始 / n 取消" if consent else "开始这张试验卡？y 开始 / n 取消", "yn")
        if k != "y":
            K.mark(card["id"], "pending", zs_dir=zs_dir)
            return {"outcome": "cancelled"}
        trial = Trial(zs_dir, card, card_path, extra={"fake": fake, "calib": str(CALIB) if CALIB.is_file() else None,
                                                     "calib_md5": C.md5_file(CALIB) if CALIB.is_file() else None})
        print(f"记录：{trial.dir}")
        outcome, det = "error", {}
        try:
            kind = card["kind"]
            if kind == "check":
                outcome, det = runner.run_check(link, gate, trial, card, CALIB if CALIB.is_file() else None)
            elif kind == "gate_selftest":
                outcome, det = runner.run_gate_selftest(link, gate, trial, card)
            elif kind == "home":
                world = World(link, gate, trial, keys)
                outcome, det = runner.run_home(world, card)
            elif K.plugin_path(kind, zs_dir).is_file():
                # T039: plugin kinds (zs/kinds/<kind>.py). ctx = everything a kind may use; World is the only publisher.
                import importlib
                mod = importlib.import_module(f"zs.kinds.{kind}")
                ctx = PluginCtx(link=link, gate=gate, trial=trial, keys=keys, card=card, fake=fake, zs_dir=Path(zs_dir),
                                calib=CALIB if CALIB.is_file() else None,
                                make_world=lambda **kw: World(link, gate, trial, keys, **kw))
                outcome, det = mod.run(ctx)
            else:
                raise NotImplementedError(kind)
        except ZsStop as e:
            outcome, det = "stopped", {"why": f"{type(e).__name__}: {e}"}
            print(f"\n■ 停止：{e}（两臂保持在当前位置）")
        except Exception as e:  # noqa: BLE001
            outcome, det = "error", {"why": repr(e), "trace": traceback.format_exc()}
            print(f"\n■ 出错：{e!r}（两臂保持在当前位置）")
            if motion and not link.read_only:
                try:
                    link.publish(link.snapshot()[0])
                except Exception:  # noqa: BLE001
                    pass
        # T040 (user 11-15): no end-of-run questions (no second grading, no "unsafe?"): the verdict is the kind's own
        # (Astra's for insertkey_stages); kinds without one record the outcome only
        human = {"verdict": det.get("verdict") if isinstance(det, dict) else None,
                 "verdict_by": det.get("verdict_by") if isinstance(det, dict) else None, "asked": False}
        trial.save_json("human.json", human)
        summ = trial.finish(outcome, details=det, human=human)
        K.mark(card["id"], "done", str(trial.dir), outcome, zs_dir=zs_dir)
        print(f"\n结果：{outcome}  记录：{trial.dir}")
        return summ
    finally:
        if own_link:
            link.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--card", default=None)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--fake", action="store_true")
    a = ap.parse_args(argv)
    if a.list:
        st = K.load_state()
        for p in K.card_files():
            c = K.load(p)
            s = st.get(str(c.get("id")), {})
            print(f"{c.get('id'):>5}  {s.get('status', 'pending'):8}  {c.get('kind'):16} {c.get('task'):9} {c.get('tier'):4}  "
                  f"{'动臂' if K.moves_arm(c) else '只读'}  {c.get('purpose', '')[:60]}  {s.get('last_outcome', '')}")
        return 0
    if a.preflight:
        link = make_link(a.fake, read_only=True)
        try:
            probs = preflight(a.fake, C.ZS_DIR, True, link)
        finally:
            link.close()
        print("预检通过" if not probs else "预检不通过：" + "；".join(probs))
        return 0 if not probs else 1
    path = K.find(a.card) if a.card else K.next_pending()
    if path is None:
        print("队列里没有待运行的试验卡（Agent 会写新的卡到 robodojo/zs/queue/）")
        return 0
    from zs.link import Keys
    keys = Keys()
    try:
        summ = run_card(path, a.fake, keys)
    finally:
        keys.close()
    return 0 if summ.get("outcome") in ("ok", "cancelled") else 1


if __name__ == "__main__":
    sys.exit(main())
