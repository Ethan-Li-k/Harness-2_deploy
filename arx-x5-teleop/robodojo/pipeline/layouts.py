"""Layout -> fixed stage sequence. Every layout ends in the opposite-side chain (S1 -> S2 -> S3 -> [giver home] ->
S4-S6); same-side layouts first grasp with the near hand and put the charger down on the other side (R), as in the
simulator's same-side scheme (PLUG-PIPELINE 10.x).

pipeline.l2r_mode = real (default, T023): all in the real world; "charger left" chains grasp with the left hand and
insert with the right hand (right wrist KPNet). = mirror_world: T020's mirror world for those chains (fallback, e.g.
for the scripted kp_insert in the mirror world; since T026 the scripted insertion also runs with the real right hand,
kp_insert_arm.py)."""
from __future__ import annotations

from pipeline.config import LAYOUTS
from pipeline.stages import (Finish, GiverAway, Insert, LockStrip, Relocate, StartRecording, StudentStage, WorldHome,
                             real_hand)

TEXT = {"opposite": "充电器在右、插排在左：右手抓 -> 交给左手 -> 左手插",
        "mirror": "充电器在左、插排在右：左手抓 -> 交给右手 -> 右手插",
        "same_left": "都在左：左手抓 -> 搬到右侧放下 -> 右手抓 -> 交给左手 -> 左手插",
        "same_right": "都在右：右手抓 -> 搬到左侧放下 -> 左手抓 -> 交给右手 -> 右手插"}
CHARGER_LEFT = {"opposite": False, "mirror": True, "same_left": True, "same_right": False}   # where the final chain's charger is
FINAL_L2R = {"opposite": False, "mirror": True, "same_left": False, "same_right": True}       # final chain: left grasps, right inserts


def mode(cfg: dict) -> str:
    return cfg["pipeline"].get("l2r_mode", "real")


def target(layout: str, cfg: dict) -> tuple[str, int]:
    """(world, inserting arm of that world) of the final chain."""
    if not FINAL_L2R[layout]:
        return "real", 0
    return ("mirror", 0) if mode(cfg) == "mirror_world" else ("real", 1)


def worlds_used(layout: str, cfg: dict) -> tuple:
    if mode(cfg) == "mirror_world" and layout != "opposite":
        return ("real", "mirror")
    return ("real",)


def chain(world: str, ins: int, giver_away: bool) -> list:
    """The opposite-side chain in ``world``: the arm 1 - ins grasps and hands over, the arm ins inserts."""
    pk = 1 - ins
    g, r = real_hand(world, pk), real_hand(world, ins)
    out = [StudentStage("S1", "S1", world, f"学生 S1：{g}抓起充电器并抬起", picker=pk),
           StudentStage("S2", "S2", world, f"学生 S2：{g}搬到交接位", picker=pk),
           StudentStage("S3", "S3", world, f"学生 S3：交接给{r}", picker=pk)]
    if giver_away:
        out.append(GiverAway(world))
    out.append(Insert(world, ins))
    return out


def plan(layout: str, cfg: dict) -> tuple[list, list]:
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}")
    ga = bool(cfg["pipeline"]["giver_away"])
    tw, ta = target(layout, cfg)
    if layout in ("opposite", "mirror"):
        stages = [WorldHome(f"home_{tw}", tw), LockStrip(tw, ta), StartRecording()] + chain(tw, ta, ga)
    elif layout == "same_left":
        # the left hand grasps first (real world, or the mirror world's right hand in mirror_world mode)
        pw, pk = ("mirror", 1) if mode(cfg) == "mirror_world" else ("real", 0)
        pre = [WorldHome("home_mirror", "mirror")] if pw == "mirror" else []
        stages = ([WorldHome("home_real", "real"), LockStrip("real", 0), StartRecording()] + pre +
                  [StudentStage("S1P", "S1", pw, "学生 S1：左手抓起充电器（之后搬到右侧）", picker=pk),
                   Relocate("left"), WorldHome("home_real2", "real")] + chain("real", 0, ga))
    else:   # same_right: the right hand grasps first (real world), the final chain inserts with the right hand
        if tw == "mirror":
            stages = [WorldHome("home_mirror", "mirror"), LockStrip("mirror", 0), WorldHome("home_real", "real"),
                      StartRecording()]
        else:
            stages = [WorldHome("home_real", "real"), LockStrip("real", 1), StartRecording()]
        stages += [StudentStage("S1P", "S1", "real", "学生 S1：右手抓起充电器（之后搬到左侧）", picker=1), Relocate("right"),
                   WorldHome(f"home_{tw}2", tw)] + chain(tw, ta, ga)
    return stages, [Finish()]
