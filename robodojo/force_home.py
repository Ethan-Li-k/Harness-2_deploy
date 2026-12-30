"""Force both arms to HOME (T017, 2026-11-11): the operator decides, the script does exactly that. Straight joint
lines to HOME in the chosen order, 0.3 rad/s. No gripper / plan / clearance checks. Keys while moving: space = pause,
c = continue, q = stop (arms hold). MOVES the arms: run it only at the arms, hand on the e-stop.
    python robodojo/force_home.py [--order left-first|right-first|together] [--grippers open|keep] [--vel 0.3] [--yes]
Without --yes it asks once (y = go). real_run.py asks its own questions and passes --yes.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (str(HERE.parent), str(HERE.parent / "src"), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
from student_rollout import (GRIPS, PUBLISH_HZ, Keys, NodeLink, TickFilter, eva_running,  # noqa: E402
                             home_error_deg, home_pose)

ap = argparse.ArgumentParser()
ap.add_argument("--vel", type=float, default=0.3, help="rad/s per joint")
ap.add_argument("--order", choices=("left-first", "right-first", "together"), default="left-first")
ap.add_argument("--grippers", choices=("open", "keep"), default="open", help="open both grippers first, or keep them")
ap.add_argument("--yes", action="store_true", help="the operator already said yes (real_run.py)")
a = ap.parse_args()
if eva_running():
    sys.exit("EVA 客户端在运行(会和本脚本抢指令)。先停: bash robodojo/stop_stack.sh")
from examples.hardware.arx_x5.robot import ARX_X5_ARM_JOINT_LIMITS  # noqa: E402

node = NodeLink("tcp://127.0.0.1:5555", "tcp://127.0.0.1:5556")
try:
    node.wait_ready()
    q, _, fault, _, _ = node.snapshot()
    if fault:
        sys.exit(f"硬件节点报错: {fault}，不动。")
    home = home_pose()
    print(f"两臂离 HOME {home_error_deg(q):.1f} 度；夹爪开度 左 {q[GRIPS[0]]:.2f} / 右 {q[GRIPS[1]]:.2f}")
    order_txt = {"left-first": "先左臂、再右臂", "right-first": "先右臂、再左臂", "together": "两臂同时"}[a.order]
    print(f"将：{'两个夹爪张开，' if a.grippers == 'open' else '夹爪保持，'}{order_txt}，关节直线回 HOME，{a.vel:.2f} rad/s，不做其他检查。")
    if not a.yes and input("要归零吗？输入 y 回车执行，其他任意键取消: ").strip().lower() != "y":
        sys.exit("已取消，不动。")
    tick = TickFilter(ARX_X5_ARM_JOINT_LIMITS, 0.0, a.vel / PUBLISH_HZ)
    last = np.asarray(q, np.float64).copy()
    if a.grippers == "open":
        last[list(GRIPS)] = 1.0
    else:   # keep: a gripper that holds something stays commanded closed (commanding its measured opening would loosen it)
        for g in GRIPS:
            last[g] = 0.0 if q[g] < 0.75 else 1.0
    L_, R_ = list(range(0, 6)), list(range(7, 13))
    stages = {"left-first": (("左臂", L_), ("右臂", R_)), "right-first": (("右臂", R_), ("左臂", L_)),
              "together": (("两臂", L_ + R_),)}[a.order]
    with Keys() as keys:
        for name, idx in stages:
            goal = last.copy(); goal[idx] = home[idx]
            steps = max(int(np.ceil(np.abs(goal[idx] - last[idx]).max() / tick.max_step)), 1)
            print(f"{name} 回 HOME（{steps / PUBLISH_HZ:.1f} s；space 暂停，q 停止）", flush=True)
            start = last.copy()
            for k in range(1, steps + 1):
                while keys.pause.is_set() and not keys.quit.is_set():
                    time.sleep(0.05)
                if keys.quit.is_set():
                    sys.exit("已停止，两臂保持在当前位置。")
                qm, _, fault, _, _ = node.snapshot()
                if fault:
                    sys.exit(f"硬件故障: {fault}，停止。")
                tgt = start + (goal - start) * (k / steps)
                cmd, _ = tick.apply(tgt, qm, last)
                node.publish(cmd); last = cmd
                time.sleep(1.0 / PUBLISH_HZ)
        for _ in range(int(0.5 * PUBLISH_HZ)):
            node.publish(last); time.sleep(1.0 / PUBLISH_HZ)
    q, _, _, _, _ = node.snapshot()
    print(f"完成：离 HOME {home_error_deg(q):.1f} 度")
finally:
    node.close()
