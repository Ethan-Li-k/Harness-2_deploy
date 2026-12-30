"""Open a gripper in place (T017, 2026-11-11). Arm joints are held at their measured values; only the gripper opens.
MOVES the gripper: run it only at the arms, with a hand ready to catch whatever it holds.
    python robodojo/open_gripper.py            # left gripper
    python robodojo/open_gripper.py right      # right gripper
    python robodojo/open_gripper.py both
"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (str(HERE.parent), str(HERE.parent / "src"), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
from student_rollout import GRIPS, PUBLISH_HZ, NodeLink, eva_running  # noqa: E402

which = (sys.argv[1] if len(sys.argv) > 1 else "left").lower()
idx = {"left": [GRIPS[0]], "right": [GRIPS[1]], "both": list(GRIPS)}.get(which)
if idx is None:
    sys.exit("usage: open_gripper.py [left|right|both]")
if eva_running():
    sys.exit("EVA 客户端在运行(会和本脚本抢指令)。先停: bash robodojo/stop_stack.sh")

node = NodeLink("tcp://127.0.0.1:5555", "tcp://127.0.0.1:5556")
try:
    node.wait_ready()
    q, _, fault, _, _ = node.snapshot()
    if fault:
        sys.exit(f"硬件节点报错: {fault}")
    hold = np.asarray(q, np.float64).copy()
    for g in GRIPS:   # the other gripper: keep it commanded closed if it holds something (its measured opening would loosen it)
        hold[g] = 0.0 if q[g] < 0.75 else 1.0
    print(f"当前夹爪开度 左 {hold[GRIPS[0]]:.2f} / 右 {hold[GRIPS[1]]:.2f}；张开 {which}，手臂关节保持不动。")
    start = hold[idx].copy()
    steps = int(1.0 * PUBLISH_HZ)                       # 1 s ramp to fully open
    for k in range(1, steps + 1):
        cmd = hold.copy()
        cmd[idx] = start + (1.0 - start) * (k / steps)
        node.publish(cmd)
        time.sleep(1.0 / PUBLISH_HZ)
    for _ in range(int(0.5 * PUBLISH_HZ)):              # keep the open command a little longer
        node.publish(cmd)
        time.sleep(1.0 / PUBLISH_HZ)
    q, _, _, _, _ = node.snapshot()
    print(f"完成：夹爪开度 左 {q[GRIPS[0]]:.2f} / 右 {q[GRIPS[1]]:.2f}")
finally:
    node.close()
