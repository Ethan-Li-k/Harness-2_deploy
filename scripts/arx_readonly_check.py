"""ARX X5 (2023) 首次上机只读检查: 连接一台臂, 只读状态, 不下发任何运动目标。

SDK 闭源, 实例化 SingleArm 会使能电机并启动 200 Hz 控制循环, IDLE 模式是保持还是松力矩无法确认,
所以按"随时可能松开"设计: 要求臂停在零位(折叠, 靠在机械限位上), 松开也不会坠落。

用法 (由人执行, Agent 不得自行运行):
    conda activate arx5
    python scripts/arx_readonly_check.py --port can1   # 左臂
    python scripts/arx_readonly_check.py --port can3   # 右臂
"""
import argparse
import json
import os
import sys
import time

import numpy as np

SDK_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ref", "repo", "ARX5_beta")
sys.path.insert(0, os.path.abspath(SDK_DIR))
from bimanual import ARM_MODELS, SingleArm  # noqa: E402

ARM_TYPE = 0             # X5 2023, 禁止改成 2
CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "physrsi_real", "config.json")
DRIFT_ABORT_RAD = 0.05   # 只读期间关节漂移超过此值说明臂在动(可能在坠落), 立刻阻尼
# 只读检查判断"读数是否合理": 零位本身就是 J2/J3 的下限, 所以向外放宽容差(编码器误差);
# 下发运动目标时则要反过来向内留 >= 5° 余量, 见 CLAUDE.md
READ_TOL_DEG = 3.0
SAMPLE_SECONDS, SAMPLE_HZ = 3.0, 10

CHECKLIST = [
    "基座 1.5 m 半径内无人员、无易碎物",
    "手放在电源开关 / 急停上",
    "机械臂处于零位附近(折叠收拢, 靠在机械限位上; J1: can1≈+90°, can3≈-90°)",
    "当前只连接/只测这一台臂: {port}",
]


def confirm(port: str) -> None:
    print(f"\n=== ARX X5-2023 只读检查 ({port}) ===")
    for item in CHECKLIST:
        if input(f"  [确认] {item.format(port=port)} ? 输入 y 继续: ").strip().lower() != "y":
            sys.exit("未确认, 退出。没有连接机械臂。")


def check_limits(q: np.ndarray) -> list:
    """对照官方文档限位(含读数容差), 返回读数不合理的关节描述。"""
    bad = []
    for i, (lo, hi) in enumerate(ARM_MODELS[ARM_TYPE].doc_limits_deg):
        d = np.degrees(q[i])
        if not (lo - READ_TOL_DEG <= d <= hi + READ_TOL_DEG):
            bad.append(f"J{i + 1}={d:.1f}° 超出 [{lo - READ_TOL_DEG}, {hi + READ_TOL_DEG}]")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True, choices=["can1", "can3"])
    port = ap.parse_args().port
    confirm(port)

    arm = SingleArm({"can_port": port, "type": ARM_TYPE})
    try:
        print("\n已连接。只读采样中, 不下发任何运动目标 ...")
        samples = []
        for _ in range(int(SAMPLE_SECONDS * SAMPLE_HZ)):
            # get_joint_positions 返回 7 个值, 第 7 个是夹爪, 只取 6 个臂关节
            q = np.asarray(arm.get_joint_positions(), dtype=float)[:6]
            samples.append(q)
            drift = np.abs(q - samples[0]).max()
            if drift > DRIFT_ABORT_RAD:
                print(f"\n!!! 只读期间关节漂移 {drift:.3f} rad, 臂在动 -> 切阻尼, 请准备断电")
                arm.damp(2.0)
                return
            time.sleep(1.0 / SAMPLE_HZ)

        q = np.mean(samples, axis=0)
        np.set_printoptions(precision=4, suppress=True)
        print("\n关节角 (deg):", np.degrees(q))
        print("关节速度     :", np.asarray(arm.get_joint_velocities()))
        print("关节电流     :", np.asarray(arm.get_joint_currents()))
        print("夹爪位置     :", arm.get_gripper_pos(), "(2023 款范围 0~5)")
        print("末端 xyzrpy  :", np.asarray(arm.get_ee_pose_xyzrpy()))
        print("采样内最大漂移:", f"{np.abs(np.array(samples) - samples[0]).max():.4f} rad")
        print("SDK 状态     :", arm.get_status())

        bad = check_limits(q)
        print("\n读数合理性:", "通过" if not bad else "异常(读数超出物理限位, 先别动) -> " + "; ".join(bad))
        home = next(a["home_q_deg"] for a in json.load(open(CONFIG))["arms"].values() if a["can_port"] == port)
        print("零位 home_q_deg  :", np.asarray(home))
        print("与零位偏差 (deg) :", np.degrees(q) - home, "(折叠在零位时应都在几度以内; 偏差大说明 J1 没转到位、零点丢失或 type 选错)")
        print("\n请对照实物确认: 读数方向/大小与实际姿态一致后, 再进入运动测试。")
    finally:
        # 不回零: 退出只做阻尼 + 断开, 零位附近阻尼下臂不会坠落
        arm.damp(1.0)
        arm.close()


if __name__ == "__main__":
    main()
