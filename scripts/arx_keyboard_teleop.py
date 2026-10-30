"""ARX X5 (2023) 键盘点动测试: 每按一次键走一小步, 支持关节模式 / 末端平移模式。

安全设计 (对应 CLAUDE.md 机械臂安全约束):
- 每步关节目标下发前离线校验: 末端位移 <= 5 cm、单步关节变化上限、限位向内留 5° 余量、末端高度下限。
- 末端模式也是先离线 IK 再校验, 最终下发关节目标, 保证执行的就是校验过的那组关节角。
- 一次只执行一步: 运动期间只响应空格(刹停), 其余按键丢弃, 防止长按自动重复排队连续运动。
- 速度上限决定每步时长(>= 1 s); 从阻尼切到位置保持的第一步原地保持 3 s。
- 退出走阻尼 -> 断开; 臂不在零位时阻尼会下沉, 所以普通退出要求先回零。
- 零位取 config.json 的 home_q_deg(软件零位: 左臂 J1=+90°、右臂 J1=-90°), 关节角坐标系不变。

用法 (由人执行):
    conda activate arx5
    python scripts/arx_keyboard_teleop.py --port can1
"""
import argparse
import json
import os
import select
import sys
import termios
import time
import tty

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # 项目根, 用于 import physrsi_real
from arx_readonly_check import ARM_MODELS, ARM_TYPE, SingleArm, confirm  # noqa: E402
import bimanual  # noqa: E402
from physrsi_real import ROOT, URDF  # noqa: E402
from physrsi_real.kinematics import ArmFK  # noqa: E402

EE_STEP_MAX = 0.05                       # 用户要求: 每次按键末端位移 <= 5 cm
EE_STEPS = [0.005, 0.01, 0.02, 0.05]     # m
JOINT_STEPS_DEG = [1.0, 2.0, 3.0, 5.0]
MAX_JOINT_DELTA = np.radians(15.0)       # 单步任一关节变化上限, 挡住 IK 跳到另一组解
JOINT_MARGIN_DEG = 5.0
MAX_JOINT_VEL = 0.25                     # rad/s, 约 14°/s
MAX_EE_VEL = 0.05                        # m/s
MIN_STEP_S, FIRST_HOLD_S, HOME_MIN_S, STOP_S = 1.0, 3.0, 3.0, 0.2
# 高度下限: 在基座系(z 向上, 原点在基座底面高度)下, 臂上所有关键点(J2~J6 原点 + 指尖)都不低于 Z_FLOOR。
# 实测桌面比基座低 10 mm (±1 mm), 取 0 即留出约 10 mm 余量。注意 SDK 的 FK 原点在"零位末端"而不是基座,
# 所以这里改用 URDF 正解(位移已与 SDK 交叉验证一致); 指尖距离与 PhysRSI 共用 config.json, 保证两边同一个数。
Z_FLOOR = 0.0
_CFG = json.load(open(ROOT / "physrsi_real" / "config.json"))
TIP_OFFSET = _CFG["safety"]["tip_offset_m"]
HOME = {a["can_port"]: np.radians(a["home_q_deg"]) for a in _CFG["arms"].values()}  # can 口 -> 回零目标 (rad)
BASE_YAW = {a["can_port"]: np.radians(a["base_yaw_deg"]) for a in _CFG["arms"].values()}  # 基座 x 相对"前"的偏航
URDF_FK = ArmFK(str(URDF), TIP_OFFSET)
HOME_TOL = np.radians(8.0)               # 判定"在零位": 与 HOME 比, 留给手动摆放的误差
GRIPPER_RANGE = ARM_MODELS[ARM_TYPE].gripper_range
GRIPPER_STEP = 0.5

_LIM = np.radians(np.array(ARM_MODELS[ARM_TYPE].doc_limits_deg))
LO, HI = _LIM[:, 0] + np.radians(JOINT_MARGIN_DEG), _LIM[:, 1] - np.radians(JOINT_MARGIN_DEG)

EE_KEYS = {"w": (0, 1), "s": (0, -1), "a": (1, 1), "d": (1, -1), "r": (2, 1), "f": (2, -1)}
HELP = """
  通用: m 切换模式  [ ] 步长减/增  , . 夹爪闭/开  p 打印状态
        h 慢速回零  空格 刹停  x 退出(需在零位)  X 强制阻尼退出  Ctrl+C 紧急阻尼退出
  关节: 1-6 选关节  = 正转  - 反转
  末端: w/s 前/后  a/d 左/右  r/f 上/下 (工位方向, 按 base_yaw_deg 换到基座系; 零位折叠时 IK 无解, 先用关节模式把 J2/J3 展开)
"""


def fk(q: np.ndarray) -> np.ndarray:
    return np.asarray(bimanual.forward_kinematics(q, type=ARM_TYPE))


def lowest_z(q: np.ndarray) -> float:
    """基座系下臂上最低关键点(含指尖)的高度 (m)。"""
    return float(URDF_FK.points(np.eye(4), q)[:, 2].min())


def limit_violation(q: np.ndarray) -> np.ndarray:
    """各关节超出安全区间 [LO, HI] 的量 (rad), 在区间内为 0。"""
    return np.maximum(0.0, np.maximum(LO - q, q - HI))


def plan_step(q_now: np.ndarray, q_tgt: np.ndarray, is_home: bool = False):
    """校验一步关节目标。返回 (时长 s, None) 或 (None, 拒绝原因)。"""
    dq = np.abs(q_tgt - q_now)
    p_now, p_tgt = fk(q_now), fk(q_tgt)
    disp = float(np.linalg.norm(p_tgt[:3] - p_now[:3]))
    if not is_home:  # 回零是已知安全的静止姿态, 只限速不限步长
        if dq.max() > MAX_JOINT_DELTA:
            return None, f"单步关节变化 {np.degrees(dq.max()):.1f}° > {np.degrees(MAX_JOINT_DELTA):.0f}°"
        if disp > EE_STEP_MAX + 1e-6:
            return None, f"末端位移 {disp * 100:.1f} cm > {EE_STEP_MAX * 100:.0f} cm, 请减小步长"
        # 零位本身就在 J2/J3 的余量带内, 所以只拦"往限位方向更深"的目标, 允许往安全区内走
        v_now, v_tgt = limit_violation(q_now), limit_violation(q_tgt)
        bad = np.flatnonzero((v_tgt > 1e-9) & (v_tgt > v_now + 1e-9))
        if bad.size:
            return None, "接近限位: " + ", ".join(f"J{i + 1}={np.degrees(q_tgt[i]):.1f}°" for i in bad)
        z_now, z_tgt = lowest_z(q_now), lowest_z(q_tgt)
        if z_tgt < Z_FLOOR and z_tgt < z_now:  # 同样只拦"往更低处走"
            return None, f"最低点(含指尖)高度 {z_tgt * 100:.1f} cm 低于基座系下限 {Z_FLOOR * 100:.0f} cm"
    return max(HOME_MIN_S if is_home else MIN_STEP_S, dq.max() / MAX_JOINT_VEL, disp / MAX_EE_VEL), None


class Keyboard:
    """cbreak 模式逐键读取; 保留 ISIG, Ctrl+C 仍触发 KeyboardInterrupt。"""

    def __enter__(self):
        self.fd = sys.stdin.fileno()
        self.old = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        return self

    def __exit__(self, *exc):
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)

    def get(self, timeout: float):
        r, _, _ = select.select([self.fd], [], [], timeout)
        return os.read(self.fd, 1).decode(errors="ignore") if r else None

    def flush(self):
        termios.tcflush(self.fd, termios.TCIFLUSH)


class Teleop:
    def __init__(self, arm, kb, home, base_yaw=0.0):
        self.arm, self.kb, self.home = arm, kb, np.asarray(home, dtype=float)
        c, s = np.cos(base_yaw), np.sin(base_yaw)
        self.env_to_base = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])  # 工位方向(x 前 y 左)-> 基座系
        self.mode, self.joint, self.step_idx = "joint", 0, 0

    def q(self) -> np.ndarray:
        # get_joint_positions 返回 7 个值, 第 7 个是夹爪
        return np.asarray(self.arm.get_joint_positions(), dtype=float)[:6]

    def check_health(self):
        st = self.arm.get_status()
        if st.get("fault") or st.get("offline") or st.get("overlimit") or st.get("gripper_offline"):
            raise RuntimeError(f"SDK 报告异常: fault={st.get('fault')} offline={st.get('offline')} "
                               f"overlimit={st.get('overlimit')} gripper_offline={st.get('gripper_offline')}")

    def wait(self, duration: float):
        """等待一步执行完。期间只响应空格刹停, 结束后丢弃积压按键。"""
        t_end = time.time() + duration
        while time.time() < t_end:
            if self.kb.get(0.02) == " ":
                self.arm.set_joint_positions(self.q(), duration=STOP_S)
                print("  已刹停 (保持当前位置)")
                time.sleep(STOP_S)
                break
            self.check_health()
        self.kb.flush()
        self.check_health()

    def move(self, q_tgt: np.ndarray, is_home: bool = False):
        q_now = self.q()
        duration, reason = plan_step(q_now, q_tgt, is_home)
        if reason:
            print(f"  ✗ 拒绝: {reason}")
            return
        if not self.arm.set_joint_positions(q_tgt, duration=duration):
            print("  ✗ SDK 拒绝了该目标")
            return
        self.wait(duration)
        self.show()

    def show(self):
        q = self.q()
        step = (f"{EE_STEPS[self.step_idx] * 100:.1f} cm" if self.mode == "ee"
                else f"{JOINT_STEPS_DEG[self.step_idx]:.0f}° (J{self.joint + 1})")
        print(f"  [{self.mode}] 步长 {step} | q(deg) {np.round(np.degrees(q), 1)} "
              f"| 末端xyz(cm) {np.round(fk(q)[:3] * 100, 1)} | 夹爪 {self.arm.get_gripper_pos():.2f}")

    def go_home(self):
        q_now, home = self.q(), self.home
        duration, _ = plan_step(q_now, home, is_home=True)
        print(f"  将用 {duration:.1f} s 回零, 路径不做碰撞检查, 确认路径无障碍后按 y, 其他键取消")
        self.kb.flush()
        if self.kb.get(10.0) == "y":
            self.move(home, is_home=True)
        else:
            print("  已取消回零")

    def on_key(self, k: str) -> bool:
        """处理一个按键, 返回 False 表示退出。"""
        if k in "123456" and self.mode == "joint":
            self.joint = int(k) - 1
            self.show()
        elif k in "=-" and self.mode == "joint":
            q_tgt = self.q()
            q_tgt[self.joint] += (1 if k == "=" else -1) * np.radians(JOINT_STEPS_DEG[self.step_idx])
            self.move(q_tgt)
        elif k in EE_KEYS and self.mode == "ee":
            axis, sign = EE_KEYS[k]
            q_now = self.q()
            pose = fk(q_now)
            step = np.zeros(3)
            step[axis] = sign * EE_STEPS[self.step_idx]
            pose[:3] += self.env_to_base @ step
            try:
                q_tgt = np.asarray(bimanual.inverse_kinematics(pose, q_init=q_now, type=ARM_TYPE))
            except ValueError as e:
                print(f"  ✗ 拒绝: {e}")
                return True
            self.move(q_tgt)
        elif k == "m":
            self.mode = "ee" if self.mode == "joint" else "joint"
            self.step_idx = 0  # 切模式回到最小步长
            self.show()
        elif k in "[]":
            n = len(EE_STEPS if self.mode == "ee" else JOINT_STEPS_DEG)
            self.step_idx = min(n - 1, self.step_idx + 1) if k == "]" else max(0, self.step_idx - 1)
            self.show()
        elif k in ",.":
            g = self.arm.get_gripper_pos() + (GRIPPER_STEP if k == "." else -GRIPPER_STEP)
            self.arm.set_gripper_pos(float(np.clip(g, *GRIPPER_RANGE)), duration=MIN_STEP_S)
            self.wait(MIN_STEP_S)
            self.show()
        elif k == "p":
            self.show()
        elif k == "h":
            self.go_home()
        elif k == "x":
            if np.abs(self.q() - self.home).max() <= HOME_TOL:
                return False
            print("  不在零位, 退出后阻尼会让臂下沉。请先按 h 回零, 或按 X 强制阻尼退出(请先托住臂)")
        elif k == "X":
            print("  强制阻尼退出")
            return False
        elif k == "\x1b":
            self.kb.flush()  # 方向键等转义序列, 整体丢弃, 防止其中的 '[' 被当成步长键
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True, choices=["can1", "can3"])
    port = ap.parse_args().port
    confirm(port)

    arm = SingleArm({"can_port": port, "type": ARM_TYPE})
    try:
        with Keyboard() as kb:
            tele = Teleop(arm, kb, HOME[port], BASE_YAW[port])
            print(f"\n从阻尼切到位置保持 ({FIRST_HOLD_S:.0f} s, 原地不动) ...")
            if not arm.set_joint_positions(tele.q(), duration=FIRST_HOLD_S):
                raise RuntimeError("SDK 拒绝切换到位置保持")
            tele.wait(FIRST_HOLD_S)
            print(HELP)
            tele.show()
            while True:
                k = kb.get(0.1)
                if k is None:
                    tele.check_health()
                elif not tele.on_key(k):
                    break
    except KeyboardInterrupt:
        print("\nCtrl+C -> 阻尼退出 (不在零位时臂会下沉)")
    finally:
        arm.damp(2.0)
        arm.close()


if __name__ == "__main__":
    main()
