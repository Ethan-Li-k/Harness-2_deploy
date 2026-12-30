"""双臂轨迹回放(来自遥操作采集的 episode)。默认只做离线校验, 加 --execute 才连接机械臂, 且必须由人执行。

安全设计 (对应 CLAUDE.md 机械臂安全约束):
- 离线校验整条轨迹: 逐帧用 DualKinematics.check (关节限位带 5° / 桌面高度 / 双臂间距, 不允许比上一帧更糟),
  任何一帧不合规就拒绝, 不会下发任何指令。
- 速度: 把轨迹按 --stride 帧切成段, 每段时长 = max(原始时长/--speed, 最大关节增量/MAX_JOINT_VEL, 1 s),
  所以任何一段的关节速度都不超过 0.25 rad/s(与键盘点动一致), 整体比采集时慢。
- 起点: 必须在零位 8° 内(连接即进入阻尼, 非零位会下沉); 先原地保持 3 s, 再慢速走到第 0 帧。
- 空格 = 急停(位置保持, 不是阻尼, 臂不会下沉); Ctrl+C 同样先保持。急停后只能选: h 慢速回零 / x 阻尼退出。
- 结束后慢速回零, 再 damp -> close。

用法 (由人执行):
    conda activate arx5
    python scripts/replay_episode.py data/replay/episode_7.npz                    # 只校验
    python scripts/replay_episode.py data/replay/episode_7.npz --execute --speed 0.5
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from physrsi_real import URDF  # noqa: E402
from physrsi_real.kinematics import ARMS, DualKinematics  # noqa: E402

LIMITS_DEG = [[-150, 180], [0, 210], [0, 180], [-90, 90], [-90, 90], [-120, 120]]  # X5-2023 官方限位
MAX_JOINT_VEL = 0.25      # rad/s
MIN_SEG_S = 1.0
FIRST_HOLD_S = 3.0
HOME_TOL = np.radians(8.0)
GRIPPER_DEADBAND = 0.05   # 归一化开度变化小于它就不重发夹爪指令


def load(path):
    z = np.load(path)
    q, grip, fps = z['q'].astype(float), z['grip'].astype(float), float(z['fps'])
    assert q.ndim == 3 and q.shape[1:] == (2, 6) and grip.shape == (len(q), 2), f'形状不对: {q.shape} {grip.shape}'
    assert np.isfinite(q).all() and np.isfinite(grip).all(), '数据含 NaN/inf'
    assert (grip >= -0.01).all() and (grip <= 1.01).all(), '夹爪开度应在 0~1'
    return q, np.clip(grip, 0, 1), fps


def as_dict(q):  # (2,6) -> {'left':..., 'right':...}
    return {arm: q[i] for i, arm in enumerate(ARMS)}


def validate(q, kin, home):
    """逐帧校验, 返回问题列表(空 = 合规)。"""
    problems = []
    for i in range(2):
        d = np.abs(q[0, i] - home[ARMS[i]]).max()
        if d > HOME_TOL:
            problems.append(f'{ARMS[i]} 第 0 帧偏离零位 {np.degrees(d):.1f}° > {np.degrees(HOME_TOL):.0f}°')
    # 零位的 J2/J3 本来就贴着下限(落在 5° 限位带内), 轨迹开头离开它、结尾回到它都是正常的。
    # 所以关节带只要求"进入深度不超过零位自身的深度 + 0.5°"; 桌面高度和双臂间距仍逐帧不允许变糟。
    depth = lambda x: np.maximum(0, np.maximum(kin.lo - x, x - kin.hi))
    allowed = {arm: depth(home[arm]) + np.radians(0.5) for arm in ARMS}
    for k in range(len(q)):
        for i, arm in enumerate(ARMS):
            over = depth(q[k, i]) - allowed[arm]
            if (over > 0).any():
                problems.append(f'第 {k} 帧: {arm} J{int(np.argmax(over)) + 1} 进入限位带比零位更深')
        if k:
            reason = kin.check(as_dict(q[k - 1]), as_dict(q[k]), joint_band=False)
            if reason:
                problems.append(f'第 {k} 帧: {reason}')
        if len(problems) >= 10:
            break
    return problems


def plan_segments(q, fps, stride, speed):
    """返回 [(帧下标, 该段时长 s)], 第一项为第 0 帧(时长 0)。"""
    idx = list(range(0, len(q), stride))
    if idx[-1] != len(q) - 1:
        idx.append(len(q) - 1)
    segs = [(0, 0.0)]
    for a, b in zip(idx[:-1], idx[1:]):
        dq = np.abs(q[b] - q[a]).max()
        segs.append((b, max(MIN_SEG_S, (b - a) / fps / speed, dq / MAX_JOINT_VEL)))
    return segs


def report(q, fps, segs, speed):
    total = sum(d for _, d in segs)
    peak = max(np.abs(q[b] - q[a]).max() / d for (a, _), (b, d) in zip(segs[:-1], segs[1:]))
    print(f'  帧数 {len(q)} @ {fps:g} fps(原始 {len(q) / fps:.0f} s) -> {len(segs) - 1} 段, 预计 {total:.0f} s '
          f'(等效倍速 {len(q) / fps / total:.2f}x, 请求 {speed:g}x)')
    print(f'  峰值关节速度 {np.degrees(peak):.1f}°/s (上限 {np.degrees(MAX_JOINT_VEL):.1f}°/s)')
    lo, hi = np.degrees(q.min((0, 1))), np.degrees(q.max((0, 1)))
    print('  关节范围(°) ' + ' '.join(f'J{j + 1}[{lo[j]:.0f},{hi[j]:.0f}]' for j in range(6)))


def execute(q, grip, segs, cfg, kin, home):
    from physrsi_real.hardware import DualArm, Keyboard, POLL_S, STOP_S  # 延迟导入: 校验模式完全不碰 SDK

    checklist = ['基座 1.5 m 半径内已清空人员和易碎物', '急停/电源开关在手边', '两臂都停在零位(config.json home_q_deg)',
                 '工作台上物体摆放与采集时一致(充电器、插线板位置)', '已理解: 空格=急停保持, 之后选 h 回零或 x 阻尼']
    for item in checklist:
        if input(f'  [确认] {item} ? 输入 y 继续: ').strip().lower() != 'y':
            sys.exit('未确认, 退出。没有连接机械臂。')

    robot = DualArm(cfg)
    try:
        q0 = robot.q()
        if any(np.abs(q0[a] - home[a]).max() > HOME_TOL for a in ARMS):
            raise RuntimeError('连接时两臂不在零位 8° 内, 拒绝运动(臂可能正在下沉, 请托住并断电处理)')
        open_v, closed_v = robot.gripper_open, robot.gripper_closed
        cur_grip = np.zeros(2)
        with Keyboard() as kb:
            def go(target, duration, g=None, label=''):
                """两臂同时到 target(2,6) 用 duration 秒; 急停返回 False。"""
                robot.check_health()
                for i, arm in enumerate(ARMS):
                    if not robot.arms[arm].set_joint_positions(np.asarray(target[i], float), duration=duration):
                        robot.hold()
                        raise RuntimeError(f'{arm} 臂 SDK 拒绝了关节目标 ({label})')
                    if g is not None and abs(g[i] - cur_grip[i]) > GRIPPER_DEADBAND:
                        robot.arms[arm].set_gripper_pos(closed_v + g[i] * (open_v - closed_v), duration=duration)
                        cur_grip[i] = g[i]
                t_end = time.time() + duration
                while time.time() < t_end:
                    if kb.estop.is_set():
                        robot.hold()
                        return False
                    robot.check_health()
                    time.sleep(POLL_S)
                return True

            def now():
                v = robot.q()
                return np.stack([v[a] for a in ARMS])

            def go_home():
                cur = now()
                reason = kin.check_path(as_dict(cur), home, joint_band=False)
                if reason:
                    print(f'  回零路径校验未通过({reason}), 保持不动, 请人工处理')
                    return False
                dur = max(5.0, max(np.abs(cur[i] - home[a]).max() for i, a in enumerate(ARMS)) / MAX_JOINT_VEL)
                print(f'  慢速回零 {dur:.0f} s')
                return go(np.stack([home[a] for a in ARMS]), dur, g=np.zeros(2), label='home')

            try:
                print(f'  原地保持 {FIRST_HOLD_S:.0f} s (阻尼 -> 位置保持)')
                ok = go(q0_arr := now(), FIRST_HOLD_S, label='hold')
                first = max(MIN_SEG_S, np.abs(q[0] - q0_arr).max() / MAX_JOINT_VEL)
                ok = ok and go(q[0], first, g=grip[0], label='to_first_frame')
                for n, (k, dur) in enumerate(segs[1:], 1):
                    if not ok:
                        break
                    ok = go(q[k], dur, g=grip[k], label=f'seg{n}')
                    print(f'\r  进度 {n}/{len(segs) - 1}', end='', flush=True)
                print()
                if ok:
                    print('  回放完成, 慢速回零')
                    ok = go_home()
            except KeyboardInterrupt:
                robot.hold()
                kb.estop.set()
                ok = False
            if not ok:
                robot.hold()
                print('  已位置保持(臂不会下沉)。')
                while True:
                    k = kb.ask('  选择: h = 慢速回零   x = 阻尼退出(非零位会下沉, 请先托住)', 'hx')
                    kb.estop.clear()
                    if k == 'x':
                        break
                    if go_home():
                        break
    finally:
        robot.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('npz')
    ap.add_argument('--execute', action='store_true', help='真机回放(默认只离线校验)')
    ap.add_argument('--speed', type=float, default=0.5, help='相对采集速度的倍率上限, 默认 0.5; 首次建议 0.25')
    ap.add_argument('--stride', type=int, default=10, help='每多少帧下发一次目标, 默认 10 (25 fps 下 0.4 s)')
    ap.add_argument('--min-arm-distance-cm', type=float, default=None,
                    help='仅本次运行覆盖双臂关键点最小间距(默认取 config.json 的 min_arm_distance_m=10 cm)。'
                         '这些轨迹来自真机遥操作, 两臂本来就会靠近; 只能调低到略小于该轨迹的实际最近间距')
    args = ap.parse_args()
    if not 0 < args.speed <= 1:
        sys.exit('--speed 必须在 (0, 1]')
    cfg = json.load(open(ROOT / 'physrsi_real' / 'config.json'))
    home = {a: np.radians(cfg['arms'][a]['home_q_deg']) for a in ARMS}
    kin = DualKinematics(cfg, str(URDF), LIMITS_DEG)
    if args.min_arm_distance_cm is not None:
        if not 1.0 <= args.min_arm_distance_cm <= kin.min_arm_distance * 100:
            sys.exit(f'--min-arm-distance-cm 必须在 [1, {kin.min_arm_distance * 100:g}] 之间')
        kin.min_arm_distance = args.min_arm_distance_cm / 100
        print(f'  [警告] 本次双臂最小间距阈值降为 {args.min_arm_distance_cm:g} cm (默认 {cfg["safety"]["min_arm_distance_m"] * 100:g} cm)')
    q, grip, fps = load(args.npz)
    print(f'轨迹 {args.npz}')
    problems = validate(q, kin, home)
    segs = plan_segments(q, fps, args.stride, args.speed)
    report(q, fps, segs, args.speed)
    if problems:
        print('离线校验未通过, 拒绝回放:')
        for p in problems:
            print('  -', p)
        sys.exit(1)
    print('离线校验通过(限位带 / 桌面高度 / 双臂间距 / 起点在零位)。')
    if args.execute:
        execute(q, grip, segs, cfg, kin, home)
    else:
        print('未加 --execute, 没有连接机械臂。')


if __name__ == '__main__':
    main()
