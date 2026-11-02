"""PhysRSI-Eval evaluate(K0) / optimize(chain) 接真机 ARX X5 双臂。涉及机械臂的命令只能由操作员现场执行, Agent 不得运行。

  python -m physrsi_real cameras                       只读: 三路 RGB 各存一张, 核对相机映射(不连机械臂)
  python -m physrsi_real codex-check --system S        只做 Codex app-server 握手 + 建线程, 不发 turn、不连机械臂
  python -m physrsi_real k0 --system S [--repeats 3]   evaluate: 每个 episode 一个全新 Codex 线程, 取平均
  python -m physrsi_real k0 --system S --start home    每个 episode 从零位(折叠)开始, 不先去准备位; 结果存 K0-home/, 不与 K0/ 混算
  python -m physrsi_real k0 --system S --fake          同上, 但用假臂 + 灰图演练流程(会消耗模型额度)
  python -m physrsi_real chain --system S [--chain c1] [--horizon 17] [--start home] [--fake]
                                                       optimize: K1..K17 共用一个持久 workspace, 每轮一次真机尝试
                                                       + 修订 + 提交, 第一次成功就停; 中断后同一命令续跑。
                                                       m1_program 只在 bwrap 沙箱里跑(sandbox.py), 自检不过不连机械臂

S 为 ref/repo/PhysRSI-Eval-code/configs/systems/ 下的名字(如 gpt-6-astra)或一个 system JSON 路径。
运行中: 空格 = 急停(本 episode 判失败), g = 操作员判定已完成(判成功),
Ctrl+C = 中止(臂原地保持, 再选 h 慢速回零 / x 阻尼退出; 复位期间再按 Ctrl+C 无效, 防止直接进阻尼下沉)。
k0 / chain 全程写运行日志(机械臂动作 + 三路图像)到结果目录的 recordings/<时间戳>/, 见 recorder.py。
"""
import argparse
import json
import signal
import sys
import time
import traceback

import numpy as np
from PIL import Image

from . import ROOT, URDF
from physrsi_eval import protocol as P
from physrsi_eval.__main__ import load_system
from physrsi_eval.agent import CodexAgent, ReasoningMeter
from physrsi_eval.loop import commit, prepare_workspace, revise
from physrsi_eval.util import read_json, write_json

from . import sandbox
from .episode import RealEpisode, RealToolHost, real_contract
from .hardware import MAX_JOINT_VEL, Cameras, DualArm, FakeArm, FakeCameras, Keyboard
from .kinematics import ARMS, DualKinematics
from .recorder import Recorder

HERE = ROOT / 'physrsi_real'
HOME_TOL = np.radians(8.0)  # 判定"在零位": 与 config.json 的 home_q_deg 比, 留给手动摆放的误差
CHECKLIST = [
    '两臂基座 1.5 m 半径内无人员、无易碎物',
    '手放在电源开关 / 急停上',
    '两臂都停在零位(折叠收拢, 左臂 J1≈+90°、右臂 J1≈-90°, 见 config.json home_q_deg)',
    'can1 = 左臂, can3 = 右臂, 已对照实物',
    '烤面包机未通电(防烫、防误触发)',
    'config.json 里 table_z_m / tip_offset_m 已按实物核对',
]


def load():
    cfg = json.loads((HERE / 'config.json').read_text())
    task = json.loads((HERE / 'task.json').read_text())
    return cfg, task


def home_q(cfg):
    """各臂回零目标 (rad)。软件零位, 关节角坐标系不变。"""
    return {arm: np.radians(cfg['arms'][arm]['home_q_deg']) for arm in ARMS}


def joint_limits_deg():
    sys.path.insert(0, str(ROOT / 'scripts'))
    from arx_readonly_check import ARM_MODELS, ARM_TYPE
    return ARM_MODELS[ARM_TYPE].doc_limits_deg


def slow_move(robot, kin, cfg, kb, q_goal, opening, label, joint_band=True):
    """大范围慢速移动(回准备位 / 回零), 先做路径校验, 再等操作员按 y。返回是否执行完成。
    q_goal 为两臂共用的 6 维关节角, 或 {arm: 6 维关节角}。"""
    q_now = robot.q()
    goal = {arm: np.asarray(q_goal[arm] if isinstance(q_goal, dict) else q_goal, float) for arm in ARMS}
    reason = kin.check_path(q_now, goal, joint_band=joint_band)
    if reason:
        raise RuntimeError(f'{label} 路径校验未通过: {reason}')
    duration = max(cfg['slow_move_min_s'], max(np.abs(goal[a] - q_now[a]).max() for a in ARMS) / MAX_JOINT_VEL)
    if kb.ask(f'\n{label}: 双臂将用 {duration:.1f} s 移动(只校验高度和两臂间距, 不检查与物体碰撞)。'
              f'清空路径后按 y, n 取消', 'yn') != 'y':
        return False
    kb.estop.clear()
    if robot.move(goal, {arm: opening for arm in ARMS}, duration, kb, label=label) == 'estop':
        print('  已急停, 臂保持当前位置')
        return False
    return True


def recover(robot, kin, cfg, kb, home, why):
    """异常 / Ctrl+C / 回零未完成后的复位: 先原地保持, 再由操作员选慢速回零或阻尼退出, 直到回零成功或选 x。
    期间屏蔽 Ctrl+C: 连按 Ctrl+C 不会跳过复位直接走 close() 的阻尼(非零位阻尼臂会下沉)。回零途中仍可空格急停。"""
    old = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        robot.hold()
        while kb.ask(f'\n{why}, 臂已保持当前位置(复位期间 Ctrl+C 无效)。h = 慢速回零, x = 阻尼退出(先托住两臂)',
                     'hx') == 'h':
            try:
                if slow_move(robot, kin, cfg, kb, home, 0.0, '回零', joint_band=False):
                    print('  已回零')
                    return
            except Exception:
                traceback.print_exc()
                robot.hold()
    finally:
        signal.signal(signal.SIGINT, old)


def run_round(system, task, kin, robot, cams, kb, contract, folder, condition='Context', k=0, chain=None,
              previous=None):
    """一轮, 流程同 physrsi_eval.loop.run_round, 只是没有仿真进程。
    Context = K0 的一个 episode; Harness = chain 的一轮, 物理动作结束后在同一线程里修订 workspace(臂原地保持)。"""
    episode = RealEpisode(task, kin, robot, cams, kb, folder / 'client')
    workspace = folder / 'workspace' if condition == 'Harness' else None
    host = RealToolHost(task, episode, contract, condition, k, workspace=workspace, chain=chain)
    prompt, tools = P.tool_specs(condition)
    agent = CodexAgent(system, folder / 'agent')
    try:
        agent.start_thread(tools)
        meter = ReasoningMeter(P.REASONING_LIMIT_S)
        window = system['revision_window_s']
        print(f'\n=== {folder.name}: Codex 开始(空格急停, g 判定完成) ===', flush=True)
        status = agent.run_turn(prompt, host, meter, window)
        if status == 'failed':  # 客户端 / 服务故障, 不是 agent 的决定: 本轮作废, 续跑时重来
            raise RuntimeError('agent turn failed; see agent/events.jsonl')
        revised_in_turn = host.closed and status == 'completed'
        if not host.closed:
            host.close('actor_completed')
        write_json(folder / 'agent' / 'reasoning-budget.json', meter.snapshot())
        if condition == 'Harness':
            print(f'  {folder.name}: 物理动作已关闭, Codex 修订 workspace(最长 {window} s, 臂原地保持) ...', flush=True)
            revise(agent, host, meter, window, k, previous, revised_in_turn, folder)
        return host.receipt
    finally:
        agent.close()


def run_chain(root, meta, horizon, play):
    """K1..K<horizon>, 第一次成功就停; 流程同 physrsi_eval.loop.run_chain。play(folder, k, previous) 跑一轮并返回 receipt。
    可续跑: 已提交(有 receipt 且有 snapshot)的轮次保留; 中断的轮次改名为 .void-<时间> 后重跑(算一次额外尝试)。"""
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / 'chain.json', dict(meta, horizon=horizon))
    rows = []
    for k in range(1, horizon + 1):
        folder = root / f'K{k:02d}'
        receipt = read_json(folder / 'client' / 'receipt.json')
        if receipt is None or not (folder / 'snapshot').is_dir():
            if folder.exists():
                folder.rename(folder.with_name(f'{folder.name}.void-{int(time.time())}'))
            previous = root / f'K{k - 1:02d}' / 'snapshot' if k > 1 else None
            prepare_workspace(folder / 'workspace', previous)
            receipt = play(folder, k, previous)
            commit(folder)
        print(f'  K{k:02d}: success={receipt["native_success"]} reason={receipt["termination_reason"]} '
              f'actions={receipt["native_control_steps"]}', flush=True)
        rows.append(dict(k=k, score=receipt['score'], success=receipt['native_success'],
                         reason=receipt['termination_reason'], steps=receipt['native_control_steps']))
        write_json(root / 'curve.json', rows)
        if receipt['native_success']:
            break
    summary = dict(task_id=meta['task_id'], system=meta['system'],
                   first_success_k=next((r['k'] for r in rows if r['success']), None), rounds=len(rows),
                   best_score=max(r['score'] for r in rows), judge='human')
    write_json(root / 'summary.json', summary)
    return summary


def session(args, cfg, kin, home, root, body):
    """一次真机会话: 检查清单 -> 连接 -> 确认在零位 -> 切位置保持 -> body(prepare, robot, cams, kb) -> 回零。
    异常 / Ctrl+C 时原地保持, 由操作员选慢速回零或阻尼退出。运行日志写到 root/recordings/, 不进 K 轮目录。
    prepare(name) 在每轮开始前让操作员复位场景, 再慢速去起始姿态(--start)。"""
    with Keyboard() as kb:
        if not args.fake:
            for item in CHECKLIST:
                if kb.ask(f'  [确认] {item} ? y 继续 / n 退出', 'yn') != 'y':
                    sys.exit('未确认, 退出。没有连接机械臂。')
        cams = FakeCameras(cfg) if args.fake else Cameras(cfg)
        rec = Recorder(root / 'recordings' / time.strftime('%Y%m%d_%H%M%S'), cams, cfg['recording_fps'])
        try:
            robot = FakeArm(home, rec) if args.fake else DualArm(cfg, rec)
            try:
                q = robot.q()
                if any(np.abs(q[a] - home[a]).max() > HOME_TOL for a in ARMS):
                    raise RuntimeError('连接时不在零位: ' + str({a: np.round(np.degrees(v), 1).tolist() for a, v in q.items()}))
                print('从阻尼切到位置保持(3 s, 原地不动) ...')
                robot.move(q, dict(robot.opening), 3.0, kb, label='切位置保持')

                def prepare(name):
                    kb.ask(f'\n[{name}] 复位场景(吐司、烤面包机摆好; 夹爪里有吐司请先接住)后按 y', 'y')
                    if args.start == 'home':  # 不去准备位, 留在零位只张开夹爪; Codex 自己用 EEF 动作展开
                        ok = slow_move(robot, kin, cfg, kb, home, 1.0, '张开夹爪并留在零位', joint_band=False)
                    else:
                        ok = slow_move(robot, kin, cfg, kb, cfg['ready_q'], 1.0, '张开夹爪并回准备位')
                    if not ok:
                        raise RuntimeError('未回到起始位, 中止')
                    kb.clear()

                body(prepare, robot, cams, kb)
                if not slow_move(robot, kin, cfg, kb, home, 0.0, '评测结束, 回零(先取走夹爪里的东西)', joint_band=False):
                    recover(robot, kin, cfg, kb, home, '评测结束但未回零')
            except BaseException as e:
                rec.event('abort', error=repr(e))
                if isinstance(e, KeyboardInterrupt):
                    print('\n[Ctrl+C] 中止评测', flush=True)
                else:
                    traceback.print_exc()
                recover(robot, kin, cfg, kb, home, '已中止' if isinstance(e, KeyboardInterrupt) else '异常')
                raise
            finally:
                robot.close()
        finally:
            rec.close()  # 先停后台取图, 再关相机
            cams.close()


def setup(args):
    cfg, task = load()
    system = load_system(args.system)
    task['public_task']['robot_and_action_contract'].update(model=system['model'], effort=system['effort'])
    runs = ROOT / cfg['runs_dir'] / (system['name'] + ('-fake' if args.fake else '')) / task['task_id']
    kin = DualKinematics(cfg, str(URDF), joint_limits_deg())
    return cfg, task, system, runs, kin, real_contract(task, cfg), home_q(cfg)


def k0(args):
    cfg, task, system, runs, kin, contract, home = setup(args)
    root = runs / ('K0' if args.start == 'ready' else 'K0-home')

    def body(prepare, robot, cams, kb):
        rows = []
        for i in range(1, args.repeats + 1):
            folder = root / f'r{i}'
            receipt = read_json(folder / 'client' / 'receipt.json')
            if receipt is None:
                if folder.exists():
                    folder.rename(folder.with_name(f'{folder.name}.void-{int(time.time())}'))
                prepare(folder.name)
                receipt = run_round(system, task, kin, robot, cams, kb, contract, folder)
            print(f'  {folder.name}: success={receipt["native_success"]} reason={receipt["termination_reason"]} '
                  f'actions={receipt["native_control_steps"]}')
            rows.append(receipt)
        summary = dict(task_id=task['task_id'], system=system['name'], repeats=rows,
                       mean_score=sum(r['score'] for r in rows) / len(rows),
                       successes=sum(bool(r['native_success']) for r in rows), judge='human')
        write_json(root / 'summary.json', summary)
        print(json.dumps({k: v for k, v in summary.items() if k != 'repeats'}, ensure_ascii=False, indent=1))

    session(args, cfg, kin, home, root, body)


def chain(args):
    """optimize: 一条 chain 共用一个持久 workspace, 每轮一次真机尝试 + 修订 + 提交, 第一次成功就停。"""
    sandbox.self_test()  # m1_program 只在 bwrap 里跑; 自检不过不连机械臂
    print('m1_program 沙箱自检通过(bwrap: 无 CAN、无网络、workspace 只读)')
    cfg, task, system, runs, kin, contract, home = setup(args)
    root = runs / (args.chain + ('' if args.start == 'ready' else '-home'))
    meta = dict(task_id=task['task_id'], system=system['name'], seeded=False, start=args.start, judge='human')

    def body(prepare, robot, cams, kb):
        def play(folder, k, previous):
            prepare(folder.name)
            return run_round(system, task, kin, robot, cams, kb, contract, folder, 'Harness', k, chain=root,
                             previous=previous)

        print(json.dumps(run_chain(root, meta, args.horizon, play), ensure_ascii=False, indent=1))

    session(args, cfg, kin, home, root, body)


def cameras(args):
    """只读: 三路 RGB 各取一帧, 存单图 + 横向拼图, 用于核对 cam_left_wrist / cam_right_wrist 映射。"""
    cfg, _ = load()
    out = ROOT / 'data' / 'camera_check' / ('physrsi_' + time.strftime('%Y%m%d_%H%M%S'))
    out.mkdir(parents=True)
    cams = Cameras(cfg)
    try:
        images = cams.grab()
    finally:
        cams.close()
    for name, img in images.items():
        Image.fromarray(img).save(out / f'{name}.png')
        print(f'{name} ({cfg["cameras"][name]["serial"]}): {img.shape[1]}x{img.shape[0]}')
    Image.fromarray(np.concatenate(list(images.values()), axis=1)).save(out / 'overview.png')
    print(f'已保存到 {out}')


def codex_check(args):
    """只握手 + 建线程(带 4 个工具), 不发 turn, 不消耗模型推理。"""
    system = load_system(args.system)
    folder = ROOT / 'runs_real' / 'codex-check' / time.strftime('%Y%m%d_%H%M%S')
    agent = CodexAgent(system, folder)
    try:
        thread = agent.start_thread(P.tool_specs('Context')[1])
    finally:
        agent.close()
    print(f'Codex app-server OK: model={system["model"]} effort={system["effort"]} thread={thread}')


def main():
    parser = argparse.ArgumentParser(prog='physrsi_real', description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('cameras')
    sub.add_parser('codex-check').add_argument('--system', required=True)
    for name in ('k0', 'chain'):
        p = sub.add_parser(name)
        p.add_argument('--system', required=True)
        if name == 'k0':
            p.add_argument('--repeats', type=int, default=3)
        else:
            p.add_argument('--chain', default='c1', help='chain 名(结果目录名), 默认 c1')
            p.add_argument('--horizon', type=int, default=17, help='最多轮数, 默认 17 (K1..K17)')
        p.add_argument('--start', choices=['ready', 'home'], default='ready', help='每轮起始姿态: ready=准备位(默认), home=零位')
        p.add_argument('--fake', action='store_true', help='假臂 + 灰图, 不连硬件')
    args = parser.parse_args()
    try:
        {'cameras': cameras, 'codex-check': codex_check, 'k0': k0, 'chain': chain}[args.command](args)
    except KeyboardInterrupt:  # 复位和关闭已在 session 里做完, 这里只免掉一大段 traceback
        sys.exit('已中止')


if __name__ == '__main__':
    main()
