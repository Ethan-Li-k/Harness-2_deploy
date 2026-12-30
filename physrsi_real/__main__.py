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
k0 / chain 支持 --task TASK, 默认 toast_into_toaster; 可选任务见子命令 --help。
运行中: 空格 = 急停(本 episode 判失败), g = 操作员判定任务全部完成(判成功),
Ctrl+C = 中止(臂原地保持, 再选 h 慢速回零 / x 阻尼退出; 复位期间再按 Ctrl+C 无效, 防止直接进阻尼下沉)。
Codex 操控期间按 Ctrl+C 先选原因: 1 = 执行时间过长, 本轮判失败(0 分)并继续下一轮, 不退出;
2 = 其它原因, 走上面的中止流程, 再次运行同一命令时可选择从终止的动作继续(见 run_round / restore_pose)。
结果目录下每次 episode 尝试一个目录 <YYYYmmdd_HHMMSS>_<r<i>|K<kk>>/, 含 meta.json、client/、agent/ 和
运行日志 recording/(机械臂动作 + 三路图像), 见 attempts.py / recorder.py。
"""
import argparse
import json
import signal
import sys
import time
import traceback
from contextlib import contextmanager

import numpy as np
from PIL import Image

from . import ROOT, URDF
from physrsi_eval import protocol as P
from physrsi_eval.__main__ import load_system
from physrsi_eval.agent import CodexAgent, ReasoningMeter
from physrsi_eval.loop import commit, prepare_workspace, revise
from physrsi_eval.util import read_json, write_json

from . import attempts, sandbox
from .episode import RESUME_PROMPT, RealAgent, RealEpisode, RealToolHost, real_contract
from .hardware import GRIPPER_S, MAX_JOINT_VEL, Cameras, DualArm, FakeArm, FakeCameras, Keyboard
from .kinematics import ARMS, DualKinematics
from .recorder import Recorder
from .safety import SafetySupervisor, SafetyTrip, validate_policy

HERE = ROOT / 'physrsi_real'
TASK_NAMES = ('toast_into_toaster', 'stack_blocks_by_language', 'cover_blocks', 'insert_key', 'plug_in_charger')
HOME_TOL = np.radians(8.0)  # 判定"在零位": 与 config.json 的 home_q_deg 比, 留给手动摆放的误差
CHECKLIST = [
    '两臂基座 1.5 m 半径内无人员、无易碎物',
    '手放在电源开关 / 急停上',
    '两臂都停在零位(折叠收拢, 左臂 J1≈+90°、右臂 J1≈-90°, 见 config.json home_q_deg)',
    'can1 = 左臂, can3 = 右臂, 已对照实物',
    'config.json 里 table_z_m / tip_offset_m 已按实物核对',
]


def load(task_name='toast_into_toaster'):
    if task_name not in TASK_NAMES:
        raise ValueError(f'未知任务: {task_name}; 可选: {", ".join(TASK_NAMES)}')
    cfg = json.loads((HERE / 'config.json').read_text())
    path = HERE / 'task.json' if task_name == 'toast_into_toaster' else HERE / 'tasks' / f'{task_name}.json'
    task = json.loads(path.read_text())
    if task.get('real_safety'):
        validate_policy(task['real_safety'])
    return cfg, task


def home_q(cfg):
    """各臂回零目标 (rad)。软件零位, 关节角坐标系不变。"""
    return {arm: np.radians(cfg['arms'][arm]['home_q_deg']) for arm in ARMS}


def joint_limits_deg():
    sys.path.insert(0, str(ROOT / 'scripts'))
    from arx_readonly_check import ARM_MODELS, ARM_TYPE
    return ARM_MODELS[ARM_TYPE].doc_limits_deg


@contextmanager
def no_interrupt():
    """块内屏蔽 Ctrl+C。"""
    old = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, old)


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
    with no_interrupt():
        if getattr(robot, 'unloaded', False):
            print('机械臂已卸载，保持卸载退出。')
            return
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


def restore_pose(robot, kin, cfg, kb, folder, pause):
    """续跑前把现场恢复成暂停时的样子: 操作员复原场景, 臂慢速回到暂停时的位姿。夹爪先张开, 到位后再闭合, 这样吐司能放回去。
    暂停时的位姿可能贴着关节余量带(动作只禁止往带内更深处走), 所以不查余量带。"""
    seen = sorted((folder / 'client' / 'observations').glob('*'))
    kb.ask(f'\n[{folder.name}] 续跑: 恢复场景' + (f'(对照 Codex 最后看到的画面 {seen[-1]})' if seen else '') +
           '; 物体如果在夹爪里, 等臂到位后再放回。好了按 y', 'y')
    goal = {arm: np.array(pause['q'][arm]) for arm in ARMS}
    if not slow_move(robot, kin, cfg, kb, goal, 1.0, '张开夹爪并回到终止时的位姿', joint_band=False):
        raise RuntimeError('未回到终止时的位姿, 中止')
    if not all(pause['opening'].values()):
        kb.ask('\n终止时有夹爪闭合: 需要的话现在把物体放回, 手离开后按 y 闭合夹爪', 'y')
        if robot.move(goal, pause['opening'], GRIPPER_S, kb, label='恢复夹爪') == 'estop':
            raise RuntimeError('恢复夹爪时急停, 中止')


def run_round(system, task, kin, robot, cams, kb, contract, folder, condition='Context', k=0, chain=None,
              previous=None):
    """一轮, 流程同 physrsi_eval.loop.run_round, 只是没有仿真进程。
    Context = K0 的一个 episode; Harness = chain 的一轮, 物理动作结束后在同一线程里修订 workspace。
    配置 real_safety 的任务在修订前记录结束位姿、回零卸载。
    folder 处于 paused 时是续跑: 接回 Codex 线程和 episode, 推理时间接着算, 只有这里之后才回到 running(之前出错仍可再续)。
    Codex 操控中 Ctrl+C: 臂原地保持, 操作员选原因。1 = 本轮 operator_timeout 判 0 分, 照常收尾返回; 2 = 存 pause.json 后
    把 KeyboardInterrupt 继续往外抛, 由 session 复位退出。此时 Codex 进程已随 Ctrl+C 退出, 所以修订要接回线程才能做。"""
    episode = RealEpisode(task, kin, robot, cams, kb, folder / 'client')
    workspace = folder / 'workspace' if condition == 'Harness' else None
    host = RealToolHost(task, episode, contract, condition, k, workspace=workspace, chain=chain)
    safety = getattr(robot, 'safety', None)
    if safety:
        def park():
            safety.end_round()
            state = episode.snapshot()
            state['eef'] = episode._current_eef({a: np.asarray(q) for a, q in state['q'].items()})
            state['temperatures'] = safety.readings
            write_json(folder / 'client/end_pose.json', state)
            robot.rec.event('round_end_pose', **state)
            # 真正的过热/反馈故障不得自动回零或自动撤力矩。
            if safety.trip and safety.trip[0] != 'wall_time_limit':
                raise SafetyTrip(*safety.trip)
            safety.trip = None  # 只解除时长闩锁，以允许受监督的回零；温度监控仍运行。
            kb.ask('\n已记录结束位姿。请取走夹爪中的物体、清空回零路径，手离开后按 y', 'y')
            if not slow_move(robot, kin, cfg=safety.cfg, kb=kb, q_goal=home_q(safety.cfg), opening=1.0,
                             label='本轮结束，回零卸载', joint_band=False):
                raise RuntimeError('回零未完成，禁止卸载或开始修订')
            robot.unload(home_q(safety.cfg))
            safety.note_unloaded()
        host.on_close = park
    prompt, tools = P.tool_specs(condition)
    meter = ReasoningMeter(P.REASONING_LIMIT_S)
    window = system['revision_window_s']
    pause = attempts.pause_state(folder)
    agent = None
    try:
        agent = RealAgent(system, folder / 'agent')
        if pause is None:
            agent.start_thread(tools)
        else:
            agent.resume_thread(pause['thread_id'])
            host.resume(pause)
            meter.active = pause['reasoning']['effective_reasoning_seconds']
            meter.excluded = pause['reasoning']['excluded_seconds']
            prompt = RESUME_PROMPT
            attempts.mark(folder, 'running')
        print(f'\n=== {folder.name}: Codex 开始(空格急停, g 判定完成, Ctrl+C 选择终止原因) ===', flush=True)
        try:
            status = agent.run_turn(prompt, host, meter, window)
        except SafetyTrip as error:
            thread_id = agent.thread_id
            agent.close()
            host.close(error.reason)
            if error.reason != 'wall_time_limit':
                raise
            status = 'interrupted'
            if condition == 'Harness':
                agent = RealAgent(system, folder / 'agent')
                agent.resume_thread(thread_id)
        except KeyboardInterrupt:
            if host.closed:  # 物理动作已关闭, Codex 在修订或收尾, 没有动作可续: 走 session 的中止流程
                raise
            with no_interrupt():
                meter.turn(False)
                robot.hold()
                if kb.ask('\n[Ctrl+C] 臂已保持当前位置(选择期间 Ctrl+C 无效)。终止原因: '
                          '1 = Codex 执行时间过长, 判失败(0 分); 2 = 其它原因(再次运行时可从这里继续)', '12') == '2':
                    state = dict(episode.snapshot(), thread_id=agent.thread_id, reasoning=meter.snapshot())
                    robot.rec.event('pause', decisions=state['decisions'], q=state['q'], opening=state['opening'])
                    attempts.pause(folder, state)
                    print(f'  已保存到 {folder.name}/pause.json, 再次运行同一命令时可选择继续', flush=True)
                    raise
                host.close('operator_timeout')
            status = 'interrupted'
            if condition == 'Harness':
                thread_id = agent.thread_id
                agent.close()
                agent = RealAgent(system, folder / 'agent')
                agent.resume_thread(thread_id)
        if status == 'failed':  # 客户端 / 服务故障, 不是 agent 的决定: 本轮作废, 续跑时重来
            raise RuntimeError('agent turn failed; see agent/events.jsonl')
        revised_in_turn = host.closed and status == 'completed'
        if not host.closed:
            host.close('actor_completed')
        write_json(folder / 'agent' / 'reasoning-budget.json', meter.snapshot())
        if condition == 'Harness':
            arm_state = '臂已回零卸载' if safety else '臂原地保持'
            print(f'  {folder.name}: 物理动作已关闭, Codex 修订 workspace(最长 {window} s, {arm_state}) ...', flush=True)
            revise(agent, host, meter, window, k, previous, revised_in_turn, folder)
        return host.receipt
    finally:
        if agent is not None:
            agent.close()


def run_k0(root, meta, repeats, prepare, play):
    """r1..r<repeats>, 取平均。prepare(label) 新建本次尝试的目录并返回, play(folder) 跑一个 episode 并返回 receipt。
    可续跑: 已判分的 episode 保留; 未判分的尝试已在会话开始前标为 void(attempts.open_group), 这里另开目录重跑;
    操作员选了续跑的尝试除外, prepare 返回的就是它的目录。"""
    rows = []
    for i in range(1, repeats + 1):
        label = f'r{i}'
        folder = attempts.done(root, label, 'k0')
        if folder is None:
            folder = prepare(label)
            receipt = play(folder)
            attempts.mark(folder, 'graded')
        else:
            receipt = read_json(folder / 'client' / 'receipt.json')
        print(f'  {folder.name}: success={receipt["native_success"]} reason={receipt["termination_reason"]} '
              f'actions={receipt["native_control_steps"]}', flush=True)
        rows.append(dict(receipt, attempt=folder.name))
    summary = dict(meta, repeats=rows, mean_score=sum(r['score'] for r in rows) / len(rows),
                   successes=sum(bool(r['native_success']) for r in rows), judge='human')
    write_json(root / 'summary.json', summary)
    return summary


def run_chain(root, meta, horizon, prepare, play):
    """K1..K<horizon>, 第一次成功就停; 流程同 physrsi_eval.loop.run_chain。prepare(label) 新建本轮尝试的目录并返回,
    play(folder, k, previous) 跑一轮并返回 receipt。
    可续跑: 已提交的轮次保留; 其余尝试已在会话开始前标为 void(attempts.open_group), 这里另开目录重跑(算一次额外尝试);
    操作员选了续跑的尝试除外, 它沿用自己的目录和 workspace。"""
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / 'chain.json', dict(meta, horizon=horizon))
    rows, previous = [], None
    for k in range(1, horizon + 1):
        folder = attempts.done(root, f'K{k:02d}', 'chain')
        if folder is None:
            folder = prepare(f'K{k:02d}')
            if not (folder / 'workspace').exists():  # 续跑的尝试已有 workspace
                prepare_workspace(folder / 'workspace', previous)
            receipt = play(folder, k, previous)
            attempts.mark(folder, 'graded')
            commit(folder)
            attempts.mark(folder, 'committed')
        else:
            receipt = read_json(folder / 'client' / 'receipt.json')
        print(f'  {folder.name}: success={receipt["native_success"]} reason={receipt["termination_reason"]} '
              f'actions={receipt["native_control_steps"]}', flush=True)
        rows.append(dict(k=k, attempt=folder.name, score=receipt['score'], success=receipt['native_success'],
                         reason=receipt['termination_reason'], steps=receipt['native_control_steps']))
        write_json(root / 'curve.json', rows)
        if receipt['native_success']:
            break
        previous = folder / 'snapshot'
    summary = dict(task_id=meta['task_id'], system=meta['system'],
                   first_success_k=next((r['k'] for r in rows if r['success']), None), rounds=len(rows),
                   best_score=max(r['score'] for r in rows), judge='human')
    write_json(root / 'summary.json', summary)
    return summary


def session(args, cfg, kin, home, first, make, body):
    """一次真机会话: 检查清单 -> 连接 -> 确认在零位 -> 切位置保持 -> body(prepare, robot, cams, kb) -> 回零。
    异常 / Ctrl+C 时原地保持, 由操作员选慢速回零或阻尼退出。
    make(label) 新建一次尝试的目录(attempts.new)。本次会话第一次尝试(标签 first)的目录在相机打开时就建好,
    连接和切位置保持也记在它的 recording/ 里; 之后每次 prepare(label) 新建尝试目录, 运行日志切过去,
    再让操作员复位场景、慢速去起始姿态(--start), 返回该目录; 续跑的尝试改为恢复到暂停时的现场(restore_pose)。"""
    _, task = load(getattr(args, 'task', 'toast_into_toaster'))
    operator = task['operator']
    policy = task.get('real_safety')
    state_path = ROOT / cfg['runs_dir'] / '.safety' / ('plug_in_charger-fake.json' if args.fake else 'plug_in_charger.json')
    with Keyboard() as kb:
        if not args.fake:
            for item in CHECKLIST + operator['checklist']:
                if kb.ask(f'  [确认] {item} ? y 继续 / n 退出', 'yn') != 'y':
                    sys.exit('未确认, 退出。没有连接机械臂。')
        cams = FakeCameras(cfg) if args.fake else Cameras(cfg)
        pending = [(first, make(first))]
        rec = Recorder(pending[0][1] / 'recording', cams, cfg['recording_fps'])
        try:
            if policy:
                # 重启进程也不能跳过上一轮卸载后的五分钟冷却。连接 SDK 会使能，故先等待。
                since = read_json(state_path, {}).get('unloaded_at')
                while since is not None and time.time() < since + policy['cooldown_s']:
                    remaining = since + policy['cooldown_s'] - time.time()
                    print(f'连接前冷却：还需 {remaining:.0f} s', flush=True)
                    time.sleep(min(30.0, remaining))
            robot = FakeArm(home, rec) if args.fake else DualArm(cfg, rec)
            safety = None
            try:
                if policy:
                    safety = SafetySupervisor(robot, policy, state_path)
                    safety.cfg = cfg
                    # 构造函数仅进入阻尼；温度未冷却或读数无效时绝不开始位置控制。
                    safety.ready_temperature()
                    safety.__enter__()
                q = robot.q()
                if any(np.abs(q[a] - home[a]).max() > HOME_TOL for a in ARMS):
                    raise RuntimeError('连接时不在零位: ' + str({a: np.round(np.degrees(v), 1).tolist() for a, v in q.items()}))
                print('从阻尼切到位置保持(3 s, 原地不动) ...')
                robot.move(q, dict(robot.opening), 3.0, kb, label='切位置保持')

                def prepare(label):
                    if pending:
                        expected, folder = pending.pop()
                        if label != expected:
                            raise RuntimeError(f'本次会话第一次尝试应为 {expected}, 实际是 {label}')
                    else:
                        folder = make(label)
                        rec.switch(folder / 'recording')
                    if safety and robot.unloaded:
                        safety.wait_cooldown()
                        kb.ask('\n冷却完成。确认两臂仍在零位、周围安全，按 y 重新连接并检查温度', 'y')
                        robot.reconnect()
                        try:
                            safety.ready_temperature()
                            q = robot.q()
                            if any(np.abs(q[a] - home[a]).max() > HOME_TOL for a in ARMS):
                                raise SafetyTrip('home_position_changed', '卸载后姿态离开零位，禁止自动位置控制')
                        except BaseException:
                            # 重新连接处于阻尼，仍需显式 disable；失败不得进入位置保持。
                            robot.disable_supported()
                            raise
                        robot.unloaded = False
                        robot.move(q, dict(robot.opening), 3.0, kb, label='冷却后切位置保持')
                    pause = attempts.pause_state(folder)
                    if pause is not None:
                        if safety:
                            if 'wall_elapsed_s' not in pause:
                                raise RuntimeError('旧暂停记录缺少实际用时，无法保证25分钟上限；请重启后选择作废重跑')
                            safety.begin_round(pause['wall_elapsed_s'])
                        restore_pose(robot, kin, cfg, kb, folder, pause)
                    else:
                        kb.ask(f'\n[{folder.name}] 复位场景({operator["scene"]}; 夹爪里有物体请先接住)后按 y', 'y')
                        print(f'成功标准: {operator["success"]}。g = 确认全部完成。')
                        if safety:
                            safety.begin_round()
                        if args.start == 'home':  # 不去准备位, 留在零位只张开夹爪; Codex 自己用 EEF 动作展开
                            ok = slow_move(robot, kin, cfg, kb, home, 1.0, '张开夹爪并留在零位', joint_band=False)
                        else:
                            ok = slow_move(robot, kin, cfg, kb, cfg['ready_q'], 1.0, '张开夹爪并回准备位')
                        if not ok:
                            raise RuntimeError('未回到起始位, 中止')
                    kb.clear()
                    return folder

                body(prepare, robot, cams, kb)
                if not robot.unloaded and not slow_move(robot, kin, cfg, kb, home, 0.0, '评测结束, 回零(先取走夹爪里的东西)', joint_band=False):
                    recover(robot, kin, cfg, kb, home, '评测结束但未回零')
            except BaseException as e:
                if safety:
                    safety.end_round()
                rec.event('abort', error=repr(e))
                if isinstance(e, KeyboardInterrupt):
                    print('\n[Ctrl+C] 中止评测', flush=True)
                else:
                    traceback.print_exc()
                if isinstance(e, SafetyTrip):
                    print(f'\n[安全保护] {e}。任务已停止；禁止自动带故障回零。', flush=True)
                    if not robot.unloaded:
                        with no_interrupt():
                            kb.ask('请托住/支撑两臂并接住夹持物，确认不会坠落后按 y 卸载；情况紧急请直接关闭电源', 'y')
                            robot.disable_supported()
                    if safety and e.reason != 'unload_failed':
                        safety.note_unloaded()
                else:
                    recover(robot, kin, cfg, kb, home, '已中止' if isinstance(e, KeyboardInterrupt) else '异常')
                    if safety and not robot.unloaded:
                        q = robot.q()
                        if any(np.abs(q[a] - home[a]).max() > np.radians(3) for a in ARMS):
                            kb.ask('请支撑两臂、接住夹持物，确认安全后按 y 卸载退出', 'y')
                        robot.disable_supported()
                        safety.note_unloaded()
                raise
            finally:
                if safety and safety.previous_handler is not None:
                    safety.__exit__()
                robot.close()
        finally:
            rec.close()  # 先停后台取图, 再关相机
            cams.close()


def setup(args):
    cfg, task = load(getattr(args, 'task', 'toast_into_toaster'))
    system = load_system(args.system)
    task['public_task']['robot_and_action_contract'].update(model=system['model'], effort=system['effort'])
    runs = ROOT / cfg['runs_dir'] / (system['name'] + ('-fake' if args.fake else '')) / task['task_id']
    kin = DualKinematics(cfg, str(URDF), joint_limits_deg())
    return cfg, task, system, runs, kin, real_contract(task, cfg), home_q(cfg)


def open_group(root, kind, n, system, args):
    """会话开始前(还没连机械臂): 有暂停的尝试时让操作员选续跑或作废, 其余未完成的尝试标 void。
    返回 (本次第一个要跑的标签或 None, make)。"""
    resume = attempts.paused(root)
    if resume is not None:
        with Keyboard() as kb:
            choice = kb.ask(f'\n{resume.name} 上次因其它原因终止(已执行 {attempts.pause_state(resume)["decisions"]} 个动作)。'
                            '1 = 从终止的动作继续, 2 = 作废, 这一轮重新开始', '12')
        if choice == '2':
            attempts.mark(resume, 'void', void_reason='operator chose not to resume')
            resume = None
    for name in attempts.open_group(root, kind, keep=resume):
        print(f'未完成的尝试标为 void(目录保留, 不计分): {name}')

    def make(label):
        if resume is not None and read_json(resume / 'meta.json')['label'] == label:
            return resume
        return attempts.new(root, label, kind=kind, system=system['name'], model=system['model'],
                            effort=system['effort'], start=args.start, fake=args.fake)
    return attempts.next_label(root, kind, n), make


def k0(args):
    cfg, task, system, runs, kin, contract, home = setup(args)
    root = runs / ('K0' if args.start == 'ready' else 'K0-home')
    meta = dict(task_id=task['task_id'], system=system['name'])
    first, make = open_group(root, 'k0', args.repeats, system, args)

    def body(prepare, robot, cams, kb):
        def play(folder):
            return run_round(system, task, kin, robot, cams, kb, contract, folder)

        summary = run_k0(root, meta, args.repeats, prepare, play)
        print(json.dumps({k: v for k, v in summary.items() if k != 'repeats'}, ensure_ascii=False, indent=1))

    if first is None:  # 都已判分: 只重写汇总, 不连机械臂
        body(None, None, None, None)
    else:
        session(args, cfg, kin, home, first, make, body)


def chain(args):
    """optimize: 一条 chain 共用一个持久 workspace, 每轮一次真机尝试 + 修订 + 提交, 第一次成功就停。"""
    sandbox.self_test()  # m1_program 只在 bwrap 里跑; 自检不过不连机械臂
    print('m1_program 沙箱自检通过(bwrap: 无 CAN、无网络、workspace 只读)')
    cfg, task, system, runs, kin, contract, home = setup(args)
    root = runs / (args.chain + ('' if args.start == 'ready' else '-home'))
    meta = dict(task_id=task['task_id'], system=system['name'], seeded=False, start=args.start, judge='human')
    first, make = open_group(root, 'chain', args.horizon, system, args)

    def body(prepare, robot, cams, kb):
        def play(folder, k, previous):
            return run_round(system, task, kin, robot, cams, kb, contract, folder, 'Harness', k, chain=root,
                             previous=previous)

        print(json.dumps(run_chain(root, meta, args.horizon, prepare, play), ensure_ascii=False, indent=1))

    if first is None:  # 已成功或已满 horizon 轮: 只重写汇总, 不连机械臂
        body(None, None, None, None)
    else:
        session(args, cfg, kin, home, first, make, body)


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
        p.add_argument('--task', choices=TASK_NAMES, default='toast_into_toaster', help='任务名称，默认吐司放入烤面包机')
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
