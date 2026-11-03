"""离线测试: 假臂 + 灰图 + 假键盘, 不连硬件、不调模型。

    conda activate arx5
    python -m physrsi_real.test_offline
"""
import json
import re
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from . import URDF
from physrsi_eval import protocol as P
from physrsi_eval.loop import commit, prepare_workspace
from physrsi_eval.util import read_json, write_json

from . import attempts, sandbox
from .__main__ import TASK_NAMES, setup, HOME_TOL, home_q, joint_limits_deg, load, open_group, run_chain, run_k0, run_round, session
from .episode import RESUME_PROMPT, RealEpisode, RealToolHost, real_contract
from .hardware import Cameras, DualArm, FakeArm, FakeCameras
from .kinematics import ARMS, DualKinematics, mat_to_quat, quat_to_mat
from .recorder import Recorder

CFG, TASK = load()
KIN = DualKinematics(CFG, str(URDF), joint_limits_deg())
READY = {a: np.array(CFG['ready_q'][a]) for a in ARMS}
HOME = home_q(CFG)
results = []


def check(name, ok, detail=''):
    results.append(ok)
    print(f'[{"ok" if ok else "FAIL"}] {name}' + (f'  {detail}' if detail else ''))


class FakeKeyboard:
    def __init__(self, answer='n', by_choices=None):
        self.estop, self.goal, self.answer = threading.Event(), threading.Event(), answer
        self.by_choices, self.prompts = by_choices or {}, []

    def ask(self, prompt, choices):
        self.prompts.append(prompt)
        return self.by_choices.get(choices, self.answer)

    def clear(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


class StubSdkArm:
    """SDK 替身。stub_dual_arm 绕过 DualArm.__init__ 直接塞进 arms, 全程不实例化真 SingleArm, 碰不到硬件。"""

    def __init__(self, bad_reads=0):
        self.bad_reads = bad_reads

    def get_joint_positions(self):
        if self.bad_reads > 0:
            self.bad_reads -= 1
            raise TypeError('stub read failure')
        return np.arange(7.0)

    def get_status(self):
        return {}

    def set_joint_positions(self, q, duration):
        return True

    def set_gripper_pos(self, pos, duration):
        pass

    def damp(self, duration):
        pass

    def close(self):
        pass


def stub_dual_arm(rec, bad_reads=0):
    robot = DualArm.__new__(DualArm)
    robot.rec, robot.gripper_open, robot.gripper_closed = rec, 4.0, 0.0
    robot.arms = {a: StubSdkArm(bad_reads) for a in ARMS}
    robot.opening = {a: 0.0 for a in ARMS}
    return robot


SYSTEM = dict(name='fake', model='gpt-test', effort='xhigh', revision_window_s=60)


class FakeAgent:
    """RealAgent 替身, 不起进程。script() 给定每个 turn 依次运行的 fn(host), 可在里面抛 KeyboardInterrupt 模拟 Ctrl+C。"""
    turns, log = [], []

    def __init__(self, system, folder):
        self.thread_id = None

    @classmethod
    def script(cls, *turns):
        cls.turns, cls.log = list(turns), []

    def start_thread(self, tools):
        self.thread_id = 'thread-1'
        self.log.append('start')

    def resume_thread(self, thread_id):
        self.thread_id = thread_id
        self.log.append('resume ' + thread_id)

    def run_turn(self, text, host, meter, window):
        self.log.append(text)
        meter.turn(True)
        time.sleep(.01)
        self.turns.pop(0)(host)
        meter.turn(False)
        return 'completed'

    def close(self):
        self.log.append('close')


def play_round(folder, robot, kb, cams=None, condition='Context', k=0, chain=None, previous=None):
    with patch('physrsi_real.__main__.RealAgent', FakeAgent):
        return run_round(SYSTEM, TASK, KIN, robot, cams or FakeCameras(CFG), kb, real_contract(TASK, CFG), folder,
                         condition, k, chain, previous)


def interrupted(fn, *args, **kwargs):
    """fn 是否以 KeyboardInterrupt 结束。"""
    try:
        fn(*args, **kwargs)
    except KeyboardInterrupt:
        return True
    return False


def read_arm_log(folder):
    return [json.loads(line) for line in (folder / 'arm.jsonl').read_text().splitlines()]


def new_host(q0=READY, answer='n', folder=None, k=0, chain=None):
    """k=0: Context(K0); k>=1: chain 的 Harness 轮次, workspace 在 folder/workspace(需先 prepare_workspace)。"""
    robot, kb = FakeArm({a: v.copy() for a, v in q0.items()}), FakeKeyboard(answer)
    robot.opening = {a: 1.0 for a in ARMS}
    folder = folder or Path(tempfile.mkdtemp())
    episode = RealEpisode(TASK, KIN, robot, FakeCameras(CFG), kb, folder / 'client')
    if k == 0:
        return RealToolHost(TASK, episode, real_contract(TASK, CFG)), robot, kb
    host = RealToolHost(TASK, episode, real_contract(TASK, CFG), 'Harness', k, workspace=folder / 'workspace', chain=chain)
    return host, robot, kb


def packet(reply):
    return json.loads(reply['contentItems'][0]['text'])


def action(pkt, dl=(0, 0, 0), dr=(0, 0, 0), closed=False, rid=None, steps=5):
    target = {}
    for arm, d in (('left', dl), ('right', dr)):
        e = pkt['current_eef'][arm]
        target[arm] = dict(position=(np.asarray(e['position']) + d).tolist(), quaternion_wxyz=e['quaternion_wxyz'],
                           gripper_closed=closed)
    return dict(request_id=rid or pkt['request_id'], mode='eef', reason='test move', steps=steps, target=target)


def test_rotations():
    rng = np.random.default_rng(0)
    errs = []
    for _ in range(200):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        q = q if q[0] >= 0 else -q
        errs.append(np.abs(mat_to_quat(quat_to_mat(q)) - q).max())
    check('四元数 <-> 旋转矩阵往返', max(errs) < 1e-9, f'max err {max(errs):.1e}')


def test_fk_matches_sdk():
    """自写 URDF 正解与 SDK forward_kinematics 的位移一致(SDK 输出系原点不在 base_link, 所以比位移)。"""
    import bimanual
    from arx_readonly_check import ARM_TYPE
    rng = np.random.default_rng(1)
    p0_sdk = np.asarray(bimanual.forward_kinematics(np.zeros(6), type=ARM_TYPE))[:3]
    p0 = KIN.fk['left'].matrix(np.zeros(6))[:3, 3]
    err = 0
    for _ in range(20):
        q = rng.uniform(KIN.lo, KIN.hi)
        d_sdk = np.asarray(bimanual.forward_kinematics(q, type=ARM_TYPE))[:3] - p0_sdk
        d = KIN.fk['left'].matrix(q)[:3, 3] - p0
        err = max(err, np.linalg.norm(d - d_sdk))
    check('URDF 正解与 SDK 正解位移一致(关节方向约定相同)', err < 2e-3, f'max err {err * 1000:.2f} mm')


def test_paths():
    check('零位 home_q_deg: 左 J1=+90°, 右 J1=-90°', np.allclose(np.degrees([HOME['left'][0], HOME['right'][0]]), [90, -90]))
    check('准备位 J1 与零位一致(±90°), 回准备位底座不转', all(np.isclose(READY[a][0], HOME[a][0], atol=1e-3) for a in ARMS))
    check('零位 -> 准备位 路径校验通过', KIN.check_path(HOME, READY) is None)
    check('准备位 -> 零位(回零, 不查关节余量带)通过', KIN.check_path(READY, HOME, joint_band=False) is None)
    check('准备位 -> 零位(查余量带)会被拦', KIN.check_path(READY, HOME) is not None)
    check('零位本身满足高度和两臂间距', not any(v.any() for v in KIN._violations(HOME)[1:]))
    check('旧零位(J1=0)不再判为在零位', np.abs(np.zeros(6) - HOME['left']).max() > HOME_TOL)
    fwd = {a: KIN.eef(a, READY[a])[0] - KIN.root[a][:3, 3] for a in ARMS}
    check('准备位两臂都朝前(环境 +x)', all(fwd[a][0] > .2 and abs(fwd[a][1]) < 1e-6 for a in ARMS),
          str({a: np.round(v, 3).tolist() for a, v in fwd.items()}))
    inward = {'left': np.r_[READY['left'][0] - 1.2, READY['left'][1:]], 'right': np.r_[READY['right'][0] + 1.2, READY['right'][1:]]}
    check('两臂 J1 内转相撞会被拦', KIN.check_path(READY, inward) is not None)


def test_camera_rotation():
    """真实 config + 假取流走 Cameras.grab, 不连相机。"""
    img = np.random.default_rng(2).integers(0, 255, (480, 640, 3), np.uint8)
    fake = staticmethod(lambda serial, w, h, fps: (None, lambda: img))
    with patch.object(Cameras, '_realsense', fake), patch.object(Cameras, '_orbbec', fake):
        out = Cameras(CFG).grab()
    check('右腕相机倒装: grab 后转 180°', np.array_equal(out['cam_right_wrist'], img[::-1, ::-1]))
    check('其余相机不旋转', np.array_equal(out['cam_high'], img) and np.array_equal(out['cam_left_wrist'], img))


def test_recording():
    """episode 全流程写进运行日志, 图像后台落盘。"""
    host, robot, kb = new_host()
    folder = Path(tempfile.mkdtemp()) / 'rec'
    robot.rec = rec = Recorder(folder, host.episode.cameras, 100)
    pkt = packet(host.call('robodojo_start', {}))
    new = packet(host.call('robodojo_act', action(pkt, dl=(0, 0, .02))))
    host.call('robodojo_act', action(new, dl=(.06, 0, 0)))
    kb.goal.set()
    host.call('robodojo_act', action(new))
    time.sleep(.2)
    rec.close()

    events = read_arm_log(folder)
    kinds = [e['event'] for e in events]
    check('日志按序记下 episode、动作、被拒动作',
          kinds == ['episode_start', 'move_start', 'move_end', 'rejected', 'episode_end'], str(kinds))
    start = events[1]
    check('move_start 带标签、目标关节角和时长', start['label'] == 'action 000' and start['duration_s'] == 1.0
          and start['q_target'] == host.episode.history[0]['q_command'])
    check('被拒动作记下原因和动作内容', events[3]['error'] == 'EEF target exceeds 5 cm' and 'target' in events[3]['action'])
    check('时间戳递增', all(a['t'] <= b['t'] for a, b in zip(events, events[1:])))
    rows = [json.loads(line) for line in (folder / 'frames.jsonl').read_text().splitlines()]
    counts = {c: len(list((folder / c).glob('*.jpg'))) for c in CFG['cameras']}
    img = Image.open(folder / 'cam_high' / '000000.jpg')
    check('图像后台落盘: 三路帧数一致, 与 frames.jsonl 对齐', len(rows) > 1 and set(counts.values()) == {len(rows)}
          and img.size == (640, 480), f'{counts}, {len(rows)} 行')


def test_dual_arm_log():
    """真 DualArm.move 的轮询和采样, 接 SDK 替身。"""
    kb = FakeKeyboard()
    folder = Path(tempfile.mkdtemp()) / 'rec'
    rec = Recorder(folder, FakeCameras(CFG), 1)
    robot = stub_dual_arm(rec)
    status = robot.move(HOME, {a: 1.0 for a in ARMS}, .1, kb, label='回零')
    robot.hold()
    robot.close()
    rec.close()
    events = read_arm_log(folder)
    samples = [e for e in events if e['event'] == 'sample']
    check('运动中连续采样实测关节和夹爪', status == 'done' and len(samples) >= 3 and len(samples[0]['q']['left']) == 6
          and samples[0]['gripper']['right'] == 6.0, f'{len(samples)} 条')
    check('收尾事件: move_end 带实测值, hold / damp 进日志', [e['event'] for e in events[-3:]] == ['move_end', 'hold', 'damp']
          and events[-3]['status'] == 'done' and len(events[-3]['q']['right']) == 6)

    # 下面两项是硬要求: 日志出错不能打断急停轮询, ToolHost._safe 会吞 TypeError, 抛出去就是轮询悄悄中断、臂还在走
    rec = Recorder(Path(tempfile.mkdtemp()) / 'rec', FakeCameras(CFG), 1)
    status = stub_dual_arm(rec, bad_reads=2).move(HOME, {a: 0.0 for a in ARMS}, .1, kb)
    check('采样读数抛 TypeError: 不打断轮询', status == 'done')
    robot = stub_dual_arm(rec)
    rec.arm_log.close()
    status = robot.move(HOME, {a: 0.0 for a in ARMS}, .1, kb)
    kb.estop.set()
    stopped = robot.move(HOME, {a: 0.0 for a in ARMS}, .1, kb)
    rec.close()
    check('日志文件写不进去: 运动和急停都照常', status == 'done' and stopped == 'estop', f'{status}, {stopped}')


def test_session_recording():
    """session() 的接线: --fake 分支, 不连硬件。每次尝试一个目录, 运行日志随 prepare 切过去。"""
    args = SimpleNamespace(fake=True, start='ready')
    root = Path(tempfile.mkdtemp()) / 'K0'

    def make(label):
        return attempts.new(root, label, kind='k0')

    def body(prepare, robot, cams, kb):
        prepare('r1')
        time.sleep(.1)
        prepare('r2')
        time.sleep(.6)  # recording_fps = 2: 让 r2 至少取到一组图

    def crash(prepare, robot, cams, kb):
        raise KeyboardInterrupt

    with patch('physrsi_real.__main__.Keyboard', lambda: FakeKeyboard('y')):
        session(args, CFG, KIN, HOME, 'r1', make, body)
        try:
            session(args, CFG, KIN, HOME, 'r3', make, crash)
        except KeyboardInterrupt:
            pass
    folders = {label: attempts.find(root, label) for label in ('r1', 'r2', 'r3')}
    check('尝试目录按 <时间>_<标签> 命名, 状态 running',
          all(re.fullmatch(r'\d{8}_\d{6}_' + label, f.name) and read_json(f / 'meta.json')['status'] == 'running'
              for label, f in folders.items()), str([f.name for f in folders.values()]))
    r1, r2, r3 = (f / 'recording' for f in folders.values())
    moves = {name: [e['label'] for e in read_arm_log(f) if e['event'] == 'move_start'] for name, f in (('r1', r1), ('r2', r2))}
    check('session 按尝试分段记录: r1 = 切保持 + 去准备位, r2 = 去准备位 + 回零',
          moves['r1'] == ['切位置保持', '张开夹爪并回准备位'] and len(moves['r2']) == 2
          and moves['r2'][0] == '张开夹爪并回准备位' and moves['r2'][1].startswith('评测结束'), str(moves))
    check('session 取图进日志, 每次尝试帧号从 0 起', (r1 / 'cam_right_wrist' / '000000.jpg').is_file()
          and (r2 / 'cam_right_wrist' / '000000.jpg').is_file())
    check('中止也进日志', 'abort' in [e['event'] for e in read_arm_log(r3)])


def test_upstream_workspace_binding():
    root = Path(tempfile.mkdtemp())
    first = root / 'K01'
    prepare_workspace(first / 'workspace')
    scene_path = first / 'workspace/memory/environment/scene.json'
    write_json(scene_path, dict(episode_id='stale', objects={'old': 'previous round'}))
    host, _, _ = new_host(folder=first, k=1, chain=root)
    check('新版上游: start 成功且 reset 元数据一致',
          host.call('robodojo_start', {})['success']
          and host.episode.reset == read_json(first / 'client/reset.json'))
    scene = read_json(scene_path)
    episode_id = host.episode.episode_id
    check('新轮次清空旧场景，绑定真实 episode_id', scene['episode_id'] == episode_id and scene['objects'] == {})
    deployment = read_json(scene_path.parent / 'deployment.json')
    check('环境标注为 real 而非 sim', deployment['backend'] == 'real'
          and deployment['calibration_id'] == 'physrsi_real/config.json')
    path = 'memory/example.txt'
    host.call('m1_files', dict(operation='write', path=path, text='example'))
    reply = host.call('m1_files', dict(operation='read', path=path, text=None))
    audit = json.loads((first / 'client/workspace-reads.jsonl').read_text().splitlines()[-1])
    check('workspace 文件读取审计带本轮 ID 和哈希', reply['success']
          and audit['episode_id'] == episode_id and audit['path'] == path and bool(audit['sha256']))
    scene['objects'] = {'current': 'keep on resume'}
    write_json(scene_path, scene)
    check('重复 start 被拒绝且不会清空场景', not host.call('robodojo_start', {})['success']
          and read_json(scene_path) == scene)
    state = host.episode.snapshot()
    resumed, _, _ = new_host(folder=first, k=1, chain=root)
    resumed.resume(state)
    check('暂停续跑保留原 reset 和本轮场景', resumed.call('robodojo_start', {})['success']
          and resumed.episode.reset == host.episode.reset and read_json(scene_path)['objects'] == scene['objects'])
    bad = dict(state, episode_id='wrong')
    try:
        resumed.resume(bad)
    except ValueError:
        check('拒绝不匹配的暂停 episode_id', True)
    else:
        check('拒绝不匹配的暂停 episode_id', False)


def test_no_action_joint_cap():
    robot, kb = FakeArm({a: v.copy() for a, v in READY.items()}), FakeKeyboard()
    episode = RealEpisode(TASK, KIN, robot, FakeCameras(CFG), kb, Path(tempfile.mkdtemp()))
    pkt = json.loads(episode.start()[0]['text'])
    args = action(pkt, dl=(0, 0, .05), dr=(0, 0, .05))
    expected = {}
    from .kinematics import transform
    for arm in ARMS:
        q = READY[arm].copy()
        goal = transform(args['target'][arm]['position'], args['target'][arm]['quaternion_wxyz'])
        for _ in range(5):
            prev = q.copy()
            q = KIN.fk[arm].bounded_step(q, KIN.lo, KIN.hi, KIN.root[arm], goal)
            check(f'{arm}: 每次 IK 迭代仍不超过 0.05 rad', np.abs(q - prev).max() <= .05 + 1e-9)
        expected[arm] = q
    episode.act(args)
    check('动作允许超过 0.1 rad，且不再缩放累计 IK 结果',
          max(np.abs(robot.q()[a] - READY[a]).max() for a in ARMS) > .1
          and all(np.allclose(robot.q()[a], expected[a]) for a in ARMS))


def test_episode():
    host, robot, kb = new_host()
    contract = json.loads(host.call('robodojo_contract', {})['contentItems'][0]['text'])
    check('contract 为真机描述且无步数上限', contract['native_horizon'] is None and 'real hardware' in contract['robot'])
    pkt = packet(host.call('robodojo_start', {}))
    images = [c for c in host.episode.last_observation() if c['type'] == 'inputImage']
    check('start 返回 3 路图像和 14D 状态', len(images) == 3 and len(pkt['current_state']) == 14)

    reply = host.call('robodojo_act', action(pkt, dl=(0, 0, .03), dr=(.03, 0, 0)))
    new = packet(reply)
    dz = new['current_eef']['left']['position'][2] - pkt['current_eef']['left']['position'][2]
    dx = new['current_eef']['right']['position'][0] - pkt['current_eef']['right']['position'][0]
    check('合法动作执行, 末端朝目标移动', reply['success'] and dz > .005 and dx > .005, f'左 dz {dz * 100:.1f} cm, 右 dx {dx * 100:.1f} cm')
    dq = max(np.abs(np.asarray(new['current_state'][i * 7:i * 7 + 6]) - pkt['current_state'][i * 7:i * 7 + 6]).max() for i in (0, 1))
    check('5 次有界 IK 累计关节变化 <= 0.25 rad', dq <= .25 + 1e-9, f'{dq:.3f} rad')
    check('每步时长 >= 1 s', min(robot.log) >= 1.0, f'{robot.log}')

    for name, args in [('旧 request_id', action(new, rid=pkt['request_id'])),
                       ('目标超过 5 cm', action(new, dl=(.06, 0, 0))),
                       ('reason 含中文', dict(action(new), reason='向前'))]:
        r = host.call('robodojo_act', args)
        check(f'拒绝: {name}', not r['success'], r['contentItems'][0]['text'][:60])

    n_before = len(robot.log)
    r = host.call('robodojo_act', action(new, closed=True))
    check('夹爪闭合: opening -> 0, 时长 >= 1 s', packet(r)['current_state'][6] == 0 and robot.log[n_before] >= 1.0)

    kb.goal.set()
    r = host.call('robodojo_act', action(packet(r)))
    check('按 g: episode 以 native_terminal 成功收尾',
          host.receipt['native_success'] and host.receipt['termination_reason'] == 'native_terminal'
          and packet(r)['rollout_finished'])
    check('收尾后物理工具关闭', not host.call('robodojo_act', action(new))['success'])


def test_table_floor():
    """一路往下压, 指尖到桌面高度下限前必被拦。"""
    host, robot, _ = new_host()
    pkt = packet(host.call('robodojo_start', {}))
    rejected = None
    for _ in range(60):
        r = host.call('robodojo_act', action(pkt, dl=(0, 0, -.05), dr=(0, 0, -.05)))
        if not r['success']:
            rejected = r['contentItems'][0]['text']
            break
        pkt = packet(r)
    tip_z = min(KIN.fk[a].points(KIN.root[a], robot.q()[a])[:, 2].min() for a in ARMS)
    check('往下压到桌面前被安全包络拦下', rejected is not None and 'below' in rejected and tip_z >= KIN.z_min - 1e-6,
          f'最低点 z={tip_z:.3f} m, 下限 {KIN.z_min:.3f} m')


def test_estop_and_actor_completed():
    host, _, kb = new_host()
    pkt = packet(host.call('robodojo_start', {}))
    kb.estop.set()
    host.call('robodojo_act', action(pkt))
    check('急停: operator_stop, 判失败',
          host.receipt['termination_reason'] == 'operator_stop' and not host.receipt['native_success'])

    host, _, _ = new_host(answer='y')
    host.call('robodojo_start', {})
    host.close('actor_completed')
    check('agent 结束 turn: 操作员判 y -> 成功', host.receipt['native_success'] and host.receipt['score'] == 1.0)


PROGRAM = """import json, socket, sys
sys.path.insert(0, 'tools')
from mcp_client import call
pkt = json.loads(call('robodojo_start', {})[0]['text'])
target = {}
for arm in ('left', 'right'):
    e = pkt['current_eef'][arm]
    target[arm] = dict(position=[e['position'][0], e['position'][1], e['position'][2] + 0.02],
                       quaternion_wxyz=e['quaternion_wxyz'], gripper_closed=False)
reply = call('robodojo_act', dict(request_id=pkt['request_id'], mode='eef', reason='program move', steps=5, target=target))
print('ack', json.loads(reply[0]['text'])['step_id'], file=sys.stderr)
try:
    socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW).bind(('can1',))
    sys.exit(3)
except OSError:
    pass
"""


def test_sandbox_program():
    try:
        sandbox.self_test()
        check('bwrap 沙箱自检通过', True)
    except RuntimeError as e:
        check('bwrap 沙箱自检通过', False, str(e))
        return
    folder = Path(tempfile.mkdtemp()) / 'K01'
    prepare_workspace(folder / 'workspace')
    host, robot, _ = new_host(folder=folder, k=1, chain=folder.parent)
    host.call('m1_files', dict(operation='write', path='tools/run.py', text=PROGRAM))
    reply = host.call('m1_program', dict(path='tools/run.py'))
    result = json.loads(reply['contentItems'][0]['text'])
    check('m1_program: 程序在沙箱里经 stdio 驱动假臂, 且打不开 can1', reply['success'] and result['exit_code'] == 0
          and len(robot.log) == 1 and len(host.episode.history) == 1, f'{result}, actions={len(robot.log)}')
    host.call('m1_files', dict(operation='write', path='tools/evil.py', text="open('memory/x', 'w')"))
    reply = host.call('m1_program', dict(path='tools/evil.py'))
    result = json.loads(reply['contentItems'][0]['text'])
    check('m1_program: 程序写不了 workspace', result['exit_code'] != 0 and not (folder / 'workspace/memory/x').exists())


def test_harness_rounds():
    chain = Path(tempfile.mkdtemp())
    stale = attempts.new(chain, 'K01', kind='chain')  # 作废的一次 K01 尝试, m1_development 不该用它
    write_json(stale / 'client' / 'receipt.json', dict(native_success=False))
    attempts.mark(stale, 'void')
    k1 = attempts.new(chain, 'K01', kind='chain')
    prepare_workspace(k1 / 'workspace')
    host, _, kb = new_host(folder=k1, k=1, chain=chain)
    contract = json.loads(host.call('robodojo_contract', {})['contentItems'][0]['text'])
    check('Harness contract: 真机描述 + prior_harness_outcomes / program_stdio',
          'real hardware' in contract['robot'] and contract['prior_harness_outcomes'] == []
          and contract['program_stdio'] is not None and contract['execution_budget']['phase'] == 'PHYSICAL_EPISODE')
    pkt = packet(host.call('robodojo_start', {}))
    check('Harness start 带 prior_harness_outcomes', pkt['prior_harness_outcomes'] == [])
    kb.goal.set()
    host.call('robodojo_act', action(pkt))
    reply = host.call('robodojo_act', action(pkt))
    check('收尾后物理动作关闭, 回复附 terminal_feedback', not reply['success']
          and 'terminal_feedback' in reply['contentItems'][-1]['text'])
    summary = dict(operation='write', path='memory/improvements/K1.json', text=json.dumps({'k': 1, 'summary': 'tried'}))
    check('收尾后仍可写 workspace(修订)', host.call('m1_files', summary)['success'])
    check('per-K summary 校验通过', P.summary_errors(k1 / 'workspace', None, 1) == [])
    commit(k1)
    attempts.mark(k1, 'committed')

    k2 = attempts.new(chain, 'K02', kind='chain')
    prepare_workspace(k2 / 'workspace', k1 / 'snapshot')
    host, _, _ = new_host(folder=k2, k=2, chain=chain)
    contract = json.loads(host.call('robodojo_contract', {})['contentItems'][0]['text'])
    listing = json.loads(host.call('m1_development', dict(path=''))['contentItems'][0]['text'])
    check('K2: 继承 K1 的 workspace, 看得到 K1 的结果和证据(不含作废的 K01 尝试)',
          (k2 / 'workspace/memory/improvements/K1.json').is_file() and len(contract['prior_harness_outcomes']) == 1
          and contract['prior_harness_outcomes'][0]['native_result']['success'] and 'H1/result.json' in listing)


def test_run_k0():
    root = Path(tempfile.mkdtemp()) / 'K0'
    meta = dict(task_id=TASK['task_id'], system='fake')
    played = []

    def prepare(label):
        return attempts.new(root, label, kind='k0')

    def play(crash_at=None):
        def run(folder):
            label = read_json(folder / 'meta.json')['label']
            played.append(label)
            if label == crash_at:  # 判分之前中断
                raise KeyboardInterrupt
            receipt = dict(native_success=label == 'r1', score=float(label == 'r1'),
                           termination_reason='actor_completed', native_control_steps=1)
            write_json(folder / 'client' / 'receipt.json', receipt)
            return receipt
        return run

    try:
        run_k0(root, meta, 3, prepare, play(crash_at='r2'))
    except KeyboardInterrupt:
        pass
    voided = attempts.open_group(root, 'k0')
    upcoming = attempts.next_label(root, 'k0', 3)
    summary = run_k0(root, meta, 3, prepare, play())
    states = sorted((m['label'], m['status']) for _, m in attempts.scan(root))
    check('K0: r1 已判分不重跑, 中断的 r2 标 void(目录保留)后另开目录重跑',
          played == ['r1', 'r2', 'r2', 'r3'] and upcoming == 'r2' and len(voided) == 1
          and states == [('r1', 'graded'), ('r2', 'graded'), ('r2', 'void'), ('r3', 'graded')], f'{played} {states}')
    check('K0 汇总: 每行带尝试目录名, 不含 void; 全部判分后 next_label 为 None',
          [r['attempt'] for r in summary['repeats']] == [attempts.done(root, f'r{i}', 'k0').name for i in (1, 2, 3)]
          and summary['successes'] == 1 and attempts.next_label(root, 'k0', 3) is None)


def test_run_chain():
    root = Path(tempfile.mkdtemp()) / 'c1'
    meta = dict(task_id=TASK['task_id'], system='fake', seeded=False, start='ready', judge='human')
    played = []

    def prepare(label):
        return attempts.new(root, label, kind='chain')

    def play(outcomes, crash_at=None):
        def run(folder, k, previous):
            played.append(k)
            success = outcomes[k - 1]
            write_json(folder / 'client' / 'receipt.json', dict(native_success=success, score=float(success),
                                                                 termination_reason='actor_completed',
                                                                 native_control_steps=k))
            if k == crash_at:  # 判分之后、提交之前中断
                raise KeyboardInterrupt
            (folder / 'workspace' / 'memory' / f'note{k}').write_text(str(k))
            return read_json(folder / 'client' / 'receipt.json')
        return run

    try:
        run_chain(root, meta, 17, prepare, play([False, False, True], crash_at=2))
    except KeyboardInterrupt:
        pass
    voided = attempts.open_group(root, 'chain')
    upcoming = attempts.next_label(root, 'chain', 17)
    summary = run_chain(root, meta, 17, prepare, play([False, False, True]))
    check('chain: K1 已提交不重跑, K2 中断作废后重跑, K3 成功即停', played == [1, 2, 2, 3] and upcoming == 'K02'
          and len(voided) == 1 and summary['first_success_k'] == 3 and summary['rounds'] == 3, f'{played} {summary}')
    k02 = [m['status'] for _, m in attempts.scan(root) if m['label'] == 'K02']
    k3 = attempts.done(root, 'K03', 'chain')
    check('chain: 中断的 K02 标 void、目录保留, workspace 逐轮继承',
          k02 == ['void', 'committed'] and (k3 / 'snapshot/memory/note1').is_file()
          and (k3 / 'snapshot/memory/note2').is_file() and attempts.find(root, 'K04') is None, str(k02))
    check('chain: curve 每行带尝试目录名; 成功后 next_label 为 None',
          [r['attempt'] for r in read_json(root / 'curve.json')]
          == [attempts.done(root, f'K{k:02d}', 'chain').name for k in (1, 2, 3)]
          and attempts.next_label(root, 'chain', 17) is None)


def ready_arm():
    robot = FakeArm({a: v.copy() for a, v in READY.items()})
    robot.opening = {a: 1.0 for a in ARMS}
    return robot


def test_ctrl_c_timeout():
    """选 1: 本轮 0 分, 不退出, 接着跑下一轮。"""
    root = Path(tempfile.mkdtemp()) / 'K0'
    robot, kb, holds = ready_arm(), FakeKeyboard('y', {'12': '1'}), []
    robot.hold = lambda: holds.append(1)

    def stuck(host):
        pkt = packet(host.call('robodojo_start', {}))
        host.call('robodojo_act', action(pkt, dl=(0, 0, .02)))
        raise KeyboardInterrupt

    FakeAgent.script(stuck, lambda host: host.call('robodojo_start', {}))
    summary = run_k0(root, dict(task_id=TASK['task_id'], system='fake'), 2, lambda label: attempts.new(root, label, kind='k0'),
                     lambda folder: play_round(folder, robot, kb))
    r1, r2 = summary['repeats']
    check('Ctrl+C 选 1: operator_timeout, 判失败 0 分, 不问成败', r1['termination_reason'] == 'operator_timeout'
          and r1['score'] == 0 and not r1['native_success'] and r1['native_control_steps'] == 1
          and len(kb.prompts) == 2 and '1 = Codex 执行时间过长' in kb.prompts[0], str(r1))
    check('Ctrl+C 选 1: 臂先保持, K0 接着跑下一轮并计入平均', len(holds) == 1 and r2['native_success']
          and summary['mean_score'] == .5 and attempts.next_label(root, 'k0', 2) is None, str(summary))
    client = attempts.done(root, 'r1', 'k0')
    check('Ctrl+C 选 1: 结果和推理预算都落盘, 无 pause.json', read_json(client / 'client/result.json')['reason'] == 'operator_timeout'
          and (client / 'agent/reasoning-budget.json').is_file() and not (client / 'pause.json').exists())
    check('Ctrl+C 选 1(K0): 不用接回线程', not any(line.startswith('resume') for line in FakeAgent.log), str(FakeAgent.log))


def test_ctrl_c_pause_resume():
    """选 2: 存状态后继续往外抛 Ctrl+C; 再次运行接回线程和 episode。"""
    root = Path(tempfile.mkdtemp()) / 'K0'
    folder = attempts.new(root, 'r1', kind='k0')
    robot, kb, seen = ready_arm(), FakeKeyboard('y', {'12': '2'}), {}

    def first(host):
        pkt = packet(host.call('robodojo_start', {}))
        host.call('r1_notes', dict(text='remember this'))
        seen['last'] = packet(host.call('robodojo_act', action(pkt, dl=(0, 0, .02))))
        raise KeyboardInterrupt

    FakeAgent.script(first)
    check('Ctrl+C 选 2: KeyboardInterrupt 继续往外抛(由 session 复位退出)', interrupted(play_round, folder, robot, kb))
    state = read_json(folder / 'pause.json')
    check('Ctrl+C 选 2: 状态 paused, 不判分, 存下线程、位姿、夹爪、推理时间',
          read_json(folder / 'meta.json')['status'] == 'paused' and not (folder / 'client/receipt.json').exists()
          and state['thread_id'] == 'thread-1' and state['decisions'] == 1 and state['opening'] == robot.opening
          and np.allclose(state['q']['left'], robot.q()['left']) and state['reasoning']['effective_reasoning_seconds'] > 0)
    check('暂停的尝试: 不被自动标 void, 下一个标签仍是 r1', attempts.open_group(root, 'k0', keep=folder) == []
          and attempts.next_label(root, 'k0', 3) == 'r1' and attempts.find(root, 'r1') == folder)

    robot = FakeArm({a: np.array(v) for a, v in state['q'].items()})
    robot.opening = state['opening']
    kb = FakeKeyboard('y')

    def second(host):
        seen['early'] = host.call('robodojo_act', action(seen['last']))
        seen['notes'] = host.call('r1_notes', dict(text=None))['contentItems'][0]['text']
        pkt = packet(host.call('robodojo_start', {}))
        seen['pkt'] = pkt
        seen['stale'] = host.call('robodojo_act', action(seen['last']))
        pkt = packet(host.call('robodojo_act', action(pkt, dl=(0, 0, .02))))
        kb.goal.set()
        seen['again'] = host.call('robodojo_start', {})
        host.call('robodojo_act', action(pkt))

    FakeAgent.script(second)
    receipt = play_round(folder, robot, kb)
    check('续跑: 接回原线程, 提示词换成续跑说明', FakeAgent.log == ['resume thread-1', RESUME_PROMPT, 'close'], str(FakeAgent.log))
    check('续跑: 回到 running 后照常收尾', read_json(folder / 'meta.json')['status'] == 'running'
          and attempts.pause_state(folder) is None and receipt['native_success'])
    check('续跑: robodojo_start 之前动作被拒, 不复位、不算新 episode', not seen['early']['success']
          and 'before robodojo_start' in seen['early']['contentItems'][0]['text']
          and seen['pkt']['episode_id'] == state['episode_id'] and seen['pkt']['step_id'] == 1)
    check('续跑: 新观测给出当前状态, 旧 request_id 作废', np.allclose(seen['pkt']['current_state'][:6], state['q']['left'])
          and seen['pkt']['request_id'] != seen['last']['request_id'] and not seen['stale']['success'])
    check('续跑: robodojo_start 只能调一次, 笔记接回, 动作数接着算', not seen['again']['success'] and seen['notes'] == 'remember this'
          and receipt['native_control_steps'] == 2 and len(read_json(folder / 'client/history.json')) == 2)
    budget = read_json(folder / 'agent/reasoning-budget.json')
    check('续跑: 推理时间接着算', budget['effective_reasoning_seconds'] > state['reasoning']['effective_reasoning_seconds'], str(budget))


def test_ctrl_c_mid_action():
    """动作执行到一半时 Ctrl+C: 记下这个动作, 续跑回到实际停下的位姿, 编号不覆盖。"""
    class Stopped(FakeArm):
        def move(self, q_tgt, opening, duration, kb, label=''):
            if label == 'action 001':
                self._q = {a: (self._q[a] + np.asarray(q_tgt[a])) / 2 for a in ARMS}
                raise KeyboardInterrupt
            return super().move(q_tgt, opening, duration, kb, label)

    root = Path(tempfile.mkdtemp()) / 'K0'
    folder = attempts.new(root, 'r1', kind='k0')
    robot = Stopped({a: v.copy() for a, v in READY.items()})
    robot.opening = {a: 1.0 for a in ARMS}

    def turn(host):
        pkt = packet(host.call('robodojo_start', {}))
        pkt = packet(host.call('robodojo_act', action(pkt, dl=(0, 0, .02))))
        host.call('robodojo_act', action(pkt, dl=(0, 0, .02)))

    FakeAgent.script(turn)
    check('动作中 Ctrl+C: 抛出且选 2', interrupted(play_round, folder, robot, FakeKeyboard('y', {'12': '2'})))
    history = read_json(folder / 'client/history.json')
    state = read_json(folder / 'pause.json')
    check('动作中 Ctrl+C: 该动作以 aborted 进 history, 计入动作数', [h['status'] for h in history] == ['done', 'aborted']
          and state['decisions'] == 2)
    check('动作中 Ctrl+C: 存的是实际停下的位姿, 不是目标', np.allclose(state['q']['left'], robot.q()['left'])
          and not np.allclose(state['q']['left'], history[1]['q_command']['left']))
    robot = FakeArm({a: np.array(v) for a, v in state['q'].items()})
    robot.opening = state['opening']
    FakeAgent.script(lambda host: host.call('robodojo_start', {}))
    play_round(folder, robot, FakeKeyboard('y'))
    check('动作中 Ctrl+C: 续跑后新观测编号 2, previous_result 为 aborted', (folder / 'client/request_002.json').is_file()
          and read_json(folder / 'client/request_002.json')['previous_result']['status'] == 'aborted'
          and (folder / 'client/response_001.json').is_file())


def test_session_resume():
    """session 全流程(--fake 分支): 暂停 -> 回零退出 -> 再次运行选续跑 -> 恢复现场 -> 跑完。"""
    args = SimpleNamespace(fake=True, start='ready')
    root = Path(tempfile.mkdtemp()) / 'K0'
    seen = {}

    def run(first, make, kb):
        def body(prepare, robot, cams, _):
            folder = prepare('r1')
            time.sleep(.6)  # recording_fps = 2: 让这一段至少取到一组图
            play_round(folder, robot, kb, cams)
            seen['opening'] = dict(robot.opening)
        with patch('physrsi_real.__main__.Keyboard', lambda: kb):
            session(args, CFG, KIN, HOME, first, make, body)

    def closed_left(host):
        pkt = packet(host.call('robodojo_start', {}))
        target = action(pkt, dl=(0, 0, .02))
        target['target']['left']['gripper_closed'] = True
        host.call('robodojo_act', target)
        raise KeyboardInterrupt

    kb = FakeKeyboard('y', {'12': '2', 'hx': 'h'})
    with patch('physrsi_real.__main__.Keyboard', lambda: kb):
        first, make = open_group(root, 'k0', 1, SYSTEM, args)
    FakeAgent.script(closed_left)
    check('session 暂停: Ctrl+C 传到外层', interrupted(run, first, make, kb))
    folder = attempts.paused(root)
    state = read_json(folder / 'pause.json')
    frames = len((folder / 'recording/frames.jsonl').read_text().splitlines())
    moves = [e['label'] for e in read_arm_log(folder / 'recording') if e['event'] == 'move_start']
    check('session 暂停: 选 2 后走原来的复位(回零)', moves[-1] == '回零' and state['opening'] == {'left': 0.0, 'right': 1.0}, str(moves))

    kb = FakeKeyboard('y', {'12': '1'})

    def done(host):
        seen['pkt'] = pkt = packet(host.call('robodojo_start', {}))
        kb.goal.set()
        host.call('robodojo_act', action(pkt))

    with patch('physrsi_real.__main__.Keyboard', lambda: kb):
        first, make = open_group(root, 'k0', 1, SYSTEM, args)
    check('再次运行选 1: 沿用暂停的目录', '上次因其它原因终止(已执行 1 个动作)' in kb.prompts[0] and first == 'r1' and make('r1') == folder)
    FakeAgent.script(done)
    run(first, make, kb)
    log = read_arm_log(folder / 'recording')
    moves = [e['label'] for e in log if e['event'] == 'move_start']
    i = moves.index('张开夹爪并回到终止时的位姿')
    check('续跑: 先张开夹爪回到位姿, 再按原状闭合, 然后才交给 Codex', moves[i + 1] == '恢复夹爪'
          and all(log[j]['opening'] == {'left': 1.0, 'right': 1.0} for j, e in enumerate(log) if e.get('label') == moves[i])
          and next(e for e in log if e.get('label') == '恢复夹爪')['opening'] == state['opening'], str(moves))
    check('续跑: Codex 第一次观测就是暂停时的位姿和夹爪', all(
        np.allclose(seen['pkt']['current_state'][n * 7:n * 7 + 6], state['q'][a]) for n, a in enumerate(ARMS))
        and seen['opening']['left'] == 0.0 and seen['opening']['right'] == 1.0)
    check('续跑提示: 让操作员对照最后的观测恢复场景、把物体放回夹爪', any('对照 Codex 最后看到的画面' in p for p in kb.prompts)
          and any('把物体放回' in p for p in kb.prompts), str(kb.prompts))
    rows = [json.loads(line)['n'] for line in (folder / 'recording/frames.jsonl').read_text().splitlines()]
    check('续跑: 运行日志接着写, 帧号不重复', len(rows) > frames > 0 and rows == list(range(len(rows))), f'{frames} -> {len(rows)}')
    check('续跑: 日志里有 pause 和 episode_resume', {'pause', 'episode_resume'} <= {e['event'] for e in log})


def test_void_paused():
    args = SimpleNamespace(fake=True, start='ready')
    root = Path(tempfile.mkdtemp()) / 'K0'
    paused = attempts.new(root, 'r1', kind='k0')
    attempts.pause(paused, dict(decisions=3))
    with patch('physrsi_real.__main__.Keyboard', lambda: FakeKeyboard('y', {'12': '2'})):
        first, make = open_group(root, 'k0', 3, SYSTEM, args)
    meta = read_json(paused / 'meta.json')
    fresh = make('r1')
    check('再次运行选 2: 暂停的尝试标 void, 另开目录重跑', meta['status'] == 'void' and first == 'r1' and fresh != paused
          and attempts.pause_state(fresh) is None and 'not to resume' in meta['void_reason'], str(meta))
    root = Path(tempfile.mkdtemp()) / 'K0'
    paused = attempts.new(root, 'r1', kind='k0')
    attempts.pause(paused, dict(decisions=3))
    stale = attempts.new(root, 'r2', kind='k0')
    with patch('physrsi_real.__main__.Keyboard', lambda: FakeKeyboard('y', {'12': '1'})):
        first, make = open_group(root, 'k0', 3, SYSTEM, args)
    check('选续跑时其余未完成的尝试照常标 void', read_json(stale / 'meta.json')['status'] == 'void'
          and read_json(paused / 'meta.json')['status'] == 'paused')


def test_resume_failure():
    """线程接不回来(比如 rollout 没了): 尝试仍是 paused, 下次还能选。"""
    root = Path(tempfile.mkdtemp()) / 'K0'
    folder = attempts.new(root, 'r1', kind='k0')
    attempts.pause(folder, dict(thread_id='lost', episode_id=None, decisions=0, reasoning=dict(
        effective_reasoning_seconds=0.0, excluded_seconds=0.0)))

    class Lost(FakeAgent):
        def resume_thread(self, thread_id):
            raise RuntimeError('thread/resume failed')

    try:
        with patch('physrsi_real.__main__.RealAgent', Lost):
            run_round(SYSTEM, TASK, KIN, ready_arm(), FakeCameras(CFG), FakeKeyboard('y'), real_contract(TASK, CFG), folder)
        raised = False
    except RuntimeError:
        raised = True
    check('接回线程失败: 报错, 尝试仍是 paused', raised and attempts.paused(root) == folder)


def test_ctrl_c_after_close():
    """物理动作关闭后 Codex 还在修订: 不问原因, 走原来的中止流程, 下次标 void。"""
    root = Path(tempfile.mkdtemp()) / 'K0'
    folder = attempts.new(root, 'r1', kind='k0')
    kb = FakeKeyboard('y', {'12': '2'})

    def turn(host):
        host.close('actor_completed')
        raise KeyboardInterrupt

    FakeAgent.script(turn)
    check('收尾后 Ctrl+C: 不问原因, 也不暂停', interrupted(play_round, folder, ready_arm(), kb)
          and not any('终止原因' in p for p in kb.prompts) and read_json(folder / 'meta.json')['status'] == 'running')


def test_chain_ctrl_c():
    root = Path(tempfile.mkdtemp()) / 'c1'
    meta = dict(task_id=TASK['task_id'], system='fake', seeded=False, start='ready', judge='human')
    resume = []

    def prepare(label):
        return resume.pop() if resume else attempts.new(root, label, kind='chain')

    def play(kb):
        def run(folder, k, previous):
            return play_round(folder, ready_arm(), kb, condition='Harness', k=k, chain=root, previous=previous)
        return run

    def summary(k):
        return lambda host: host.call('m1_files', dict(operation='write', path=f'memory/improvements/K{k}.json',
                                                       text=json.dumps(dict(k=k, summary='tried'))))

    def stuck(host):
        packet(host.call('robodojo_start', {}))
        raise KeyboardInterrupt

    def noted(host):
        host.call('m1_files', dict(operation='write', path='memory/k2.txt', text='before pause'))
        host.call('robodojo_start', {})
        raise KeyboardInterrupt

    FakeAgent.script(stuck, summary(1), noted)
    kb, reasons = FakeKeyboard('y'), iter('12')  # K1 选 1, K2 选 2
    kb.ask = lambda prompt, choices: next(reasons) if choices == '12' else 'y'
    check('chain: K2 选 2 时 Ctrl+C 往外抛', interrupted(run_chain, root, meta, 2, prepare, play(kb)))
    k1 = attempts.done(root, 'K01', 'chain')
    log = FakeAgent.log
    check('chain 选 1: 判 0 分后换新进程接回线程修订, 然后提交', log[:2] == ['start', P.tool_specs('Harness')[0]]
          and log[2:4] == ['close', 'resume thread-1'] and 'operator_timeout' in log[4]
          and (k1 / 'snapshot/memory/improvements/K1.json').is_file(), str(log[:5])[:300])
    check('chain 选 1: 记进 curve 和 revision.json', read_json(root / 'curve.json')[0]['reason'] == 'operator_timeout'
          and read_json(root / 'curve.json')[0]['score'] == 0 and read_json(k1 / 'revision.json')['summary_errors'] == [])

    k2 = attempts.paused(root)
    check('chain 选 2: K02 暂停, workspace 保留', read_json(k2 / 'meta.json')['label'] == 'K02'
          and (k2 / 'workspace/memory/k2.txt').read_text() == 'before pause'
          and attempts.next_label(root, 'chain', 2) == 'K02')
    resume.append(k2)
    kb = FakeKeyboard('y')

    def finish(host):
        kb.goal.set()
        pkt = packet(host.call('robodojo_start', {}))
        host.call('robodojo_act', action(pkt))
        summary(2)(host)

    FakeAgent.script(finish)
    done = run_chain(root, meta, 2, prepare, play(kb))
    check('chain 续跑: 沿用 workspace(不重新从 K1 snapshot 复制), 成功后提交', done['first_success_k'] == 2
          and read_json(k2 / 'meta.json')['status'] == 'committed'
          and (k2 / 'snapshot/memory/k2.txt').read_text() == 'before pause'
          and (k2 / 'snapshot/memory/improvements/K1.json').is_file(), str(done))
    check('chain 续跑: m1_development 用的是同一个尝试', attempts.round_dir(root, 2) == k2)


def test_task_selection():
    check('默认任务兼容吐司', load()[1]['task_id'] == 'toast_into_toaster')
    try:
        load('../task')
    except ValueError:
        check('未知任务拒绝加载', True)
    else:
        check('未知任务拒绝加载', False)
    paths = set()
    for name in TASK_NAMES:
        args = SimpleNamespace(task=name, system='gpt-6-astra', fake=True)
        cfg, task, _, runs, _, contract, _ = setup(args)
        paths.add(runs)
        check(f'{name}: 真机配置和独立结果目录', task['task_id'] == name
              and runs.name == name and task['scoring'] == {'kind': 'binary', 'judge': 'human'}
              and task['native_horizon_steps'] is None
              and contract['task_definition']['task_id'] == name
              and task['public_task']['robot_and_action_contract']['physics_backend'].startswith('real hardware'))
        kb = FakeKeyboard('y')
        folder = Path(tempfile.mkdtemp())
        episode = RealEpisode(task, KIN, FakeArm(READY), FakeCameras(cfg), kb, folder)
        observation = json.loads(episode.start()[0]['text'])
        outcome = episode.finish('actor_completed')
        check(f'{name}: 观测和人工判分使用所选任务',
              observation['task'] == name and observation['instruction'] == task['public_instruction']
              and outcome['native_success'] and task['operator']['success'] in kb.prompts[-1])
        if name != 'toast_into_toaster':
            source = read_json(Path('ref/repo/PhysRSI-Eval-code/tasks') / name / 'task.json')
            check(f'{name}: 保留上游成功要求', task['public_instruction'] == source['public_instruction'])
    check('五个任务的结果路径互相隔离', len(paths) == 5)


if __name__ == '__main__':
    test_upstream_workspace_binding()
    test_no_action_joint_cap()
    test_task_selection()
    test_rotations()
    test_fk_matches_sdk()
    test_paths()
    test_camera_rotation()
    test_recording()
    test_dual_arm_log()
    test_session_recording()
    test_episode()
    test_table_floor()
    test_estop_and_actor_completed()
    test_sandbox_program()
    test_harness_rounds()
    test_run_k0()
    test_run_chain()
    test_ctrl_c_timeout()
    test_ctrl_c_pause_resume()
    test_ctrl_c_mid_action()
    test_session_resume()
    test_void_paused()
    test_resume_failure()
    test_ctrl_c_after_close()
    test_chain_ctrl_c()
    print(f'\n{sum(results)}/{len(results)} passed')
    sys.exit(0 if all(results) else 1)
