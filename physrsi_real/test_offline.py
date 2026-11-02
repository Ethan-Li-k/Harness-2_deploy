"""离线测试: 假臂 + 灰图 + 假键盘, 不连硬件、不调模型。

    conda activate arx5
    python -m physrsi_real.test_offline
"""
import json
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

from . import sandbox
from .__main__ import HOME_TOL, home_q, joint_limits_deg, load, run_chain, session
from .episode import RealEpisode, RealToolHost, real_contract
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
    def __init__(self, answer='n'):
        self.estop, self.goal, self.answer = threading.Event(), threading.Event(), answer

    def ask(self, prompt, choices):
        return self.answer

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
    """session() 的接线: --fake 分支, 不连硬件。"""
    args = SimpleNamespace(fake=True, start='ready')
    root = Path(tempfile.mkdtemp()) / 'K0'

    def body(prepare, robot, cams, kb):
        prepare('r1')
        time.sleep(.1)

    def crash(prepare, robot, cams, kb):
        raise KeyboardInterrupt

    with patch('physrsi_real.__main__.Keyboard', lambda: FakeKeyboard('y')):
        session(args, CFG, KIN, HOME, root, body)
        time.sleep(1.1)  # recordings/ 按秒命名
        try:
            session(args, CFG, KIN, HOME, root, crash)
        except KeyboardInterrupt:
            pass
    first, second = sorted((root / 'recordings').iterdir())
    labels = [e['label'] for e in read_arm_log(first) if e['event'] == 'move_start']
    check('session 全程记录: 切保持、去准备位、回零', len(labels) == 3 and labels[:2] == ['切位置保持', '张开夹爪并回准备位']
          and labels[2].startswith('评测结束'), str(labels))
    check('session 取图进日志', (first / 'cam_right_wrist' / '000000.jpg').is_file())
    check('中止也进日志', 'abort' in [e['event'] for e in read_arm_log(second)])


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
    check('单步关节变化 <= 0.1 rad', dq <= .1 + 1e-9, f'{dq:.3f} rad')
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
    k1 = chain / 'K01'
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

    k2 = chain / 'K02'
    prepare_workspace(k2 / 'workspace', k1 / 'snapshot')
    host, _, _ = new_host(folder=k2, k=2, chain=chain)
    contract = json.loads(host.call('robodojo_contract', {})['contentItems'][0]['text'])
    listing = json.loads(host.call('m1_development', dict(path=''))['contentItems'][0]['text'])
    check('K2: 继承 K1 的 workspace, 看得到 K1 的结果和证据',
          (k2 / 'workspace/memory/improvements/K1.json').is_file() and len(contract['prior_harness_outcomes']) == 1
          and contract['prior_harness_outcomes'][0]['native_result']['success'] and 'H1/result.json' in listing)


def test_run_chain():
    root = Path(tempfile.mkdtemp()) / 'c1'
    meta = dict(task_id=TASK['task_id'], system='fake', seeded=False, start='ready', judge='human')
    played = []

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
        run_chain(root, meta, 17, play([False, False, True], crash_at=2))
    except KeyboardInterrupt:
        pass
    summary = run_chain(root, meta, 17, play([False, False, True]))
    check('chain: K1 已提交不重跑, K2 中断作废后重跑, K3 成功即停', played == [1, 2, 2, 3]
          and summary['first_success_k'] == 3 and summary['rounds'] == 3, f'{played} {summary}')
    check('chain: 中断的 K02 改名为 void, workspace 逐轮继承',
          len(list(root.glob('K02.void-*'))) == 1 and (root / 'K03/snapshot/memory/note1').is_file()
          and (root / 'K03/snapshot/memory/note2').is_file() and not (root / 'K04').exists())


if __name__ == '__main__':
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
    test_run_chain()
    print(f'\n{sum(results)}/{len(results)} passed')
    sys.exit(0 if all(results) else 1)
