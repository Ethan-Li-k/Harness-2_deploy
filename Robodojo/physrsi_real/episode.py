"""真机版 Episode: 接口与 physrsi_eval.sim.Episode 相同(start / act / finish / last_observation),
ToolHost 不用改就能驱动它。仿真里由 RoboDojo 判分, 这里由操作员判成功/失败。

终止方式(无步数上限):
  native_terminal                 操作员按 g 判定完成 -> 成功
  operator_stop                   操作员按空格急停 -> 失败
  operator_timeout                操作员 Ctrl+C 判定 Codex 执行时间过长 -> 失败(0 分)
  actor_completed                 agent 自己结束 turn -> 操作员判分
  effective_reasoning_time_limit  推理时间到 4200 s -> 操作员判分
Ctrl+C 选"其它原因"不算终止: episode 暂停, 下次运行可接着跑(snapshot / resume, 流程见 __main__.run_round)。
"""
import json
import uuid

import numpy as np
from PIL import Image

from physrsi_eval import protocol as P
from physrsi_eval.agent import CodexAgent
from physrsi_eval.sim import ActionRejected, jpeg_url
from physrsi_eval.tools import ToolHost, text
from physrsi_eval.util import read_json, write_json

from . import attempts  # noqa: F401  import 即让 m1_development 按尝试目录找 chain 各轮
from . import sandbox  # noqa: F401  import 即把 m1_program 换成 bwrap 版本
from .hardware import step_duration
from .kinematics import ARMS, mat_to_rotvec, quat_to_mat

CAMERAS = ('cam_high', 'cam_left_wrist', 'cam_right_wrist')
MAX_TRANSLATION_M = 0.05
MAX_ROTATION_RAD = 0.35
RESUME_PROMPT = ('The operator paused this episode and has now resumed it. Nothing was reset: the arms were moved back '
                 'to their pose at the pause and the scene was put back by hand, so small differences are possible. '
                 'Earlier request_ids are no longer valid. Call robodojo_start once to get the current observation '
                 '(it does not reset anything), then continue the task.')


def _has_cjk(s):
    return any('㐀' <= c <= '鿿' or '\U00020000' <= c <= '\U000323af' for c in s)


def validate_action(args, request, current_eef):
    """与 physrsi_eval.sim.validate_action 逐条相同(去掉 scipy 依赖)。"""
    if not isinstance(args, dict) or args.get('request_id') != request['request_id']:
        raise ActionRejected('Response must match the current observation request_id')
    if not isinstance(args.get('reason'), str) or not args['reason'].strip():
        raise ActionRejected('Brief visible evidence and action purpose are required')
    if _has_cjk(args['reason']):
        raise ActionRejected('Public decision text must be written in English')
    if args.get('mode') != 'eef':
        raise ActionRejected('Only bounded EEF actions are available')
    if type(args.get('steps')) is not int or not 1 <= args['steps'] <= 5:
        raise ActionRejected('Expected 1..5 execution steps')
    target = args.get('target')
    if not isinstance(target, dict) or set(target) != set(ARMS):
        raise ActionRejected('EEF action requires explicit left and right targets')
    for arm in ARMS:
        t = target[arm]
        if not isinstance(t, dict) or set(t) != {'position', 'quaternion_wxyz', 'gripper_closed'}:
            raise ActionRejected('unexpected arm target fields')
        p, q = np.asarray(t['position'], float), np.asarray(t['quaternion_wxyz'], float)
        if p.shape != (3,) or q.shape != (4,) or not np.isfinite(np.r_[p, q]).all():
            raise ActionRejected('Finite EEF position/quaternion required')
        if abs(np.linalg.norm(q) - 1) > 1e-4 or type(t['gripper_closed']) is not bool:
            raise ActionRejected('Unit quaternion and explicit boolean gripper required')
        if np.linalg.norm(p - np.asarray(current_eef[arm]['position'])) > MAX_TRANSLATION_M + 1e-9:
            raise ActionRejected('EEF target exceeds 5 cm')
        old = quat_to_mat(current_eef[arm]['quaternion_wxyz'])
        if np.linalg.norm(mat_to_rotvec(quat_to_mat(q) @ old.T)) > MAX_ROTATION_RAD + 1e-9:
            raise ActionRejected('EEF target exceeds 0.35 rad')


class RealEpisode:
    def __init__(self, task, kin, robot, cameras, kb, client_dir):
        self.task, self.kin, self.robot, self.cameras, self.kb = task, kin, robot, cameras, kb
        self.client = client_dir
        self.client.mkdir(parents=True, exist_ok=True)
        self.history, self.request, self.outcome, self.started, self.episode_id = [], None, None, False, None
        self.reset = {}  # 上游 ToolHost 用于场景绑定及 workspace 读取审计

    @property
    def closed(self):
        return self.outcome is not None

    def start(self):
        if self.started:
            raise ActionRejected('assigned episode already started')
        self.started = True
        if self.episode_id is None:
            self.episode_id = uuid.uuid4().hex
            self.reset = dict(episode_id=self.episode_id, q=_lists(self.robot.q()))
            if self.task.get('real_safety'):
                self.reset['real_safety'] = self.task['real_safety']
            write_json(self.client / 'reset.json', self.reset)
            self.robot.rec.event('episode_start', episode_id=self.episode_id, client=str(self.client))
        else:
            self.robot.rec.event('episode_resume', episode_id=self.episode_id, client=str(self.client))
        return self._observation()

    def snapshot(self):
        """暂停时存进 pause.json 的状态; history 和 notes 本来就在 client/ 里。"""
        state = dict(episode_id=self.episode_id, decisions=len(self.history), q=_lists(self.robot.q()),
                     opening=dict(self.robot.opening))
        if getattr(self.robot, 'safety', None):
            state['wall_elapsed_s'] = self.robot.safety.elapsed
        return state

    def resume(self, state):
        """接回暂停的 episode, 臂此时已回到暂停时的位姿。started 留 False: Codex 调一次 robodojo_start 才拿到新观测,
        旧 request_id 随之作废。暂停时若还没执行观测 <n> 对应的动作, 新观测会覆盖 request_<n>.json 和 observations/<n>/,
        旧的那份在 recording/ 和 Codex 线程里还有。"""
        self.episode_id = state['episode_id']
        self.reset = read_json(self.client / 'reset.json')
        if not self.reset or self.reset.get('episode_id') != self.episode_id:
            raise ValueError('暂停记录与 reset.json 的 episode_id 不一致，不能续跑')
        self.history = read_json(self.client / 'history.json', [])

    def _current_eef(self, q):
        eef = {}
        for arm in ARMS:
            position, quat, rpy = self.kin.eef(arm, q[arm])
            eef[arm] = dict(position=position.tolist(), quaternion_wxyz=quat.tolist(), rpy_deg=rpy.tolist(),
                            frame='environment_origin', link='link6',
                            gripper_opening_command=float(self.robot.opening[arm]))
        return eef

    def _observation(self, result=None):
        """字段与仿真观测包相同; step_id 计已执行动作数, 无步数上限所以 max/remaining 为 null。"""
        q = self.robot.q()
        images = self.cameras.grab()
        decision = len(self.history)
        self.current_eef = self._current_eef(q)
        finished = result is not None
        state = np.concatenate([np.r_[q[arm], self.robot.opening[arm]] for arm in ARMS]).tolist()
        packet = dict(episode_id=self.episode_id, step_id=decision, task=self.task['task_id'], max_episode_steps=None,
                      instruction=self.task['public_instruction'], remaining_steps=None, current_state=state,
                      current_eef=self.current_eef, task_context=dict(task_definition=self.task['public_task']),
                      robot_profile='arx_x5_real', request_id=None if finished else uuid.uuid4().hex,
                      rollout_finished=finished, result=result,
                      previous_result=self.history[-1] if self.history else None)
        self.request = packet
        write_json(self.client / f'request_{decision:03d}.json', packet)
        folder = self.client / 'observations' / f'{decision:03d}'
        folder.mkdir(parents=True, exist_ok=True)
        content = [dict(type='inputText', text=json.dumps(packet, ensure_ascii=False))]
        for camera in CAMERAS:
            Image.fromarray(images[camera]).save(folder / f'{camera}.png')
            content += [dict(type='inputText', text='camera_id=' + camera),
                        dict(type='inputImage', imageUrl=jpeg_url(images[camera]))]
        return content

    def last_observation(self):
        if not self.started:
            return []
        content = [dict(type='inputText', text=json.dumps(self.request, ensure_ascii=False))]
        folder = self.client / 'observations' / f'{len(self.history):03d}'
        for camera in CAMERAS:
            content += [dict(type='inputText', text='camera_id=' + camera),
                        dict(type='inputImage', imageUrl=jpeg_url(np.asarray(Image.open(folder / f'{camera}.png'))))]
        return content

    def _end(self, reason):
        return self._observation(result=self.finish(reason))

    def act(self, args):
        if not self.started:
            raise ActionRejected('native action before robodojo_start')
        if self.closed:
            raise ActionRejected('native episode is closed')
        # 急停 / 判定完成的按键可能在模型思考期间按下, 先于动作处理
        if self.kb.estop.is_set():
            return self._end('operator_stop')
        if self.kb.goal.is_set():
            return self._end('native_terminal')
        validate_action(args, self.request, self.current_eef)
        q_now = self.robot.q()
        q_tgt = self.kin.plan(q_now, args['target'], args['steps'])
        reason = self.kin.check(q_now, q_tgt)
        if reason:
            raise ActionRejected('Safety envelope: ' + reason + '; nothing was executed')
        opening = {arm: float(not args['target'][arm]['gripper_closed']) for arm in ARMS}
        duration = step_duration(self.kin, q_now, q_tgt, opening != self.robot.opening)
        decision = len(self.history)
        write_json(self.client / f'response_{decision:03d}.json', args)
        print(f'  #{decision:03d} {duration:.1f}s  {args["reason"][:100]}', flush=True)
        status = 'aborted'  # Ctrl+C 打断时动作只执行了一部分, 也要进 history, 否则续跑时 response_<n>.json 会被覆盖
        try:
            status = self.robot.move(q_tgt, opening, duration, self.kb, label=f'action {decision:03d}')
        finally:
            self.history.append(dict(decision=decision, response=args, q_command=_lists(q_tgt), duration_s=duration,
                                     status=status, terminal=status == 'estop' or self.kb.goal.is_set()))
            write_json(self.client / 'history.json', self.history)
        if status == 'estop':
            return self._end('operator_stop')
        if self.kb.goal.is_set():
            return self._end('native_terminal')
        return self._observation()

    def finish(self, reason):
        if self.outcome is None:
            if self.episode_id is None:
                self.outcome = dict(reason=reason, valid=False, native_success=False, native_score=0.0,
                                    native_control_steps=0, note='episode never started')
            else:
                if reason == 'native_terminal':
                    success = True
                elif reason in ('operator_stop', 'operator_timeout', 'wall_time_limit', 'thermal_protection',
                                'temperature_feedback_lost', 'motor_fault'):
                    success = False
                else:
                    criterion = self.task['operator']['success']
                    success = self.kb.ask(f'\n[{reason}] 判分: 是否满足全部成功标准：{criterion}? y=成功 n=失败', 'yn') == 'y'
                self.outcome = dict(reason=reason, valid=True, native_success=success,
                                    native_score=1.0 if success else 0.0, native_control_steps=len(self.history),
                                    judge='human')
            self.outcome['decisions'] = len(self.history)
            write_json(self.client / 'result.json', self.outcome)
            self.robot.rec.event('episode_end', reason=reason, success=self.outcome['native_success'])
        return self.outcome


def _lists(q):
    return {arm: np.asarray(v).tolist() for arm, v in q.items()}


class RealToolHost(ToolHost):
    """适配真机 contract、环境绑定和收尾原因(区分 operator_stop)。
    Harness(chain K1..)的 m1_files / m1_program / m1_development 全用上游实现; m1_program 的沙箱见 sandbox.py。"""

    def __init__(self, task, episode, contract, condition='Context', k=0, workspace=None, chain=None):
        super().__init__(condition, task, episode, k, workspace=workspace, chain=chain)
        self.real_contract = contract
        self.on_close = None
        if self.workspace is not None:
            from physrsi_eval.workspace import initialize_environment, file_hashes
            scene = self.workspace / 'memory/environment/scene.json'
            # 新轮次丢弃前一轮场景绑定；暂停续跑保留本轮绑定。
            if not (episode.client / 'reset.json').exists() or not scene.exists():
                initialize_environment(self.workspace, dict(backend='real', real=dict(profile=dict(
                    robot=self.real_contract['robot'], frame=self.real_contract['frame'],
                    calibration_id='physrsi_real/config.json'))), self.task)
            loaded = episode.client.parent / 'workspace-loaded.json'
            if not loaded.exists():
                write_json(loaded, dict(condition=condition, k=k, backend='real',
                                        status='available_not_yet_read', files=file_hashes(self.workspace)))

    def close(self, reason):
        was_closed = self.closed
        receipt = super().close(reason)
        if not was_closed and self.on_close is not None:
            self.on_close()
            # 修订时间从安全回零卸载完成后开始计算。
            import time
            self.closed_at = time.monotonic()
        return receipt

    def start(self, args):
        if not self.program_active:
            return super().start(args)
        if args != {}:
            raise ActionRejected('tool takes no actor reset/task/path override')
        # 程序运行期间 workspace 必须不变；宿主场景绑定推迟到程序结束。
        content = self.episode.start()
        packet = json.loads(content[0]['text'])
        packet['execution_budget'] = dict(phase='PHYSICAL_EPISODE')
        packet['prior_harness_outcomes'] = self.evidence.prior_outcomes(self.k)
        content[0] = text(packet)
        return content

    def program(self, args):
        try:
            return super().program(args)
        finally:
            if self.episode.reset:
                from physrsi_eval.workspace import bind_reset
                bind_reset(self.workspace, self.episode.reset)

    def resume(self, state):
        self.episode.resume(state)
        self.notes = read_json(self.episode.client / 'episode-notes.json', dict(text=''))['text']

    def contract(self, args):
        if args != {}:
            raise ActionRejected('contract takes no arguments')
        value = dict(self.real_contract)
        if self.condition == 'Harness':  # Harness 专有的键直接取上游 public_contract, 与仿真保持一致
            upstream = P.public_contract(self.task, 'Harness', prior_outcomes=self.evidence.prior_outcomes(self.k),
                                         phase='POST_TERMINAL' if self.closed else 'PHYSICAL_EPISODE')
            value.update({key: upstream[key] for key in ('execution_budget', 'prior_harness_outcomes',
                                                          'budget_terminal_rule', 'program_stdio')})
        return [text(value)]

    def act(self, args):
        try:
            content = self.episode.act(args)
        except ActionRejected as error:  # 臂没动, client/ 里也不留痕; m1_program 发的动作连 Codex 事件日志都没有
            self.episode.robot.rec.event('rejected', error=str(error), action=args)
            raise
        if self.episode.closed:
            self.close(self.episode.outcome['reason'])
        return content


class RealAgent(CodexAgent):
    """多一个 resume_thread。Ctrl+C 会连带杀掉 app-server(它和 Python 在同一个前台进程组), 所以之后都是新进程接回原线程。"""

    def resume_thread(self, thread_id):
        """历史和动态工具由本尝试 codex-home 里的 rollout 恢复, 没回复的工具调用记为 aborted, 系统提示词、工具列表与
        首轮相同(codex 0.166.0 实测; 180 个动作、77 MB 的线程 1.4 s 恢复完)。excludeTurns: 不把全部历史图像塞进回复。"""
        result = self.request('thread/resume', dict(
            threadId=thread_id, model=self.system['model'], modelProvider='openai', cwd=str(self.cwd),
            approvalPolicy='never', sandbox='read-only', baseInstructions='', developerInstructions='',
            excludeTurns=True,
            config=dict(model_reasoning_effort=self.system['effort'], web_search='disabled', project_doc_max_bytes=0)))
        if (result.get('model'), result.get('reasoningEffort')) != (self.system['model'], self.system['effort']):
            raise RuntimeError('model/effort differs from the requested system')
        self.thread_id = result['thread']['id']
        return self.thread_id


def real_contract(task, cfg):
    """robodojo_contract 的真机版: 与仿真 public_contract 同样的键, 数值换成真机; 不含任务策略。"""
    s = cfg['safety']
    return dict(robot='ARX X5 (2023 model) dual arms, real hardware, one parallel two-finger gripper per arm',
                frame='shared environment_origin: midpoint between the two arm bases at base height; x forward, '
                      'y left, z up; each base frame is yawed about z by arm_base_yaw_deg relative to this frame',
                arm_base_positions_m={arm: cfg['arms'][arm]['base_xyz_m'] for arm in ARMS},
                arm_base_yaw_deg={arm: cfg['arms'][arm]['base_yaw_deg'] for arm in ARMS},
                eef_link='link6', gripper_axis='link6 +x', position_unit='metre', orientation='unit quaternion wxyz',
                gripper_closed='boolean', mode='eef',
                proprioception='14D: left six measured joint radians and commanded opening, then right six measured '
                               'joint radians and commanded opening',
                opening='0 closed, 1 open; commanded opening is not a measured gap or grasp confirmation',
                action_steps=[1, 5],
                action_semantics='from the measured joints, `steps` bounded IK iterations toward the fixed EEF target '
                                 '(task error capped at 2 cm / 0.1 rad and each joint at 0.05 rad per iteration), '
                                 'then executed with a duration determined by speed limits (at least 1 s). '
                                 'There is no additional whole-action joint increment cap. '
                                 'The target may not be reached in one action.',
                max_translation_m=MAX_TRANSLATION_M, max_rotation_rad=MAX_ROTATION_RAD,
                safety_envelope=dict(
                    rule='an action is rejected with nothing executed if it would move further into any of these',
                    joint_limit_band_deg=s['joint_margin_deg'],
                    min_point_height_m=round(s['table_z_m'] + s['table_clearance_m'], 4),
                    table_z_m=s['table_z_m'], fingertip_offset_m=s['tip_offset_m'],
                    min_distance_between_arms_m=s['min_arm_distance_m']),
                cameras=dict(names=list(CAMERAS), image='RGB only, 640x480, no depth'),
                action_submissions=None, tool_calls=None,
                wall_timeout_s=task.get('real_safety', {}).get('round_wall_limit_s'), native_horizon=None,
                task_definition=task['public_task'], effective_reasoning_limit_seconds=P.REASONING_LIMIT_S,
                reset='one per assigned ticket; no retry',
                terminal='physical actions close when the human judge confirms success, at an operator emergency '
                         'stop, at the measured reasoning limit, or when you end your turn; the human judge grades '
                         'success', program_stdio=None)
