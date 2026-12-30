"""Safety regression tests: fake clocks, cached SDK feedback, fake arms/model only.
Run: python -m unittest physrsi_real.test_safety -v
"""
import copy
import contextlib
import io
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from physrsi_eval.loop import prepare_workspace
from physrsi_eval.util import read_json, write_json
from .__main__ import load, run_round, session, home_q
from .episode import RealEpisode, real_contract
from .hardware import DualArm, FakeArm, FakeCameras
from . import attempts
from .safety import SafetySupervisor, SafetyTrip, temperature_problem
from .test_offline import FakeKeyboard, FakeAgent, KIN, READY, HOME, SYSTEM

CFG, TASK = load('plug_in_charger')
POLICY = TASK['real_safety']


class Clock:
    def __init__(self):
        self.now = 1000.0

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class SafetyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def supervisor(self, robot=None, **kwargs):
        robot = robot or FakeArm(READY)
        safety = SafetySupervisor(robot, copy.deepcopy(POLICY), self.root / 'cooldown.json', **kwargs)
        safety.cfg = CFG
        return safety

    def test_temperature_faults_and_incomplete_feedback(self):
        good = FakeArm().temperatures()
        self.assertIsNone(temperature_problem(good, POLICY))
        for field, value, reason in [('temperature_c', 70, 'thermal_protection'),
                                     ('rotor_c', 70, 'thermal_protection'),
                                     ('error', 1, 'motor_fault'),
                                     ('timestamp', time.time() - 10, 'temperature_feedback_lost'),
                                     ('temperature_c', 0, 'temperature_feedback_lost'),
                                     ('temperature_c', float('nan'), 'temperature_feedback_lost')]:
            with self.subTest(field=field, value=value):
                readings = copy.deepcopy(good)
                readings['right'][6][field] = value
                self.assertEqual(temperature_problem(readings, POLICY)[0], reason)
        self.assertEqual(temperature_problem({'left': []}, POLICY)[0], 'temperature_feedback_lost')

    def test_reading_adapter_uses_sdk_feedback_without_connecting(self):
        fb = SimpleNamespace(motor_id=1, temperature=56, temp_rotor=58, ts=time.time(), error=0)
        motor = SimpleNamespace(feedback=fb, decode_error=lambda code: str(code))
        robot = DualArm.__new__(DualArm)
        robot.arms = {a: SimpleNamespace(_ctrl=SimpleNamespace(motors=[motor] * 6, gripper=motor))
                      for a in ('left', 'right')}
        rows = robot.temperatures()
        self.assertEqual(rows['left'][0]['temperature_c'], 56)
        self.assertEqual(rows['right'][6]['rotor_c'], 58)
        self.assertEqual(rows['left'][0]['timestamp'], fb.ts)

    def test_no_unload_away_from_home(self):
        safety = self.supervisor()
        with self.assertRaises(RuntimeError):
            safety.robot.unload(HOME)
        self.assertFalse(safety.robot.unloaded)

    def test_cooldown_minimum_and_persistence(self):
        clock = Clock()
        safety = self.supervisor(clock=clock.time, wall=clock.time, sleep=clock.sleep)
        safety.note_unloaded()
        clock.sleep(120)  # revision already used two minutes while unloaded
        safety.wait_cooldown()
        self.assertEqual(clock.now, 1300)
        other = self.supervisor(clock=clock.time, wall=clock.time, sleep=clock.sleep)
        clock.now = 1100  # another process sees the same durable cooldown marker
        other.wait_cooldown()
        self.assertEqual(clock.now, 1300)

    def test_wall_clock_counts_tools_and_resume_budget(self):
        clock = Clock()
        safety = self.supervisor(clock=clock.time)
        safety.begin_round(1490)
        clock.sleep(10)  # wall time, even when no model reasoning is running
        self.assertEqual(safety.tick()[0], 'wall_time_limit')
        safety.end_round()
        self.assertEqual(safety.elapsed, 1500)
        with self.assertRaises(SafetyTrip):
            safety.begin_round(1500)

    def test_temperature_is_published_without_printing_in_task_terminal(self):
        safety = self.supervisor()
        with contextlib.redirect_stdout(io.StringIO()) as output:
            safety.tick()
        self.assertEqual(output.getvalue(), '')
        path = self.root / 'cooldown-temperature.json'
        data = read_json(path)
        self.assertTrue(data['active'])
        self.assertEqual(len(data['motors']['left']), 7)
        self.assertIsNotNone(data['sampled_at'])
        self.assertEqual(data['policy']['stop_c'], 70)
        safety.publish_temperature(active=False)
        self.assertFalse(read_json(path)['active'])

    def test_display_publication_failure_does_not_disable_temperature_protection(self):
        safety = self.supervisor()
        rows = safety.robot.temperatures()
        rows['right'][6]['rotor_c'] = 71
        safety.robot.temperatures = lambda: rows
        with patch('physrsi_real.safety.write_json', side_effect=OSError('disk full')):
            self.assertEqual(safety.tick()[0], 'thermal_protection')

    def test_real_signal_interrupts_idle_model_wait(self):
        safety = self.supervisor()
        safety.policy.update(round_wall_limit_s=.04, sample_period_s=.01, display_period_s=100)
        safety.begin_round()
        with self.assertRaises(SafetyTrip) as error:
            with safety:
                time.sleep(2)  # no tools or actions: watchdog must still wake the main thread
        self.assertEqual(error.exception.reason, 'wall_time_limit')
        self.assertIsNotNone(safety.trip)
        with self.assertRaises(SafetyTrip):
            safety.robot.move(READY, {'left': 1, 'right': 1}, 1, FakeKeyboard())

    def test_hot_motor_interrupts_without_waiting_for_an_action(self):
        safety = self.supervisor()
        safety.policy.update(sample_period_s=.01, display_period_s=100)
        rows = safety.robot.temperatures()
        rows['left'][0]['rotor_c'] = 71
        safety.robot.temperatures = lambda: rows
        with self.assertRaises(SafetyTrip) as error:
            with safety:
                time.sleep(2)
        self.assertEqual(error.exception.reason, 'thermal_protection')
        self.assertFalse(safety.robot.unloaded)  # never silently drop an unsupported arm

    def test_resume_temperature_gate_and_unloaded_stale_values(self):
        safety = self.supervisor()
        rows = safety.robot.temperatures()
        rows['left'][0]['temperature_c'] = 46
        safety.robot.temperatures = lambda: rows
        with self.assertRaises(SafetyTrip) as error:
            safety.ready_temperature()
        self.assertEqual(error.exception.reason, 'not_cooled')
        rows['left'][0]['temperature_c'] = 45
        safety.ready_temperature()
        safety.robot.unloaded = True
        for motors in rows.values():
            for row in motors:
                row['timestamp'] = 0
        self.assertIsNone(safety.tick())  # disabled motors may stop sending fresh feedback
        with self.assertRaises(SafetyTrip):
            safety.ready_temperature()  # stale values must not permit rearming

    def test_park_before_any_revision_preserves_final_pose(self):
        folder = self.root / 'K01'
        prepare_workspace(folder / 'workspace')
        write_json(folder / 'meta.json', dict(status='running'))
        robot = FakeArm(READY)
        safety = self.supervisor(robot)
        safety.begin_round()
        kb = FakeKeyboard('y')
        end = {a: READY[a].copy() for a in READY}
        end['left'][5] += .1
        robot._q = end
        observed = []

        def physical(host):
            host.call('robodojo_start', {})
            host.close('operator_timeout')
            observed.append(robot.unloaded)

        def revision(agent, host, *args):
            observed.append(robot.unloaded)
            pose = read_json(folder / 'client/end_pose.json')
            np.testing.assert_allclose(pose['q']['left'], end['left'])
            self.assertIn('eef', pose)
            self.assertIn('temperatures', pose)
            self.assertTrue((self.root / 'cooldown.json').exists())
            np.testing.assert_allclose(robot.q()['left'], HOME['left'])

        FakeAgent.script(physical)
        with patch('physrsi_real.__main__.RealAgent', FakeAgent), patch('physrsi_real.__main__.revise', revision):
            result = run_round(SYSTEM, TASK, KIN, robot, FakeCameras(CFG), kb, real_contract(TASK, CFG),
                               folder, 'Harness', 1, chain=self.root)
        self.assertEqual(observed, [True, True])
        self.assertFalse(result['native_success'])

    def test_wall_timeout_is_failure_and_still_parks_before_revision(self):
        folder = self.root / 'K01'
        prepare_workspace(folder / 'workspace')
        write_json(folder / 'meta.json', dict(status='running'))
        robot = FakeArm(READY)
        safety = self.supervisor(robot)
        safety.begin_round()

        def physical(host):
            host.call('robodojo_start', {})
            safety.trip = ('wall_time_limit', '1500 seconds')
            raise SafetyTrip(*safety.trip)

        FakeAgent.script(physical)
        with patch('physrsi_real.__main__.RealAgent', FakeAgent), patch('physrsi_real.__main__.revise') as revise:
            result = run_round(SYSTEM, TASK, KIN, robot, FakeCameras(CFG), FakeKeyboard('y'),
                               real_contract(TASK, CFG), folder, 'Harness', 1, chain=self.root)
        self.assertEqual(result['termination_reason'], 'wall_time_limit')
        self.assertEqual(result['score'], 0)
        self.assertTrue(robot.unloaded)
        revise.assert_called_once()

    def test_overheat_records_pose_and_never_revises_or_auto_moves_home(self):
        folder = self.root / 'K01'
        prepare_workspace(folder / 'workspace')
        write_json(folder / 'meta.json', dict(status='running'))
        robot = FakeArm(READY)
        safety = self.supervisor(robot)
        safety.begin_round()

        def physical(host):
            host.call('robodojo_start', {})
            safety.trip = ('thermal_protection', '70 C')
            raise SafetyTrip(*safety.trip)

        FakeAgent.script(physical)
        with patch('physrsi_real.__main__.RealAgent', FakeAgent), patch('physrsi_real.__main__.revise') as revise:
            with self.assertRaises(SafetyTrip):
                run_round(SYSTEM, TASK, KIN, robot, FakeCameras(CFG), FakeKeyboard('y'),
                          real_contract(TASK, CFG), folder, 'Harness', 1, chain=self.root)
        self.assertTrue((folder / 'client/end_pose.json').exists())
        self.assertFalse(robot.unloaded)
        self.assertEqual(robot.log, [])
        revise.assert_not_called()

    def test_failed_home_confirmation_blocks_revision(self):
        folder = self.root / 'K01'
        prepare_workspace(folder / 'workspace')
        write_json(folder / 'meta.json', dict(status='running'))
        robot = FakeArm(READY)
        safety = self.supervisor(robot)
        safety.begin_round()
        FakeAgent.script(lambda h: (h.call('robodojo_start', {}), h.close('operator_timeout')))
        with patch('physrsi_real.__main__.RealAgent', FakeAgent), patch('physrsi_real.__main__.revise') as revise:
            with self.assertRaises(RuntimeError):
                run_round(SYSTEM, TASK, KIN, robot, FakeCameras(CFG), FakeKeyboard('n'),
                          real_contract(TASK, CFG), folder, 'Harness', 1, chain=self.root)
        self.assertFalse(robot.unloaded)
        revise.assert_not_called()

    def test_new_policy_is_only_for_plug_task(self):
        for name in ('toast_into_toaster', 'cover_blocks', 'insert_key', 'stack_blocks_by_language'):
            self.assertNotIn('real_safety', load(name)[1])
        self.assertEqual(real_contract(TASK, CFG)['wall_timeout_s'], 1500)

    def test_two_round_session_stays_unloaded_during_cooldown(self):
        clock = Clock()
        cfg = copy.deepcopy(CFG)
        cfg['runs_dir'] = str(self.root / 'runs')
        arms = []
        supervisors = []

        class QuietSupervisor(SafetySupervisor):
            def __enter__(self):
                return self  # independent watchdog covered by real-signal tests above

        def supervisor(robot, policy, path):
            result = QuietSupervisor(robot, policy, path, clock=clock.time, wall=clock.time, sleep=clock.sleep)
            original_sleep = result.sleep
            def cooling(seconds):
                self.assertTrue(robot.unloaded)
                original_sleep(seconds)
            result.sleep = cooling
            supervisors.append(result)
            return result

        def arm(q, rec):
            robot = FakeArm(q, rec)
            def readings():
                return {a: [dict(temperature_c=25., rotor_c=25., timestamp=clock.now, error=0)
                            for _ in range(7)] for a in ('left', 'right')}
            robot.temperatures = readings
            arms.append(robot)
            return robot

        root = self.root / 'K0'
        def make(label):
            return attempts.new(root, label, kind='k0')
        def body(prepare, robot, cams, kb):
            for i in (1, 2):
                folder = prepare(f'r{i}')
                FakeAgent.script(lambda host: (host.call('robodojo_start', {}), host.close('operator_timeout')))
                with patch('physrsi_real.__main__.RealAgent', FakeAgent):
                    run_round(SYSTEM, TASK, KIN, robot, cams, kb, real_contract(TASK, cfg), folder)
                self.assertTrue(robot.unloaded)
        with patch('physrsi_real.__main__.SafetySupervisor', supervisor), \
             patch('physrsi_real.__main__.FakeArm', arm), \
             patch('physrsi_real.__main__.Keyboard', lambda: FakeKeyboard('y')):
            session(SimpleNamespace(fake=True, task='plug_in_charger', start='ready'),
                    cfg, KIN, HOME, 'r1', make, body)
        self.assertEqual(clock.now, 1300)
        self.assertTrue(arms[0].unloaded)
        self.assertIsNone(supervisors[0].started)

    def test_failed_disable_never_reenters_position_or_damping(self):
        calls = []
        ctrl = SimpleNamespace(stop=lambda: calls.append('stop'), _disable_all=lambda: calls.append('disable_all'))
        sdk = SimpleNamespace(disable=lambda: False, damp=lambda *args: calls.append('damp'), close=lambda: None,
                              _ctrl=ctrl)
        robot = DualArm.__new__(DualArm)
        robot.arms = {'left': sdk, 'right': sdk}
        robot._command_lock = threading.RLock()
        with self.assertRaises(SafetyTrip):
            robot.disable_supported()
        self.assertTrue(robot.unloaded)
        from .recorder import NullRecorder
        robot.rec = NullRecorder()
        robot.close()
        self.assertEqual(calls, ['stop', 'disable_all', 'stop', 'disable_all'])

    def test_sdk_unload_stops_commands_before_disabling_all_motors(self):
        calls = []
        class Arm:
            def disable(self):
                calls.append('idle')
                return True
            _ctrl = SimpleNamespace(stop=lambda: calls.append('stop'),
                                    _disable_all=lambda: calls.append('disable_all'))
        from .recorder import NullRecorder
        robot = DualArm.__new__(DualArm)
        robot.arms = {'left': Arm(), 'right': Arm()}
        robot._command_lock = threading.RLock()
        robot.rec = NullRecorder()
        robot.disable_supported()
        self.assertTrue(robot.unloaded)
        self.assertEqual(calls, ['idle', 'stop', 'disable_all'] * 2)


if __name__ == '__main__':
    unittest.main()
