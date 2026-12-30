"""Task wall-clock budget and independent cached-feedback temperature watchdog.

No SDK constructors here. The monitor reads cached motor feedback; motion commands
are serialized by DualArm. An overheated arm is stopped, never dropped automatically.
"""
import math
import os
import signal
import threading
import time
from pathlib import Path

from physrsi_eval.util import read_json, write_json


class SafetyTrip(RuntimeError):
    def __init__(self, reason, detail=''):
        self.reason = reason
        super().__init__(f'{reason}: {detail}')


def validate_policy(policy):
    for key in ('round_wall_limit_s', 'cooldown_s', 'sample_period_s', 'feedback_max_age_s'):
        if not math.isfinite(policy[key]) or policy[key] <= 0:
            raise ValueError(f'real_safety.{key} must be positive')
    if not 0 < policy['resume_c'] < policy['warn_c'] < policy['stop_c'] < 150:
        raise ValueError('real_safety requires 0 < resume_c < warn_c < stop_c < 150')


def temperature_problem(readings, policy, now=None):
    """Return a latched stop reason; zero/missing/stale feedback is not a cool motor."""
    now = time.time() if now is None else now
    for arm in ('left', 'right'):
        rows = readings.get(arm, [])
        if len(rows) != 7:
            return 'temperature_feedback_lost', f'{arm}: expected six joints and gripper'
        for i, row in enumerate(rows):
            values = [row.get('temperature_c'), row.get('rotor_c')]
            temp = values[0]
            if temp is None or not math.isfinite(temp) or not 0 < temp < 150:
                return 'temperature_feedback_lost', f'{arm} motor {i + 1}: invalid temperature {temp}'
            if any(v is not None and not math.isfinite(v) for v in values):
                return 'temperature_feedback_lost', f'{arm} motor {i + 1}: invalid rotor temperature'
            stamp = row.get('timestamp', 0)
            if not math.isfinite(stamp) or not 0 <= now - stamp <= policy['feedback_max_age_s']:
                return 'temperature_feedback_lost', f'{arm} motor {i + 1}: stale feedback'
            if row.get('error'):
                return 'motor_fault', f'{arm} motor {i + 1}: {row.get("error_name", row["error"])}'
            if max(v for v in values if v is not None) >= policy['stop_c']:
                return 'thermal_protection', f'{arm} motor {i + 1}: {values} C'
    return None


class SafetySupervisor:
    def __init__(self, robot, policy, state_path, *, clock=time.monotonic, wall=time.time, sleep=time.sleep):
        validate_policy(policy)
        self.robot, self.policy, self.state_path = robot, policy, Path(state_path)
        self.clock, self.wall, self.sleep = clock, wall, sleep
        self.started = None
        self.consumed = 0.0
        self.trip = None
        self.readings = {}
        self.stop_event = threading.Event()
        self.previous_handler = None
        self.last_sample_at = None
        self.last_unload = None
        self.robot.safety = self

    @property
    def elapsed(self):
        return self.consumed + (self.clock() - self.started if self.started is not None else 0)

    def begin_round(self, consumed=0.0):
        self.consumed, self.started = consumed, self.clock()
        self.robot.rec.event('round_timer_start', consumed_s=consumed, limit_s=self.policy['round_wall_limit_s'])
        if consumed >= self.policy['round_wall_limit_s']:
            raise SafetyTrip('wall_time_limit', 'paused round has exhausted its budget')

    def end_round(self):
        self.consumed = self.elapsed
        self.started = None

    def tick(self):
        self.readings = self.robot.temperatures()
        self.last_sample_at = self.wall()
        self.robot.rec.event('temperature', unloaded=self.robot.unloaded, motors=self.readings)
        problem = None
        if not self.robot.unloaded:
            problem = temperature_problem(self.readings, self.policy, self.wall())
        if not problem and self.started is not None and self.elapsed >= self.policy['round_wall_limit_s']:
            problem = ('wall_time_limit', f'{self.elapsed:.1f} s >= {self.policy["round_wall_limit_s"]} s')
        self.publish_temperature(problem=problem)
        return problem

    def publish_temperature(self, *, active=True, problem=None):
        """单独终端只读此原子快照；显示/磁盘失败不能关闭温度保护。"""
        path = self.state_path.with_name(self.state_path.stem + '-temperature.json')
        temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
        try:
            write_json(temporary, dict(pid=os.getpid(), active=active, sampled_at=self.last_sample_at,
                                       unloaded=self.robot.unloaded, motors=self.readings, policy=self.policy,
                                       protection=problem or self.trip, round_elapsed_s=self.elapsed))
            os.replace(temporary, path)
        except Exception as error:
            self.robot.rec.event('temperature_publish_failed', error=repr(error))

    def check(self):
        if self.trip:
            raise SafetyTrip(*self.trip)

    def _loop(self):
        while not self.stop_event.wait(self.policy['sample_period_s']):
            try:
                problem = self.tick()
            except Exception as error:
                problem = ('temperature_feedback_lost', repr(error))
            if problem and self.trip is None:
                self.trip = problem
                self.robot.rec.event('safety_trip', reason=problem[0], detail=problem[1])
                try:
                    self.robot.protect(problem[0])
                except Exception as error:
                    self.robot.rec.event('protection_failed', error=repr(error))
                # Wake the main thread even while it waits for model messages or keyboard input.
                if not self.stop_event.is_set():
                    os.kill(os.getpid(), signal.SIGUSR1)

    def __enter__(self):
        def interrupt(signum, frame):
            self.check()
        self.previous_handler = signal.signal(signal.SIGUSR1, interrupt)
        self.thread = threading.Thread(target=self._loop, name='motor-temperature', daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop_event.set()
        self.thread.join(timeout=3)
        self.publish_temperature(active=False)
        signal.signal(signal.SIGUSR1, self.previous_handler)

    def note_unloaded(self):
        self.last_unload = self.wall()
        write_json(self.state_path, dict(unloaded_at=self.last_unload, cooldown_s=self.policy['cooldown_s']))
        self.robot.rec.event('cooldown_start', unloaded_at=self.last_unload, minimum_s=self.policy['cooldown_s'])

    def wait_cooldown(self):
        record = read_json(self.state_path, {})
        since = self.last_unload if self.last_unload is not None else record.get('unloaded_at')
        if since is None:
            return
        remaining = max(0, since + self.policy['cooldown_s'] - self.wall())
        if remaining:
            print(f'零位卸载冷却还需 {remaining:.0f} s；修订期间已卸载的时间计入冷却。', flush=True)
        while remaining > 0:
            self.check()
            self.sleep(min(1.0, remaining))
            remaining = max(0, since + self.policy['cooldown_s'] - self.wall())

    def ready_temperature(self):
        readings = self.robot.temperatures()
        self.readings = readings
        problem = temperature_problem(readings, self.policy, self.wall())
        if problem:
            raise SafetyTrip(*problem)
        if any(max(r['temperature_c'], r.get('rotor_c') or 0) > self.policy['resume_c']
               for rows in readings.values() for r in rows):
            raise SafetyTrip('not_cooled', f'not all motors <= {self.policy["resume_c"]} C; remain unloaded')
