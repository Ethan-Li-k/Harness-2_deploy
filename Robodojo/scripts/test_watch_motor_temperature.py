"""Read-only dashboard tests, no SDK/hardware dependency."""
import copy
import unittest

from scripts.watch_motor_temperature import format_temperature


class TemperatureDisplayTests(unittest.TestCase):
    def setUp(self):
        self.data = dict(active=True, sampled_at=100, unloaded=False, pid=123,
                         motors={a: [dict(temperature_c=40, rotor_c=42, timestamp=100, error=0)
                                     for _ in range(7)] for a in ('left', 'right')},
                         policy=dict(warn_c=65, stop_c=70, resume_c=45, feedback_max_age_s=2))

    def test_both_arms_and_grippers_are_visible(self):
        output = format_temperature(self.data, now=100)
        self.assertIn('控制器°C', output)
        self.assertIn('转子°C', output)
        self.assertEqual(output.count('正常'), 14)
        self.assertIn('J6', output)
        self.assertIn('G', output)

    def test_warnings_and_overheat(self):
        self.data['motors']['left'][0]['rotor_c'] = 65
        self.data['motors']['right'][6]['temperature_c'] = 70
        output = format_temperature(self.data, now=100)
        self.assertIn('温度预警', output)
        self.assertIn('过热保护', output)

    def test_stale_stream_and_finished_session_never_report_live_normal(self):
        for active, now in ((True, 110), (False, 100)):
            with self.subTest(active=active):
                data = copy.deepcopy(self.data)
                data['active'] = active
                output = format_temperature(data, now=now)
                self.assertIn('历史读数', output)
                self.assertNotIn('正常', output)

    def test_unloaded_feedback_can_be_stale_while_publisher_is_live(self):
        self.data['unloaded'] = True
        self.data['sampled_at'] = 110
        output = format_temperature(self.data, now=110)
        self.assertIn('已卸载/冷却', output)
        self.assertIn('旧值/无反馈', output)
        self.assertNotIn('正常', output)

    def test_missing_sample_is_waiting(self):
        self.assertIn('等待', format_temperature({}, now=100))


if __name__ == '__main__':
    unittest.main()
