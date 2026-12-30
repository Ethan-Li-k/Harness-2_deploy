"""Read-only temperature display: never imports the robot SDK or connects to CAN.

    python scripts/watch_motor_temperature.py
    python scripts/watch_motor_temperature.py --fake
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def default_path(fake=False):
    cfg = json.loads((ROOT / 'physrsi_real/config.json').read_text())
    name = 'plug_in_charger-fake' if fake else 'plug_in_charger'
    return ROOT / cfg['runs_dir'] / '.safety' / (name + '-temperature.json')


def number(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def format_temperature(data, now=None):
    now = time.time() if now is None else now
    stamp = data.get('sampled_at')
    if not number(stamp):
        return '尚无温度采样，等待任务进程发布数据。'
    policy = data.get('policy', {})
    warn, stop = policy.get('warn_c', 65), policy.get('stop_c', 70)
    max_age = policy.get('feedback_max_age_s', 2)
    stream_stale = not 0 <= now - stamp <= max(3, policy.get('sample_period_s', 1) * 3)
    if not data.get('active'):
        status = '任务监测已结束（历史读数）'
    elif stream_stale:
        status = '数据流已过期，任务进程可能已退出（历史读数）'
    else:
        status = '已卸载/冷却' if data.get('unloaded') else '监测中'
    lines = [f'{time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now))}  {status}',
             f'PID {data.get("pid", "?")}  最近采样 {now - stamp:.1f}s 前  '
             f'预警 {warn:g}°C / 保护 {stop:g}°C / 恢复 {policy.get("resume_c", 45):g}°C',
             '臂    电机    控制器°C    转子°C    反馈年龄    状态']
    for arm, label in (('left', '左'), ('right', '右')):
        rows = data.get('motors', {}).get(arm, [])
        for i in range(7):
            row = rows[i] if i < len(rows) else {}
            vals = (row.get('temperature_c'), row.get('rotor_c'))
            text = [f'{v:.1f}' if number(v) and v > 0 else '--' for v in vals]
            high = max([v for v in vals if number(v) and v > 0], default=0)
            feedback_stamp = row.get('timestamp')
            age = now - feedback_stamp if number(feedback_stamp) else math.inf
            if not data.get('active') or stream_stale:
                state = '历史读数'
            elif not 0 <= age <= max_age:
                state = '旧值/无反馈'
            elif row.get('error'):
                state = '故障: ' + str(row.get('error_name') or row['error'])
            elif text[0] == '--':
                state = '无有效温度'
            elif high >= stop:
                state = '过热保护'
            elif high >= warn:
                state = '温度预警'
            else:
                state = '正常'
            lines.append(f'{label:<3}   {"G" if i == 6 else "J" + str(i + 1):<3} '
                         f'{text[0]:>10} {text[1]:>9} {age:>8.1f}s    {state}')
    if data.get('protection'):
        lines.append('保护事件: ' + str(data['protection']))
    lines.append('只读显示；Ctrl+C 仅关闭此窗口，不影响任务进程及温度保护。')
    return '\n'.join(lines)


def positive_seconds(value):
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError('刷新间隔必须为正数')
    return parsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fake', action='store_true', help='查看假臂演练数据')
    parser.add_argument('--file', type=Path, help='指定温度快照 JSON 文件')
    parser.add_argument('--interval', type=positive_seconds, default=1.0, help='刷新间隔秒数，默认1秒')
    parser.add_argument('--once', action='store_true', help='仅打印一次后退出')
    args = parser.parse_args()
    path = args.file or default_path(args.fake)
    try:
        while True:
            try:
                data = json.loads(path.read_text())
                output = format_temperature(data)
            except (OSError, ValueError, TypeError, AttributeError) as error:
                output = f'等待温度数据: {path}\n{error}'
            if sys.stdout.isatty() and not args.once:
                print('\033[H\033[2J', end='')
            print(output, flush=True)
            if args.once:
                return
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
