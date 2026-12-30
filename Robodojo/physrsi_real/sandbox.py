"""m1_program 的沙箱(真机版): 只用 bwrap, 不可用就拒绝, 不退回无沙箱。

上游 physrsi_eval.program.command 在本机不能直接用:
  - 本机 bubblewrap 0.4.0 没有 --clearenv, 改由沙箱内 env -i 清环境变量(宿主的 API key 等不进沙箱);
  - 上游探测命令没绑 /lib64, 在本机判 bwrap 不可用, sandbox=auto 就会裸跑 agent 程序。
    裸跑的程序可以用标准库 socket.AF_CAN 直接往 can1/can3 发帧, 绕过全部安全校验。
import 本模块即把 physrsi_eval.program.command 换成这里的 command; chain 启动前必须 self_test() 通过。
"""
import subprocess
import tempfile
from pathlib import Path

from physrsi_eval import program

PYTHON = '/usr/bin/python3'  # 系统 Python 3.8 (numpy 1.17 / PIL 7 / cv2 4.2), 沙箱内看不到 conda 环境
CAN_PORTS = ('can1', 'can3')


def command(workspace, relative, cfg=None):
    """与上游 command 同签名; 忽略 cfg 里的 sandbox / python, 始终 bwrap。"""
    argv = ['bwrap', '--unshare-all', '--die-with-parent', '--new-session',
            '--ro-bind', '/usr', '/usr', '--ro-bind', '/etc/alternatives', '/etc/alternatives',  # libblas 等经此链接
            '--symlink', 'usr/bin', '/bin', '--symlink', 'usr/lib', '/lib', '--symlink', 'usr/lib64', '/lib64',
            '--proc', '/proc', '--dev', '/dev', '--tmpfs', '/tmp',
            '--ro-bind', str(workspace), '/workspace', '--chdir', '/workspace',
            '--', '/usr/bin/env', '-i', 'PATH=/usr/bin', 'HOME=/tmp',
            PYTHON, '-B', '/workspace/' + relative]
    return argv, '/'


program.command = command

PROBE = '''import os, socket, sys
fail = []
names = [n for _, n in socket.if_nameindex()]
if names != ['lo']:
    fail.append('network interfaces visible: %%s' %% names)
for port in %r:
    try:
        socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW).bind((port,))
        fail.append(port + ' reachable')
    except OSError:
        pass
try:
    socket.create_connection(('1.1.1.1', 80), timeout=2)
    fail.append('network reachable')
except OSError:
    pass
try:
    open('/workspace/probe_write', 'w')
    fail.append('workspace writable')
except OSError:
    pass
if os.path.exists('/home'):
    fail.append('/home visible')
extra = set(os.environ) - {'PATH', 'HOME', 'LC_CTYPE'}
if extra:
    fail.append('host environment leaked: %%s' %% sorted(extra))
try:
    import numpy
except ImportError as e:
    fail.append('numpy import failed: %%s' %% e)
print('; '.join(fail))
sys.exit(1 if fail else 0)
''' % (CAN_PORTS,)


def self_test():
    """在沙箱里跑探针: 看不到 CAN 和网络、workspace 只读、看不到 /home、无宿主环境变量。不通过就抛异常。"""
    if program.command is not command:
        raise RuntimeError('physrsi_eval.program.command 未替换为 bwrap 版本')
    with tempfile.TemporaryDirectory() as workspace:
        (Path(workspace) / 'probe.py').write_text(PROBE)
        argv, cwd = command(workspace, 'probe.py')
        try:
            result = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=30)
        except FileNotFoundError:
            raise RuntimeError('未安装 bwrap (bubblewrap), m1_program 不能无沙箱运行')
        written = (Path(workspace) / 'probe_write').exists()
    if result.returncode != 0 or written:
        raise RuntimeError('m1_program 沙箱自检未通过: ' + (result.stdout.strip() or result.stderr.strip()[-500:]))
