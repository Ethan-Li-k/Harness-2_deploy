"""结果目录结构: 每次 episode 尝试一个目录, 以开始时间 + 标签命名, 建好后不再改名。
(取代旧结构的 r<i>/ K<kk>/ *.void-<ts>/ recordings/<ts>/, 2026-11-02 起)

    <runs>/<system>[-fake]/<task>/<组>/          组 = K0 / K0-home / <chain> / <chain>-home
      <YYYYmmdd_HHMMSS>_<标签>/                   标签 = r<i>(K0 第 i 个 episode)或 K<kk>(chain 第 k 轮)
        meta.json       标签、system、起始姿态、是否假臂、状态及最近一次进入各状态的时间(<状态>_at)
        pause.json      最近一次暂停时的 Codex 线程、关节角、夹爪、已用推理时间, 见 pause()
        recording/      本次尝试的运行日志(recorder.py): 从"复位场景"提示起, 到下一次尝试开始或会话结束;
                        会话的第一次尝试还含连接后的切位置保持
        client/ agent/  观测、动作、判分 / Codex 事件日志, 同上游
        workspace/ snapshot/ revision.json          仅 chain
      summary.json(K0)/ chain.json curve.json summary.json(chain), 每行的 attempt 为对应目录名

状态: running -> graded(K0 到此完成)-> committed(chain 修订已提交)。Codex 操控中 Ctrl+C 选"其它原因"时
running -> paused; 下次运行时操作员选续跑就回到 running 接着写同一目录, 选作废就标 void。
会话开始前(open_group), 其余没到完成状态的尝试一律标 void: 目录原样保留、不计分, 同一标签另开新目录重跑
(算一次额外尝试)。所以每个标签至多一个非 void 尝试。
Codex 只经 m1_development 看到 H<k>/ 虚拟路径, 看不到这里的目录名; import 本模块即把上游按 K<kk> 找轮次目录的
evidence.round_dir 换成按标签找。
"""
import time
from pathlib import Path

from physrsi_eval import evidence
from physrsi_eval.util import read_json, write_json

DONE = {'k0': 'graded', 'chain': 'committed'}


def label_of(kind, n):
    return f'r{n}' if kind == 'k0' else f'K{n:02d}'


def scan(root):
    """[(目录, meta)], 按目录名(即开始时间)排序; 没有 meta.json 的不算尝试。"""
    root = Path(root)
    if not root.is_dir():
        return []
    return [(p, read_json(p / 'meta.json')) for p in sorted(root.iterdir()) if (p / 'meta.json').is_file()]


def find(root, label):
    """该标签的非 void 尝试(进行中或已完成), 没有则 None。"""
    hits = [p for p, m in scan(root) if m['label'] == label and m['status'] != 'void']
    return hits[-1] if hits else None


def done(root, label, kind):
    """该标签已完成(K0 已判分 / chain 已提交)的尝试, 没有则 None。"""
    hits = [p for p, m in scan(root) if m['label'] == label and m['status'] == DONE[kind]]
    return hits[-1] if hits else None


def next_label(root, kind, n):
    """本组下一个要跑的标签; 都已完成(chain 为已成功或已满 n 轮)时返回 None。"""
    for i in range(1, n + 1):
        folder = done(root, label_of(kind, i), kind)
        if folder is None:
            return label_of(kind, i)
        if kind == 'chain' and read_json(folder / 'client' / 'receipt.json')['native_success']:
            return None
    return None


def paused(root):
    """等操作员决定续跑还是作废的尝试, 没有则 None。暂停后进程就退出, 下次运行先做决定, 所以至多一个。"""
    hits = [p for p, m in scan(root) if m['status'] == 'paused']
    return hits[-1] if hits else None


def pause(folder, state):
    write_json(Path(folder) / 'pause.json', state)
    mark(folder, 'paused')


def pause_state(folder):
    """暂停中的尝试的 pause.json 内容, 其余状态返回 None。"""
    return read_json(Path(folder) / 'pause.json') if read_json(Path(folder) / 'meta.json')['status'] == 'paused' else None


def open_group(root, kind, keep=None):
    """会话开始前调用(还没连机械臂)。除 keep(要续跑的尝试)外, 没到完成状态的尝试标 void(目录不动)。返回被标 void 的目录名。"""
    voided = []
    for folder, meta in scan(root):
        if meta['status'] not in ('void', DONE[kind]) and folder != keep:
            mark(folder, 'void', void_reason=f'interrupted while {meta["status"]}')
            voided.append(folder.name)
    return voided


def new(root, label, **meta):
    """新建一次尝试的目录, 状态 running。"""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    name = time.strftime('%Y%m%d_%H%M%S') + '_' + label
    folder, n = root / name, 1
    while folder.exists():  # 同一秒内重开同一标签, 只在离线测试里出现
        n += 1
        folder = root / f'{name}-{n}'
    folder.mkdir()
    write_json(folder / 'meta.json', dict(label=label, **meta, status='running',
                                          running_at=time.strftime('%Y-%m-%dT%H:%M:%S')))
    return folder


def mark(folder, status, **fields):
    meta = read_json(Path(folder) / 'meta.json')
    meta.update(fields, status=status)
    meta[status + '_at'] = time.strftime('%Y-%m-%dT%H:%M:%S')
    write_json(Path(folder) / 'meta.json', meta)


def round_dir(chain, k):
    """替换上游 evidence.round_dir: chain 第 k 轮的非 void 尝试。没有时给不存在的路径 K<kk>,
    上游据此当作该轮不存在。"""
    return find(chain, label_of('chain', k)) or Path(chain) / label_of('chain', k)


evidence.round_dir = round_dir
