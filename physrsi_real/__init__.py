"""PhysRSI-Eval 真机版(ARX X5 双臂): 复用 ref 仓库的 Codex 客户端 / ToolHost / 协议文本, 只替换仿真 Episode。"""
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PHYSRSI = ROOT / 'ref' / 'repo' / 'PhysRSI-Eval-code'
URDF = ROOT / 'ref' / 'repo' / 'ARX5_beta' / 'bimanual' / 'models' / 'X5-2023' / 'urdf' / 'X5-2023.urdf'
sys.path.insert(0, str(PHYSRSI))
try:
    import msgpack  # noqa: F401
except ImportError:
    # physrsi_eval.tools 经 .sim 间接 import 了仿真 RPC(rpc.py 需要 msgpack); 真机不走 RPC, 放空模块即可, 不为此加依赖
    sys.modules['msgpack'] = types.ModuleType('msgpack')
