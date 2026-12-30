"""Human approval of zs/safety.yaml (T037). Run by the human only: bash robodojo/zs/approve_safety.sh

Shows the file (and the diff to the last approved version), validates it, asks you to type y / yes (T040) and optionally a name, then
writes zs/safety.approved (md5, time, name) and keeps a copy as zs/safety.approved.yaml. go.sh refuses cards that move
the arm while safety.yaml differs from the approved md5.
"""
from __future__ import annotations

import difflib
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from zs import common as C  # noqa: E402
from zs.safety import SafetyConfigError, approval_status, load_config  # noqa: E402


def main() -> int:
    if not sys.stdin.isatty():
        print("必须在终端里由人运行（stdin 不是终端）")
        return 2
    y = HERE / "safety.yaml"
    print(f"==== {y} ====\n" + y.read_text(encoding="utf-8"))
    try:
        load_config(y)
    except SafetyConfigError as e:
        print(f"✗ 文件不合法：{e}")
        return 1
    snap = HERE / "safety.approved.yaml"
    if snap.is_file():
        d = list(difflib.unified_diff(snap.read_text(encoding="utf-8").splitlines(), y.read_text(encoding="utf-8").splitlines(),
                                      "上次批准", "现在", lineterm=""))
        print("==== 和上次批准的差别 ====\n" + ("\n".join(d) if d else "（没有差别）"))
    ok, msg = approval_status(HERE)
    print(f"当前状态：{msg}")
    # T040 (user 11-15): confirm with plain English y / yes (no Chinese input needed); 批准 still accepted
    if input("确认按上面的安全范围运行 zs？ y / yes 确认，其他任何输入取消 > ").strip().lower() not in ("y", "yes", "批准"):
        print("已取消，没有改动")
        return 1
    who = input("名字或代号（写进记录，可直接回车跳过）> ").strip() or "operator"
    (HERE / "safety.approved").write_text(f"md5: {C.md5_file(y)}\napproved_at: {time.strftime('%Y-%m-%d %H:%M:%S')}\nby: {who}\n",
                                         encoding="utf-8")
    snap.write_text(y.read_text(encoding="utf-8"), encoding="utf-8")
    print("✓ 已批准：" + approval_status(HERE)[1])
    return 0


if __name__ == "__main__":
    sys.exit(main())
