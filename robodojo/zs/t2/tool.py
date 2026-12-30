#!/usr/bin/env python3
"""T2 tool client (T039) — what Opus 5.5 calls with Bash. JSON out on stdout.

    python3 robodojo/zs/t2/tool.py help
    python3 robodojo/zs/t2/tool.py observe
    python3 robodojo/zs/t2/tool.py move_tip --arm left --dz 0.02
    python3 robodojo/zs/t2/tool.py student_stage --stage S1 --skills '["grasp_center"]'
    python3 robodojo/zs/t2/tool.py end_round --summary_file drafts/round_summary.md

Endpoint: $ZS_T2_ENDPOINT (json) or robodojo/zs/t2/run/current.json (written by the runner for the current round).
Only the standard library: it never touches the robot itself, the runner executes every call through the zs gate.
"""
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent


def endpoint() -> dict:
    e = os.environ.get("ZS_T2_ENDPOINT")
    if e:
        return json.loads(e)
    p = HERE / "run" / "current.json"
    if not p.is_file():
        raise SystemExit(json.dumps({"ok": False, "error": "没有正在进行的 T2 轮次（run/current.json 不存在）"}, ensure_ascii=False))
    return json.loads(p.read_text(encoding="utf-8"))


def parse(argv):
    if not argv:
        return "help", {}
    cmd, args, i = argv[0], {}, 1
    while i < len(argv):
        k = argv[i]
        if not k.startswith("--"):
            raise SystemExit(json.dumps({"ok": False, "error": f"参数要写成 --name value：{k!r}"}, ensure_ascii=False))
        k = k[2:].replace("-", "_")
        if i + 1 >= len(argv) or argv[i + 1].startswith("--") and not _num(argv[i + 1]):
            args[k] = True
            i += 1
            continue
        v = argv[i + 1]
        try:
            args[k] = json.loads(v)
        except ValueError:
            args[k] = v
        i += 2
    return cmd, args


def _num(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


def call(cmd, args, ep=None, timeout=900):
    ep = ep or endpoint()
    req = urllib.request.Request(ep["url"] + "/call", data=json.dumps({"cmd": cmd, "args": args}).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "X-ZS-T2-Token": ep["token"]})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return json.loads(e.read())
        except Exception:  # noqa: BLE001
            return {"ok": False, "error": f"HTTP {e.code}"}
    except urllib.error.URLError as e:
        return {"ok": False, "error": f"连不上工具服务（本轮可能已结束）：{e.reason}"}


def main(argv=None) -> int:
    cmd, args = parse(sys.argv[1:] if argv is None else argv)
    res = call(cmd, args)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
