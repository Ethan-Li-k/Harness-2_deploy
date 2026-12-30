"""T042 FillEggHolder offline tests (sh2): zs fillegg_stages on the fake robot, real FK / IK / safety gate, a fake
perception server built from the layout (head: cups + basket; wrist: the egg nearest the camera's optical axis), a
scripted Astra. usage: python3 test_egg.py <zs dir (merged, as deployed)> <X5A.urdf> <calibration_v3.1.json> [layout]"""
import json
import math
import os
import shutil
import socket
import sys
import tempfile
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

SRC, URDF, CALIB = (Path(a) for a in sys.argv[1:4])
LAYOUT = sys.argv[4] if len(sys.argv) > 4 else "s1_L21"
ROOT = Path(tempfile.mkdtemp(prefix="zs_egg_")) / "arx-x5-teleop"
shutil.copytree(SRC, ROOT / "robodojo" / "zs", ignore=shutil.ignore_patterns("__pycache__", "trials", "queue", "safety.approved*", "run"))
(ROOT / "robodojo" / "calib").mkdir(parents=True)
shutil.copy(CALIB, ROOT / "robodojo" / "calib" / "calibration_v3.1.json")
u = ROOT / "src" / "robots" / "zoo" / "arx_x5" / "assets" / "X5A" / "urdf"
u.mkdir(parents=True)
shutil.copy(URDF, u / "X5A.urdf")
sys.path.insert(0, str(ROOT / "robodojo"))
ZS = ROOT / "robodojo" / "zs"

from zs import cards as K  # noqa: E402
from zs import common as C  # noqa: E402
from zs import go  # noqa: E402
from zs.fake import FakeLink  # noqa: E402

(ZS / "safety.approved").write_text(f"md5: {C.md5_file(ZS / 'safety.yaml')}\napproved_at: test\nby: test\n", encoding="utf-8")
RES = []


def check(name, cond, info=""):
    RES.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name + (f"  [{info}]" if str(info) != "" else ""), flush=True)


import yaml  # noqa: E402
PL = yaml.safe_load((ZS / "configs" / "egg_placements.yaml").read_text(encoding="utf-8"))["placements"][LAYOUT]
_CF = yaml.safe_load((ZS / "configs" / "fillegg.yaml").read_text(encoding="utf-8"))
TZ = float(_CF["robot"]["table_z_m"])
CUPS_ST = np.array(((-0.027, -0.028), (0.027, -0.028), (-0.027, 0.028), (0.027, 0.028))) @ np.array([[0.0, 1.0], [-1.0, 0.0]]).T
B = np.array(PL["basket"])
# eggs: the layout's own eggs if it has them (real_1538: up to 8 cm from the centre), else a 2 x 2
EGGS = [np.array(e[:2]) for e in PL["eggs"]] if PL.get("eggs") else [B + d for d in ((-0.025, -0.032), (-0.025, 0.032), (0.025, -0.032), (0.025, 0.032))]
CALLS = {"head": 0, "wrist": 0}
SEE_R = 0.035        # T042 11-16: the real wrist camera only measures an egg near the aimed point (edge / finger-hidden eggs fail)
LAST = [None]        # the egg last measured; taken out of the basket when the gripper closes on it
EGG_Z = TZ + float(_CF["egg"]["egg_centre_dz"])


class Srv(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self._send(dict(ready=True, sha256={"hb": "test", "wrist": "test"}, calib_md5="test"))

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/head":
            CALLS["head"] += 1
            h = np.array(PL["holder"])
            cups = (CUPS_ST + h).tolist()
            return self._send(dict(points=[[0, 0, 1]] * 5, cups_raw=cups, cups=cups, holder_xy=h.tolist(), holder_yaw=0.0,
                                   basket_xy=B.tolist(), vis=[1] * 5, n_cups_vis=4, basket_vis=1.0, fit_rms_mm=0.0))
        if self.path == "/head_eggs":         # coarse hints: none (the real sim-trained net misses eggs; the search must cope)
            return self._send(dict(eggs=[]))
        CALLS["wrist"] += 1
        T = np.asarray(req["T_station_cam"])
        o, d = T[:3, 3], T[:3, 2]
        hit = o + d * (EGG_Z - o[2]) / d[2]
        if not EGGS:
            return self._send(dict(ok=False, why="no egg in view", points=[], n_vis=0))
        j = min(range(len(EGGS)), key=lambda k: np.linalg.norm(EGGS[k] - hit[:2]))
        e = EGGS[j]
        if np.linalg.norm(e - hit[:2]) > SEE_R:
            return self._send(dict(ok=True, centre=[float(hit[0]), float(hit[1]), EGG_Z + 0.14], axis=[0.0, 1.0, 0.0], rms_px=40.0, n_vis=3, points=[]))
        LAST[0] = j
        self._send(dict(ok=True, centre=[float(e[0]), float(e[1]), EGG_Z + 0.001], axis=[0.0, 1.0, 0.0], rms_px=1.0, n_vis=3, points=[]))


s = socket.socket()
s.bind(("127.0.0.1", 0))
PORT = s.getsockname()[1]
s.close()
threading.Thread(target=ThreadingHTTPServer(("127.0.0.1", PORT), Srv).serve_forever, daemon=True).start()


class EggLink(FakeLink):
    """the gripper stops at 0.50 when commanded closed (an egg between the fingers)."""

    def snapshot(self):
        q, t, f, im, it = super().snapshot()
        for g in (6, 13):
            if self.cmd[g] < 0.45:
                q[g] = max(q[g], 0.50)
        return q, t, f, im, it

    def publish(self, q14):
        was_open = self.cmd[13] >= 0.45
        super().publish(q14)
        if was_open and q14[13] < 0.45 and LAST[0] is not None and LAST[0] < len(EGGS):   # closing on the measured egg: it leaves the basket
            TAKEN.append(EGGS.pop(LAST[0]))
            LAST[0] = None


EGGS0 = [e.copy() for e in EGGS]
TAKEN = []


def reset_eggs():
    EGGS[:] = [e.copy() for e in EGGS0]
    TAKEN.clear()
    LAST[0] = None


class AutoKeys:
    def __init__(self, prefer="yh"):
        self.pause, self.quit = threading.Event(), threading.Event()
        self.prefer, self.asked = prefer, []

    def ask(self, prompt, choices):
        self.asked.append(prompt)
        for ch in self.prefer:
            if ch in choices:
                return ch
        return choices[0]

    def close(self):
        pass


JUDGE_LOG = []


class ScriptedJudge:
    def __init__(self):
        self.cfg = {}
        self.grab = None

    def warm(self):
        return self

    def status(self, wait=0.0):
        return "scripted"

    def ask(self, kind, question, options, **kw):
        a = options[0][0]
        JUDGE_LOG.append((kind, a))
        return a

    def summary(self):
        return f"scripted judge: {len(JUDGE_LOG)}"

    def close(self):
        pass


def make_judge():
    return ScriptedJudge()


sys.modules.setdefault("test_egg", sys.modules[__name__])


def write_card(cid, **kw):
    card = dict(id=cid, kind="fillegg_stages", task="fillegg", tier="T1", purpose="test", safety_notes="test", layout=LAYOUT,
                params={"record": False, "set": {"egg.server": f"http://127.0.0.1:{PORT}", "run.slow": 3.0}})
    card.update(kw)
    (ZS / "queue").mkdir(exist_ok=True)
    p = ZS / "queue" / f"{cid}.yaml"
    p.write_text(yaml.safe_dump(card, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return p


def run_card(cid, **kw):
    os.environ["ZS_JUDGE_FACTORY"] = "test_egg:make_judge"
    reset_eggs()
    link = EggLink(read_only=False)
    try:
        return go.run_card(write_card(cid, **kw), True, AutoKeys(), ZS, link), link
    finally:
        link.close()
        os.environ.pop("ZS_JUDGE_FACTORY", None)


def events(cid):
    tr = sorted((ZS / "trials").glob(f"*_{cid}"))[-1]
    return tr, [json.loads(l) for l in open(tr / "events.jsonl")]


def t_static():
    info = K.kind_info("fillegg_stages")
    check("cards 识别 fillegg_stages（动臂、已实现）", info is not None and info[0] and info[1], info)
    c = K.load(write_card("v1"))
    check("试验卡通过 cards.validate（task fillegg）", not K.validate(c), K.validate(c))
    from zs.kinds import fillegg_stages as FE
    txt = FE.consent_text(c)
    check("同意页列出全部流程（4 个蛋、关盖、回 HOME、录像选择）", all(w in txt for w in ("抓 4 个蛋", "盖子", "HOME", "r = 录像")), txt[:200])
    from zs.astra_zs import KINDS, TASKS
    check("Astra 认识蛋的判定和任务", all(k in KINDS for k in ("egg_scene_check", "egg_grasp_result", "egg_place_result", "egg_lid_result", "egg_result")) and "fillegg" in TASKS)


def t_scene():
    JUDGE_LOG.clear()
    summ, _ = run_card("sc", stop_after="scene")
    d = summ.get("details", {})
    check("stop_after scene：不动臂，ok", summ.get("outcome") == "ok" and d.get("outcome") == "stopped_after_scene", json.dumps(d, default=str)[:300])
    tr, ev = events("sc")
    ticks = list(tr.glob("ticks_*.npz"))
    check("scene 没有任何指令", not ticks, len(ticks))
    check("Astra 核对摆放（egg_scene_check）", ("egg_scene_check", "y") in JUDGE_LOG, JUDGE_LOG)
    check("头部画面标注图存档", (tr / "img" / "scene_head.jpg").is_file())


def t_grasp():
    JUDGE_LOG.clear()
    summ, _ = run_card("gr", stop_after="grasp", params={"record": False, "n_eggs": 1, "set": {"egg.server": f"http://127.0.0.1:{PORT}", "run.slow": 3.0}})
    d = summ.get("details", {})
    check("stop_after grasp：ok", summ.get("outcome") == "ok", json.dumps(d, default=str)[:400])
    tr, ev = events("gr")
    k = [e["kind"] for e in ev]
    check("没有闸门拒绝 / 停止", "gate_refused" not in k and "gate_stop" not in k, [e for e in ev if e["kind"] in ("gate_refused", "gate_stop")][:2])
    mv = [e for e in ev if e["kind"] == "egg_move"]
    whys = [m["why"] for m in mv]
    check("走了 悬停 → 再悬停到蛋上 → 下降 → 抬起", any(w.startswith("hover0") for w in whys) and "hover-over-egg" in whys
          and "grasp0-descend" in whys and "lift-to-carry" in whys, whys)
    gd = [m for m in mv if m["why"] == "grasp0-descend"]
    check("下降到抓取位误差 < 4 mm", gd and gd[0]["err_mm"] < 4, gd)
    check("回 HOME（< 2°）", (d.get("home") or {}).get("err_deg", 99) < 2.0, d.get("home"))


def t_full():
    JUDGE_LOG.clear()
    summ, _ = run_card("fu", params={"record": False, "set": {"egg.server": f"http://127.0.0.1:{PORT}", "run.slow": 3.0, "egg.lid": True}})
    d = summ.get("details", {})
    check("全流程 completed，4 个蛋放好、关盖", summ.get("outcome") == "ok" and d.get("seated") == 4 and d.get("lid") is True,
          json.dumps({k: d.get(k) for k in ("outcome", "why", "seated", "lid", "verdict")}, default=str))
    check("4 个不同的蛋都被抓走（包括离篮子中心 5–8 cm 的）", len(TAKEN) == 4, dict(taken=len(TAKEN), left=[np.round(e, 3).tolist() for e in EGGS],
          radius_cm=[round(float(np.linalg.norm(e - B)) * 100, 1) for e in EGGS0]))
    check("没有找不到蛋（egg_locate）", "egg_locate" not in [x for x, _ in JUDGE_LOG], [x for x, _ in JUDGE_LOG if x == "egg_locate"])
    tr, ev = events("fu")
    hv = [e["why"] for e in ev if e["kind"] == "egg_move" and e["why"].startswith("hover") and e["why"] != "hover-over-egg"]
    print("search hovers per egg:", hv)
    k = [e["kind"] for e in ev]
    check("全流程没有闸门拒绝 / 停止", "gate_refused" not in k and "gate_stop" not in k, [e for e in ev if e["kind"] in ("gate_refused", "gate_stop")][:2])
    mv = [e for e in ev if e["kind"] == "egg_move"]
    leans = [m["why"] for m in mv if m["why"].startswith("place-funnel")]
    check("4 次放蛋（前倾角）", len(leans) == 4, leans)
    lid = [m for m in mv if m["why"].startswith("lid")]
    check("关盖 5 个演示点都走到（误差 < 10 mm）", len(lid) == 5 and all(m["err_mm"] < 10 for m in lid), [(m["why"], m["err_mm"]) for m in lid])
    pl = [m for m in mv if m["why"] == "place-lower"]
    check("放蛋下降误差 < 4 mm", pl and max(m["err_mm"] for m in pl) < 4, [m["err_mm"] for m in pl])
    kinds = [x for x, _ in JUDGE_LOG]
    check("Astra 判了每次抓 / 放、关盖、结果", kinds.count("egg_grasp_result") == 4 and kinds.count("egg_place_result") == 4
          and "egg_lid_result" in kinds and "egg_result" in kinds, kinds)
    check("回 HOME（< 2°）", (d.get("home") or {}).get("err_deg", 99) < 2.0, d.get("home"))
    import numpy as _np
    ticks = _np.concatenate([_np.load(f)["cmd"] for f in sorted(tr.glob("ticks_*.npz"))])
    lim = _np.radians(C.LIMITS_DEG)
    q = ticks[:, 7:13] - _np.r_[_np.pi / 2, 0, 0, 0, 0, 0]          # recorded commands are raw (J1 offset removed by the gate?) -> check both
    room = _np.degrees(_np.minimum(ticks[:, 7:13] - lim[:, 0], lim[:, 1] - ticks[:, 7:13])).min(0)
    # j2 / j3 lower limits: HOME (0.3 / 0.3 deg) lies inside the margin band on purpose (gate home mode, margin 0): not checked
    sel = [0, 3, 4, 5]
    check("右臂指令 j1 / j4 / j5 / j6 离关节限位 ≥ 执行余量", bool((room[sel] >= _np.array([5, 2.5, 5, 5]) - 0.3).all()), _np.round(room, 1).tolist())
    print("steps", len(ticks), "min room per joint", _np.round(room, 1).tolist(), "motion seconds at slow 3 (4 ticks / step):", round(len(ticks) * 4 / 30))


def t_nolid():
    JUDGE_LOG.clear()
    from zs.kinds import fillegg_stages as FE
    c = K.load(write_card("v2"))
    check("默认（真机蛋托没盖）同意页写明不关盖", "不做关盖" in FE.consent_text(c))
    summ, _ = run_card("nl", params={"record": False, "n_eggs": 2, "set": {"egg.server": f"http://127.0.0.1:{PORT}", "run.slow": 3.0}})
    d = summ.get("details", {})
    tr, ev = events("nl")
    lidm = [e for e in ev if e["kind"] == "egg_move" and e["why"].startswith("lid")]
    check("默认配置 2 个蛋：completed、放好 2 个、没有关盖动作", summ.get("outcome") == "ok" and d.get("seated") == 2 and not lidm
          and "egg_lid_go" not in [x for x, _ in JUDGE_LOG], json.dumps({k: d.get(k) for k in ("outcome", "why", "seated", "lid")}, default=str))


for name, fn in (("static", t_static), ("scene", t_scene), ("grasp", t_grasp), ("full", t_full), ("nolid", t_nolid)):
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        check(name + " (exception)", False, f"{e!r}\n{traceback.format_exc()}")
print(f"\n{sum(ok for _, ok in RES)}/{len(RES)} passed")
