"""EXACT offline replay of the 'o' retrace (return_to_start) on recorded runs: old client (.bak-retrace1114) vs patched, simulated node
(target clipped to the official limits, as the hardware node does), virtual clock, real FK / clearance (Kin). No node, no motion.
  arm model 'track': measured = the clipped target after every command (perfect tracking)
  arm model 'stuck': measured never changes (blocked arm)
Also: plan_direct_home on the final pose (why direct HOME had no plan).
usage: python test/retrace_replay.py RUN_DIR [RUN_DIR ...]"""
import importlib.util, sys, threading
from pathlib import Path
import numpy as np

D = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(D))


def load(name, path):
    from importlib.machinery import SourceFileLoader  # the backup's .bak suffix is not a known source suffix
    spec = importlib.util.spec_from_file_location(name, path, loader=SourceFileLoader(name, str(path)))
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)
    return m


NEW = load("new_b0", D / "exact_b0_rollout.py")
OLD = load("old_b0", D / "exact_b0_rollout.py.bak-retrace1114")
from examples.hardware.arx_x5.robot import ARX_X5_ARM_JOINT_LIMITS as LIM  # noqa: E402


class Hang(Exception):
    pass


class FakeTime:
    def __init__(self, cap):
        self.t, self.cap = 0.0, cap

    def monotonic(self):
        return self.t

    def time(self):
        return self.t

    def sleep(self, s):
        self.t += max(0.0, s)
        if self.t > self.cap:
            raise Hang(f"still looping after {self.cap:.0f} s virtual")


class Node:
    STALL_HANG_S = 60.0  # the command unchanged this long (virtual) = the old hang

    def __init__(self, q, model, clock):
        self.q, self.model, self.n, self.clock = np.asarray(q, np.float64).copy(), model, 0, clock
        self.last_cmd, self.t_change = None, 0.0

    def snapshot(self):
        return self.q.copy(), None, None, None, None

    def publish(self, cmd):
        self.n += 1
        c = np.asarray(cmd, np.float64)
        if self.last_cmd is None or not np.allclose(c, self.last_cmd, atol=1e-9, rtol=0):
            self.last_cmd, self.t_change = c.copy(), self.clock.t
        elif self.clock.t - self.t_change > self.STALL_HANG_S:
            raise Hang(f"command unchanged for {self.STALL_HANG_S:.0f} s virtual (loops forever)")
        if self.model == "track":
            t = np.asarray(cmd, np.float64).copy()
            for idx in NEW.ARM_JOINTS:
                t[idx] = np.clip(t[idx], LIM[:, 0], LIM[:, 1])
            self.q = t


class Keys:
    def __init__(self):
        self.pause, self.quit = threading.Event(), threading.Event()

    def ask(self, prompt, choices):
        return "o"


class Run:
    def __init__(self):
        self.ev = []

    def event(self, kind, **f):
        self.ev.append((kind, f))


def replay(mod, kin, path, start, q, model):
    ft = FakeTime(cap=60 + 3 * len(path))
    mod.time = ft
    node, run = Node(q, model, ft), Run()
    back = mod.TickFilter(LIM, 0.0, 0.3 / mod.PUBLISH_HZ)
    try:
        ok = mod.return_to_start(node, kin, back, Keys(), [p.copy() for p in path], start.copy(), run)
        end = [f for k, f in run.ev if k == "return_end"]
        st = end[-1] if end else {}
        r = f"returned {ok}, status {st.get('status')}"
        if st.get("status") == "no_progress":
            j = st["joint"]
            r += f" at waypoint {st['waypoint'] + 1}/{st['of']} joint {j} goal {st['goal'][j]:.6f} cmd {st['cmd'][j]:.6f}"
        if st.get("status") == "done":
            r += f", {st['error_deg']:.2f} deg from start"
        if st.get("status") == "clearance":
            r += f" {st['why']}"
    except Hang as e:
        r = f"HANG: {e}"
    js = np.r_[NEW.ARM_JOINTS[0], NEW.ARM_JOINTS[1]]
    clip = [f.get("clipped_to_limits") for k, f in run.ev if k == "return_start"]
    return f"{r}; virtual {ft.t:.0f} s, {node.n} commands, clipped waypoints {clip[0] if clip else 'n/a'}," \
           f" end {np.degrees(np.abs(node.q[js] - start[js]).max()):.1f} deg from start"


kin = NEW.Kin(str(NEW.HERE / "configs" / "x5_vr.py"))
for rd in sys.argv[1:]:
    rd = Path(rd)
    path, start = NEW.load_path(rd)
    files = sorted((rd / "blocks").glob("[0-9][0-9][0-9][0-9].npz"))
    q = np.asarray(np.load(files[-1])["measured"].reshape(-1, 14)[-1], np.float64)
    P = np.array(path)
    over = [(int(i % 7), float(P[:, i].max() - LIM[i % 7, 1])) for i in list(range(6)) + list(range(7, 13)) if P[:, i].max() > LIM[i % 7, 1]]
    under = [(int(i % 7), float(LIM[i % 7, 0] - P[:, i].min())) for i in list(range(6)) + list(range(7, 13)) if P[:, i].min() < LIM[i % 7, 0]]
    print(f"== {rd.name}: {len(path)} sent rows; joints sent past a limit (joint, rad over): hi {over} lo {under};"
          f" final left J4 {q[3]:.6f} (limit {LIM[3, 1]:.6f})", flush=True)
    for model in ("track", "stuck"):
        for name, mod in (("old", OLD), ("new", NEW)):
            print(f"  {model:5s} {name}: {replay(mod, kin, path, start, q, model)}", flush=True)
    now = NEW.pose_metrics(kin, q)[0]
    plan = NEW.plan_direct_home(kin, q, NEW.home_pose(), 0.3 / NEW.PUBLISH_HZ)
    print(f"  direct HOME plan from the final pose: {None if plan is None else plan[0]}; now link/grip/lowz cm {(now * 100).round(1)},"
          f" clearance min_z {kin.clearance.min_z_m}", flush=True)
