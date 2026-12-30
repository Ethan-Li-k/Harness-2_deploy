"""S4-S6 by the scripted KPNet insertion ("脚本 + KPNet"): a fixed approach -> align -> insert -> release script driven by
KPNet measurements, the alternative to the Astra executor.
  * real world, left hand: kp_insert.py (the chain that seated the charger on 11-11 / 11-12), as auto_run.body;
  * real world, right hand (T026): kp_insert_arm.py --arm right, the same script with the hand bound by --arm: right
    wrist KPNet instance (26532), right calibration, run/kp_strip_right.json, the right-hand target of this world
    (mirror_run.yaml target_shift_real_mm + target_socket, World.target_shift_mm);
  * mirror world (pipeline.l2r_mode: mirror_world, T020 fallback): kp_insert.py through mirror_exec, as mirror_run.body.
Command: --auto --tilt straight --stop-after insert ... in a subprocess; the operator answers its insertion question
(y seated / p press 2 mm / r lift and retry / n not in) and its end question (open the gripper and go home)."""
from __future__ import annotations

import os
from pathlib import Path

from pipeline.components import InsertExecutor
from pipeline.core import FAILED, OK, StageResult

KOPTS = ["--auto", "--tilt", "straight", "--stop-after", "insert", "--strip-max-age-min", "100000", "--no-grip-check"]


def _newest(d: Path) -> Path | None:
    ds = sorted(p for p in d.glob("[0-9]*_[0-9]*") if p.is_dir())
    return ds[-1] if ds else None


class KpInsertScripted(InsertExecutor):
    """components.insert: impl kp_insert, extra_args (list, appended to the kp_insert command)."""

    def __init__(self, spec):
        self.extra = [str(x) for x in (spec.take("extra_args", []) or [])]
        spec.done()

    def preflight(self) -> list[str]:
        import real_run as rr
        f = rr.HERE / "kp_insert_arm.py"
        return [] if f.is_file() else [f"缺 {f}（右手脚本插入，T026）"]

    def run(self, rc, world, arm: int = 0) -> StageResult:
        import real_run as rr
        rc.mark_external()
        rb = rr.robot() or {}
        kopts = list(KOPTS)
        # the giving arm (the other one): if it is not home / not open yet, the script first sends it home
        if world.name == "real":
            g_err, g_grip = (rb.get("right_err", 999.0), rb.get("grip_r", 0.0)) if arm == 0 else \
                (rb.get("left_err", 999.0), rb.get("grip_l", 0.0))
        else:                                               # mirror world: its right arm is the real left one
            g_err, g_grip = rb.get("left_err", 999.0), rb.get("grip_l", 0.0)
        if g_err > rr.HOME_TOL or g_grip < 0.9:
            kopts.append("--right-away")                    # kp_insert_arm: alias --giver-away (the other arm)
        if world.name == "real" and arm == 0:
            data = rr.HERE / "data" / "kp_insert"
            cmd = [rr.PY, rr.KPI, *kopts, *self.extra, *rr.KP_OPTS]
            what = "KP（真实世界，左手插，kp_insert.py）"
        elif world.name == "real":
            data = rr.HERE / "data" / "kp_insert"
            kopts += ["--arm", "right", "--url", rc.kp_url(world, arm),
                      "--target-shift-mm", *[f"{v:g}" for v in world.target_shift_mm(arm)]]
            cmd = [rr.PY, rr.HERE / "kp_insert_arm.py", *kopts, *self.extra, *rr.KP_OPTS]
            what = "KP（真实世界，右手插，kp_insert_arm.py）"
        else:
            import mirror_exec as mx
            data = mx.DATA / "data" / "kp_insert"
            kopts += ["--target-shift-mm", *[f"{v:g}" for v in world.target_shift_mm(arm)]]
            cmd = [rr.PY, rr.HERE / "mirror_exec.py", "kp", *kopts, *self.extra, *rr.KP_OPTS]
            what = "KP（镜像世界）"
        rc.log("kp_insert_cmd", cmd=[str(c) for c in cmd], world=world.name, arm=arm)
        before = _newest(data)
        # T029: the script's questions (seated? press / retry, open and go home ...) go to the Astra referee when the
        # framework has one (ROBODOJO_JUDGE for the subprocess); the operator keys inside kp_insert work as before
        judge = getattr(rc, "judge", None)
        env = judge.child_env("kp") if judge is not None else {}
        old = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        try:
            code = rr.run(cmd, what)
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        d = _newest(data)
        d = d if d != before else None
        ev = rr.events(d) if d else []
        last = lambda kind: next((e for e in reversed(ev) if e.get("kind") == kind), None)  # noqa: E731
        verdict, endq, home = last("verdict"), last("end_question"), last("home_requested")
        kp_result = (last("end") or {}).get("result", f"rc {code}")
        rc.success = None if verdict is None else bool(verdict.get("inserted"))
        rc.home_hint = "y" if home is not None else (endq.get("answer") if endq is not None else None)
        info = dict(dir=str(d) if d else None, kp_result=kp_result, inserted=rc.success, exit_code=code, home=rc.home_hint)
        if verdict is None and code != 0:
            return StageResult(FAILED, info, f"kp_insert 中途结束（{kp_result}）")
        return StageResult(OK, info, f"{kp_result}，{'插好了' if rc.success else '没插进' if rc.success is False else '没到插入判断'}")
