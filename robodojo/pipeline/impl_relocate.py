"""Same-side stage R by T021's relocate.py (lift -> straight horizontal carry -> put down at the configured spot,
yaw kept -> open -> lift -> that arm home), parameters in configs/sameside_run.yaml. A learned R (the simulator's
s13s relocate_charger stage) would be another Relocator.

The command is sameside_run.relocate()'s, except that the S1 record is marked as mirrored only when it really is: in
the real-world mode (T023) the left hand's S1 runs in the real world, sameside_run always ran it mirrored."""
from __future__ import annotations

from pipeline.components import Relocator
from pipeline.core import OK, FAILED, StageResult


class RelocateScript(Relocator):
    """components.relocate: impl relocate_script (no own keys; see configs/sameside_run.yaml)."""

    def __init__(self, spec):
        spec.done()

    def run(self, rc, side, s1_dir, s1_mirrored) -> StageResult:
        import real_run as rr
        import sameside_run as ss
        sc = ss.scfg()
        to = sc["place_right_side_xy_m"] if side == "left" else sc["place_left_side_xy_m"]
        cmd = [rr.PY, ss.HERE / "relocate.py", "--arm", side, "--to", f"{to[0]:g}", f"{to[1]:g}",
               "--place-up-mm", f"{sc['place_up_mm']:g}", "--carry-up-m", f"{sc['carry_up_m']:g}",
               "--lin-vel", f"{sc['lin_vel']:g}", "--max-vel", f"{sc['max_vel']:g}", "--contact-mm", f"{sc['contact_mm']:g}",
               "--release-lift-mm", f"{sc['release_lift_mm']:g}"]
        if s1_dir is not None:
            cmd += ["--rollout", str(s1_dir)] + (["--rollout-mirror"] if s1_mirrored else [])
        code = rr.run(cmd, f"搬运放下（{'左' if side == 'left' else '右'}手 -> x {to[0]:.2f} / y {to[1]:+.2f}）")
        info = dict(exit_code=code, to_xy_m=to, s1_dir=str(s1_dir) if s1_dir else None, s1_mirrored=s1_mirrored, cmd=[str(c) for c in cmd])
        return StageResult(OK if code == 0 else FAILED, info, "" if code == 0 else f"relocate.py 退出码 {code}")
