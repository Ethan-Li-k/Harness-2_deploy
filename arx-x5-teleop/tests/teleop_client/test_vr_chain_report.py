from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import vr_chain_report as report  # noqa: E402

from teleop_client.vr import diag_log  # noqa: E402


def _write_run(directory: Path) -> None:
    rng = np.random.default_rng(0)
    raw = diag_log.RawFrameLog(str(directory), "left")
    t = 100.0
    for k in range(400):
        t += 1 / 85
        raw.write(t, k, t * 1000, SimpleNamespace(
            pose=SimpleNamespace(position=np.array([0, 1.0, 0]) + rng.normal(0, 3e-4, 3),
                                 orientation_xyzw=Rotation.from_rotvec(rng.normal(0, 3e-3, 3)).as_quat()),
            valid=True, grip_engaged=True, trigger=0.0))
    raw.close()
    arm = diag_log.ArmLog(str(directory), "left_arm")
    base = np.radians([60, 100, 90, -40, 5, 20])
    for k in range(240):
        stages = {}
        ik = base + 0.05 * np.sin(k / 20) + rng.normal(0, 0.004, 6)
        stages["ik"] = ik
        stages["proj"] = ik
        stages["cand"] = 0.5 * ik + 0.5 * base
        stages["act"] = stages["cand"]
        stages["meas"] = stages["act"] + 0.001
        stages["act"][3] = np.radians(-85.0) if k > 120 else stages["act"][3]   # J4 sits at its command limit
        arm.write(100.0 + k / 30, True, k % 50 != 0, False, 1.0 if k < 120 else 0.0, "left_arm held: IK position error 0.0812 m" if k % 50 == 0 else "", stages)
    arm.close()


def test_report_runs_on_a_chain_directory_and_names_the_sections(tmp_path, capsys) -> None:
    _write_run(tmp_path)
    sys.argv = ["vr_chain_report", str(tmp_path), "--min-seconds", "1"]
    report.main()
    out = capsys.readouterr().out
    assert "1 PICO" in out and "rate 85 Hz" in out and "3 ARM" in out
    assert "-- approach" in out and "-- align" in out and "READING" in out
    assert "J4 at its limit" in out                                  # the pinned wrist joint is picked up
    assert "held ticks" in out and "IK position error N m" in out   # holds are counted and normalised


def test_loader_skips_the_clock_comment_and_a_torn_last_line(tmp_path) -> None:
    path = tmp_path / "x.csv"
    path.write_text("# mono0=1 wall0=2\nt,a\n1,2\n3,4\n5\n")
    data = report.load(path)
    assert list(data["t"]) == [1.0, 3.0] and list(data["a"]) == [2.0, 4.0]
