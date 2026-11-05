"""Software-only PICO input validation; output must never be treated as real demonstrations.

Inherits x5_vr.py (HOME, VR-to-base rotations, workspaces, tool floor, 5 deg joint
margin, 1:1 following), but relaxes the teleop safety limits for simulation only
(user, 2026-11-04): faster joint steps, no lead cap and a looser IK acceptance, so the
fake arm follows a best-effort pose instead of holding. Real arms keep the x5_vr.py
values, so the sim's J2/J3 are faster than a real arm's can be commanded to be.
"""

_base_ = ["x5_vr.py"]
policy = dict(type="mock")
collection = dict(
    # Relative to the repo root (start_fake_stack.sh runs from there).
    storage=dict(log_dir="robodojo/data/fake_collection"),
    teleop=dict(
        safety=dict(
            max_qpos_step=0.12,  # 3.6 rad/s at 30 Hz (real: 0.05, real fast: 0.08)
            max_command_lead_rad=0.0,  # the fake arm cannot be blocked (real: 0.12)
            max_position_error_m=0.08,  # upstream EVA value (real: 0.05)
            max_orientation_error_rad=0.5,  # upstream EVA 0.35 (real: 0.35)
        ),
        client=dict(workspace_anchor_tolerance_m=0.10),  # max_position_error_m + 0.02
    ),
    tasks=dict(
        _delete_=True,
        FAKE_X5_INPUT_CHECK=[("Software-only PICO dual-controller validation.", 1)],
    ),
)
