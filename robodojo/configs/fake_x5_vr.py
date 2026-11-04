"""Software-only PICO input validation; output must never be treated as real demonstrations.

Inherits x5_vr.py (HOME, VR-to-base rotations, workspaces, 5 deg joint margin), but
relaxes the teleop safety limits for simulation only (user, 2026-11-04): faster joint
steps and a looser IK acceptance, so the fake arm follows a best-effort pose instead of
holding. Real arms keep the x5_vr.py values.
"""

_base_ = ["x5_vr.py"]
policy = dict(type="mock")
collection = dict(
    # Relative to the repo root (start_fake_stack.sh runs from there).
    storage=dict(log_dir="robodojo/data/fake_collection"),
    teleop=dict(
        safety=dict(
            max_qpos_step=0.03,  # r4 value, about 0.9 rad/s at 30 Hz (real: 0.01)
            max_position_error_m=0.08,  # upstream EVA value (real: 0.03)
            max_orientation_error_rad=0.5,  # upstream EVA 0.35 (real: 0.20)
            ik_limit_tolerance_rad=3.141592653589793,  # project any overshoot (real: 0.02)
        ),
        client=dict(workspace_anchor_tolerance_m=0.10),  # max_position_error_m + 0.02
    ),
    tasks=dict(
        _delete_=True,
        FAKE_X5_INPUT_CHECK=[("Software-only PICO dual-controller validation.", 1)],
    ),
)
