"""Software-only PICO input validation; output must never be treated as real demonstrations.

Inherits the real Robodojo limits (x5_vr.py) so the fake run exercises the same
HOME, VR-to-base rotations, workspaces and step limits as the real arms.
"""

_base_ = ["x5_vr.py"]
policy = dict(type="mock")
collection = dict(
    # Relative to the repo root (start_fake_stack.sh runs from there).
    storage=dict(log_dir="robodojo/data/fake_collection"),
    tasks=dict(
        _delete_=True,
        FAKE_X5_INPUT_CHECK=[("Software-only PICO dual-controller validation.", 1)],
    ),
)
