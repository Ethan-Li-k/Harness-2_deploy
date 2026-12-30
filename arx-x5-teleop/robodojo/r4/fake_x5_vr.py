"""Software-only PICO input validation; output must never be treated as real demonstrations."""
_base_ = ["bounded_x5_vr.py"]
policy = dict(type="mock")
collection = dict(
    storage=dict(log_dir="../fake_collection"),
    tasks=dict(_delete_=True, FAKE_X5_INPUT_CHECK=[("Software-only PICO dual-controller validation.", 1)]),
)
