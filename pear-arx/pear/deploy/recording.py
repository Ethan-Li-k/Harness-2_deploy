"""Wire identifiers and serialization shared by cloud archives and station uploads."""

import hashlib
import json
import re

TASK_HEADER = "X-Pear-Task-ID"
ATTEMPT_HEADER = "X-Pear-Attempt-ID"
SESSION_HEADER = "X-Pear-Session-ID"


def reject_nonfinite(value):
    raise ValueError(f"Non-finite JSON number: {value}")


def read_json(value):
    return json.loads(value, parse_constant=reject_nonfinite)


def checked_id(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", value):
        raise ValueError("Invalid recording identifier")
    return value


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def digest(value) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()
