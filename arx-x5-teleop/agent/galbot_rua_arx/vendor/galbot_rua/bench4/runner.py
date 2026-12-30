"""CLI forwarding shim: `python3 -m galbot_rua.bench4.runner` -> `galbot_rua.eval.runner`."""
from __future__ import annotations

from ..eval.runner import *  # noqa: F401,F403
from ..eval.runner import main

if __name__ == "__main__":
    raise SystemExit(main())
