"""CLI forwarding shim: `python3 -m galbot_rua.bench4.robocoliseum_server` -> `galbot_rua.adapters.robocoliseum.server`."""
from __future__ import annotations

from ..adapters.robocoliseum.server import *  # noqa: F401,F403
from ..adapters.robocoliseum.server import main

if __name__ == "__main__":
    raise SystemExit(main())
