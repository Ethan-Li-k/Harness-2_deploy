"""Read-only preflight. Does not acquire control."""

import argparse
import json

from .runtime.real.execution import audit
from .runtime.real.gui import GuiReader


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gui", required=True)
    s = GuiReader(p.parse_args().gui).snapshot()
    print(
        json.dumps({arm: audit(s, arm) for arm in ("left_arm", "right_arm")}, indent=2)
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
