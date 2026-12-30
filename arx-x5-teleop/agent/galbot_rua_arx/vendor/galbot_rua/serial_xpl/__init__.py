"""Read-only facade exposing the frozen `release/galbot-rua-xpolicylab` (`f72371d`) RoboDojo Serial stack.

Hard Invariant:
  The underlying modules (`driver.py`, `model_client.py`, `prompts/guidance.md`,
  `runtime/robodojo.py`, `runtime/robodojo_xpl_rgb.py`, `runtime/sandbox.py`)
  are kept byte-identical to `release/galbot-rua-xpolicylab` (`f72371d`) so that
  RoboDojo Serial reproduces the exact official 95.54% evaluation behavior.
"""
from __future__ import annotations

from .. import driver, model_client
from ..driver import run_direct_episode

__all__ = ["driver", "model_client", "run_direct_episode"]
