"""Rules that several systems share, each a plain function that returns a rate."""

from __future__ import annotations

from systemax._src.rules.chemistry import arrhenius, first_order, mass_action
from systemax._src.rules.operations import limited
from systemax._src.rules.physics import exchange


__all__ = ["arrhenius", "exchange", "first_order", "limited", "mass_action"]
