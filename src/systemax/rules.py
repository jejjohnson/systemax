"""Rules that several systems share, each a plain function that returns a rate."""

from __future__ import annotations

from systemax._src.rules.chemistry import first_order, mass_action


__all__ = ["first_order", "mass_action"]
