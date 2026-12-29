"""Small models of systems, built from shared rules, in JAX.

A *rule* turns amounts into a rate and knows no system. A *flow* moves that
rate from one stock to another, so nothing is lost between them. A *system*
names its stocks and flows, and says what is observed.

| Module | What it holds |
|---|---|
| `systemax.core` | the contract: `State`, `Params`, `Term`, `Flow`, `Model` |
| `systemax.rules` | the rules: `first_order`, `mass_action` |
| `systemax.systems` | the systems: `Epidemic`, `Drug` |
"""

from __future__ import annotations

from systemax.exceptions import SystemaxError, ValidationError


__version__ = "0.1.0"

__all__ = ["SystemaxError", "ValidationError", "__version__"]
