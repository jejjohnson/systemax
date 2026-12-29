"""Systems: their stocks, their flows, and what is observed of them."""

from __future__ import annotations

from systemax._src.systems.body.drug import Drug, DrugParams, DrugState
from systemax._src.systems.population.epidemic import (
    Epidemic,
    EpidemicParams,
    EpidemicState,
)


__all__ = [
    "Drug",
    "DrugParams",
    "DrugState",
    "Epidemic",
    "EpidemicParams",
    "EpidemicState",
]
