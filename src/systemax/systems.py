"""Systems: their stocks, their flows, and what is observed of them."""

from __future__ import annotations

from systemax._src.systems.body.drug import Drug, DrugParams, DrugState
from systemax._src.systems.body.training import (
    Training,
    TrainingParams,
    TrainingState,
)
from systemax._src.systems.kitchen.roast import Roast, RoastParams, RoastState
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
    "Roast",
    "RoastParams",
    "RoastState",
    "Training",
    "TrainingParams",
    "TrainingState",
]
