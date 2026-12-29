"""The contract: stocks, parameters, terms, flows and models."""

from __future__ import annotations

from systemax._src.core.flow import Flow, FlowModel, total
from systemax._src.core.model import Model, TermModel
from systemax._src.core.terms import (
    Compose,
    Scaled,
    Sum,
    Term,
    TermFn,
    build_diffrax_terms,
    explicit,
    implicit,
    partition,
)
from systemax._src.core.types import Params, State, as_parameter, frozen


__all__ = [
    "Compose",
    "Flow",
    "FlowModel",
    "Model",
    "Params",
    "Scaled",
    "State",
    "Sum",
    "Term",
    "TermFn",
    "TermModel",
    "as_parameter",
    "build_diffrax_terms",
    "explicit",
    "frozen",
    "implicit",
    "partition",
    "total",
]
