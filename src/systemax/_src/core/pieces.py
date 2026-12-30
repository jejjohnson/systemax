"""Running a model whose parameters change from one stretch of time to the next."""

from __future__ import annotations

from dataclasses import replace

import jax
from jaxtyping import Array, Float

from systemax._src.core.flow import FlowModel
from systemax._src.core.shapes import keep_precision
from systemax._src.core.types import State


def run_by_unit[S: State](
    model: FlowModel, state: S, dt: float, **values: Float[Array, "unit *#batch"]
) -> S:
    """The state after each unit of time, with some parameters given for each unit.

    The solver starts anew at each unit, so a jump of a parameter falls between
    two steps.

    Args:
        model: The model.
        state: The first state, in the shape of all it will meet.
        dt: The time step.
        **values: The parameters that change, by name, with one value for each unit
            of time along the first axis.

    Returns:
        The states, with the units along the first axis.
    """

    def unit(state: S, now: dict[str, Array]) -> tuple[S, S]:
        changed = replace(model, params=replace(model.params, **now))
        run = changed.integrate(state, 0.0, 1.0, dt)
        after = jax.tree.map(lambda leaf: leaf[-1], run.ys)
        state = keep_precision(after, state)
        return state, state

    _, states = jax.lax.scan(unit, state, values)
    return states
