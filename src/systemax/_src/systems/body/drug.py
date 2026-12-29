"""A drug: what is still in the gut, what is in the blood, and what is gone."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax.numpy as jnp
import paramax
from jaxtyping import Array, ArrayLike

from systemax._src.core.flow import Flow, FlowModel
from systemax._src.core.terms import Term
from systemax._src.core.types import Params, State, as_parameter
from systemax._src.rules.chemistry import first_order


class DrugState(State):
    """Where the dose is, in mg for each kilogram of the person."""

    gut: Array
    blood: Array
    gone: Array


class DrugParams(Params):
    """The numbers of a drug in one person.

    Args:
        absorption: The rate at which the drug enters the blood, kₐ in 1/h. A
            measured curve: it differs between people, and with food.
        loss: The rate at which it leaves the blood, kₑ in 1/h. A measured
            curve: it holds while the liver is far from its limit.
        volume: The litres that the drug seems to spread in, for each kilogram,
            V in L/kg. A scale, which nobody could measure in the body.
    """

    absorption: Any = eqx.field(converter=as_parameter)
    loss: Any = eqx.field(converter=as_parameter)
    volume: Any = eqx.field(converter=as_parameter)


def _absorption(state: DrugState, params: DrugParams) -> Array:
    return first_order(state.gut, params.absorption)


def _loss(state: DrugState, params: DrugParams) -> Array:
    return first_order(state.blood, params.loss)


class Drug(FlowModel):
    """A swallowed dose passes from the gut to the blood, and out of it.

    dG/dt = −kₐ G, dB/dt = kₐ G − kₑ B, dX/dt = kₑ B

    with G in the gut, B in the blood and X gone. Time is in hours.

    Args:
        params: The numbers.
        flows: Absorption and loss, unless others are given.

    Examples:
        >>> import diffrax as dfx
        >>> import jax.numpy as jnp
        >>> model = Drug(DrugParams(absorption=1.5, loss=0.08, volume=0.5))
        >>> hours = jnp.array([1.0, 2.0, 12.0])
        >>> found = model.integrate(
        ...     model.start(4.0), 0.0, 12.0, 0.05, saveat=dfx.SaveAt(ts=hours)
        ... )
        >>> model.level(found.ys).shape
        (3,)

    References:
        Gibaldi, M., and Perrier, D. (1982). Pharmacokinetics, 2nd edition,
        chapter 1. Marcel Dekker, New York.
    """

    params: DrugParams
    flows: Term = Flow("gut", "blood", _absorption) + Flow("blood", "gone", _loss)

    def start(self, dose: ArrayLike) -> DrugState:
        """The moment a ``dose``, in mg/kg, is swallowed."""
        dose = jnp.asarray(dose, dtype=jnp.result_type(float))
        return DrugState(
            gut=dose, blood=jnp.zeros_like(dose), gone=jnp.zeros_like(dose)
        )

    def level(self, states: DrugState) -> Array:
        """What is observed: the concentration in the blood, B/V in mg/L."""
        return states.blood / paramax.unwrap(self.params).volume
