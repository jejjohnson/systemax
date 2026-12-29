"""A drug: what is still in the gut, what is in the blood, and what is gone."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax.numpy as jnp
import paramax
from jaxtyping import Array, ArrayLike, Float, Real

from systemax._src.core.flow import Flow, FlowModel
from systemax._src.core.terms import Term
from systemax._src.core.types import Params, State, as_parameter, as_stock
from systemax._src.rules.chemistry import first_order


class DrugState(State):
    """Where the dose is, in mg for each kilogram of the person.

    Args:
        gut: What is still in the gut, G in mg/kg.
        blood: What is in the blood, B in mg/kg.
        gone: What has left the blood, X in mg/kg.

    Examples:
        >>> import jax.numpy as jnp
        >>> from systemax.core import total
        >>> from systemax.systems import DrugState
        >>> state = DrugState(
        ...     gut=jnp.array(3.0), blood=jnp.array(1.0), gone=jnp.array(0.0)
        ... )
        >>> bool(total(state) == 4.0)
        True
    """

    gut: Float[Array, "*batch"]
    blood: Float[Array, "*batch"]
    gone: Float[Array, "*batch"]


class DrugParams(Params):
    """The numbers of a drug in one person.

    Args:
        absorption: The rate at which the drug enters the blood, k_a in 1/h. A
            measured curve: it differs between people, and with food.
        loss: The rate at which it leaves the blood, k_e in 1/h. A measured
            curve: it holds while the liver is far from its limit.
        volume: The litres that the drug seems to spread in, for each kilogram,
            V in L/kg. A scale, which nobody could measure in the body.

    Examples:
        >>> from systemax.core import frozen
        >>> from systemax.systems import DrugParams
        >>> params = DrugParams(absorption=1.5, loss=0.08, volume=0.5)
        >>> params.loss.shape
        ()

        A number that a fit must not move is frozen:

        >>> held = DrugParams(absorption=1.5, loss=0.08, volume=frozen(0.5))
        >>> type(held.volume).__name__
        'NonTrainable'
    """

    absorption: Any = eqx.field(converter=as_parameter)
    loss: Any = eqx.field(converter=as_parameter)
    volume: Any = eqx.field(converter=as_parameter)


def _absorption(state: DrugState, params: DrugParams) -> Float[Array, "*batch"]:
    """What enters the blood, k_a G in mg/kg per hour."""
    return first_order(state.gut, params.absorption)


def _loss(state: DrugState, params: DrugParams) -> Float[Array, "*batch"]:
    """What leaves the blood, k_e B in mg/kg per hour."""
    return first_order(state.blood, params.loss)


class Drug(FlowModel):
    """A swallowed dose passes from the gut to the blood, and out of it.

    dG/dt = −k_a G, dB/dt = k_a G − k_e B, dX/dt = k_e B

    with G in the gut, B in the blood and X gone. Time is in hours.

    Args:
        params: The numbers k_a, k_e and V.
        flows: Absorption and loss, unless others are given.

    Examples:
        The level in the blood at three times after a dose of 4 mg/kg:

        >>> import diffrax as dfx
        >>> import jax.numpy as jnp
        >>> from systemax.core import total
        >>> from systemax.systems import Drug, DrugParams
        >>> model = Drug(DrugParams(absorption=1.5, loss=0.08, volume=0.5))
        >>> dose = model.start(4.0)
        >>> hours = jnp.array([1.0, 2.0, 12.0])
        >>> found = model.integrate(
        ...     dose, 0.0, 12.0, 0.05, saveat=dfx.SaveAt(ts=hours)
        ... )
        >>> model.level(found.ys).shape
        (3,)

        The dose is always somewhere:

        >>> bool(jnp.allclose(total(found.ys), 4.0))
        True

        At the moment it is swallowed, nothing is in the blood:

        >>> bool(model.level(dose) == 0.0)
        True

    References:
        Gibaldi, M., and Perrier, D. (1982). Pharmacokinetics, 2nd edition,
        chapter 1. Marcel Dekker, New York.
    """

    params: DrugParams
    flows: Term = Flow("gut", "blood", _absorption) + Flow("blood", "gone", _loss)

    def start(self, dose: Real[ArrayLike, "*batch"]) -> DrugState:
        """The moment a dose is swallowed: G = D, B = X = 0.

        Args:
            dose: The dose D, in mg/kg.

        Returns:
            The state with all of the dose in the gut.
        """
        dose = as_stock(dose)
        return DrugState(
            gut=dose, blood=jnp.zeros_like(dose), gone=jnp.zeros_like(dose)
        )

    def level(self, states: DrugState) -> Float[Array, "*batch"]:
        """What is observed: the concentration in the blood, y = B/V.

        Args:
            states: The state of one time, or of many along the first axis.

        Returns:
            The concentration y, in mg/L.
        """
        params = paramax.unwrap(self.params)
        # y = B / V
        return states.blood / params.volume
