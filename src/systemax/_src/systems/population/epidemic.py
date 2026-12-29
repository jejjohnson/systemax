"""An epidemic: people who can fall ill, people who are ill, and people who were."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax.numpy as jnp
import paramax
from jaxtyping import Array, ArrayLike

from systemax._src.core.flow import Flow, FlowModel
from systemax._src.core.terms import Term
from systemax._src.core.types import Params, State, as_parameter
from systemax._src.rules.chemistry import first_order, mass_action


class EpidemicState(State):
    """Who is where, each as a share of the people who can fall ill at all."""

    well: Array
    ill: Array
    over: Array


class EpidemicParams(Params):
    """The numbers of an epidemic.

    Args:
        contact: How many people one ill person would infect in a day if all
            were well, β in 1/day. A habit and not a law: it stands for
            contacts that the model does not see.
        recovery: The rate at which the ill get over it, γ in 1/day. A measured
            curve: how long people stay ill, taken as one average, 1/γ.
        pool: Confirmed cases if everyone who can fall ill does, in the unit
            the cases are counted in. A scale.
    """

    contact: Any = eqx.field(converter=as_parameter)
    recovery: Any = eqx.field(converter=as_parameter)
    pool: Any = eqx.field(converter=as_parameter, default=1.0)


def _infection(state: EpidemicState, params: EpidemicParams) -> Array:
    return mass_action(state.well, state.ill, params.contact)


def _recovery(state: EpidemicState, params: EpidemicParams) -> Array:
    return first_order(state.ill, params.recovery)


class Epidemic(FlowModel):
    """People fall ill by meeting the ill, and get over it at a steady rate.

    dS/dt = −β S I, dI/dt = β S I − γ I, dR/dt = γ I

    with S the well, I the ill and R those who are over it. Time is in days.

    Args:
        params: The numbers.
        flows: Infection and recovery, unless others are given.

    Examples:
        >>> import diffrax as dfx
        >>> import jax.numpy as jnp
        >>> model = Epidemic(EpidemicParams(contact=0.6, recovery=0.4))
        >>> round(model.reproduction_number.item(), 6)
        1.5
        >>> weeks = 7.0 * jnp.arange(5)
        >>> found = model.integrate(
        ...     model.start(0.01), 0.0, 28.0, 0.5, saveat=dfx.SaveAt(ts=weeks)
        ... )
        >>> model.new_cases(found.ys).shape
        (4,)

    References:
        Kermack, W. O., and McKendrick, A. G. (1927). A contribution to the
        mathematical theory of epidemics. Proceedings of the Royal Society A
        115, 700-721. doi:10.1098/rspa.1927.0118
    """

    params: EpidemicParams
    flows: Term = Flow("well", "ill", _infection) + Flow("ill", "over", _recovery)

    @property
    def reproduction_number(self) -> Array:
        """How many people one ill person infects at the start, R₀ = β/γ."""
        params = paramax.unwrap(self.params)
        return params.contact / params.recovery

    def start(self, ill: ArrayLike) -> EpidemicState:
        """The first day, with a share ``ill`` of the pool ill and nobody over it."""
        ill = jnp.asarray(ill, dtype=jnp.result_type(float))
        return EpidemicState(well=1 - ill, ill=ill, over=jnp.zeros_like(ill))

    def new_cases(self, states: EpidemicState) -> Array:
        """What is observed: the confirmed cases between one time and the next.

        Whoever fell ill since the last time is ill now or over it, and was
        neither then. This holds only while nobody leaves ``over``: with a flow
        out of it, the count is too low, by those who left.

        Args:
            states: The states along the first axis, as ``integrate`` saves them.

        Returns:
            The new cases, one fewer than the times, in the unit of ``pool``.
        """
        ever = states.ill + states.over
        return paramax.unwrap(self.params).pool * (ever[1:] - ever[:-1])
