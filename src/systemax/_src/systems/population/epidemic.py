"""An epidemic: people who can fall ill, people who are ill, and people who were."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax.numpy as jnp
import paramax
from jaxtyping import Array, ArrayLike, Float, Real

from systemax._src.core.flow import Flow, FlowModel
from systemax._src.core.terms import Term
from systemax._src.core.types import Params, State, as_parameter, as_stock
from systemax._src.rules.chemistry import first_order, mass_action


class EpidemicState(State):
    """Who is where, each as a share of the people who can fall ill at all.

    Args:
        well: Those who can still fall ill, S.
        ill: Those who are ill, I.
        over: Those who are over it, R.

    Examples:
        >>> import jax.numpy as jnp
        >>> from systemax.core import total
        >>> from systemax.systems import EpidemicState
        >>> state = EpidemicState(
        ...     well=jnp.array(0.75), ill=jnp.array(0.25), over=jnp.array(0.0)
        ... )
        >>> bool(total(state) == 1.0)
        True
    """

    well: Float[Array, "*batch"]
    ill: Float[Array, "*batch"]
    over: Float[Array, "*batch"]


class EpidemicParams(Params):
    """The numbers of an epidemic.

    Args:
        contact: How many people one ill person would infect in a day if all
            were well, β in 1/day. A habit and not a law: it stands for
            contacts that the model does not see.
        recovery: The rate at which the ill get over it, γ in 1/day. A measured
            curve: how long people stay ill, taken as one average, 1/γ.
        pool: Confirmed cases if everyone who can fall ill does, P in the unit
            the cases are counted in. A scale.

    Examples:
        >>> from systemax.core import frozen
        >>> from systemax.systems import EpidemicParams
        >>> params = EpidemicParams(contact=0.6, recovery=0.4)
        >>> bool(params.pool == 1.0)
        True

        A number that a fit must not move is frozen:

        >>> held = EpidemicParams(contact=0.6, recovery=frozen(0.4))
        >>> type(held.recovery).__name__
        'NonTrainable'
    """

    contact: Any = eqx.field(converter=as_parameter)
    recovery: Any = eqx.field(converter=as_parameter)
    pool: Any = eqx.field(converter=as_parameter, default=1.0)


def _infection(state: EpidemicState, params: EpidemicParams) -> Float[Array, "*batch"]:
    """Those who fall ill, β S I per day."""
    return mass_action(state.well, state.ill, params.contact)


def _recovery(state: EpidemicState, params: EpidemicParams) -> Float[Array, "*batch"]:
    """Those who get over it, γ I per day."""
    return first_order(state.ill, params.recovery)


class Epidemic(FlowModel):
    """People fall ill by meeting the ill, and get over it at a steady rate.

    dS/dt = −β S I, dI/dt = β S I − γ I, dR/dt = γ I

    with S the well, I the ill and R those who are over it. Time is in days.

    Args:
        params: The numbers β, γ and P.
        flows: Infection and recovery, unless others are given.

    Examples:
        The new cases of four weeks, from five weekly states:

        >>> import diffrax as dfx
        >>> import jax.numpy as jnp
        >>> from systemax.core import total
        >>> from systemax.systems import Epidemic, EpidemicParams
        >>> model = Epidemic(EpidemicParams(contact=0.6, recovery=0.4))
        >>> weeks = 7.0 * jnp.arange(5)
        >>> found = model.integrate(
        ...     model.start(0.01), 0.0, 28.0, 0.5, saveat=dfx.SaveAt(ts=weeks)
        ... )
        >>> model.new_cases(found.ys).shape
        (4,)

        Everybody is always somewhere:

        >>> bool(jnp.allclose(total(found.ys), 1.0))
        True

        One ill person infects 1.5 others at the start, so the illness spreads:

        >>> bool(jnp.allclose(model.reproduction_number, 1.5))
        True

    References:
        Kermack, W. O., and McKendrick, A. G. (1927). A contribution to the
        mathematical theory of epidemics. Proceedings of the Royal Society A
        115, 700-721. doi:10.1098/rspa.1927.0118
    """

    params: EpidemicParams
    flows: Term = Flow("well", "ill", _infection) + Flow("ill", "over", _recovery)

    @property
    def reproduction_number(self) -> Float[Array, "*batch"]:
        """How many people one ill person infects at the start, R₀ = β/γ."""
        params = paramax.unwrap(self.params)
        # R₀ = β / γ
        return params.contact / params.recovery

    def start(self, ill: Real[ArrayLike, "*batch"]) -> EpidemicState:
        """The first day: S = 1 − I, with nobody over it, R = 0.

        Args:
            ill: The share I of the pool that is ill.

        Returns:
            The state of the first day.
        """
        ill = as_stock(ill)
        # S = 1 − I
        well = 1 - ill
        return EpidemicState(well=well, ill=ill, over=jnp.zeros_like(ill))

    def new_cases(self, states: EpidemicState) -> Float[Array, " interval *batch"]:
        """What is observed: the confirmed cases between one time and the next.

        y_k = P (I_k + R_k − I_{k−1} − R_{k−1})

        Whoever fell ill since the last time is ill now or over it, and was
        neither then. This holds only while nobody leaves ``over``: with a flow
        out of it, the count is too low, by those who left.

        Args:
            states: The states at the times t_k along the first axis, as
                ``integrate`` saves them.

        Returns:
            The new cases y_k, one fewer than the times, in the unit of ``pool``.
        """
        params = paramax.unwrap(self.params)
        # I_k + R_k
        ever_ill = states.ill + states.over
        # ΔI_k + ΔR_k
        newly_ill = ever_ill[1:] - ever_ill[:-1]
        # y_k = P (ΔI_k + ΔR_k)
        return params.pool * newly_ill
