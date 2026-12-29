"""A roast: heat that works its way from the oven to the centre, and a crust."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax.numpy as jnp
import paramax
from jaxtyping import Array, ArrayLike

from systemax._src.core.flow import Flow, FlowModel
from systemax._src.core.terms import Term
from systemax._src.core.types import Params, State, as_parameter
from systemax._src.rules.chemistry import arrhenius, first_order
from systemax._src.rules.physics import exchange


# --- where a ball is cut into three, as shares of its radius ---
# These two cuts were chosen so that three zones follow the exact solution: the
# minute the centre is done is within 4 % of it with an oven's air around the
# food, and within 6 % with none in the way, in the ovens of `test_three_zones_follow_the_exact_ball`.
_INNER_CUT = 0.3
_OUTER_CUT = 0.75

# the share of the ball in each zone, r₂³ − r₁³
_CENTRE_SHARE = _INNER_CUT**3
_MIDDLE_SHARE = _OUTER_CUT**3 - _INNER_CUT**3
_CRUST_SHARE = 1.0 - _OUTER_CUT**3


def _mean_radius(inner: float, outer: float) -> float:
    # ∫ r³ dr / ∫ r² dr
    return 0.75 * (outer**4 - inner**4) / (outer**3 - inner**3)


# where each zone's temperature is read; the first is the centre itself
_MIDDLE_RADIUS = _mean_radius(_INNER_CUT, _OUTER_CUT)
_CRUST_RADIUS = _mean_radius(_OUTER_CUT, 1.0)


class RoastState(State):
    """Where the heat is, and how much of the surface is still raw.

    Each zone's heat is its temperature times its share of the piece, in K, so
    the three add up to the average temperature of the food.
    """

    centre: Array
    middle: Array
    crust: Array
    oven: Array
    raw: Array
    brown: Array


class RoastParams(Params):
    """The numbers of a round piece of food in an oven.

    Args:
        radius: Half the thickness of the piece, L in m. A scale.
        spread: How fast heat spreads through the food, its diffusivity α in
            m²/s. A measured curve: about 1.3e-7 for meat, which is mostly
            water, and it drifts as the food cooks.
        transfer: How fast heat crosses from the air to the surface, u in m/s,
            as a transfer velocity does at the sea surface: h/(ρ c). A habit: it
            stands for the fan, the tin and the glow of the walls. With
            ``jnp.inf`` the surface is as hot as the oven at once.
        oven: The temperature of the oven, in K. A setting.
        browning: The browning constant with no barrier in the way, A in 1/s. A
            measured curve, fitted to one recipe.
        barrier: The energy that browning needs, Eₐ in J/mol. A measured curve,
            fitted together with ``browning``.
    """

    radius: Any = eqx.field(converter=as_parameter)
    spread: Any = eqx.field(converter=as_parameter)
    transfer: Any = eqx.field(converter=as_parameter)
    oven: Any = eqx.field(converter=as_parameter)
    browning: Any = eqx.field(converter=as_parameter, default=1.0)
    barrier: Any = eqx.field(converter=as_parameter, default=50000.0)


def _conductance(params: RoastParams, area: float, distance: float) -> Array:
    # k = 3 α a² / (L² Δ), for a sphere of radius a L and a distance Δ L
    return 3.0 * params.spread * area / (distance * params.radius**2)


def _crust_to_middle(state: RoastState, params: RoastParams) -> Array:
    constant = _conductance(params, _OUTER_CUT**2, _CRUST_RADIUS - _MIDDLE_RADIUS)
    return exchange(state.crust / _CRUST_SHARE, state.middle / _MIDDLE_SHARE, constant)


def _middle_to_centre(state: RoastState, params: RoastParams) -> Array:
    constant = _conductance(params, _INNER_CUT**2, _MIDDLE_RADIUS)
    return exchange(
        state.middle / _MIDDLE_SHARE, state.centre / _CENTRE_SHARE, constant
    )


def _resistances(params: RoastParams) -> tuple[Array, Array]:
    # in s/m: the air's, 1/u, and that of the outer part of the crust, Δ L / α
    air = 1.0 / params.transfer
    food = (1.0 - _CRUST_RADIUS) * params.radius / params.spread
    return air, food


def _oven_to_crust(state: RoastState, params: RoastParams) -> Array:
    air, food = _resistances(params)
    # k = 3 / (L (1/u + Δ L / α)), the two resistances in series
    constant = 3.0 / (params.radius * (air + food))
    return exchange(params.oven, state.crust / _CRUST_SHARE, constant)


def _surface(state: RoastState, params: RoastParams) -> Array:
    # the temperature at which both resistances pass the same heat
    air, food = _resistances(params)
    crust = state.crust / _CRUST_SHARE
    return crust + (params.oven - crust) * food / (air + food)


def _browning(state: RoastState, params: RoastParams) -> Array:
    constant = arrhenius(_surface(state, params), params.browning, params.barrier)
    return first_order(state.raw, constant)


class Roast(FlowModel):
    """Heat enters a round piece of food, reaches its centre, and browns its crust.

    d(vᵢ Tᵢ)/dt = kᵢ₊ (Tᵢ₊₁ − Tᵢ) − kᵢ₋ (Tᵢ − Tᵢ₋₁), dP/dt = −k(Tₛ) P

    for three zones of temperature Tᵢ, each a share vᵢ of the piece, the oven
    outside the last, a surface at Tₛ, and P the share of it still raw. The
    stock ``oven`` counts the heat the oven has gained, so it falls below zero.
    Time is in seconds.

    The food dries nowhere in this model, so a wet surface, which stays near
    100 °C in a real oven, gets too hot and too brown here.

    Args:
        params: The numbers.
        flows: Three steps of heat and the browning, unless others are given.

    Examples:
        >>> import diffrax as dfx
        >>> import jax.numpy as jnp
        >>> params = RoastParams(
        ...     radius=0.05, spread=1.3e-7, transfer=6e-6, oven=453.15
        ... )
        >>> model = Roast(params)
        >>> hours = 3600.0 * jnp.arange(3)
        >>> found = model.integrate(
        ...     model.start(278.15), 0.0, 7200.0, 60.0, saveat=dfx.SaveAt(ts=hours)
        ... )
        >>> [round(value - 273.15) for value in model.centre(found.ys).tolist()]
        [5, 65, 128]

    References:
        Carslaw, H. S., and Jaeger, J. C. (1959). Conduction of Heat in Solids,
        2nd edition, chapter 9. Oxford University Press.
        Purlis, E., and Salvadori, V. O. (2009). Modelling the browning of bread
        during baking. Food Research International 42, 865-870.
        doi:10.1016/j.foodres.2009.03.007
    """

    params: RoastParams
    flows: Term = (
        Flow("oven", "crust", _oven_to_crust)
        + Flow("crust", "middle", _crust_to_middle)
        + Flow("middle", "centre", _middle_to_centre)
        + Flow("raw", "brown", _browning)
    )

    def start(self, temperature: ArrayLike) -> RoastState:
        """The moment the food goes in, at one ``temperature`` throughout, in K."""
        temperature = jnp.asarray(temperature, dtype=jnp.result_type(float))
        return RoastState(
            centre=_CENTRE_SHARE * temperature,
            middle=_MIDDLE_SHARE * temperature,
            crust=_CRUST_SHARE * temperature,
            oven=jnp.zeros_like(temperature),
            raw=jnp.ones_like(temperature),
            brown=jnp.zeros_like(temperature),
        )

    def centre(self, states: RoastState) -> Array:
        """What is observed: the temperature a probe reads at the centre, in K."""
        return states.centre / _CENTRE_SHARE

    def surface(self, states: RoastState) -> Array:
        """The temperature of the surface, in K, between the crust's and the oven's."""
        return _surface(states, paramax.unwrap(self.params))

    def browning(self, states: RoastState) -> Array:
        """How far the browning has gone, ∫ k(Tₛ) dt = −ln P, with no unit."""
        return -jnp.log(states.raw)
