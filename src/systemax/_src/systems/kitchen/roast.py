"""A roast: heat that works its way from the oven to the centre, and a crust."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax.numpy as jnp
import paramax
from jaxtyping import Array, ArrayLike, Float, Real

from systemax._src.core.flow import Flow, FlowModel
from systemax._src.core.terms import Term
from systemax._src.core.types import Params, State, as_parameter, as_stock
from systemax._src.rules.chemistry import arrhenius
from systemax._src.rules.physics import exchange


# --- where a ball is cut into three, as shares of its radius ---
# These two cuts were chosen so that three zones follow the exact solution: the
# minute the centre is done is within 4 % of it with an oven's air around the
# food, and within 6 % with none in the way, for the ovens in the tests.
_INNER_CUT = 0.3
_OUTER_CUT = 0.75

# the share of the ball in each zone, r₂³ − r₁³
_CENTRE_SHARE = _INNER_CUT**3
_MIDDLE_SHARE = _OUTER_CUT**3 - _INNER_CUT**3
_CRUST_SHARE = 1.0 - _OUTER_CUT**3


def _mean_radius(inner: float, outer: float) -> float:
    """The mean radius of a shell between two radii, as a share of the whole."""
    # ∫ r³ dr = (r₂⁴ − r₁⁴)/4
    moment = (outer**4 - inner**4) / 4.0
    # ∫ r² dr = (r₂³ − r₁³)/3
    volume = (outer**3 - inner**3) / 3.0
    # r̄ = ∫ r³ dr / ∫ r² dr
    return moment / volume


# where each zone's temperature is read; the first is the centre itself
_MIDDLE_RADIUS = _mean_radius(_INNER_CUT, _OUTER_CUT)
_CRUST_RADIUS = _mean_radius(_OUTER_CUT, 1.0)


class RoastState(State):
    """Where the heat is, and how far the crust has browned.

    Each zone's heat is its temperature times its share of the piece, in K, so
    the three add up to the average temperature of the food. ``browned`` is not
    heat and has no unit: it is the browning reaction added up over the cook.

    Args:
        centre: The heat of the innermost zone, v₁ T₁ in K.
        middle: The heat of the zone around it, v₂ T₂ in K.
        crust: The heat of the outer zone, v₃ T₃ in K.
        oven: The heat the oven has gained, below zero once the food warms.
        browned: How far the crust has browned, B.

    Examples:
        >>> import jax.numpy as jnp
        >>> from systemax.systems import RoastState
        >>> state = RoastState(
        ...     centre=jnp.array(8.0),
        ...     middle=jnp.array(110.0),
        ...     crust=jnp.array(162.0),
        ...     oven=jnp.array(0.0),
        ...     browned=jnp.array(0.0),
        ... )
        >>> bool(state.centre + state.middle + state.crust == 280.0)
        True
    """

    centre: Float[Array, "*batch"]
    middle: Float[Array, "*batch"]
    crust: Float[Array, "*batch"]
    oven: Float[Array, "*batch"]
    browned: Float[Array, "*batch"]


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
            ``jnp.inf`` the surface is as hot as the oven at once. Above zero.
        oven: The temperature of the oven, in K. A setting.
        browning: The browning constant with no barrier in the way, A in 1/s. A
            measured curve, fitted to one recipe.
        barrier: The energy that browning needs, E_a in J/mol. A measured curve,
            fitted together with ``browning``.

    Examples:
        >>> from systemax.core import frozen
        >>> from systemax.systems import RoastParams
        >>> params = RoastParams(
        ...     radius=0.05,
        ...     spread=1.3e-7,
        ...     transfer=6e-6,
        ...     oven=frozen(453.15),
        ...     browning=1.0,
        ...     barrier=50000.0,
        ... )
        >>> params.radius.shape
        ()

        The oven's setting is known, so a fit must not move it:

        >>> type(params.oven).__name__
        'NonTrainable'
    """

    radius: Any = eqx.field(converter=as_parameter)
    spread: Any = eqx.field(converter=as_parameter)
    transfer: Any = eqx.field(converter=as_parameter)
    oven: Any = eqx.field(converter=as_parameter)
    browning: Any = eqx.field(converter=as_parameter)
    barrier: Any = eqx.field(converter=as_parameter)


def _conductance(
    params: RoastParams, area: float, distance: float
) -> Float[Array, "*batch"]:
    """What passes a sphere of radius a L over a distance Δ L, k in 1/s."""
    # Δ L²
    length = distance * params.radius**2
    # k = 3 α a² / (Δ L²)
    return 3.0 * params.spread * area / length


def _crust_to_middle(state: RoastState, params: RoastParams) -> Float[Array, "*batch"]:
    """The heat that the crust gives the middle, in K/s."""
    constant = _conductance(params, _OUTER_CUT**2, _CRUST_RADIUS - _MIDDLE_RADIUS)
    # T_i = (v_i T_i) / v_i
    crust = state.crust / _CRUST_SHARE
    middle = state.middle / _MIDDLE_SHARE
    return exchange(crust, middle, constant)


def _middle_to_centre(state: RoastState, params: RoastParams) -> Float[Array, "*batch"]:
    """The heat that the middle gives the centre, in K/s."""
    constant = _conductance(params, _INNER_CUT**2, _MIDDLE_RADIUS)
    # T_i = (v_i T_i) / v_i
    middle = state.middle / _MIDDLE_SHARE
    centre = state.centre / _CENTRE_SHARE
    return exchange(middle, centre, constant)


def _resistances(
    params: RoastParams,
) -> tuple[Float[Array, "*#batch"], Float[Array, "*#batch"]]:
    """What holds the heat back: the air, and the outer part of the crust, in s/m."""
    # 1/u
    air = 1.0 / params.transfer
    # Δ L/α
    food = (1.0 - _CRUST_RADIUS) * params.radius / params.spread
    return air, food


def _oven_to_crust(state: RoastState, params: RoastParams) -> Float[Array, "*batch"]:
    """The heat that the oven gives the crust, in K/s."""
    air, food = _resistances(params)
    # k = 3 / (L (1/u + Δ L/α)), the two resistances in series
    constant = 3.0 / (params.radius * (air + food))
    # T_i = (v_i T_i) / v_i
    crust = state.crust / _CRUST_SHARE
    return exchange(params.oven, crust, constant)


def _surface(state: RoastState, params: RoastParams) -> Float[Array, "*batch"]:
    """The temperature T_s at which both resistances pass the same heat, in K."""
    air, food = _resistances(params)
    # T_i = (v_i T_i) / v_i
    crust = state.crust / _CRUST_SHARE
    # T_oven − T_i
    gap = params.oven - crust
    # T_s = T_i + (T_oven − T_i) (Δ L/α) / (1/u + Δ L/α)
    return crust + gap * food / (air + food)


def _browning(state: RoastState, params: RoastParams) -> Float[Array, "*batch"]:
    """How fast the surface browns, k(T_s) in 1/s."""
    surface = _surface(state, params)
    return arrhenius(surface, params.browning, params.barrier)


class Roast(FlowModel):
    """Heat enters a round piece of food, reaches its centre, and browns its crust.

    d(v_i T_i)/dt = k_i (T_{i+1} − T_i) − k_{i−1} (T_i − T_{i−1}), dB/dt = k(T_s)

    for three zones of temperature T_i, each a share v_i of the piece, with the
    oven outside the last and nothing inside the first (k₀ = 0), a surface at
    T_s, and B the browning so far. k_i is the conductance between zone i and
    the next one out, and k(T_s) the browning constant of `arrhenius`. The stock
    ``oven`` counts the heat the oven has gained, so it falls below zero. Time is
    in seconds.

    The food dries nowhere in this model, so a wet surface, which stays near
    100 °C in a real oven, gets too hot and too brown here.

    Args:
        params: The numbers L, α, u, T_oven, A and E_a.
        flows: Three steps of heat and the browning, unless others are given.

    Examples:
        The centre of a roast after no, one and two hours at 180 °C:

        >>> import diffrax as dfx
        >>> import jax.numpy as jnp
        >>> from systemax.systems import Roast, RoastParams
        >>> params = RoastParams(
        ...     radius=0.05,
        ...     spread=1.3e-7,
        ...     transfer=6e-6,
        ...     oven=453.15,
        ...     browning=1.0,
        ...     barrier=50000.0,
        ... )
        >>> model = Roast(params)
        >>> cold = model.start(278.15)
        >>> hours = 3600.0 * jnp.arange(3)
        >>> found = model.integrate(
        ...     cold, 0.0, 7200.0, 60.0, saveat=dfx.SaveAt(ts=hours)
        ... )
        >>> expected = jnp.array([278.15, 338.0, 401.0])
        >>> bool(jnp.allclose(model.centre(found.ys), expected, atol=1.0))
        True

        The surface is hotter than the food from the first moment:

        >>> bool(model.surface(cold) > model.centre(cold))
        True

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
        + Flow(None, "browned", _browning)
    )

    def start(self, temperature: Real[ArrayLike, "*batch"]) -> RoastState:
        """The moment the food goes in: every zone at T₀, and B = 0.

        Args:
            temperature: The temperature T₀ of the whole piece, in K.

        Returns:
            The state with the heat v_i T₀ in each zone.
        """
        temperature = as_stock(temperature)
        return RoastState(
            centre=_CENTRE_SHARE * temperature,
            middle=_MIDDLE_SHARE * temperature,
            crust=_CRUST_SHARE * temperature,
            oven=jnp.zeros_like(temperature),
            browned=jnp.zeros_like(temperature),
        )

    def centre(self, states: RoastState) -> Float[Array, "*batch"]:
        """What is observed: the temperature that a probe reads at the centre.

        Args:
            states: The state of one time, or of many along the first axis.

        Returns:
            The temperature, in K.
        """
        # T_i = (v_i T_i) / v_i
        return states.centre / _CENTRE_SHARE

    def surface(self, states: RoastState) -> Float[Array, "*batch"]:
        """The temperature T_s of the surface, between the crust's and the oven's.

        Args:
            states: The state of one time, or of many along the first axis.

        Returns:
            The temperature, in K.
        """
        params = paramax.unwrap(self.params)
        return _surface(states, params)
