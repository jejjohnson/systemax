"""Training: the gain and the tiredness that each session leaves behind."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import paramax
from jaxtyping import Array, ArrayLike, Float, Real

from systemax._src.core.flow import Flow, FlowModel
from systemax._src.core.terms import Term
from systemax._src.core.types import Params, State, as_parameter, as_stock
from systemax._src.rules.chemistry import first_order


class TrainingState(State):
    """What the training so far has left in one person.

    Nothing is conserved here: a session feeds both stocks at once, so their
    sum means nothing. What the body reads out is their difference.

    Args:
        fitness: The power that the training has added, F in W.
        fatigue: The power that the tiredness takes off, H in W.
        season_load: The training done this season, added up, S, in the unit of
            the loads. No rate reads it: it is there to compare two plans.

    Examples:
        >>> import jax.numpy as jnp
        >>> from systemax.systems import TrainingState
        >>> state = TrainingState(
        ...     fitness=jnp.array(60.0),
        ...     fatigue=jnp.array(20.0),
        ...     season_load=jnp.array(7200.0),
        ... )
        >>> bool(state.fitness - state.fatigue == 40.0)
        True
    """

    fitness: Float[Array, "*batch"]
    fatigue: Float[Array, "*batch"]
    season_load: Float[Array, "*batch"]


class TrainingParams(Params):
    """The numbers of one person in training.

    All five are fitted to that person's own tests. None comes from physiology.

    Args:
        baseline: The power held before this season's training, p₀ in W. A
            scale.
        gain: What a session adds to the fitness, k₁ in W per unit of load. The
            load is in whatever unit the diary keeps. A habit.
        cost: What it adds to the fatigue, k₂ in W per unit of load, usually
            larger than ``gain``. A habit.
        slow_days: The days in which the fitness falls to a share 1/e of
            itself, τ₁. A measured curve.
        fast_days: The same for the fatigue, τ₂, shorter than ``slow_days``. A
            measured curve.

    Examples:
        >>> from systemax.core import frozen
        >>> from systemax.systems import TrainingParams
        >>> params = TrainingParams(
        ...     baseline=250.0, gain=0.025, cost=0.05, slow_days=42.0, fast_days=7.0
        ... )
        >>> params.gain.shape
        ()

        A few tests can't tell all five apart, so a fit may hold the two times:

        >>> held = TrainingParams(
        ...     baseline=250.0,
        ...     gain=0.025,
        ...     cost=0.05,
        ...     slow_days=frozen(42.0),
        ...     fast_days=frozen(7.0),
        ... )
        >>> type(held.slow_days).__name__
        'NonTrainable'
    """

    baseline: Any = eqx.field(converter=as_parameter)
    gain: Any = eqx.field(converter=as_parameter)
    cost: Any = eqx.field(converter=as_parameter)
    slow_days: Any = eqx.field(converter=as_parameter)
    fast_days: Any = eqx.field(converter=as_parameter)


def _detraining(state: TrainingState, params: TrainingParams) -> Float[Array, "*batch"]:
    """The fitness that is lost, F/τ₁ in W per day."""
    return first_order(state.fitness, 1.0 / params.slow_days)


def _recovery(state: TrainingState, params: TrainingParams) -> Float[Array, "*batch"]:
    """The fatigue that is lost, H/τ₂ in W per day."""
    return first_order(state.fatigue, 1.0 / params.fast_days)


class Training(FlowModel):
    """A session adds fitness and more fatigue, and the fatigue fades first.

    dF/dt = −F/τ₁, dH/dt = −H/τ₂, and a session of load w adds k₁ w to F and k₂ w to H

    with F the fitness and H the fatigue, and p = p₀ + F − H the power that a
    test shows. Time is in days. A session takes an hour and its traces fade
    over days, so it is a jump of the state and not a flow. Between two sessions
    the flows run.

    Every unit of load counts the same: an easy hour and a hard interval of one
    load are one session here, and a trained body gains as much from it as an
    untrained one.

    Args:
        params: The numbers p₀, k₁, k₂, τ₁ and τ₂.
        flows: The two fadings, unless others are given.

    Examples:
        One hard session. The day after, the power is below where it began, and
        three weeks later it is above:

        >>> import jax.numpy as jnp
        >>> from systemax.systems import Training, TrainingParams
        >>> model = Training(
        ...     TrainingParams(
        ...         baseline=250.0,
        ...         gain=0.025,
        ...         cost=0.05,
        ...         slow_days=42.0,
        ...         fast_days=7.0,
        ...     )
        ... )
        >>> loads = jnp.zeros(22).at[0].set(100.0)
        >>> power = model.power(model.season(model.start(), loads))
        >>> bool(power[1] < 250.0), bool(power[21] > 250.0)
        (True, True)

        The load is counted:

        >>> bool(model.season(model.start(), loads).season_load[-1] == 100.0)
        True

    References:
        Morton, R. H., Fitz-Clarke, J. R., and Banister, E. W. (1990). Modeling
        human performance in running. Journal of Applied Physiology 69(3),
        1171-1177. doi:10.1152/jappl.1990.69.3.1171
    """

    params: TrainingParams
    flows: Term = Flow("fitness", None, _detraining) + Flow("fatigue", None, _recovery)

    def start(self, load: Real[ArrayLike, "*batch"] = 0.0) -> TrainingState:
        """The state after a first session of load w, or before any: F = k₁ w, H = k₂ w.

        Args:
            load: The load w of the first session.

        Returns:
            The state, with the traces of that session alone.
        """
        load = as_stock(load)
        rested = TrainingState(
            fitness=jnp.zeros_like(load),
            fatigue=jnp.zeros_like(load),
            season_load=jnp.zeros_like(load),
        )
        return self.train(rested, load)

    def train(
        self, state: TrainingState, load: Real[ArrayLike, "*#batch"]
    ) -> TrainingState:
        """The state just after a session: F + k₁ w, H + k₂ w and S + w.

        Args:
            state: The state just before it.
            load: The load w of the session, zero for a day of rest.

        Returns:
            The state just after it.
        """
        params = paramax.unwrap(self.params)
        # one shape for the whole squad, whichever of the numbers differs in it
        squad = jnp.broadcast_shapes(
            state.fitness.shape,
            jnp.shape(load),
            *(number.shape for number in jax.tree.leaves(params)),
        )
        return TrainingState(
            # F ← F + k₁ w
            fitness=jnp.broadcast_to(state.fitness + params.gain * load, squad),
            # H ← H + k₂ w
            fatigue=jnp.broadcast_to(state.fatigue + params.cost * load, squad),
            # S ← S + w
            season_load=jnp.broadcast_to(state.season_load + load, squad),
        )

    def season(
        self, state: TrainingState, loads: Real[ArrayLike, "day *#batch"]
    ) -> TrainingState:
        """The state after each day's session, from a diary with one load per day.

        Each day takes one time step of a day. That is exact to 0.1% for fading
        times of a day or more, and it is unstable below about 0.3 days.

        Algorithm:
            1. Let the traces fade for a day.
            2. Add the session of that day.

        Args:
            state: The state after the session of the day before the diary.
            loads: The load w of each day, with zeros for days of rest.

        Returns:
            The states, with the days along the first axis.
        """

        def day(
            state: TrainingState, load: Float[Array, "*#batch"]
        ) -> tuple[TrainingState, TrainingState]:
            faded = self.step(state, 1.0)
            trained = self.train(faded, load)
            return trained, trained

        loads = as_stock(loads)
        # a session of nothing gives the state the shape of the squad
        state = self.train(state, jnp.zeros(loads.shape[1:], loads.dtype))
        _, states = jax.lax.scan(day, state, loads)
        return states

    def power(self, states: TrainingState) -> Float[Array, "*batch"]:
        """What is observed: the power held in a test, p = p₀ + F − H.

        A test shows the difference alone, never the fitness or the fatigue.

        Args:
            states: The state of one time, or of many along the first axis.

        Returns:
            The power p, in W.
        """
        params = paramax.unwrap(self.params)
        # p = p₀ + F − H
        return params.baseline + states.fitness - states.fatigue
