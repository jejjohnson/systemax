"""A bar: what is on the shelf from day to day, and who waits at the counter tonight."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import paramax
from jaxtyping import Array, ArrayLike, Float, Real

from systemax._src.core.flow import Flow, FlowModel
from systemax._src.core.shapes import keep_precision, spread
from systemax._src.core.terms import Term
from systemax._src.core.types import Params, State, as_parameter, as_stock
from systemax._src.rules.chemistry import first_order
from systemax._src.rules.operations import limited


# --- the cellar: one kind of goods, day by day ---


class CellarState(State):
    """Where the portions of one kind of goods have gone so far.

    What was bought is on the shelf, sold or wasted: B = G + S + W. The missed
    portions were never there, so they are a count beside this balance.

    Args:
        shelf: The portions that can be sold, G.
        sold: The portions sold so far, S. The till knows them.
        wasted: The portions that went off so far, W.
        bought: The portions delivered so far, B.
        missed: The portions that guests asked for and did not get, M. The till
            does not know them.

    Examples:
        >>> import jax.numpy as jnp
        >>> from systemax.systems import CellarState
        >>> state = CellarState(
        ...     shelf=jnp.array(5.0),
        ...     sold=jnp.array(40.0),
        ...     wasted=jnp.array(3.0),
        ...     bought=jnp.array(48.0),
        ...     missed=jnp.array(2.0),
        ... )
        >>> bool(state.bought == state.shelf + state.sold + state.wasted)
        True
    """

    shelf: Float[Array, "*batch"]
    sold: Float[Array, "*batch"]
    wasted: Float[Array, "*batch"]
    bought: Float[Array, "*batch"]
    missed: Float[Array, "*batch"]


class CellarParams(Params):
    """The one number of a kind of goods.

    Args:
        shelf_life: The days in which the shelf falls to a share 1/e of itself
            when nothing is sold, τ. A measured curve.

    Examples:
        >>> from systemax.systems import CellarParams
        >>> CellarParams(shelf_life=3.0).shelf_life.shape
        ()
    """

    shelf_life: Any = eqx.field(converter=as_parameter)


def _spoiling(state: CellarState, params: CellarParams) -> Float[Array, "*batch"]:
    """The portions that go off, G/τ in portions per day."""
    return first_order(state.shelf, 1.0 / params.shelf_life)


class Cellar(FlowModel):
    """Goods are delivered, go off, and are sold for as long as they last.

    dG/dt = −G/τ, dW/dt = G/τ, and an evening sells min(G, D) when D are wanted

    with G the portions on the shelf and W the wasted ones. Time is in days. A
    delivery and an evening are jumps of the state, and the goods go off between
    them.

    It is one kind of goods, delivered on the day it is ordered. A guest who
    does not get it orders nothing else.

    Args:
        params: The shelf life τ.
        flows: The spoiling, unless others are given.

    Examples:
        Ten portions, and 14 are wanted. The till shows 10, and nothing says that
        four more were asked for:

        >>> from systemax.systems import Cellar, CellarParams
        >>> model = Cellar(CellarParams(shelf_life=3.0))
        >>> night = model.evening(model.start(10.0), 14.0)
        >>> bool(night.sold == 10.0), bool(night.missed == 4.0)
        (True, True)

        A week in which the shelf is filled up to 20 every day:

        >>> import jax.numpy as jnp
        >>> wanted = jnp.array([12.0, 9.0, 14.0, 18.0, 31.0, 26.0, 11.0])
        >>> week = model.season(model.start(), wanted, jnp.full(7, 20.0))
        >>> bool(jnp.allclose(model.till(week)[4], 20.0))
        True

    References:
        Arrow, K. J., Harris, T., and Marschak, J. (1951). Optimal inventory
        policy. Econometrica 19(3), 250-272. doi:10.2307/1906813
    """

    params: CellarParams
    flows: Term = Flow("shelf", "wasted", _spoiling)

    def start(self, delivered: Real[ArrayLike, "*batch"] = 0.0) -> CellarState:
        """The state after a first delivery, or before any: G = B.

        Args:
            delivered: The portions of the first delivery.

        Returns:
            The state, with nothing sold, wasted or missed.
        """
        delivered = as_stock(delivered)
        none = jnp.zeros_like(delivered)
        empty = CellarState(
            shelf=none, sold=none, wasted=none, bought=none, missed=none
        )
        return self.deliver(empty, delivered)

    def deliver(
        self, state: CellarState, delivered: Real[ArrayLike, "*#batch"]
    ) -> CellarState:
        """The state just after a delivery: G + A and B + A.

        Args:
            state: The state just before it.
            delivered: The portions A that arrive.

        Returns:
            The state just after it.
        """
        state = spread(state, self.params, delivered)
        return replace(
            state,
            shelf=state.shelf + delivered,
            bought=state.bought + delivered,
        )

    def evening(
        self, state: CellarState, wanted: Real[ArrayLike, "*#batch"]
    ) -> CellarState:
        """The state after an evening: min(G, D) are sold, and the rest is missed.

        Args:
            state: The state when the bar opens.
            wanted: The portions D that guests ask for.

        Returns:
            The state when it closes.
        """
        state = spread(state, self.params, wanted)
        # min(G, D)
        sold = jnp.minimum(state.shelf, wanted)
        return replace(
            state,
            shelf=state.shelf - sold,
            sold=state.sold + sold,
            missed=state.missed + (wanted - sold),
        )

    def season(
        self,
        state: CellarState,
        wanted: Real[ArrayLike, "day *#batch"],
        levels: Real[ArrayLike, "day *#batch"],
    ) -> CellarState:
        """The state after each evening, when the shelf is filled up to a level.

        Each day takes one time step of a day. That is exact to 0.1% for a shelf
        life of a day or more, and it is unstable below about 0.3 days.

        A gradient in a level or in the demand is a mean of its two sides on a day
        when they are equal, since a sale is the smaller of the two.

        Algorithm:
            1. Let the goods go off for a day.
            2. Fill the shelf up to the level L of that day, or leave it when
               more is there: A = max(L − G, 0).
            3. Open the bar.

        Args:
            state: The state after the evening before the first day.
            wanted: The portions D that guests ask for on each day.
            levels: The level L to which the shelf is filled on each day.

        Returns:
            The states, with the days along the first axis.
        """
        wanted, levels = as_stock(wanted), as_stock(levels)
        state = spread(
            state, self.params, jnp.zeros(wanted.shape[1:]), jnp.zeros(levels.shape[1:])
        )

        def day(
            state: CellarState,
            inputs: tuple[Float[Array, "*#batch"], Float[Array, "*#batch"]],
        ) -> tuple[CellarState, CellarState]:
            wanted, level = inputs
            before, state = state, self.step(state, 1.0)
            # A = max(L − G, 0)
            state = self.deliver(state, jnp.maximum(level - state.shelf, 0.0))
            state = keep_precision(self.evening(state, wanted), before)
            return state, state

        _, states = jax.lax.scan(day, state, (wanted, levels))
        return states

    def till(
        self, states: CellarState, before: Real[ArrayLike, ...] = 0.0
    ) -> Float[Array, "*batch"]:
        """What is observed: the portions sold on each day, y_n = S_n − S_{n−1}.

        On a day that sold out, more may have been wanted, and it does not show.

        Args:
            states: The states after each evening, with the days along the first
                axis.
            before: The portions sold before the first of them.

        Returns:
            The sales of each day, as many as there are states.
        """
        first = jnp.broadcast_to(jnp.asarray(before), states.sold[:1].shape)
        # y_n = S_n − S_{n−1}
        return jnp.diff(states.sold, axis=0, prepend=first)


# --- the queue: guests at the counter, minute by minute ---


class QueueState(State):
    """Where the guests of one evening are.

    Args:
        counter: The guests at the counter, Q, both those who wait and those who
            are being served.
        served: The guests served so far, V.
        left: The guests who gave up waiting so far, X.

    Examples:
        >>> import jax.numpy as jnp
        >>> from systemax.systems import QueueState
        >>> state = QueueState(
        ...     counter=jnp.array(8.0), served=jnp.array(90.0), left=jnp.array(4.0)
        ... )
        >>> state.counter.shape
        ()
    """

    counter: Float[Array, "*batch"]
    served: Float[Array, "*batch"]
    left: Float[Array, "*batch"]


class QueueParams(Params):
    """The numbers of one counter.

    Args:
        arrivals: The guests who come to the counter, λ per hour. A habit: it
            changes with the hour, the weather and a match on television.
        pace: The guests one bartender serves, μ per hour. A measured curve.
        staff: The bartenders at work, n. A choice.
        patience: The hours after which a waiting guest gives up, on average,
            1/θ. A habit. It must be finite.

    Examples:
        >>> from systemax.systems import QueueParams
        >>> params = QueueParams(
        ...     arrivals=120.0, pace=30.0, staff=3.0, patience=0.25
        ... )
        >>> params.staff.shape
        ()
    """

    arrivals: Any = eqx.field(converter=as_parameter)
    pace: Any = eqx.field(converter=as_parameter)
    staff: Any = eqx.field(converter=as_parameter)
    patience: Any = eqx.field(converter=as_parameter)


def _waiting(state: QueueState, params: QueueParams) -> Float[Array, "*batch"]:
    """The guests whom nobody serves yet, max(Q − n, 0)."""
    return jnp.maximum(state.counter - params.staff, 0.0)


def _arriving(state: QueueState, params: QueueParams) -> Float[Array, "*batch"]:
    """The guests who come, λ per hour."""
    return jnp.broadcast_to(params.arrivals, state.counter.shape)


def _serving(state: QueueState, params: QueueParams) -> Float[Array, "*batch"]:
    """The guests served, μ min(Q, n) per hour."""
    return limited(state.counter, params.staff, params.pace)


def _giving_up(state: QueueState, params: QueueParams) -> Float[Array, "*batch"]:
    """The guests who leave without a drink, θ max(Q − n, 0) per hour."""
    return first_order(_waiting(state, params), 1.0 / params.patience)


class Queue(FlowModel):
    """Guests come, are served by a few hands, or give up.

    dQ/dt = λ − μ min(Q, n) − θ max(Q − n, 0)

    with Q the guests at the counter, n the bartenders, μ the pace of one of them
    and 1/θ the patience of a guest. Time is in hours.

    The guests are a flow and not single people, so chance is left out. A small
    bar has a queue even when its staff could serve everyone on average, and
    this model says it has none. It is right when the staff can do much more or
    much less than is asked of them, and wrong at any size when they can only
    just keep up. While nobody waits, one more bartender changes nothing here,
    so the gradient in the staff is zero.

    Args:
        params: The numbers λ, μ, n and 1/θ.
        flows: Arriving, serving and giving up, unless others are given.

    Examples:
        120 guests an hour, and three bartenders who serve 30 each. The queue
        settles where 30 an hour give up:

        >>> import jax.numpy as jnp
        >>> from systemax.systems import Queue, QueueParams
        >>> model = Queue(
        ...     QueueParams(arrivals=120.0, pace=30.0, staff=3.0, patience=0.25)
        ... )
        >>> hours = model.evening(model.start(), jnp.full(6, 120.0))
        >>> bool(jnp.allclose(hours.counter[-1], 10.5, rtol=1e-4))
        True

        A fourth one makes it go away:

        >>> model = Queue(
        ...     QueueParams(arrivals=120.0, pace=30.0, staff=4.0, patience=0.25)
        ... )
        >>> hours = model.evening(model.start(), jnp.full(6, 120.0))
        >>> bool(hours.left[-1] < 1e-6)
        True

    References:
        Garnett, O., Mandelbaum, A., and Reiman, M. (2002). Designing a call
        center with impatient customers. Manufacturing & Service Operations
        Management 4(3), 208-227. doi:10.1287/msom.4.3.208.7753
        Whitt, W. (2004). Efficiency-driven heavy-traffic approximations for
        many-server queues with abandonments. Management Science 50(10),
        1449-1461. doi:10.1287/mnsc.1040.0279
    """

    params: QueueParams
    flows: Term = (
        Flow(None, "counter", _arriving)
        + Flow("counter", "served", _serving)
        + Flow("counter", "left", _giving_up)
    )

    def start(self, guests: Real[ArrayLike, "*batch"] = 0.0) -> QueueState:
        """The state when the counter opens, with some guests at it or none.

        Args:
            guests: The guests who are there already.

        Returns:
            The state, with nobody served or gone.
        """
        guests = as_stock(guests)
        none = jnp.zeros_like(guests)
        return spread(QueueState(counter=guests, served=none, left=none), self.params)

    def evening(
        self,
        state: QueueState,
        arrivals: Real[ArrayLike, "hour *#batch"],
        dt: float = 1.0 / 60.0,
    ) -> QueueState:
        """The state after each hour, when the guests who come change by the hour.

        Args:
            state: The state when the counter opens.
            arrivals: The guests who come in each hour, λ, in place of the one
                in the parameters.
            dt: The time step in hours, a minute by default. It is stable below
                about 3.5/μ and 3.5/θ.

        Returns:
            The states, with the hours along the first axis.
        """
        arrivals = as_stock(arrivals)
        state = spread(state, self.params, jnp.zeros(arrivals.shape[1:]))

        def hour(
            state: QueueState, coming: Float[Array, "*#batch"]
        ) -> tuple[QueueState, QueueState]:
            model = replace(self, params=replace(self.params, arrivals=coming))
            run = model.integrate(state, 0.0, 1.0, dt)
            after = jax.tree.map(lambda leaf: leaf[-1], run.ys)
            state = keep_precision(after, state)
            return state, state

        _, states = jax.lax.scan(hour, state, arrivals)
        return states

    def wait(self, states: QueueState) -> Float[Array, "*batch"]:
        """What is observed: how long a guest who comes now would wait, in hours.

        w = ln(1 + θ max(Q − n, 0)/(μ n))/θ, the time in which those ahead are
        served or give up, for a guest who does not give up. It is infinite when
        nobody serves.

        Args:
            states: The state of one time, or of many along the first axis.

        Returns:
            The wait w, in hours.
        """
        params = paramax.unwrap(self.params)
        ahead = _waiting(states, params)
        # μ n, with a stand-in where nobody serves, so that no gradient is NaN
        together = params.pace * params.staff
        serves = together > 0.0
        safe = jnp.where(serves, together, 1.0)
        # w = ln(1 + θ max(Q − n, 0)/(μ n))/θ
        wait = params.patience * jnp.log1p(ahead / (params.patience * safe))
        return jnp.where(serves, wait, jnp.inf)
