"""Flows between stocks, and the models made of them."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax.numpy as jnp
import jax.tree_util as jtu
from jaxtyping import Array, ArrayLike, Float, PyTree

from systemax._src.core.model import Model
from systemax._src.core.terms import EXPLICIT, Term
from systemax._src.core.types import Params
from systemax.exceptions import ValidationError


class Flow(Term):
    """An amount that leaves one stock and enters another.

    dx_source/dt = −r(x; θ), dx_target/dt = +r(x; θ)

    with x the state, θ the parameters and r the rate. Whatever the rate says,
    nothing is made or lost between two stocks.

    Args:
        source: The stock it leaves, or None when it comes from outside.
        target: The stock it enters, or None when it leaves the system.
        rate: The amount r per unit of time, from the state x and the
            parameters θ. Write it at the top of a module: a function made anew
            for every model compiles anew for every model.

    Raises:
        ValidationError: If neither end is a stock, or both are the same one;
            and when it is called, if the state lacks a stock that it names.

    Examples:
        A leak from one tank into the other:

        >>> import jax.numpy as jnp
        >>> from jaxtyping import Array, Float
        >>> from systemax.core import Flow, State
        >>> class Tanks(State):
        ...     upper: Float[Array, "*batch"]
        ...     lower: Float[Array, "*batch"]
        >>> tanks = Tanks(upper=jnp.array(4.0), lower=jnp.array(0.0))
        >>> leak = Flow("upper", "lower", lambda state, params: 0.5 * state.upper)
        >>> change = leak(0.0, tanks)
        >>> bool(change.upper == -2.0), bool(change.lower == 2.0)
        (True, True)

        Rain comes from outside, and two flows add up:

        >>> rain = Flow(None, "upper", lambda state, params: 0.25)
        >>> change = (leak + rain)(0.0, tanks)
        >>> bool(change.upper == -1.75), bool(change.lower == 2.0)
        (True, True)

        A flow needs two different ends:

        >>> Flow("upper", "upper", rain.rate)  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ...
        ValidationError: 'target' must differ from 'source', got 'upper' for both
    """

    source: str | None = eqx.field(static=True)
    target: str | None = eqx.field(static=True)
    rate: Callable[[Any, Any], ArrayLike]

    def __check_init__(self) -> None:
        if self.source is None and self.target is None:
            raise ValidationError(
                "'source' or 'target' must name a stock, got None for both"
            )
        if self.source == self.target:
            raise ValidationError(
                f"'target' must differ from 'source', got {self.target!r} for both"
            )

    def __call__(
        self, t: ArrayLike, state: PyTree, args: PyTree | None = None
    ) -> PyTree:
        """The change dx/dt of every stock.

        Args:
            t: The time t, which no rate reads.
            state: The stocks x.
            args: The parameters θ.

        Returns:
            −r in ``source``, +r in ``target``, and zero in every other stock.

        Raises:
            ValidationError: If the state lacks a stock that the flow names.
        """
        # r = r(x; θ)
        amount = self.rate(state, args)
        change = jtu.tree_map(jnp.zeros_like, state)
        for name, sign in ((self.source, -1), (self.target, 1)):
            if name is None:
                continue
            stock_change = getattr(change, name, None)
            if stock_change is None:
                raise ValidationError(
                    f"a flow names the stock {name!r}, which "
                    f"{type(state).__name__} does not have"
                )
            # dx_source/dt = −r, dx_target/dt = +r
            stock_change = stock_change + sign * amount
            change = eqx.tree_at(
                lambda stocks, name=name: getattr(stocks, name), change, stock_change
            )
        return change


class FlowModel(Model):
    """A model made of flows, with the parameters their rates read.

    dx/dt = ∑_i f_i(x; θ)

    with f_i the change that flow i makes. A system is a subclass that gives
    its own flows and says what is observed. To change one process, give other
    flows: ``Epidemic(params, flows=other)``.

    Args:
        params: The numbers θ that the rates read.
        flows: The flows f_i, added with ``+``, all explicit.

    Raises:
        ValidationError: If a flow is marked implicit. A `TermModel` can split
            its terms.

    Examples:
        A tank that leaks into another one:

        >>> from typing import Any
        >>> import equinox as eqx
        >>> import jax.numpy as jnp
        >>> from jaxtyping import Array, Float
        >>> from systemax.core import (
        ...     Flow,
        ...     FlowModel,
        ...     Params,
        ...     State,
        ...     implicit,
        ...     total,
        ... )
        >>> from systemax.rules import first_order
        >>> class Tanks(State):
        ...     upper: Float[Array, "*batch"]
        ...     lower: Float[Array, "*batch"]
        >>> class Pipe(Params):
        ...     leak: Any
        >>> def leak_rate(state, params):
        ...     return first_order(state.upper, params.leak)
        >>> leak = Flow("upper", "lower", leak_rate)
        >>> model = FlowModel(Pipe(leak=0.5), leak)
        >>> tanks = Tanks(upper=jnp.array(4.0), lower=jnp.array(0.0))
        >>> later = model.step(tanks, 0.1)
        >>> bool(jnp.allclose(later.upper, 4.0 * jnp.exp(-0.05)))
        True
        >>> bool(jnp.allclose(total(later), total(tanks)))
        True

        An implicit flow is refused:

        >>> FlowModel(
        ...     Pipe(leak=0.5), implicit(leak)
        ... )  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ...
        ValidationError: 'flows' must all be explicit, got 'implicit'
    """

    params: Params
    flows: Term

    def __check_init__(self) -> None:
        if self.flows.kind != EXPLICIT:
            raise ValidationError(
                f"'flows' must all be explicit, got {self.flows.kind!r}"
            )

    def vector_field(
        self, t: ArrayLike, state: PyTree, args: PyTree | None = None
    ) -> PyTree:
        """The change of every stock, dx/dt = ∑_i f_i(x; θ).

        Args:
            t: The time t, which no rate reads.
            state: The stocks x.
            args: Always None; the parameters θ are the model's own.

        Returns:
            The change, with one field per stock.

        Raises:
            ValidationError: If ``args`` is given.
        """
        if args is not None:
            raise ValidationError(
                "'args' must be None: a FlowModel reads its own 'params'"
            )
        return self.flows(t, state, self.params)

    def apply_boundary_conditions(self, state: PyTree) -> PyTree:
        """The state as it is: boxes have no edges."""
        return state


def total(state: PyTree) -> Float[Array, "*batch"]:
    """The sum of all stocks, ∑_s x_s, which flows between them never change.

    Args:
        state: The stocks x_s of one time, or of many along the first axis.

    Returns:
        The sum, of the shape of one stock.

    Examples:
        >>> import jax.numpy as jnp
        >>> from systemax.core import total
        >>> from systemax.systems import DrugState
        >>> state = DrugState(
        ...     gut=jnp.array(1.0), blood=jnp.array(2.0), gone=jnp.array(0.5)
        ... )
        >>> bool(total(state) == 3.5)
        True

        Two times give two sums:

        >>> states = DrugState(
        ...     gut=jnp.ones(2), blood=jnp.ones(2), gone=jnp.zeros(2)
        ... )
        >>> total(states).shape
        (2,)
    """
    return jtu.tree_reduce(jnp.add, state)
