"""Flows between stocks, and the models made of them."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax.numpy as jnp
import jax.tree_util as jtu
from jaxtyping import Array, PyTree

from systemax._src.core.model import Model
from systemax._src.core.terms import EXPLICIT, Term
from systemax._src.core.types import Params
from systemax.exceptions import ValidationError


class Flow(Term):
    """An amount that leaves one stock and enters another.

    With r the rate, d(source)/dt = −r and d(target)/dt = +r, so whatever the
    rate says, nothing is made or lost between two stocks.

    Args:
        source: The stock it leaves, or None when it comes from outside.
        target: The stock it enters, or None when it leaves the system.
        rate: The amount per unit of time, from the state and the parameters.
            Write it at the top of a module: a function made anew for every
            model compiles anew for every model.

    Raises:
        ValidationError: If neither end is a stock, or both are the same one.

    Examples:
        >>> import jax.numpy as jnp
        >>> from jaxtyping import Array
        >>> from systemax.core import State
        >>> class Tanks(State):
        ...     upper: Array
        ...     lower: Array
        >>> leak = Flow("upper", "lower", lambda state, params: 0.5 * state.upper)
        >>> change = leak(0.0, Tanks(jnp.array(4.0), jnp.array(0.0)))
        >>> change.upper.item(), change.lower.item()
        (-2.0, 2.0)
    """

    source: str | None = eqx.field(static=True)
    target: str | None = eqx.field(static=True)
    rate: Callable[[Any, Any], Any]

    def __check_init__(self) -> None:
        if self.source is None and self.target is None:
            raise ValidationError(
                "'source' or 'target' must name a stock, got None for both"
            )
        if self.source == self.target:
            raise ValidationError(
                f"'target' must differ from 'source', got {self.target!r} for both"
            )

    def __call__(self, t: Any, state: PyTree, args: PyTree | None = None) -> PyTree:
        """The change of every stock at the parameters ``args``."""
        amount = self.rate(state, args)
        change = jtu.tree_map(jnp.zeros_like, state)
        for name, sign in ((self.source, -1), (self.target, 1)):
            if name is None:
                continue
            stock = getattr(change, name, None)
            if stock is None:
                raise ValidationError(
                    f"a flow names the stock {name!r}, which "
                    f"{type(state).__name__} does not have"
                )
            change = eqx.tree_at(
                lambda c, name=name: getattr(c, name), change, stock + sign * amount
            )
        return change


class FlowModel(Model):
    """A model made of flows, with the parameters their rates read.

    A system is a subclass that gives its own flows and says what is observed.
    To change one process, give other flows:
    ``Epidemic(params, flows=other)``.

    Args:
        params: The numbers the rates read.
        flows: The flows, added with ``+``, all explicit.

    Raises:
        ValidationError: If a flow is marked implicit. A
            [`TermModel`][systemax.core.TermModel] can split its terms.
    """

    params: Params
    flows: Term

    def __check_init__(self) -> None:
        if self.flows.kind != EXPLICIT:
            raise ValidationError(
                f"'flows' must all be explicit, got {self.flows.kind!r}"
            )

    def vector_field(self, t: Any, state: PyTree, args: PyTree | None = None) -> PyTree:
        """The change of every stock.

        Raises:
            ValidationError: If ``args`` is given; the parameters are the model's.
        """
        if args is not None:
            raise ValidationError(
                "'args' must be None: a FlowModel reads its own 'params'"
            )
        return self.flows(t, state, self.params)

    def apply_boundary_conditions(self, state: PyTree) -> PyTree:
        """The state as it is: boxes have no edges."""
        return state


def total(state: PyTree) -> Array:
    """The sum of all stocks, which flows between them never change.

    Args:
        state: The stocks of one time, or of many along the first axis.

    Returns:
        ∑ₛ xₛ, of the shape of one stock.

    Examples:
        >>> import jax.numpy as jnp
        >>> from systemax.systems import DrugState
        >>> state = DrugState(jnp.array(1.0), jnp.array(2.0), jnp.array(0.5))
        >>> total(state).item()
        3.5
    """
    return jtu.tree_reduce(jnp.add, state)
