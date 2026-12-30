"""The shape and the precision that a state keeps when many are run at once."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import paramax
from jaxtyping import ArrayLike

from systemax._src.core.types import Params, State


def common_shape(params: Params, *amounts: ArrayLike) -> tuple[int, ...]:
    """The shape that all the parameters and amounts broadcast to.

    Args:
        params: The parameters, wrapped or not.
        *amounts: The stocks and inputs of one time.

    Returns:
        The common shape.
    """
    numbers = jax.tree.leaves(paramax.unwrap(params))
    return jnp.broadcast_shapes(*(jnp.shape(x) for x in (*numbers, *amounts)))


def spread[S: State](state: S, params: Params, *amounts: ArrayLike) -> S:
    """The state in the shape of all the parameters and amounts it will meet.

    A state has to take this shape even where only a parameter differs that no
    rate reads. Else the states of many times could broadcast against that
    parameter along the wrong axis, without an error.

    Args:
        state: The state of one time.
        params: The parameters, wrapped or not.
        *amounts: The inputs of that time.

    Returns:
        The same state, each stock repeated to the common shape.
    """
    shape = common_shape(params, *jax.tree.leaves(state), *amounts)
    return jax.tree.map(lambda stock: jnp.broadcast_to(stock, shape), state)


def keep_precision[S: State](state: S, before: S) -> S:
    """The state in the floating-point type it had before.

    A step returns float64 for a float32 state when 64-bit numbers are on, and a
    scan needs the same type each time.

    Args:
        state: The state after a step.
        before: The state before it, with the same stocks.

    Returns:
        The state, each stock in the type of the same stock in ``before``.
    """
    return jax.tree.map(lambda new, old: new.astype(old.dtype), state, before)
