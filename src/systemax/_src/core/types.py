"""What a model holds: its stocks and its parameters."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import ArrayLike
from paramax import AbstractUnwrappable, NonTrainable


class State(eqx.Module):
    """The stocks of a system, one field each.

    A subclass names them; a `Flow` refers to them by those names.
    """


class Params(eqx.Module):
    """The numbers a system's rates read, one field each.

    ``jax.grad`` reaches every field. A field may also hold a ``paramax``
    wrapper, such as `frozen` or a constrained
    parameter: `Model` unwraps it before a rate sees
    it. The gradient is then the one of the stored, unconstrained value.
    """


def frozen(value: ArrayLike) -> NonTrainable:
    """Hide a parameter from gradients while keeping it a runtime value.

    Its gradient comes back as exact zero.

    Args:
        value: The value to freeze.

    Returns:
        A wrapper that unwraps to ``value``.
    """
    return NonTrainable(jnp.asarray(value))


def as_parameter(value: Any) -> Any:
    """A number as an array, and a ``paramax`` wrapper as it is.

    The converter of a `Params` field.

    Args:
        value: A number, an array or a wrapper.

    Returns:
        The wrapper unchanged, or an array. A whole number becomes a float, since
        an integer has no gradient. Typed ``Any``, because a converter has to fit
        the type that each field declares.
    """
    if isinstance(value, AbstractUnwrappable):
        return value
    value = jnp.asarray(value)
    if not jnp.issubdtype(value.dtype, jnp.inexact):
        # not a cast, so that a Python number takes the precision of the state
        value = value * 1.0
    return value
