"""What a model holds: its stocks and its parameters."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax.numpy as jnp
import paramax
from jaxtyping import Array, ArrayLike, Float


class State(eqx.Module):
    """The stocks of a system, one field each.

    A subclass names them; a `Flow` refers to them by those names.

    Examples:
        >>> import jax.numpy as jnp
        >>> from jaxtyping import Array, Float
        >>> from systemax.core import State, total
        >>> class Tanks(State):
        ...     upper: Float[Array, "*batch"]
        ...     lower: Float[Array, "*batch"]
        >>> tanks = Tanks(upper=jnp.array(4.0), lower=jnp.array(1.0))
        >>> bool(total(tanks) == 5.0)
        True

        Many boxes at once are one state with longer fields:

        >>> boxes = Tanks(upper=jnp.ones(3), lower=jnp.zeros(3))
        >>> total(boxes).shape
        (3,)
    """


class Params(eqx.Module):
    """The numbers θ that a system's rates read, one field each.

    ``jax.grad`` reaches every field. A field may also hold a ``paramax``
    wrapper, such as `frozen` or a constrained parameter: `Model` unwraps it
    before a rate sees it. The gradient is then the one of the stored,
    unconstrained value.

    Examples:
        >>> from typing import Any
        >>> import equinox as eqx
        >>> from systemax.core import Params, as_parameter, frozen
        >>> class Pipe(Params):
        ...     leak: Any = eqx.field(converter=as_parameter)
        >>> eqx.is_inexact_array(Pipe(leak=0.5).leak)
        True

        A frozen number stays wrapped until a model reads it:

        >>> type(Pipe(leak=frozen(0.5)).leak).__name__
        'NonTrainable'
    """


def frozen(value: ArrayLike) -> paramax.NonTrainable:
    """Hide a parameter from gradients while keeping it a runtime value.

    Its gradient comes back as exact zero.

    Args:
        value: The value to freeze.

    Returns:
        A wrapper that unwraps to ``value``.

    Examples:
        >>> import equinox as eqx
        >>> import paramax
        >>> from systemax.core import frozen
        >>> held = frozen(2.0)
        >>> bool(paramax.unwrap(held) == 2.0)
        True

        The square of a frozen number has no slope:

        >>> slope = eqx.filter_grad(lambda x: paramax.unwrap(x) ** 2)(held)
        >>> bool(slope.tree == 0.0)
        True
    """
    return paramax.NonTrainable(jnp.asarray(value))


def as_parameter(value: Any) -> Any:
    """A number as an array, and a ``paramax`` wrapper as it is.

    The converter of a `Params` field.

    Args:
        value: A number, an array or a wrapper.

    Returns:
        The wrapper unchanged, or an array. A whole number becomes a float, since
        an integer has no gradient. Typed ``Any``, because a converter has to fit
        the type that each field declares.

    Examples:
        >>> import jax.numpy as jnp
        >>> from systemax.core import as_parameter, frozen
        >>> jnp.issubdtype(as_parameter(8).dtype, jnp.floating)
        True

        An array keeps its precision, and a wrapper is passed on:

        >>> as_parameter(jnp.ones(2, dtype=jnp.float32)).dtype
        dtype('float32')
        >>> held = frozen(2.0)
        >>> as_parameter(held) is held
        True
    """
    if isinstance(value, paramax.AbstractUnwrappable):
        return value
    value = jnp.asarray(value)
    if not jnp.issubdtype(value.dtype, jnp.inexact):
        # not a cast, so that a Python number takes the precision of the state
        value = value * 1.0
    return value


def as_stock(amount: Any) -> Float[Array, "*batch"]:
    """What a stock holds at the start, as an array with a fixed precision.

    Args:
        amount: The amount, a number, an array or a list of numbers.

    Returns:
        The amount as floats. An array of floats keeps its own precision, and
        anything else takes the default one.
    """
    amount = jnp.asarray(amount)
    return amount.astype(jnp.result_type(amount, float))
