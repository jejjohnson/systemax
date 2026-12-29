"""Rules of chemistry: rates that hold for amounts of anything.

A rule knows no system. It takes amounts and a constant, and returns how much
moves per unit of time. The constant and how far to trust the rule belong to
the system that uses it.
"""

from __future__ import annotations

import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, Float


def first_order(
    amount: Float[ArrayLike, "*#batch"], constant: Float[ArrayLike, "*#batch"]
) -> Float[Array, "*batch"]:
    """A fixed share of an amount moves per unit of time: r = k x.

    The amount left alone falls as x(t) = x(0) exp(−k t), and stays 1/k on
    average.

    Args:
        amount: The amount x that is left.
        constant: The share k that moves, per unit of time.

    Returns:
        The rate r, in the unit of x per unit of time.

    Examples:
        Half of the amount moves per unit of time:

        >>> import jax.numpy as jnp
        >>> from systemax.rules import first_order
        >>> bool(jnp.allclose(first_order(4.0, 0.5), 2.0))
        True

        Many amounts share one constant, and nothing moves where nothing is:

        >>> rate = first_order(jnp.array([0.0, 2.0, 4.0]), 0.5)
        >>> bool(jnp.allclose(rate, jnp.array([0.0, 1.0, 2.0])))
        True

    References:
        Rutherford, E., and Soddy, F. (1902). The cause and nature of
        radioactivity, part I. Philosophical Magazine 4, 370-396.
        doi:10.1080/14786440209462856
    """
    # r = k x
    return jnp.multiply(constant, amount)


def mass_action(
    first: Float[ArrayLike, "*#batch"],
    second: Float[ArrayLike, "*#batch"],
    constant: Float[ArrayLike, "*#batch"],
) -> Float[Array, "*batch"]:
    """Two amounts meet, and each meeting moves the same: r = k x y.

    It assumes that both are well mixed, so that a meeting is as likely
    anywhere.

    Args:
        first: One amount, x.
        second: The other, y.
        constant: What moves per meeting, k, in 1/(unit of y) per unit of time.

    Returns:
        The rate r, in the unit of x per unit of time.

    Examples:
        Half of each amount, and two meetings that count per unit of time:

        >>> import jax.numpy as jnp
        >>> from systemax.rules import first_order, mass_action
        >>> bool(jnp.allclose(mass_action(0.5, 0.5, 2.0), 0.5))
        True

        With nobody to meet, nothing moves:

        >>> bool(mass_action(0.5, 0.0, 2.0) == 0.0)
        True

        While the second amount stays the same, the rule is first order:

        >>> amounts = jnp.array([0.1, 0.5, 0.9])
        >>> rate = mass_action(amounts, 3.0, 0.5)
        >>> bool(jnp.allclose(rate, first_order(amounts, 1.5)))
        True

    References:
        Waage, P., and Guldberg, C. M. (1864). Studies concerning affinity.
        English translation: Journal of Chemical Education 63, 1044 (1986).
        doi:10.1021/ed063p1044
    """
    # k x
    share = jnp.multiply(constant, first)
    # r = k x y
    return share * second
