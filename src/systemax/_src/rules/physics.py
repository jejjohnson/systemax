"""Rules of physics: rates that hold for heat, mass or momentum alike."""

from __future__ import annotations

import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, Float


def exchange(
    first: Float[ArrayLike, "*#batch"],
    second: Float[ArrayLike, "*#batch"],
    constant: Float[ArrayLike, "*#batch"],
) -> Float[Array, "*batch"]:
    """Two places swap in proportion to how much they differ: r = k (x − y).

    It assumes that each place is well mixed, and that what lies between them
    holds nothing itself. Newton's cooling, Fick's diffusion between two boxes
    and the gas exchange at the sea surface all have this form.

    Args:
        first: The level x of the place that is left: a temperature, a
            concentration.
        second: The level y of the place that is entered.
        constant: What moves per unit of difference and of time, k.

    Returns:
        The rate r from the first to the second, below zero when y > x.

    Examples:
        Heat flows from the warm place to the cold one:

        >>> import jax.numpy as jnp
        >>> from systemax.rules import exchange
        >>> bool(jnp.allclose(exchange(5.0, 3.0, 0.5), 1.0))
        True

        The other way round, the rate is below zero, and between equals it is
        zero:

        >>> rate = exchange(jnp.array([3.0, 5.0]), 5.0, 0.5)
        >>> bool(jnp.allclose(rate, jnp.array([-1.0, 0.0])))
        True

    References:
        Newton, I. (1701). Scala graduum caloris. Philosophical Transactions of
        the Royal Society 22, 824-829. doi:10.1098/rstl.1700.0082
        Fick, A. (1855). Ueber Diffusion. Annalen der Physik 170, 59-86.
        doi:10.1002/andp.18551700105
    """
    # x − y
    difference = jnp.subtract(first, second)
    # r = k (x − y)
    return jnp.multiply(constant, difference)
