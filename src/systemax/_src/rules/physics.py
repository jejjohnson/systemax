"""Rules of physics: rates that hold for heat, mass or momentum alike."""

from __future__ import annotations

import jax.numpy as jnp
from jaxtyping import Array, ArrayLike


def exchange(first: ArrayLike, second: ArrayLike, constant: ArrayLike) -> Array:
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
        >>> exchange(5.0, 3.0, 0.5).item()
        1.0
        >>> exchange(3.0, 5.0, 0.5).item()
        -1.0

    References:
        Newton, I. (1701). Scala graduum caloris. Philosophical Transactions of
        the Royal Society 22, 824-829. doi:10.1098/rstl.1700.0082
        Fick, A. (1855). Ueber Diffusion. Annalen der Physik 170, 59-86.
        doi:10.1002/andp.18551700105
    """
    return jnp.multiply(constant, jnp.subtract(first, second))
