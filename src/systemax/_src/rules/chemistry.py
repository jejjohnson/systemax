"""Rules of chemistry: rates that hold for amounts of anything.

A rule knows no system. It takes amounts and a constant, and returns how much
moves per unit of time. The constant and how far to trust the rule belong to
the system that uses it.
"""

from __future__ import annotations

import jax.numpy as jnp
from jaxtyping import Array, ArrayLike


# J/(mol K), exact since the SI of 2019
_GAS_CONSTANT = 8.31446261815324


def arrhenius(
    temperature: ArrayLike, prefactor: ArrayLike, barrier: ArrayLike
) -> Array:
    """How the constant of a reaction grows with temperature: k = A exp(−Eₐ/(R T)).

    It assumes one barrier, the same at every temperature. What comes back is a
    constant for another rule, such as `first_order`.

    Args:
        temperature: The absolute temperature T, in K and above zero.
        prefactor: The constant with no barrier in the way, A, per unit of time.
        barrier: The energy that a mole of the reaction needs, Eₐ in J/mol.

    Returns:
        The constant k, in the unit of the prefactor.

    Examples:
        >>> round(arrhenius(400.0, 1.0, 50000.0).item() * 1e7, 2)
        2.96
        >>> arrhenius(400.0, 2.0, 0.0).item()
        2.0

    References:
        Arrhenius, S. (1889). Über die Reaktionsgeschwindigkeit bei der
        Inversion von Rohrzucker durch Säuren. Zeitschrift für Physikalische
        Chemie 4U, 226-248. doi:10.1515/zpch-1889-0416
    """
    exponent = jnp.divide(barrier, jnp.multiply(_GAS_CONSTANT, temperature))
    return jnp.multiply(prefactor, jnp.exp(-exponent))


def first_order(amount: ArrayLike, constant: ArrayLike) -> Array:
    """A fixed share of an amount moves per unit of time: r = k x.

    The amount left alone falls as x(t) = x(0) exp(−k t), and stays 1/k on
    average.

    Args:
        amount: The amount x that is left.
        constant: The share k that moves, per unit of time.

    Returns:
        The rate r, in the unit of x per unit of time.

    Examples:
        >>> first_order(4.0, 0.5).item()
        2.0

    References:
        Rutherford, E., and Soddy, F. (1902). The cause and nature of
        radioactivity, part I. Philosophical Magazine 4, 370-396.
        doi:10.1080/14786440209462856
    """
    return jnp.multiply(constant, amount)


def mass_action(first: ArrayLike, second: ArrayLike, constant: ArrayLike) -> Array:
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
        >>> mass_action(0.5, 0.5, 2.0).item()
        0.5

    References:
        Waage, P., and Guldberg, C. M. (1864). Studies concerning affinity.
        English translation: Journal of Chemical Education 63, 1044 (1986).
        doi:10.1021/ed063p1044
    """
    return jnp.multiply(constant, first) * second
