"""Rules of operations: how fast a service with a limited number of hands works."""

from __future__ import annotations

import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, Float


def limited(
    amount: Float[ArrayLike, "*#batch"],
    capacity: Float[ArrayLike, "*#batch"],
    constant: Float[ArrayLike, "*#batch"],
) -> Float[Array, "*batch"]:
    """What is worked on at once has a limit: r = k min(x, c).

    Below the limit it is `first_order`. Above it the rate stays at k c, however
    much is waiting. It assumes that every hand works at the same speed, and that
    a hand is never idle while something waits. A counter with c bartenders, a
    ward with c beds and a harbour with c berths all have this form.

    Args:
        amount: What is there, x, both what waits and what is being worked on.
        capacity: How much can be worked on at once, c, in the unit of
            ``amount``.
        constant: How much one unit of capacity finishes per unit of time, k.

    Returns:
        The rate r at which the amount leaves.

    Examples:
        Three bartenders, 30 guests an hour each. Two guests keep two of them
        busy, and eight guests are served no faster than three:

        >>> import jax.numpy as jnp
        >>> from systemax.rules import limited
        >>> rate = limited(jnp.array([2.0, 3.0, 8.0]), 3.0, 30.0)
        >>> bool(jnp.allclose(rate, jnp.array([60.0, 90.0, 90.0])))
        True

    References:
        Whitt, W. (2004). Efficiency-driven heavy-traffic approximations for
        many-server queues with abandonments. Management Science 50(10),
        1449-1461. doi:10.1287/mnsc.1040.0279
    """
    # min(x, c)
    busy = jnp.minimum(amount, capacity)
    # r = k min(x, c)
    return jnp.multiply(constant, busy)
