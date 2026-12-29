"""The rules, against their formulas."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from systemax.rules import first_order, mass_action


def test_first_order_is_k_x() -> None:
    amounts = jnp.array([0.0, 2.0, 5.0])
    assert jnp.array_equal(first_order(amounts, 0.5), jnp.array([0.0, 1.0, 2.5]))


def test_mass_action_is_k_x_y() -> None:
    assert mass_action(jnp.array(3.0), jnp.array(4.0), jnp.array(0.5)) == 6.0
    # Its slope in each amount is the constant times the other.
    slopes = jax.grad(mass_action, argnums=(0, 1))(3.0, 4.0, 0.5)
    assert slopes == (2.0, 1.5)


def test_mass_action_with_an_amount_that_stays_is_first_order() -> None:
    amounts = jnp.linspace(0.0, 2.0, 5)
    assert jnp.allclose(mass_action(amounts, 3.0, 0.5), first_order(amounts, 1.5))
