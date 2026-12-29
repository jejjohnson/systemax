"""The rules, against their formulas."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from systemax.rules import arrhenius, exchange, first_order, mass_action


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


def test_exchange_is_k_times_the_difference() -> None:
    warm = jnp.array([4.0, 2.0, 1.0])
    assert jnp.array_equal(exchange(warm, 2.0, 0.5), jnp.array([1.0, 0.0, -0.5]))
    # What one side loses the other gains.
    assert exchange(3.0, 7.0, 0.25) == -exchange(7.0, 3.0, 0.25)
    assert jax.grad(exchange, argnums=(0, 1))(3.0, 7.0, 0.25) == (0.25, -0.25)


def test_arrhenius_is_a_line_in_one_over_temperature() -> None:
    warm = jnp.array([300.0, 400.0, 500.0])
    found = jnp.log(arrhenius(warm, 3.0, 50_000.0))
    np.testing.assert_allclose(found, np.log(3.0) - 50_000.0 / 8.314462618 / warm)


def test_arrhenius_grows_by_the_barrier_over_r_t_squared() -> None:
    """d ln k / dT = Eₐ/(R T²)."""
    slope = jax.grad(lambda t: jnp.log(arrhenius(t, 3.0, 50_000.0)))(400.0)
    np.testing.assert_allclose(slope, 50_000.0 / 8.314462618 / 400.0**2, rtol=1e-6)
