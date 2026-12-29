"""The rules: their formulas, their slopes, and what holds for any amounts."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given, strategies as st

from systemax.rules import first_order, mass_action


AMOUNTS = st.floats(0.0, 1e3)
CONSTANTS = st.floats(0.0, 1e2)

#: Each rule with numbers to evaluate it at, the constant last.
CASES = [(first_order, (3.0, 0.5)), (mass_action, (3.0, 4.0, 0.5))]
each_rule = pytest.mark.parametrize(("rule", "numbers"), CASES, ids=["first", "mass"])


def test_first_order_is_k_x() -> None:
    amounts = jnp.array([0.0, 2.0, 5.0])
    assert jnp.array_equal(first_order(amounts, 0.5), jnp.array([0.0, 1.0, 2.5]))


def test_mass_action_is_k_x_y() -> None:
    assert mass_action(jnp.array(3.0), jnp.array(4.0), jnp.array(0.5)) == 6.0
    # ∂r/∂x = k y, ∂r/∂y = k x
    slopes = jax.grad(mass_action, argnums=(0, 1))(3.0, 4.0, 0.5)
    assert slopes == (2.0, 1.5)


def test_mass_action_with_an_amount_that_stays_is_first_order() -> None:
    amounts = jnp.linspace(0.0, 2.0, 5)
    rate = mass_action(amounts, 3.0, 0.5)
    assert jnp.allclose(rate, first_order(amounts, 1.5), rtol=1e-12)


@given(amount=AMOUNTS, constant=CONSTANTS, factor=st.floats(0.0, 10.0))
def test_first_order_grows_in_step_with_the_amount(
    amount: float, constant: float, factor: float
) -> None:
    rate = first_order(amount, constant)
    assert rate >= 0.0
    scaled = first_order(factor * amount, constant)
    np.testing.assert_allclose(scaled, factor * rate, rtol=1e-12, atol=1e-300)


@given(first=AMOUNTS, second=AMOUNTS, constant=CONSTANTS)
def test_mass_action_does_not_care_who_meets_whom(
    first: float, second: float, constant: float
) -> None:
    rate = mass_action(first, second, constant)
    assert rate >= 0.0
    swapped = mass_action(second, first, constant)
    np.testing.assert_allclose(swapped, rate, rtol=1e-12, atol=1e-300)


@each_rule
def test_the_slopes_agree_with_central_differences(
    rule: Callable[..., Any], numbers: tuple[float, ...]
) -> None:
    slopes = jax.jacrev(rule, argnums=tuple(range(len(numbers))))(*numbers)
    step = 1e-6
    for position, slope in enumerate(slopes):
        up, down = list(numbers), list(numbers)
        up[position] += step
        down[position] -= step
        # ∂r/∂x_i ≈ (r(x_i + h) − r(x_i − h)) / (2 h)
        expected = (rule(*up) - rule(*down)) / (2 * step)
        np.testing.assert_allclose(slope, expected, rtol=1e-8)


@each_rule
def test_a_rule_is_the_same_eager_compiled_and_mapped(
    rule: Callable[..., Any], numbers: tuple[float, ...]
) -> None:
    factors = jnp.array([0.0, 0.5, 2.0])
    columns = [factors * number for number in numbers]
    looped = jnp.stack([rule(*row) for row in zip(*columns, strict=True)])
    for rates in (rule(*columns), jax.jit(rule)(*columns), jax.vmap(rule)(*columns)):
        np.testing.assert_allclose(rates, looped, rtol=1e-12)
