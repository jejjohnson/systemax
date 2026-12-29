"""The two systems, against known solutions and against GeoBench's own code."""

from __future__ import annotations

from typing import Any

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import Array
from scipy import optimize

from systemax.core import Flow, total
from systemax.rules import first_order
from systemax.systems import (
    Drug,
    DrugParams,
    DrugState,
    Epidemic,
    EpidemicParams,
    EpidemicState,
)


HOURS = jnp.array([0.0, 0.5, 1.0, 2.0, 5.0, 12.0, 24.0])
WEEKS = 7.0 * jnp.arange(7)


def _levels(params: DrugParams, dose: float = 4.02) -> Array:
    model = Drug(params)
    found = model.integrate(
        model.start(dose), 0.0, 24.0, 0.05, saveat=dfx.SaveAt(ts=HOURS)
    )
    return model.level(found.ys)


def _weekly(params: EpidemicParams, ill: float = 0.02) -> Array:
    model = Epidemic(params)
    found = model.integrate(
        model.start(ill), 0.0, 42.0, 0.25, saveat=dfx.SaveAt(ts=WEEKS)
    )
    return model.new_cases(found.ys)


def test_the_drug_follows_its_exact_solution() -> None:
    """B(t) = D k_a (exp(−k_e t) − exp(−k_a t)) / (k_a − k_e)."""
    exact = 4.02 * 1.5 / 1.42 * (jnp.exp(-0.08 * HOURS) - jnp.exp(-1.5 * HOURS))
    found = _levels(DrugParams(absorption=1.5, loss=0.08, volume=0.5))
    np.testing.assert_allclose(found, exact / 0.5, rtol=1e-6, atol=1e-12)


def test_the_epidemic_ends_at_its_known_size() -> None:
    """With nearly nobody ill at first, the share z that is ever ill solves
    1 − z = exp(−R₀ z)."""
    params = EpidemicParams(contact=0.6, recovery=0.4)
    model = Epidemic(params)
    end = model.integrate(model.start(1e-7), 0.0, 600.0, 0.25).ys
    # 1 − z − exp(−R₀ z) = 0
    size = optimize.brentq(
        lambda share: 1.0 - share - np.exp(-1.5 * share), 0.1, 0.9, xtol=1e-14
    )
    np.testing.assert_allclose(end.over[-1], size, rtol=1e-5)
    assert end.ill[-1] < 1e-7


def test_an_epidemic_needs_r0_above_one() -> None:
    params = EpidemicParams(contact=0.3, recovery=0.4)
    model = Epidemic(params)
    assert jnp.allclose(model.reproduction_number, 0.75, rtol=1e-12)
    found = model.integrate(
        model.start(0.01), 0.0, 42.0, 0.25, saveat=dfx.SaveAt(ts=WEEKS)
    )
    assert jnp.all(jnp.diff(found.ys.ill) < 0)


# geobench 1c74f00, geobench.tutorials.balances.run: a Runge-Kutta scheme of
# its own in NumPy, on the same numbers. It shares no code with this package.
GEOBENCH_CASES = [
    0.11803166,
    0.17607941,
    0.13574004,
    0.06668407,
    0.02707893,
    0.01031319,
]
GEOBENCH_LEVELS = [
    0.0,
    4.14815494,
    5.9449531,
    6.81438173,
    5.68830251,
    3.25189297,
    1.24512673,
]


def test_geobench_s_own_code_gives_the_same_numbers() -> None:
    cases = _weekly(EpidemicParams(contact=0.55, recovery=1 / 2.6))
    np.testing.assert_allclose(cases, GEOBENCH_CASES, rtol=1e-5, atol=1e-7)
    levels = _levels(DrugParams(absorption=1.5, loss=0.08, volume=0.5))
    np.testing.assert_allclose(levels, GEOBENCH_LEVELS, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize(
    ("model", "start"),
    [
        (
            Epidemic(EpidemicParams(0.6, 0.4)),
            EpidemicState(jnp.array(0.9), jnp.array(0.1), jnp.array(0.0)),
        ),
        (
            Drug(DrugParams(1.5, 0.08, 0.5)),
            DrugState(jnp.array(4.0), jnp.array(0.0), jnp.array(0.0)),
        ),
    ],
    ids=["epidemic", "drug"],
)
def test_nothing_is_made_or_lost(model: Any, start: Any) -> None:
    times = jnp.linspace(0.0, 40.0, 9)
    found = model.integrate(start, 0.0, 40.0, 0.1, saveat=dfx.SaveAt(ts=times))
    np.testing.assert_allclose(total(found.ys), total(start), rtol=1e-13)


def test_the_pool_only_scales_what_is_seen() -> None:
    seen = _weekly(EpidemicParams(0.55, 0.4, pool=300.0))
    alone = _weekly(EpidemicParams(0.55, 0.4))
    np.testing.assert_allclose(seen, 300.0 * alone, rtol=1e-12)


@pytest.mark.parametrize(
    ("observe", "params"),
    [
        (_weekly, EpidemicParams(contact=0.55, recovery=0.4, pool=300.0)),
        (_levels, DrugParams(absorption=1.5, loss=0.08, volume=0.5)),
    ],
    ids=["epidemic", "drug"],
)
def test_the_gradient_agrees_with_finite_differences(observe: Any, params: Any) -> None:
    def cost(candidate: Any) -> Array:
        # 𝒥(θ) = ∑_i y_i(θ)²
        return jnp.sum(observe(candidate) ** 2)

    leaves, form = jax.tree.flatten(eqx.filter_grad(cost)(params))
    values = jax.tree.leaves(params)
    assert len(leaves) == 3
    for i, slope in enumerate(leaves):
        step = 1e-5 * values[i]
        up, down = list(values), list(values)
        up[i], down[i] = values[i] + step, values[i] - step
        rise = cost(form.unflatten(up)) - cost(form.unflatten(down))
        # ∂𝒥/∂θ_i ≈ (𝒥(θ_i + h) − 𝒥(θ_i − h)) / (2 h)
        expected = rise / (2 * step)
        np.testing.assert_allclose(slope, expected, rtol=1e-5)


def test_many_people_at_once() -> None:
    loss = jnp.array([0.06, 0.08, 0.1])

    def levels(one_loss: Array) -> Array:
        return _levels(DrugParams(absorption=1.5, loss=one_loss, volume=0.5))

    many = eqx.filter_jit(jax.vmap(levels))(loss)
    alone = jnp.stack([levels(one_loss) for one_loss in loss])
    np.testing.assert_allclose(many, alone, rtol=1e-12)


def _forgetting(state: EpidemicState, params: EpidemicParams) -> Array:
    return first_order(state.over, 0.01)


def test_a_process_is_added_as_a_flow() -> None:
    """People who are over it can fall ill again, so the illness stays."""
    params = EpidemicParams(contact=0.6, recovery=0.4)
    usual = Epidemic(params)
    model = Epidemic(params, usual.flows + Flow("over", "well", _forgetting))
    start = usual.start(0.01)
    end = model.integrate(start, 0.0, 3000.0, 0.5, max_steps=10_000).ys
    # at rest S = 1/R₀ = 2/3, and I = 0.01 (1 − S) / (0.4 + 0.01)
    np.testing.assert_allclose(end.well[-1], 2 / 3, rtol=1e-6)
    np.testing.assert_allclose(end.ill[-1], 0.01 / 0.41 / 3, rtol=1e-6)


def test_new_cases_are_the_infections_of_the_week() -> None:
    params = EpidemicParams(contact=0.6, recovery=0.4, pool=300.0)
    model = Epidemic(params)
    times = jnp.linspace(0.0, 28.0, 2801)
    states = model.integrate(
        model.start(0.01), 0.0, 28.0, 0.01, saveat=dfx.SaveAt(ts=times)
    ).ys
    rate = np.asarray(300.0 * 0.6 * states.well * states.ill)
    weekly = [np.trapezoid(rate[i : i + 701], dx=0.01) for i in range(0, 2800, 700)]
    seen = model.new_cases(jax.tree.map(lambda leaf: leaf[::700], states))
    np.testing.assert_allclose(seen, weekly, rtol=1e-5)


@pytest.mark.parametrize(
    "model",
    [Epidemic(EpidemicParams(0.6, 0.4)), Drug(DrugParams(1.5, 0.08, 0.5))],
    ids=["epidemic", "drug"],
)
def test_the_start_keeps_the_precision_of_an_array(model: Any) -> None:
    """The tests run in float64, which a float32 array must not become."""
    single = model.start(jnp.asarray(0.25, dtype=jnp.float32))
    assert {leaf.dtype for leaf in jax.tree.leaves(single)} == {jnp.dtype("float32")}
    # anything else takes the default precision, a whole number included
    for number in (0.25, 1):
        leaves = jax.tree.leaves(model.start(number))
        assert {leaf.dtype for leaf in leaves} == {jnp.dtype("float64")}
