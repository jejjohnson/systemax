"""The systems, against known solutions and against GeoBench's own code."""

from __future__ import annotations

import dataclasses
from typing import Any

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import Array
from scipy import linalg, optimize

from systemax.core import Flow, frozen, total
from systemax.exceptions import ValidationError
from systemax.rules import first_order
from systemax.systems import (
    Account,
    AccountParams,
    Cellar,
    CellarParams,
    Country,
    CountryParams,
    Drug,
    DrugParams,
    DrugState,
    Epidemic,
    EpidemicParams,
    EpidemicState,
    Queue,
    QueueParams,
    Roast,
    RoastParams,
    Roughness,
    RoughnessParams,
    Training,
    TrainingParams,
)


HOURS = jnp.array([0.0, 0.5, 1.0, 2.0, 5.0, 12.0, 24.0])
WEEKS = 7.0 * jnp.arange(7)
MINUTES = 60.0 * jnp.arange(0, 181)


ROAST = Roast(
    RoastParams(
        radius=0.05,
        spread=1.3e-7,
        transfer=6e-6,
        oven=453.15,
        browning=1.0,
        barrier=5e4,
    )
)


_FITTED = dict(baseline=250.0, gain=0.025, cost=0.05, slow_days=42.0, fast_days=7.0)
TRAINING = Training(TrainingParams(**_FITTED))
WANTED = jnp.array([12.0, 30.0, 8.0, 20.0, 5.0, 14.0])
PRICES = jnp.array([[50.0, 20.0], [55.0, 19.0], [40.0, 25.0], [42.0, 24.0]])
PARTS = jnp.array([[0.5, 0.3]] * 4)
RETURNS = jnp.array([0.004, -0.05, 0.02, 0.001, -0.006])
ACCOUNT = Account(AccountParams(interest=0.001, fee=0.01))
ROUGH = Roughness(RoughnessParams(usual=0.01, reaction=0.1, memory=20.0))
_LAND = dict(
    public=20.0,
    exports=15.0,
    lending=5.0,
    tax=0.3,
    imports=0.2,
    hiring=0.25,
    saving=0.5,
    term=4.0,
    pay=0.04,
)
COUNTRY = Country(CountryParams(**_LAND))
BUYING = jnp.array([20.0, 30.0, 10.0, 25.0])
LENDING = jnp.array([5.0, 0.0, 12.0, 6.0])
DIARY = np.array([0.0, 50.0, 0.0, 80.0, 30.0, 0.0, 0.0, 120.0])


def _season_powers(params: TrainingParams) -> Array:
    model = Training(params)
    return model.power(model.season(model.start(), jnp.asarray(DIARY)))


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


def _roast(params: RoastParams, start: float = 278.15) -> tuple[Roast, Any]:
    model = Roast(params)
    found = model.integrate(
        model.start(start), 0.0, 10_800.0, 60.0, saveat=dfx.SaveAt(ts=MINUTES)
    )
    return model, found.ys


def _browned(params: RoastParams) -> Array:
    _, states = _roast(params)
    return 1e3 * states.browned[::30]


def _evening_out(params: QueueParams) -> Array:
    model = Queue(params)
    hours = model.evening(model.start(), jnp.array([40.0, 130.0, 60.0]))
    return jnp.stack([hours.served, hours.left, model.wait(hours)])


def _spoilt(params: CellarParams) -> Array:
    model = Cellar(params)
    return model.season(model.start(9.0), WANTED, jnp.full(6, 20.0)).wasted


def _grown(params: AccountParams) -> Array:
    model = Account(params)
    when = jnp.array([True, False, True, True])
    states = model.season(model.start(1000.0, 2), PRICES, PARTS, when)
    return model.wealth(states, PRICES)


def _rough(params: RoughnessParams) -> Array:
    model = Roughness(params)
    return 1e4 * model.season(model.start(), RETURNS).variance


def _paid(params: CountryParams) -> Array:
    model = Country(params)
    states = model.years(model.start(), BUYING, LENDING)
    # an account of its own for each number that the wages do not read
    return jnp.stack([model.jobs(states), 100.0 * states.banks, model.wages(states)])


def _probed(params: RoastParams) -> Array:
    model, states = _roast(params)
    return model.centre(states)[::30] / 300.0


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
        (_season_powers, TrainingParams(**_FITTED)),
        (_spoilt, CellarParams(3.0)),
        (_evening_out, QueueParams(100.0, 30.0, 3.0, 0.25)),
        (_grown, AccountParams(0.001, 0.01)),
        (_rough, RoughnessParams(0.01, 0.1, 20.0)),
        (_paid, CountryParams(**_LAND)),
        (_probed, RoastParams(0.05, 1.3e-7, 6e-6, 453.15, 1.0, 5e4)),
        (_browned, RoastParams(0.05, 1.3e-7, 6e-6, 453.15, 1.0, 5e4)),
    ],
    ids=[
        "epidemic",
        "drug",
        "training",
        "cellar",
        "queue",
        "account",
        "roughness",
        "country",
        "roast-centre",
        "roast-crust",
    ],
)
def test_the_gradient_agrees_with_finite_differences(observe: Any, params: Any) -> None:
    @eqx.filter_jit  # compiled once, not once for each number
    def cost(candidate: Any) -> Array:
        # 𝒥(θ) = ∑_i y_i(θ)²
        return jnp.sum(observe(candidate) ** 2)

    leaves, form = jax.tree.flatten(eqx.filter_grad(cost)(params))
    values = jax.tree.leaves(params)
    assert len(leaves) == len(values)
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
    [
        Epidemic(EpidemicParams(0.6, 0.4)),
        Drug(DrugParams(1.5, 0.08, 0.5)),
        ROAST,
        Queue(QueueParams(100.0, 30.0, 3.0, 0.25)),
        Cellar(CellarParams(3.0)),
    ],
    ids=["epidemic", "drug", "roast", "queue", "cellar"],
)
def test_the_start_keeps_the_precision_of_an_array(model: Any) -> None:
    """The tests run in float64, which a float32 array must not become."""
    single = model.start(jnp.asarray(0.25, dtype=jnp.float32))
    assert {leaf.dtype for leaf in jax.tree.leaves(single)} == {jnp.dtype("float32")}
    # anything else takes the default precision, a whole number included
    for number in (0.25, 1):
        leaves = jax.tree.leaves(model.start(number))
        assert {leaf.dtype for leaf in leaves} == {jnp.dtype("float64")}


def _exact_ball(params: RoastParams, start: float) -> tuple[np.ndarray, np.ndarray]:
    """The centre and the surface of a ball, by the series of Carslaw and Jaeger.

    (T − T_oven)/(T₀ − T_oven) = ∑_n c_n exp(−z_n² α t/L²) sin(z_n r)/(z_n r), with
    c_n = 4 (sin z_n − z_n cos z_n)/(2 z_n − sin 2z_n) and 1 − z_n cot z_n = u L/α.
    """
    ratio = float(params.transfer * params.radius / params.spread)
    roots = np.array(
        [
            optimize.brentq(
                lambda root: (1.0 - ratio) * np.sin(root) - root * np.cos(root),
                term * np.pi + 1e-9,
                (term + 1) * np.pi - 1e-9,
            )
            for term in range(40)
        ]
    )
    weights = 4 * (np.sin(roots) - roots * np.cos(roots))
    weights /= 2 * roots - np.sin(2 * roots)
    # the series needs many terms at first, so it starts after five minutes
    spread = float(params.spread / params.radius**2) * np.asarray(MINUTES[5:])
    fading = weights * np.exp(-np.outer(spread, roots**2))
    gap = start - float(params.oven)
    centre = float(params.oven) + gap * fading.sum(axis=1)
    surface = float(params.oven) + gap * (fading @ (np.sin(roots) / roots))
    return centre, surface


@pytest.mark.parametrize("oven", [393.15, 453.15, 513.15])
@pytest.mark.parametrize("transfer", [3e-6, 6e-6, 1e-5, 1.0])
def test_three_zones_follow_the_exact_ball(transfer: float, oven: float) -> None:
    """The centre is done within 4 % of the exact minute; the surface is within 2 K.

    With no air in the way, the last ``transfer``, the minute is within 6 %.
    """
    params = RoastParams(0.05, 1.3e-7, transfer, oven, 1.0, 5e4)
    model, states = _roast(params)
    centre, surface = _exact_ball(params, 278.15)
    minutes = np.arange(181)
    done = np.interp(336.15, model.centre(states), minutes)
    exact = np.interp(336.15, centre, minutes[5:])
    np.testing.assert_allclose(done, exact, rtol=0.06 if transfer == 1.0 else 0.04)
    np.testing.assert_allclose(model.surface(states)[15:], surface[10:], atol=2.0)


def test_a_surface_with_no_air_in_the_way_is_as_hot_as_the_oven() -> None:
    params = RoastParams(0.05, 1.3e-7, jnp.inf, 453.15, 1.0, 5e4)
    model, states = _roast(params)
    np.testing.assert_allclose(model.surface(states), 453.15, rtol=1e-12)


def test_the_food_gains_what_the_oven_gives() -> None:
    _, states = _roast(ROAST.params)
    average = states.centre + states.middle + states.crust
    np.testing.assert_allclose(average - 278.15, -states.oven, atol=1e-9)


def test_a_crust_at_a_steady_temperature_browns_at_a_steady_rate() -> None:
    """At the oven's temperature throughout, B = A exp(−E_a/(R T)) t."""
    _, states = _roast(ROAST.params, start=453.15)
    rate = np.exp(-50_000.0 / (8.314462618 * 453.15))
    np.testing.assert_allclose(
        states.browned, rate * np.asarray(MINUTES), rtol=1e-6, atol=1e-12
    )


def test_a_hotter_oven_is_sooner_and_browner() -> None:
    done, brown = [], []
    for oven in (393.15, 453.15, 513.15):
        model, states = _roast(RoastParams(0.05, 1.3e-7, 6e-6, oven, 1.0, 5e4))
        done.append(np.interp(336.15, model.centre(states), MINUTES))
        brown.append(np.interp(done[-1], MINUTES, states.browned))
    assert done[0] > done[1] > done[2]
    assert brown[0] < brown[1] < brown[2]


def test_the_crust_browns_at_the_temperature_of_its_surface() -> None:
    """B = ∫ A exp(−E_a/(R T_s)) dt, with T_s from the exact series."""
    params = RoastParams(0.05, 1.3e-7, 6e-6, 453.15, 1.0, 5e4)
    _, states = _roast(params)
    _, surface = _exact_ball(params, 278.15)
    rate = np.exp(-50_000.0 / (8.314462618 * surface[10:]))
    expected = np.trapezoid(rate, dx=60.0)
    found = states.browned[-1] - states.browned[15]
    np.testing.assert_allclose(found, expected, rtol=0.01)


def test_the_surface_reads_a_frozen_parameter() -> None:
    held = Roast(RoastParams(0.05, 1.3e-7, frozen(6e-6), 453.15, 1.0, 5e4))
    state = ROAST.start(278.15)
    np.testing.assert_allclose(held.surface(state), ROAST.surface(state), rtol=1e-12)


def test_training_is_the_sum_of_what_each_session_left() -> None:
    # F_n = k₁ ∑_{i ≤ n} w_i exp(−(n − i)/τ₁), as GeoKnowledge's fitness_fatigue_model
    states = TRAINING.season(TRAINING.start(), jnp.asarray(DIARY))
    days = np.arange(len(DIARY))
    ages = days[:, None] - days
    fading = np.where(ages >= 0, np.exp(-ages / 42.0), 0.0)
    recovering = np.where(ages >= 0, np.exp(-ages / 7.0), 0.0)
    np.testing.assert_allclose(states.fitness, 0.025 * fading @ DIARY, rtol=1e-7)
    np.testing.assert_allclose(states.fatigue, 0.05 * recovering @ DIARY, rtol=1e-7)
    np.testing.assert_allclose(states.season_load, np.cumsum(DIARY))


def test_a_steady_season_settles_where_a_day_gains_what_it_loses() -> None:
    # F = k₁ w / (1 − exp(−1/τ₁)), the sum of a geometric series
    states = TRAINING.season(TRAINING.start(), jnp.full(1000, 60.0))
    np.testing.assert_allclose(
        states.fitness[-1], 0.025 * 60.0 / -np.expm1(-1 / 42.0), rtol=1e-6
    )
    np.testing.assert_allclose(
        states.fatigue[-1], 0.05 * 60.0 / -np.expm1(-1 / 7.0), rtol=1e-6
    )


def test_one_session_pays_off_after_six_days_and_most_after_three_weeks() -> None:
    # p = p₀ where k₁ exp(−t/τ₁) = k₂ exp(−t/τ₂): t = ln(k₂/k₁) τ₁τ₂/(τ₁ − τ₂) = 5.8,
    # and p is highest at t = ln(k₂τ₁/(k₁τ₂)) τ₁τ₂/(τ₁ − τ₂) = 20.9 days
    loads = jnp.zeros(60)
    power = TRAINING.power(TRAINING.season(TRAINING.start(100.0), loads)) - 250.0
    assert power[4] < 0.0 < power[5]  # five and six days after the session
    assert int(jnp.argmax(power)) + 1 == 21


def test_the_season_can_go_on_from_where_it_stopped() -> None:
    loads = jnp.asarray(DIARY)
    whole = TRAINING.season(TRAINING.start(), loads)
    first = TRAINING.season(TRAINING.start(), loads[:3])
    halfway = jax.tree.map(lambda leaf: leaf[-1], first)
    second = TRAINING.season(halfway, loads[3:])
    np.testing.assert_allclose(TRAINING.power(second), TRAINING.power(whole)[3:])


@pytest.mark.parametrize("name", list(_FITTED))
@pytest.mark.parametrize("shared", [True, False], ids=["one-diary", "own-diaries"])
def test_a_squad_is_each_person_alone(name: str, shared: bool) -> None:
    # eight people and eight days: a mix-up of the two axes keeps the shape
    values = _FITTED[name] * np.linspace(0.8, 1.2, 8)
    diaries = np.stack([np.roll(DIARY, i) for i in range(8)], axis=1)
    if shared:
        diaries = np.repeat(DIARY[:, None], 8, axis=1)
    squad = Training(TrainingParams(**{**_FITTED, name: values}))
    found = squad.power(squad.season(squad.start(), DIARY if shared else diaries))
    for i in (0, 7):
        alone = Training(TrainingParams(**{**_FITTED, name: values[i]}))
        own = alone.power(alone.season(alone.start(), diaries[:, i]))
        np.testing.assert_allclose(found[:, i], own)


def test_training_takes_a_diary_of_whole_numbers() -> None:
    whole = TRAINING.season(TRAINING.start(), DIARY.astype(int))
    np.testing.assert_allclose(TRAINING.power(whole), _season_powers(TRAINING.params))


# --- the bar ---


def test_what_was_bought_is_on_the_shelf_sold_or_wasted() -> None:
    model = Cellar(CellarParams(2.0))
    states = model.season(model.start(9.0), WANTED, jnp.full(6, 20.0))
    there = states.shelf + states.sold + states.wasted
    np.testing.assert_allclose(states.bought, there, rtol=1e-12)
    np.testing.assert_allclose(states.sold + states.missed, np.cumsum(WANTED))
    # the first day by hand: 9 exp(−1/2) are left, then 20 are there and 12 sell
    np.testing.assert_allclose(states.wasted[0], 9.0 * -np.expm1(-0.5), rtol=1e-4)
    np.testing.assert_allclose(states.shelf[0], 8.0)


def test_the_till_shows_the_smaller_of_shelf_and_demand() -> None:
    model = Cellar(CellarParams(2.0))
    states = model.season(model.start(), WANTED, jnp.full(6, 20.0))
    np.testing.assert_allclose(model.till(states), np.minimum(WANTED, 20.0))
    second = jax.tree.map(lambda leaf: leaf[3:], states)
    np.testing.assert_allclose(
        model.till(second, before=states.sold[2]), np.minimum(WANTED, 20.0)[3:]
    )


def test_a_full_shelf_is_not_filled_up_further() -> None:
    model = Cellar(CellarParams(1000.0))
    states = model.season(model.start(50.0), WANTED[:1], jnp.array([20.0]))
    np.testing.assert_allclose(states.bought, 50.0)


def test_the_cheapest_level_covers_the_share_of_days_that_theory_gives() -> None:
    # q = c_m/(c_m + c_w (1 − exp(−1/τ))), after Arrow, Harris and Marschak (1951)
    wanted = np.random.default_rng(0).poisson(40.0, 4000).astype(float)
    levels = np.arange(40.0, 60.0)
    model = Cellar(CellarParams(3.0))
    states = model.season(
        model.start(), wanted[:, None], np.broadcast_to(levels, (4000, 20))
    )
    cost = 4.0 * states.missed[-1] + 1.0 * states.wasted[-1]
    share = 4.0 / (4.0 + 1.0 * -np.expm1(-1.0 / 3.0))
    # the sampling error of a quantile at 93% of 4000 days is well below one
    assert abs(levels[int(jnp.argmin(cost))] - np.quantile(wanted, share)) <= 1.0


def _waiting_by_chance(arrivals: float, pace: float, staff: int, patience: float):
    """The mean number who wait, from the balance of a birth and death chain."""
    many = np.arange(1, 3000)
    leaving = pace * np.minimum(many, staff) + np.maximum(many - staff, 0) / patience
    # p_k = p_{k−1} λ/(μ min(k, n) + θ max(k − n, 0))
    log_share = np.concatenate([[0.0], np.cumsum(np.log(arrivals / leaving))])
    share = np.exp(log_share - log_share.max())
    return np.maximum(np.arange(3000) - staff, 0) @ share / share.sum()


@pytest.mark.parametrize(
    ("arrivals", "staff", "off_by"),
    # a rush at a large counter, one at a small counter, and a counter that
    # can just keep up, where chance is all there is
    [(1200.0, 30, 1e-3), (120.0, 3, 0.5), (90.0, 3, 3.0)],
)
def test_the_queue_against_guests_who_come_by_chance(
    arrivals: float, staff: int, off_by: float
) -> None:
    model = Queue(QueueParams(arrivals, 30.0, staff, 0.25))
    hours = model.evening(model.start(), jnp.full(8, arrivals))
    waiting = max(float(hours.counter[-1]) - staff, 0.0)
    exact = _waiting_by_chance(arrivals, 30.0, staff, 0.25)
    assert abs(waiting - exact) < off_by
    # without chance the queue is never too long
    assert waiting < exact + 1e-3


def test_every_guest_is_at_the_counter_served_or_gone() -> None:
    model = Queue(QueueParams(100.0, 30.0, 3.0, 0.25))
    arrivals = jnp.array([20.0, 130.0, 60.0])
    states = model.evening(model.start(2.0), arrivals)
    np.testing.assert_allclose(total(states), 2.0 + np.cumsum(arrivals), rtol=1e-12)
    # and one evening of steady arrivals is what the parameters alone give
    steady = model.evening(model.start(2.0), jnp.full(3, 100.0))
    alone = model.integrate(model.start(2.0), 0.0, 3.0, 1.0 / 60.0).ys
    np.testing.assert_allclose(steady.left[-1], alone.left[-1], rtol=1e-6)


def test_the_wait_is_the_time_in_which_those_ahead_are_gone() -> None:
    # nobody else comes: the 20 who wait are served or give up after w hours
    model = Queue(QueueParams(0.0, 30.0, 3.0, 0.25))
    start = model.start(23.0)
    end = model.integrate(start, 0.0, model.wait(start), 1e-3).ys
    np.testing.assert_allclose(end.counter[-1], 3.0, rtol=1e-6)


@pytest.mark.parametrize("name", ["arrivals", "pace", "staff", "patience"])
def test_many_counters_are_each_one_alone(name: str) -> None:
    usual = dict(arrivals=100.0, pace=30.0, staff=3.0, patience=0.25)
    values = usual[name] * np.array([0.8, 1.0, 1.2])
    arrivals = jnp.array([40.0, 130.0, 60.0])
    many = Queue(QueueParams(**{**usual, name: values}))
    found = many.wait(many.evening(many.start(), arrivals))
    alone = Queue(QueueParams(**{**usual, name: values[2]}))
    np.testing.assert_allclose(
        found[:, 2], alone.wait(alone.evening(alone.start(), arrivals)), rtol=1e-12
    )


def test_goods_with_other_shelf_lives_are_each_one_alone() -> None:
    lives, levels = np.array([1.5, 3.0, 9.0]), jnp.full(6, 20.0)
    many = Cellar(CellarParams(lives))
    found = many.season(many.start(5.0), WANTED, levels).wasted
    alone = Cellar(CellarParams(9.0))
    np.testing.assert_allclose(
        found[:, 2], alone.season(alone.start(5.0), WANTED, levels).wasted
    )


def test_nobody_is_served_where_nobody_works() -> None:
    model = Queue(QueueParams(100.0, 30.0, jnp.array([0.0, 3.0]), 0.25))
    np.testing.assert_allclose(model.wait(model.start()), [jnp.inf, 0.0])

    def busy(staff: Array) -> Array:
        open_ = Queue(QueueParams(100.0, 30.0, staff, 0.25))
        return open_.wait(open_.start(8.0))[1]

    slope = jax.grad(busy)(jnp.array([0.0, 3.0]))
    assert jnp.isfinite(slope).all()


def _as(state: Any, kind: type) -> Any:
    return jax.tree.map(lambda leaf: leaf.astype(kind), state)


@pytest.mark.parametrize("kind", [np.float32, np.float64])
def test_a_diary_keeps_the_precision_of_the_state(kind: type) -> None:
    first = jnp.zeros((), kind)
    diary = jnp.full(3, 20.0, jnp.float32)
    queue = Queue(QueueParams(100.0, 30.0, 3.0, 0.25))
    cellar = Cellar(CellarParams(3.0))
    states = (
        queue.evening(queue.start(first), diary),
        cellar.season(cellar.start(first), WANTED[:3], diary),
        TRAINING.season(TRAINING.start(first), diary),
        ACCOUNT.season(ACCOUNT.start(first, 2), PRICES, PARTS, jnp.ones(4, bool)),
        ROUGH.season(_as(ROUGH.start(), kind), RETURNS),
        COUNTRY.years(_as(COUNTRY.start(), kind), BUYING, LENDING),
    )
    assert all(leaf.dtype == kind for leaf in jax.tree.leaves(states))


# --- savings ---


def test_cash_earns_compound_interest() -> None:
    model = Account(AccountParams(interest=0.01, fee=0.0))
    end = model.integrate(model.start(100.0, 1), 0.0, 30.0, 1.0).ys
    np.testing.assert_allclose(end.cash[-1], 100.0 * np.exp(0.3), rtol=1e-9)


def test_a_trade_costs_the_shares_and_the_fee() -> None:
    model = Account(AccountParams(interest=0.0, fee=0.01))
    bought = model.trade(model.start(1000.0, 2), PRICES[0], jnp.array([10.0, 5.0]))
    # 10·50 + 5·20 = 600, and 1% of it is 6
    np.testing.assert_allclose([bought.cash, bought.fees], [394.0, 6.0])
    sold = model.trade(bought, PRICES[0], jnp.array([-10.0, -5.0]))
    np.testing.assert_allclose([sold.cash, sold.fees], [988.0, 12.0])
    np.testing.assert_allclose(sold.shares, 0.0)


def test_only_prices_and_fees_change_the_wealth() -> None:
    model = Account(AccountParams(interest=0.0, fee=0.01))
    states = model.season(model.start(1000.0, 2), PRICES, PARTS, jnp.ones(4, bool))
    wealth = model.wealth(states, PRICES)
    held = jnp.sum(states.shares[:-1] * (PRICES[1:] - PRICES[:-1]), axis=-1)
    np.testing.assert_allclose(jnp.diff(wealth), held - jnp.diff(states.fees))


def test_rebalancing_gives_each_asset_its_share_of_the_wealth() -> None:
    model = Account(AccountParams(interest=0.0, fee=0.01))
    state = model.trade(model.start(1000.0, 2), PRICES[0], jnp.array([3.0, -4.0]))
    after = model.rebalance(state, PRICES[1], PARTS[0])
    np.testing.assert_allclose(
        after.shares * PRICES[1], PARTS[0] * model.wealth(state, PRICES[1])
    )


def test_an_account_trades_only_on_the_days_it_is_told_to() -> None:
    when = jnp.array([False, True, False, False])
    states = ACCOUNT.season(ACCOUNT.start(1000.0, 2), PRICES, PARTS, when)
    np.testing.assert_array_equal(states.shares[0], 0.0)
    np.testing.assert_array_equal(states.shares[1], states.shares[3])
    assert states.fees[0] == 0.0
    assert states.fees[1] == states.fees[3] > 0.0


@pytest.mark.parametrize("name", ["interest", "fee"])
def test_many_accounts_are_each_one_alone(name: str) -> None:
    usual = dict(interest=0.001, fee=0.01)
    # as many accounts as days, so a mix-up of the two would not raise
    values = usual[name] * np.arange(4.0)
    when = jnp.ones(4, bool)
    many = Account(AccountParams(**{**usual, name: values}))
    found = many.season(many.start(1000.0, 2), PRICES[:, None], PARTS[:, None], when)
    alone = Account(AccountParams(**{**usual, name: values[2]}))
    one = alone.season(alone.start(1000.0, 2), PRICES, PARTS, when)
    np.testing.assert_allclose(found.cash[:, 2], one.cash)
    np.testing.assert_allclose(found.shares[:, 2], one.shares)
    np.testing.assert_allclose(
        many.wealth(found, PRICES[:, None])[:, 2], alone.wealth(one, PRICES)
    )


def test_the_roughness_is_garch_1_1() -> None:
    # Bollerslev (1986): v_{n+1} = ω + α y_n² + β v_n
    kept = np.exp(-1.0 / 20.0)
    alpha, beta, omega = 0.1 * kept, 0.9 * kept, 1e-4 * (1.0 - kept)
    expected = [1e-4]
    for day_return in np.asarray(RETURNS[:-1]):
        expected.append(omega + alpha * day_return**2 + beta * expected[-1])
    states = ROUGH.season(ROUGH.start(), RETURNS)
    np.testing.assert_allclose(states.variance, expected, rtol=1e-8)
    np.testing.assert_allclose(ROUGH.swing(states), np.sqrt(expected), rtol=1e-8)


def test_a_forecast_of_the_roughness_has_not_seen_its_own_day() -> None:
    def forecast(returns: Array) -> Array:
        return ROUGH.season(ROUGH.start(), returns).variance

    reads = jax.jacrev(forecast)(RETURNS)
    np.testing.assert_array_equal(jnp.triu(reads), 0.0)
    assert (jnp.abs(jnp.diag(reads, -1)) > 0.0).all()


@pytest.mark.parametrize("name", ["usual", "reaction", "memory"])
def test_many_markets_are_each_one_alone(name: str) -> None:
    usual = dict(usual=0.01, reaction=0.1, memory=20.0)
    values = usual[name] * np.arange(1.0, 6.0)
    many = Roughness(RoughnessParams(**{**usual, name: values}))
    alone = Roughness(RoughnessParams(**{**usual, name: values[2]}))
    # as many markets as days, so a mix-up of the two would not raise
    np.testing.assert_allclose(
        many.season(many.start(), RETURNS).variance[:, 2],
        alone.season(alone.start(), RETURNS).variance,
    )


def test_prices_that_could_be_days_or_accounts_are_refused() -> None:
    many = Account(AccountParams(interest=0.0, fee=np.arange(4.0) / 100.0))
    states = many.season(many.start(1000.0, 2), PRICES, PARTS, jnp.ones(4, bool))
    with pytest.raises(ValidationError, match="'prices' must have as many axes"):
        many.wealth(states, PRICES)


def test_an_account_starts_in_the_shape_of_its_parameters() -> None:
    model = Account(AccountParams(interest=np.array([0.01, 0.02]), fee=0.0))
    end = model.integrate(model.start(100.0, 1), 0.0, 3.0, 1.0).ys
    np.testing.assert_allclose(end.cash[-1], 100.0 * np.exp([0.03, 0.06]), rtol=1e-9)


@pytest.mark.parametrize("price", [0.0, np.nan])
def test_a_missing_price_on_a_day_without_trades_changes_nothing(price: float) -> None:
    prices = PRICES.at[2, 0].set(price)
    when = jnp.array([True, False, False, True])

    def last(cash: Array) -> Array:
        states = ACCOUNT.season(ACCOUNT.start(cash, 2), prices, PARTS, when)
        return ACCOUNT.wealth(states, PRICES)[-1]

    value, slope = jax.value_and_grad(last)(jnp.array(1000.0))
    # twice the cash is twice the wealth
    np.testing.assert_allclose(slope, value / 1000.0)


def test_an_asset_that_is_worth_nothing_is_given_up() -> None:
    prices = PRICES.at[1:, 0].set(0.0)
    states = ACCOUNT.season(ACCOUNT.start(1000.0, 2), prices, PARTS, jnp.ones(4, bool))
    np.testing.assert_array_equal(states.shares[1:, 0], 0.0)
    assert jnp.isfinite(states.cash).all()


def test_an_account_can_have_a_season_of_no_days() -> None:
    none = jnp.zeros((0, 2))
    states = ACCOUNT.season(ACCOUNT.start(1000.0, 2), none, none, jnp.zeros(0, bool))
    assert states.shares.shape == (0, 2)


# --- a country ---


def test_the_accounts_of_a_country_add_up_to_zero() -> None:
    states = COUNTRY.years(COUNTRY.start(), BUYING, LENDING)
    np.testing.assert_allclose(total(states), 0.0, atol=1e-11)


def test_a_country_starts_where_wages_and_loans_stand_still() -> None:
    start = COUNTRY.start()
    # Y = (g + x)/(1 − (1 − m)(1 − θ)) = 35/0.44
    np.testing.assert_allclose(COUNTRY.wages(start), 35.0 / 0.44)
    np.testing.assert_allclose(COUNTRY.jobs(start), 35.0 / 0.44 / 0.04)
    change = COUNTRY.vector_field(0.0, start)
    moving = [change.households, change.firms, change.banks]
    np.testing.assert_allclose(moving, 0.0, atol=1e-12)
    # what is left over at home is owed abroad: θ Y − g = −(m C − x)
    np.testing.assert_allclose(change.government, -change.abroad)
    np.testing.assert_allclose(change.government, 0.3 * 35.0 / 0.44 - 20.0)


def test_more_public_buying_raises_wages_by_the_multiplier() -> None:
    buying = jnp.full(40, 30.0)
    states = COUNTRY.years(COUNTRY.start(), buying, jnp.full(40, 5.0))
    np.testing.assert_allclose(COUNTRY.wages(states)[-1], 45.0 / 0.44, rtol=1e-6)


def test_the_loans_follow_their_exact_solution() -> None:
    # from −20, with 5 a year paid out for two years: L τ_B is where they end
    lending = jnp.array([10.0, 10.0])
    states = COUNTRY.years(COUNTRY.start(), jnp.full(2, 20.0), lending)
    exact = -40.0 + 20.0 * np.exp(-np.array([1.0, 2.0]) / 4.0)
    np.testing.assert_allclose(states.banks, exact, rtol=1e-8)


def test_the_payments_of_a_country_against_the_matrix_exponential() -> None:
    # dF/dt = g + x + (1 − m) H/τ_H − F/τ_F and
    # dH/dt = (1 − θ) F/τ_F − H/τ_H, about their steady values
    rates = np.array([[-4.0, 0.8 * 2.0], [0.7 * 4.0, -2.0]])
    start = COUNTRY.start()
    first = np.array([8.0, -3.0])
    state = dataclasses.replace(
        start, firms=start.firms + first[0], households=start.households + first[1]
    )
    end = COUNTRY.integrate(state, 0.0, 1.0, 0.01).ys
    exact = linalg.expm(rates) @ first
    found = [end.firms[-1] - start.firms, end.households[-1] - start.households]
    np.testing.assert_allclose(found, exact, rtol=1e-6)


@pytest.mark.parametrize("name", list(_LAND))
def test_many_countries_are_each_one_alone(name: str) -> None:
    # as many countries as years, so a mix-up of the two would not raise
    values = _LAND[name] * np.array([0.8, 0.9, 1.0, 1.1])
    many = Country(CountryParams(**{**_LAND, name: values}))
    alone = Country(CountryParams(**{**_LAND, name: values[3]}))
    found = many.jobs(many.years(many.start(), BUYING, LENDING))
    one = alone.jobs(alone.years(alone.start(), BUYING, LENDING))
    np.testing.assert_allclose(found[:, 3], one, rtol=1e-9)
