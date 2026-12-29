"""Flows, the models made of them, and the parameters they read."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import paramax
import pytest
from hypothesis import given, strategies as st
from jaxtyping import Array, Float

from systemax import ValidationError
from systemax.core import (
    Flow,
    FlowModel,
    Params,
    State,
    as_parameter,
    frozen,
    implicit,
    total,
)
from systemax.rules import first_order


class Tanks(State):
    upper: Float[Array, "*batch"]
    lower: Float[Array, "*batch"]


class Pipe(Params):
    leak: Any = eqx.field(converter=as_parameter)


def _leak(state: Tanks, params: Pipe) -> Array:
    return first_order(state.upper, params.leak)


def _rain(state: Tanks, params: Pipe) -> Array:
    return jnp.asarray(0.25)


FULL = Tanks(upper=jnp.array(4.0), lower=jnp.array(1.0))
LEAK = Flow("upper", "lower", _leak)


def test_what_leaves_one_stock_enters_the_other() -> None:
    change = LEAK(0.0, FULL, Pipe(leak=0.5))
    assert (change.upper, change.lower) == (-2.0, 2.0)


def test_a_flow_from_outside_and_one_that_leaves() -> None:
    rain = Flow(None, "upper", _rain)(0.0, FULL, Pipe(leak=0.5))
    assert (rain.upper, rain.lower) == (0.25, 0.0)
    drain = Flow("upper", None, _leak)(0.0, FULL, Pipe(leak=0.5))
    assert (drain.upper, drain.lower) == (-2.0, 0.0)


@pytest.mark.parametrize(
    ("ends", "message"),
    [((None, None), "must name a stock"), (("upper", "upper"), "must differ")],
)
def test_a_flow_needs_two_different_ends(ends: tuple, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        Flow(*ends, _leak)


def test_a_stock_that_the_state_lacks_is_named() -> None:
    with pytest.raises(ValidationError, match=r"'cellar'.*Tanks"):
        Flow("upper", "cellar", _leak)(0.0, FULL, Pipe(leak=0.5))


def test_the_total_of_many_boxes_and_times_is_kept() -> None:
    boxes = Tanks(upper=jnp.array([4.0, 1.0]), lower=jnp.array([1.0, 7.0]))
    found = FlowModel(Pipe(leak=0.5), LEAK).integrate(boxes, 0.0, 9.0, 0.1)
    assert jnp.allclose(total(found.ys), total(boxes), rtol=1e-14)


def test_the_parameters_are_the_model_s() -> None:
    model = FlowModel(Pipe(leak=0.5), LEAK)
    with pytest.raises(ValidationError, match="'args' must be None"):
        model.vector_field(0.0, FULL, Pipe(leak=9.0))


def test_a_frozen_parameter_has_no_gradient() -> None:
    def left(params: Pipe) -> Array:
        return FlowModel(params, LEAK).step(FULL, 0.1).upper

    free = eqx.filter_grad(left)(Pipe(leak=0.5))
    held = eqx.filter_grad(left)(Pipe(leak=frozen(0.5)))
    # ∂/∂k 4 exp(−k t) = −4 t exp(−k t), at t = 0.1
    assert jnp.allclose(free.leak, -0.4 * jnp.exp(-0.05), rtol=1e-6)
    assert jax.tree.leaves(held) == [0.0]


def test_a_whole_number_takes_the_precision_of_the_state() -> None:
    state = jnp.ones(2, dtype=jnp.float32)
    for number in (8, 8.0, True):
        assert (as_parameter(number) * state).dtype == jnp.float32
    # and it has a gradient, which an integer has not
    assert eqx.is_inexact_array(as_parameter(8))


def test_as_parameter_keeps_a_wrapper_and_makes_a_number_an_array() -> None:
    wrapper = frozen(2.0)
    assert as_parameter(wrapper) is wrapper
    assert paramax.unwrap(wrapper) == 2.0
    assert eqx.is_array(as_parameter(2.0))


def test_a_whole_number_still_has_a_gradient() -> None:
    slope = eqx.filter_grad(lambda params: LEAK(0.0, FULL, params).lower)(Pipe(leak=1))
    assert slope.leak == 4.0


@given(leak=st.floats(0.0, 10.0), upper=st.floats(0.0, 1e3), lower=st.floats(0.0, 1e3))
def test_a_flow_never_changes_the_total(
    leak: float, upper: float, lower: float
) -> None:
    tanks = Tanks(upper=jnp.asarray(upper), lower=jnp.asarray(lower))
    change = LEAK(0.0, tanks, Pipe(leak=leak))
    assert total(change) == 0.0


def test_a_flow_is_the_same_eager_compiled_and_mapped() -> None:
    boxes = Tanks(upper=jnp.array([4.0, 1.0]), lower=jnp.array([1.0, 7.0]))
    params = Pipe(leak=0.5)
    eager = LEAK(0.0, boxes, params)
    compiled = eqx.filter_jit(LEAK)(0.0, boxes, params)
    mapped = jax.vmap(lambda box: LEAK(0.0, box, params))(boxes)
    assert eqx.tree_equal(eager, compiled, rtol=1e-12)
    assert eqx.tree_equal(eager, mapped, rtol=1e-12)


def test_an_implicit_flow_is_refused() -> None:
    with pytest.raises(ValidationError, match="must all be explicit"):
        FlowModel(Pipe(leak=0.5), implicit(LEAK) + LEAK)
