"""The contract every model keeps, ported in part from sesmax-core."""

from __future__ import annotations

from typing import Any

import diffrax as dfx
import equinox as eqx
import jax.numpy as jnp
import jax.tree_util as jtu
import paramax
import pytest
from jaxtyping import Array

from systemax.core import Model


class ExponentialDecay(Model):
    """dx/dt = −k x."""

    rate: float = 1.0

    def vector_field(self, t: Any, state: Any, args: Any = None) -> Any:
        return -self.rate * state

    def apply_boundary_conditions(self, state: Any) -> Any:
        return state


class MissingBCs(Model):
    """Model that only implements vector_field."""

    def vector_field(self, t: Any, state: Any, args: Any = None) -> Any:
        return -state


def test_cannot_instantiate_abstract() -> None:
    """Model cannot be instantiated directly."""
    with pytest.raises(TypeError):
        Model()


def test_concrete_model_instantiation() -> None:
    model = ExponentialDecay(rate=2.0)
    assert model.rate == 2.0


def test_vector_field() -> None:
    model = ExponentialDecay(rate=1.0)
    state = jnp.array([1.0, 2.0, 3.0])
    change = model.vector_field(0.0, state)
    assert jnp.allclose(change, -state, rtol=1e-12)


def test_build_terms_returns_ode_term() -> None:
    model = ExponentialDecay()
    terms = model.build_terms()
    assert isinstance(terms, dfx.ODETerm)


def test_integrate_produces_solution() -> None:
    model = ExponentialDecay(rate=1.0)
    state0 = jnp.array([1.0])
    solution = model.integrate(state0, t0=0.0, t1=1.0, dt=0.01)
    assert isinstance(solution, dfx.Solution)
    # x(1) = exp(−1)
    assert jnp.allclose(solution.ys[-1], jnp.exp(-1.0), atol=1e-3)


def test_integrate_with_saveat() -> None:
    model = ExponentialDecay(rate=1.0)
    state0 = jnp.array([1.0])
    solution = model.integrate(
        state0,
        t0=0.0,
        t1=1.0,
        dt=0.01,
        saveat=dfx.SaveAt(ts=jnp.array([0.0, 0.5, 1.0])),
    )
    assert solution.ys.shape == (3, 1)


def test_diagnose_returns_empty_by_default() -> None:
    model = ExponentialDecay()
    state = jnp.array([1.0])
    assert model.diagnose(state) == {}


def test_missing_apply_bcs_raises() -> None:
    """Model missing apply_boundary_conditions cannot be instantiated."""
    with pytest.raises(TypeError):
        MissingBCs()


def test_step_returns_bare_state() -> None:
    """``step`` returns a bare state matching integrate's final state."""
    model = ExponentialDecay(rate=1.0)
    state0 = jnp.array([1.0, 2.0])

    stepped = model.step(state0, dt=0.01)

    solution = model.integrate(state0, t0=0.0, t1=0.01, dt=0.01)
    final = jtu.tree_map(lambda leaf: leaf[-1], solution.ys)

    # the structure and shape of the input state, with no time axis
    assert jtu.tree_structure(stepped) == jtu.tree_structure(state0)
    assert stepped.shape == state0.shape
    assert jnp.allclose(stepped, final, rtol=1e-12)


def test_step_composes_to_integration_window() -> None:
    """Repeated ``step`` calls match the analytic decay over the window."""
    model = ExponentialDecay(rate=1.0)
    state = jnp.array([1.0, -2.0, 0.5])

    dt = 0.05
    stepped = state
    for step in range(10):
        stepped = model.step(stepped, dt=dt, t0=step * dt)

    # x(0.5) = x(0) exp(−0.5)
    expected = state * jnp.exp(-0.5)
    assert jnp.allclose(stepped, expected, rtol=1e-3)


class Clamped(ExponentialDecay):
    """Decay with the first entry held at zero by its boundary condition."""

    def apply_boundary_conditions(self, state: Any) -> Any:
        return state.at[0].set(0.0)


def test_every_saved_state_has_its_boundary_condition() -> None:
    saveat = dfx.SaveAt(ts=jnp.array([0.0, 0.5, 1.0]))
    found = Clamped().integrate(jnp.array([1.0, 2.0]), 0.0, 1.0, 0.1, saveat=saveat)
    assert jnp.all(found.ys[:, 0] == 0.0)
    assert jnp.all(found.ys[:, 1] > 0.0)


@pytest.mark.parametrize("adjoint", [dfx.BacksolveAdjoint(), dfx.DirectAdjoint()])
def test_the_other_adjoints_have_it_too(adjoint: Any) -> None:
    found = Clamped().integrate(
        jnp.array([1.0, 2.0]), 0.0, 1.0, 0.1, adjoint=adjoint, max_steps=16
    )
    assert found.ys[-1, 0] == 0.0
    assert jnp.allclose(found.ys[-1, 1], 2.0 * jnp.exp(-1.0), rtol=1e-6)


def positive(value: float) -> paramax.AbstractUnwrappable:
    """A parameter kept positive by an exponential."""
    return paramax.Parameterize(jnp.exp, jnp.log(value))


def test_a_constrained_parameter_acts_as_its_plain_value() -> None:
    state = jnp.array([1.0, -2.0])
    plain = ExponentialDecay(rate=0.7)
    wrapped = ExponentialDecay(rate=positive(0.7))
    change = wrapped.vector_field(0.0, state)
    assert jnp.allclose(change, -0.7 * state, rtol=1e-12)
    assert jnp.allclose(wrapped.step(state, 0.1), plain.step(state, 0.1), rtol=1e-12)


def test_the_gradient_is_the_one_of_the_stored_value() -> None:
    """With k = exp(u), d/du exp(−k t) = −k t exp(−k t)."""

    def end(model: Model) -> Array:
        return model.integrate(jnp.array([1.0]), 0.0, 1.0, 0.01).ys[-1, 0]

    gradient = eqx.filter_grad(end)(ExponentialDecay(rate=positive(0.7)))
    stored = jtu.tree_leaves(gradient)
    assert len(stored) == 1
    assert jnp.allclose(stored[0], -0.7 * jnp.exp(-0.7), rtol=1e-6)


def test_diagnostics_see_plain_parameters() -> None:
    class Observed(ExponentialDecay):
        def diagnose(self, state: Any) -> Any:
            return {"half": 0.5 * self.rate * state}

    model = Observed(rate=positive(0.7))
    half = model.diagnostics(jnp.array(2.0))["half"]
    assert jnp.allclose(half, 0.7, rtol=1e-12)
