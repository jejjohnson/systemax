"""The contract every model keeps, ported in part from sesmax-core."""

from __future__ import annotations

import diffrax as dfx
import equinox as eqx
import jax.numpy as jnp
import jax.tree_util as jtu
import paramax
import pytest

from systemax.core import Model


class ExponentialDecay(Model):
    """Minimal concrete model: dx/dt = -x."""

    rate: float = 1.0

    def vector_field(self, t, state, args=None):
        return -self.rate * state

    def apply_boundary_conditions(self, state):
        return state


class MissingBCs(Model):
    """Model that only implements vector_field."""

    def vector_field(self, t, state, args=None):
        return -state


def test_cannot_instantiate_abstract():
    """Model cannot be instantiated directly."""
    with pytest.raises(TypeError):
        Model()


def test_concrete_model_instantiation():
    model = ExponentialDecay(rate=2.0)
    assert model.rate == 2.0


def test_vector_field():
    model = ExponentialDecay(rate=1.0)
    state = jnp.array([1.0, 2.0, 3.0])
    rhs = model.vector_field(0.0, state)
    assert jnp.allclose(rhs, -state)


def test_build_terms_returns_ode_term():
    model = ExponentialDecay()
    terms = model.build_terms()
    assert isinstance(terms, dfx.ODETerm)


def test_integrate_produces_solution():
    model = ExponentialDecay(rate=1.0)
    state0 = jnp.array([1.0])
    sol = model.integrate(state0, t0=0.0, t1=1.0, dt=0.01)
    assert isinstance(sol, dfx.Solution)
    # After t=1 with rate=1, x ≈ e^{-1} ≈ 0.368
    assert jnp.allclose(sol.ys[-1], jnp.exp(-1.0), atol=1e-3)


def test_integrate_with_saveat():
    model = ExponentialDecay(rate=1.0)
    state0 = jnp.array([1.0])
    sol = model.integrate(
        state0,
        t0=0.0,
        t1=1.0,
        dt=0.01,
        saveat=dfx.SaveAt(ts=jnp.array([0.0, 0.5, 1.0])),
    )
    assert sol.ys.shape == (3, 1)


def test_diagnose_returns_empty_by_default():
    model = ExponentialDecay()
    state = jnp.array([1.0])
    diag = model.diagnose(state)
    assert diag == {}


def test_missing_apply_bcs_raises():
    """Model missing apply_boundary_conditions cannot be instantiated."""
    with pytest.raises(TypeError):
        MissingBCs()


def test_step_returns_bare_state():
    """``step`` returns a bare state matching integrate's final state."""
    model = ExponentialDecay(rate=1.0)
    state0 = jnp.array([1.0, 2.0])

    stepped = model.step(state0, dt=0.01)

    sol = model.integrate(state0, t0=0.0, t1=0.01, dt=0.01)
    final = jtu.tree_map(lambda x: x[-1], sol.ys)

    # same pytree structure / shape as the input state (no leading time axis)
    assert jtu.tree_structure(stepped) == jtu.tree_structure(state0)
    assert stepped.shape == state0.shape
    assert jnp.allclose(stepped, final)


def test_step_composes_to_integration_window():
    """Repeated ``step`` calls match the analytic decay over the window."""
    model = ExponentialDecay(rate=1.0)
    state = jnp.array([1.0, -2.0, 0.5])

    dt = 0.05
    out = state
    for i in range(10):
        out = model.step(out, dt=dt, t0=i * dt)

    # dx/dt = -x integrated over 0.5 -> x * e^{-0.5}
    expected = state * jnp.exp(-0.5)
    assert jnp.allclose(out, expected, rtol=1e-3)


class Clamped(ExponentialDecay):
    """Decay with the first entry held at zero by its boundary condition."""

    def apply_boundary_conditions(self, state):
        return state.at[0].set(0.0)


def test_every_saved_state_has_its_boundary_condition():
    saveat = dfx.SaveAt(ts=jnp.array([0.0, 0.5, 1.0]))
    found = Clamped().integrate(jnp.array([1.0, 2.0]), 0.0, 1.0, 0.1, saveat=saveat)
    assert jnp.all(found.ys[:, 0] == 0.0)
    assert jnp.all(found.ys[:, 1] > 0.0)


@pytest.mark.parametrize("adjoint", [dfx.BacksolveAdjoint(), dfx.DirectAdjoint()])
def test_the_other_adjoints_have_it_too(adjoint):
    found = Clamped().integrate(
        jnp.array([1.0, 2.0]), 0.0, 1.0, 0.1, adjoint=adjoint, max_steps=16
    )
    assert found.ys[-1, 0] == 0.0
    assert jnp.allclose(found.ys[-1, 1], 2.0 * jnp.exp(-1.0), rtol=1e-6)


def positive(value):
    """A parameter kept positive by an exponential."""
    return paramax.Parameterize(jnp.exp, jnp.log(value))


def test_a_constrained_parameter_acts_as_its_plain_value():
    state = jnp.array([1.0, -2.0])
    plain = ExponentialDecay(rate=0.7)
    wrapped = ExponentialDecay(rate=positive(0.7))
    assert jnp.allclose(wrapped.vector_field(0.0, state), -0.7 * state)
    assert jnp.allclose(wrapped.step(state, 0.1), plain.step(state, 0.1), rtol=1e-12)


def test_the_gradient_is_the_one_of_the_stored_value():
    """With k = exp(u), d/du exp(−k t) = −k t exp(−k t)."""

    def end(model):
        return model.integrate(jnp.array([1.0]), 0.0, 1.0, 0.01).ys[-1, 0]

    gradient = eqx.filter_grad(end)(ExponentialDecay(rate=positive(0.7)))
    stored = jtu.tree_leaves(gradient)
    assert len(stored) == 1
    assert jnp.allclose(stored[0], -0.7 * jnp.exp(-0.7), rtol=1e-6)


def test_diagnostics_see_plain_parameters():
    class Observed(ExponentialDecay):
        def diagnose(self, state):
            return {"half": 0.5 * self.rate * state}

    model = Observed(rate=positive(0.7))
    assert jnp.allclose(model.diagnostics(jnp.array(2.0))["half"], 0.7)
