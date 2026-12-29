"""The algebra of terms, ported from sesmax-core."""

from __future__ import annotations

from typing import Any

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

from systemax._src.core.model import TermModel
from systemax._src.core.terms import (
    _ZERO,
    EXPLICIT,
    IMPLICIT,
    MIXED,
    Compose,
    Scaled,
    Sum,
    Term,
    TermFn,
    add_fields,
    build_diffrax_terms,
    explicit,
    implicit,
    partition,
)


class Linear(Term):
    """f(x) = k x."""

    rate: float = 1.0

    def __call__(self, t: Any, state: Any, args: Any = None) -> Any:
        # k x
        return jax.tree.map(lambda leaf: self.rate * leaf, state)


class ConstForce(Term):
    """f(x) = a, whatever the state."""

    amp: float = 1.0

    def __call__(self, t: Any, state: Any, args: Any = None) -> Any:
        return jax.tree.map(lambda leaf: jnp.full_like(leaf, self.amp), state)


def test_leaf_term_evaluates() -> None:
    term = Linear(rate=2.0)
    state = jnp.array([1.0, 3.0])
    assert jnp.allclose(term(0.0, state), jnp.array([2.0, 6.0]), rtol=1e-12)


def test_sum_adds_contributions() -> None:
    term = Linear(rate=2.0) + ConstForce(amp=1.0)
    state = jnp.array([1.0, 3.0])
    # 2 x + 1
    assert jnp.allclose(term(0.0, state), jnp.array([3.0, 7.0]), rtol=1e-12)


class Placed(eqx.Module):
    """A field that knows its point, and adds only to one on the same point."""

    data: Any
    point: str = eqx.field(static=True)


@add_fields.register
def _(left: Placed, right: Any) -> Placed:
    if isinstance(right, Placed) and right.point != left.point:
        raise ValueError(f"cannot add {right.point!r} to {left.point!r}")
    return Placed(left.data + getattr(right, "data", right), left.point)


def _gives(field: Any) -> Term:
    return TermFn(lambda t, state, args: {"h": field, "n": jnp.ones(2)})


def test_sum_adds_a_registered_field_by_its_rule() -> None:
    here = Placed(jnp.array([1.0, 2.0]), "T")
    total = (_gives(here) + _gives(here) + _gives(jnp.ones(2)))(0.0, None)
    assert total["h"].point == "T"
    assert total["h"].data.tolist() == [3.0, 5.0]
    # a plain field of the same state is added as before
    assert total["n"].tolist() == [3.0, 3.0]


def test_the_rule_gets_its_own_type_first() -> None:
    plain, placed = _gives(jnp.ones(2)), _gives(Placed(jnp.array([1.0, 2.0]), "T"))
    for term in (plain + placed, placed + plain):
        total = term(0.0, None)["h"]
        assert total.point == "T"
        assert total.data.tolist() == [2.0, 3.0]


def test_the_rule_can_refuse_two_fields() -> None:
    with pytest.raises(ValueError, match="cannot add 'U' to 'T'"):
        (_gives(Placed(jnp.ones(2), "T")) + _gives(Placed(jnp.ones(2), "U")))(0.0, None)


def test_sum_flattens_nested() -> None:
    first, second, third = Linear(1.0), Linear(2.0), Linear(3.0)
    left = (first + second) + third
    right = first + (second + third)
    assert isinstance(left, Sum)
    assert len(left.terms) == 3
    assert len(right.terms) == 3


def test_scaled_scales_output() -> None:
    term = 3.0 * Linear(rate=2.0)
    state = jnp.array([1.0, 1.0])
    assert jnp.allclose(term(0.0, state), jnp.array([6.0, 6.0]), rtol=1e-12)
    # __rmul__ and __mul__ agree
    assert jnp.allclose((Linear(2.0) * 3.0)(0.0, state), term(0.0, state), rtol=1e-12)


def test_neg_and_sub() -> None:
    state = jnp.array([2.0])
    negated = -Linear(rate=1.0)
    assert jnp.allclose(negated(0.0, state), jnp.array([-2.0]), rtol=1e-12)
    difference = Linear(rate=3.0) - Linear(rate=1.0)
    # (3 − 1) · 2 = 4
    assert jnp.allclose(difference(0.0, state), jnp.array([4.0]), rtol=1e-12)


def test_compose_is_operator_composition() -> None:
    double = Linear(rate=2.0)
    increment = TermFn(lambda t, state, args: state + 1.0)
    composed = double @ increment
    # 2 (3 + 1) = 8
    assert jnp.allclose(composed(0.0, jnp.array([3.0])), jnp.array([8.0]), rtol=1e-12)
    assert isinstance(composed, Compose)


def test_sum_with_zero_identity() -> None:
    # the built-in sum starts from the integer 0, which ``__radd__`` drops
    summed = sum([Linear(rate=1.0), Linear(rate=2.0)])
    assert jnp.allclose(summed(0.0, jnp.array([1.0])), jnp.array([3.0]), rtol=1e-12)


def test_pytree_state_added_leafwise() -> None:
    term = Linear(rate=2.0) + ConstForce(amp=1.0)
    state = {"u": jnp.array([1.0]), "v": jnp.array([5.0])}
    change = term(0.0, state)
    assert jnp.allclose(change["u"], jnp.array([3.0]), rtol=1e-12)
    assert jnp.allclose(change["v"], jnp.array([11.0]), rtol=1e-12)


def test_scaled_coeff_is_differentiable() -> None:
    state = jnp.array([1.0, 2.0, 3.0])

    def cost(coeff: Any) -> Any:
        term = Scaled(Linear(rate=1.0), coeff)
        # 𝒥(c) = ∑_i (c x_i)²
        return jnp.sum(term(0.0, state) ** 2)

    slope = jax.grad(cost)(2.0)
    # d𝒥/dc = 2 c ∑_i x_i²
    expected = 2.0 * 2.0 * jnp.sum(state**2)
    assert jnp.allclose(slope, expected, rtol=1e-12)


def test_default_kind_is_explicit() -> None:
    assert Linear().kind == EXPLICIT


def test_implicit_tagging() -> None:
    assert implicit(Linear()).kind == IMPLICIT
    assert explicit(implicit(Linear())).kind == EXPLICIT


def test_sum_kind_is_mixed_when_kinds_differ() -> None:
    term = explicit(Linear(1.0)) + implicit(Linear(2.0))
    assert term.kind == MIXED


def test_sum_kind_uniform() -> None:
    term = explicit(Linear(1.0)) + explicit(Linear(2.0))
    assert term.kind == EXPLICIT


def test_partition_splits_by_kind() -> None:
    explicit_part, implicit_part = partition(Linear(1.0) + implicit(Linear(5.0)))
    assert explicit_part is not None and implicit_part is not None

    state = jnp.array([2.0])
    # 1 · 2 = 2
    assert jnp.allclose(explicit_part(0.0, state), jnp.array([2.0]), rtol=1e-12)
    # 5 · 2 = 10
    assert jnp.allclose(implicit_part(0.0, state), jnp.array([10.0]), rtol=1e-12)


def test_partition_all_explicit() -> None:
    explicit_part, implicit_part = partition(Linear(1.0) + Linear(2.0))
    assert explicit_part is not None
    assert implicit_part is None


def test_partition_recurses_nested_sum() -> None:
    term = (explicit(Linear(1.0)) + implicit(Linear(2.0))) + implicit(Linear(3.0))
    explicit_part, implicit_part = partition(term)
    state = jnp.array([1.0])
    assert jnp.allclose(explicit_part(0.0, state), jnp.array([1.0]), rtol=1e-12)
    # (2 + 3) x
    assert jnp.allclose(implicit_part(0.0, state), jnp.array([5.0]), rtol=1e-12)


def test_build_terms_single_kind_is_odeterm() -> None:
    term = Linear(rate=1.0) + Linear(rate=2.0)
    assert isinstance(build_diffrax_terms(term), dfx.ODETerm)


def test_build_terms_mixed_is_multiterm() -> None:
    term = explicit(Linear(1.0)) + implicit(Linear(2.0))
    assert isinstance(build_diffrax_terms(term), dfx.MultiTerm)


def test_zero_term_builds_explicit_odeterm() -> None:
    # the zero term counts as a summand, so nothing is raised
    diffrax_term = build_diffrax_terms(_ZERO)
    assert isinstance(diffrax_term, dfx.ODETerm)
    change = diffrax_term.vector_field(0.0, jnp.array([3.0, 4.0]), None)
    assert jnp.array_equal(change, jnp.zeros(2))


def test_state_fn_applied_before_term() -> None:
    # state_fn zeroes the state, so 2 x = 0 whatever comes in.
    term = Linear(rate=2.0)
    diffrax_term = build_diffrax_terms(term, state_fn=jnp.zeros_like)
    change = diffrax_term.vector_field(0.0, jnp.array([9.0, 9.0]), None)
    assert jnp.array_equal(change, jnp.zeros(2))


class DecayModel(TermModel):
    """dx/dt = −k x, from a single term."""


def test_term_model_integrates_explicit() -> None:
    # dx/dt = −x, so x(1) = x(0) exp(−1)
    model = DecayModel(terms=Scaled(Linear(rate=1.0), -1.0))
    state0 = jnp.array([1.0])
    solution = model.integrate(state0, t0=0.0, t1=1.0, dt=0.01)
    assert jnp.allclose(solution.ys[-1], jnp.exp(-1.0), atol=1e-3)


def test_term_model_step_conforms() -> None:
    model = DecayModel(terms=Scaled(Linear(rate=1.0), -1.0))
    state0 = jnp.array([1.0, 2.0])
    stepped = model.step(state0, dt=0.01)
    assert stepped.shape == state0.shape


def test_term_model_imex_integrates() -> None:
    # dx/dt = −x, half of it explicit and half implicit
    model = DecayModel(
        terms=explicit(Scaled(Linear(1.0), -0.5)) + implicit(Scaled(Linear(1.0), -0.5))
    )
    state0 = jnp.array([1.0])
    # an implicit solver takes its tolerances from an adaptive controller
    solution = model.integrate(
        state0,
        t0=0.0,
        t1=1.0,
        dt=0.01,
        solver=dfx.KenCarp3(),
        stepsize_controller=dfx.PIDController(rtol=1e-5, atol=1e-7),
        max_steps=10_000,
    )
    assert jnp.allclose(solution.ys[-1], jnp.exp(-1.0), atol=1e-3)


def _mixed() -> Term:
    return Linear(rate=-0.5) + implicit(Linear(rate=-2.0))


def test_scaled_mixed_sum_keeps_its_implicit_part() -> None:
    explicit_part, implicit_part = partition(2.0 * _mixed())
    assert explicit_part is not None and explicit_part.kind == EXPLICIT
    assert implicit_part is not None and implicit_part.kind == IMPLICIT
    assert isinstance(build_diffrax_terms(2.0 * _mixed()), dfx.MultiTerm)


def test_negated_and_nested_scalings_keep_their_implicit_part() -> None:
    for term in (-_mixed(), 3.0 * (2.0 * _mixed()), ConstForce() - _mixed()):
        _, implicit_part = partition(term)
        assert implicit_part is not None and implicit_part.kind == IMPLICIT, term


def test_partitioned_parts_sum_to_the_scaled_term() -> None:
    state = jnp.array([1.0, -2.0, 3.0])
    term = 2.0 * _mixed()
    explicit_part, implicit_part = partition(term)
    total = explicit_part(0.0, state) + implicit_part(0.0, state)
    assert jnp.allclose(total, term(0.0, state), rtol=1e-12)


def test_single_kind_scaled_sum_stays_one_summand() -> None:
    term = 2.0 * (Linear() + ConstForce())
    explicit_part, implicit_part = partition(term)
    assert implicit_part is None and explicit_part is term


def test_composition_with_a_mixed_operand_routes_implicit() -> None:
    """``(a + implicit(b)) @ c`` keeps its stiff part implicit."""
    for term in (_mixed() @ Linear(), Linear() @ _mixed()):
        assert term.kind == IMPLICIT
        explicit_part, implicit_part = partition(term)
        assert explicit_part is None and implicit_part is term


def test_composition_of_explicit_operands_stays_explicit() -> None:
    term = Linear() @ (Linear() + ConstForce())
    assert term.kind == EXPLICIT
