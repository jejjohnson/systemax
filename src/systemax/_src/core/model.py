"""What every model offers: a right-hand side, and its integration in time."""

from __future__ import annotations

import abc
import functools
from collections.abc import Callable
from typing import Any

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import paramax
from jaxtyping import ArrayLike, PyTree

from systemax._src.core.terms import Term, build_diffrax_terms


# The methods that read the parameters, and so must see them unwrapped.
# ``Model.__init_subclass__`` wraps those that a subclass defines.
_UNWRAPPED_METHODS = ("vector_field", "diagnose", "apply_boundary_conditions")


def _unwrapping(implementation: Callable[..., Any]) -> Callable[..., Any]:
    """A method of a model that sees the parameters unwrapped."""

    @functools.wraps(implementation)
    def wrapper(self, *args: Any, **kwargs: Any) -> Any:
        # the raw function: the method would come back to this wrapper
        return implementation(paramax.unwrap(self), *args, **kwargs)

    vars(wrapper)["_unwraps_parameters"] = True
    return wrapper


class RightHandSide(eqx.Module):
    """A model's right-hand side dx/dt = f(t, x; θ), as a pytree.

    It is what a solver integrates. A closure would hide the model's leaves from
    ``eqx.filter_grad``, and as a new function in every call it would miss
    diffrax's compile cache.

    Algorithm:
        1. Unwrap the parameters θ.
        2. Apply the boundary conditions to the state x.
        3. Evaluate ``vector_field``.

    Args:
        model: The model.

    Examples:
        >>> import jax.numpy as jnp
        >>> from systemax.core import RightHandSide, total
        >>> from systemax.systems import Drug, DrugParams
        >>> model = Drug(DrugParams(absorption=1.5, loss=0.08, volume=0.5))
        >>> change = RightHandSide(model)(0.0, model.start(4.0))
        >>> bool(jnp.allclose(change.blood, 6.0))
        True

        What leaves the gut enters the blood:

        >>> bool(total(change) == 0.0)
        True
    """

    model: Any

    def __call__(
        self, t: ArrayLike, state: PyTree, args: PyTree | None = None
    ) -> PyTree:
        model = paramax.unwrap(self.model)
        state = model.apply_boundary_conditions(state)
        return model.vector_field(t, state, args)


class _SaveWithBoundaries(eqx.Module):
    """What to save, from a state with its boundary conditions.

    Args:
        model: The model, whose conditions are applied.
        fn: The function that a ``diffrax.SaveAt`` saves.
    """

    model: Any
    fn: Callable[[Any, PyTree, Any], PyTree]

    def __call__(self, t: Any, state: PyTree, args: Any) -> PyTree:
        state = paramax.unwrap(self.model).apply_boundary_conditions(state)
        return self.fn(t, state, args)


def _with_boundaries(saveat: dfx.SaveAt, model: Any) -> dfx.SaveAt:
    """``saveat``, saving states with the model's boundary conditions."""

    def wrap(sub: dfx.SubSaveAt) -> dfx.SubSaveAt:
        save = _SaveWithBoundaries(model, sub.fn)
        return eqx.tree_at(lambda old: old.fn, sub, save)

    subs = jtu.tree_map(
        wrap, saveat.subs, is_leaf=lambda leaf: isinstance(leaf, dfx.SubSaveAt)
    )
    return eqx.tree_at(
        lambda old: old.subs,
        saveat,
        subs,
        is_leaf=lambda leaf: leaf is None or leaf is saveat.subs,
    )


# These adjoints solve for the final state alone, and refuse a ``SaveAt(fn=...)``.
_BARE_SAVE = (dfx.ImplicitAdjoint, dfx.BacksolveAdjoint)


def _as_time(t: Any) -> Any:
    """A time as an array, so that a new one does not compile again.

    diffrax holds a Python number static, and compiles once per value.
    """
    if t is None or eqx.is_array(t):
        return t
    return jnp.asarray(t, dtype=jnp.result_type(float))


class Model(eqx.Module):
    """The contract every model keeps, so that one solver runs them all.

    dx/dt = f(t, x; θ)

    diffrax, ``jax.grad`` and the assimilation libraries (vardax, filterax) see
    this interface and never the system behind it. A subclass gives
    ``vector_field``, the right-hand side f, and ``apply_boundary_conditions``.

    A constrained parameter, such as a ``paramax`` wrapper or a
    ``Reparametrised(...).parameter`` of ``gauss_flows_maps.reparam``, acts as
    its plain value in every way of calling the model: it is unwrapped on the
    way into ``vector_field``, ``diagnose`` and ``apply_boundary_conditions``.
    That happens in each call and not once at the start, so that the gradient
    reaches the *stored*, unconstrained value.

    Examples:
        A stock that decays, x(t) = x(0) exp(−k t):

        >>> import jax.numpy as jnp
        >>> import paramax
        >>> from jaxtyping import Array, Float
        >>> from systemax.core import Model
        >>> class Decay(Model):
        ...     rate: Float[Array, ""] | paramax.AbstractUnwrappable
        ...
        ...     def vector_field(self, t, state, args=None):
        ...         return -self.rate * state
        ...
        ...     def apply_boundary_conditions(self, state):
        ...         return state
        >>> model = Decay(rate=jnp.array(0.5))
        >>> later = model.step(jnp.array([4.0, 1.0]), 0.1)
        >>> bool(jnp.allclose(later, jnp.array([4.0, 1.0]) * jnp.exp(-0.05)))
        True

        A rate kept positive by an exponential acts as its plain value:

        >>> rate = paramax.Parameterize(jnp.exp, jnp.log(0.5))
        >>> change = Decay(rate=rate).vector_field(0.0, jnp.array(4.0))
        >>> bool(jnp.allclose(change, -2.0))
        True
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        for name in _UNWRAPPED_METHODS:
            implementation = cls.__dict__.get(name)
            if implementation is None or getattr(
                implementation, "_unwraps_parameters", False
            ):
                continue
            setattr(cls, name, _unwrapping(implementation))

    @abc.abstractmethod
    def vector_field(
        self, t: ArrayLike, state: PyTree, args: PyTree | None = None
    ) -> PyTree:
        """The right-hand side f(t, x; θ), with the arguments diffrax gives.

        Args:
            t: The time t.
            state: The state x.
            args: What else the right-hand side reads, or None.

        Returns:
            The change dx/dt, a pytree with the structure of ``state``.
        """
        ...

    @abc.abstractmethod
    def apply_boundary_conditions(self, state: PyTree) -> PyTree:
        """The state with its boundary conditions.

        Args:
            state: The state x of one time.

        Returns:
            The state, with the same structure.
        """
        ...

    def build_terms(self) -> dfx.AbstractTerm:
        """What diffrax integrates: one ``ODETerm`` of the `RightHandSide`.

        Override it to split the right-hand side, or to add noise.

        Returns:
            A diffrax term that applies the boundary conditions and unwraps the
            parameters in every evaluation.
        """
        return dfx.ODETerm(RightHandSide(self))

    def integrate(
        self,
        state0: PyTree,
        t0: ArrayLike,
        t1: ArrayLike,
        dt: ArrayLike | None,
        **kw: Any,
    ) -> dfx.Solution:
        """The states from t₀ to t₁, integrated by diffrax.

        x(t₁) = x(t₀) + ∫ f(t, x; θ) dt, from t₀ to t₁

        Repeated calls compile once: with the same model structure, state
        shapes, solver and controller, a call at other times or with other
        values of the parameters reuses the compiled solve.

        Algorithm:
            1. Apply the boundary conditions to the first state.
            2. Step from t₀ to t₁, with the boundary conditions applied in every
               evaluation of the right-hand side, but not between two steps.
            3. Apply them to every state that is saved, so that ``diagnose`` may
               read the ghost cells of what this returns.

        Args:
            state0: The first state, x(t₀).
            t0: The first time, t₀.
            t1: The last time, t₁.
            dt: The time step Δt, or the first one of an adaptive controller,
                which may choose it itself when this is None.
            **kw: Passed to ``diffrax.diffeqsolve``. The defaults are
                ``solver=Tsit5()``, ``saveat=SaveAt(t1=True)`` and
                ``stepsize_controller=ConstantStepSize()``.

        Returns:
            The diffrax solution. Its ``ys`` has the structure of ``state0``,
            with the saved times along the first axis, unless ``saveat`` saves
            something else.
        """
        state0 = self.apply_boundary_conditions(state0)
        solver = kw.pop("solver", dfx.Tsit5())
        saveat = kw.pop("saveat", dfx.SaveAt(t1=True))
        stepsize_controller = kw.pop("stepsize_controller", dfx.ConstantStepSize())
        bare_save = isinstance(kw.get("adjoint"), _BARE_SAVE)
        solution = dfx.diffeqsolve(
            terms=self.build_terms(),
            solver=solver,
            t0=_as_time(t0),
            t1=_as_time(t1),
            dt0=_as_time(dt),
            y0=state0,
            saveat=saveat if bare_save else _with_boundaries(saveat, self),
            stepsize_controller=stepsize_controller,
            **kw,
        )
        if bare_save:
            filled = jax.vmap(self.apply_boundary_conditions)(solution.ys)
            solution = eqx.tree_at(lambda old: old.ys, solution, filled)
        return solution

    def step(
        self,
        state: PyTree,
        dt: ArrayLike,
        *,
        t0: ArrayLike = 0.0,
        **kw: Any,
    ) -> PyTree:
        """The state one step later, x(t₀ + Δt).

        Unlike `integrate`, it returns a bare state, with no time axis. The step
        has no default, since a bare model has none of its own.

        Args:
            state: The state x(t₀).
            dt: The step Δt, both the length of the window and the solver's own
                step.
            t0: The time t₀, for a model whose right-hand side reads it.
            **kw: Passed to `integrate`, such as ``solver``.

        Returns:
            The state x(t₀ + Δt), with the structure of ``state``.
        """
        # t₁ = t₀ + Δt
        t1 = t0 + dt
        solution = self.integrate(
            state,
            t0=t0,
            t1=t1,
            dt=dt,
            saveat=dfx.SaveAt(t1=True),
            **kw,
        )
        # ``SaveAt(t1=True)`` saves one time, along a first axis of length one
        return jtu.tree_map(lambda leaf: leaf[-1], solution.ys)

    def diagnose(self, state: PyTree) -> PyTree:
        """What else can be computed from a state, by name. Nothing by default.

        An override reads plain parameters: constrained ones are unwrapped
        before the call.

        Args:
            state: The state x of one time.

        Returns:
            The quantities, by name.
        """
        return {}

    def diagnostics(self, state: PyTree) -> PyTree:
        """What `diagnose` returns, on a model with its parameters unwrapped.

        Args:
            state: The state x of one time.

        Returns:
            The quantities, by name.
        """
        return paramax.unwrap(self).diagnose(state)

    @property
    def state_signature(self) -> None:
        """None: a state is a bare pytree, with no named dimensions.

        It is part of the contract of ``pipekit_cycle.ForwardModel`` (``step``,
        ``dt``, ``state_signature``), kept here without importing pipekit. A
        model that names its dimensions overrides it with a
        ``pipekit_ops.Signature``.
        """
        return None


class TermModel(Model):
    """A model whose right-hand side is a tree of terms.

    dx/dt = ∑_i f_i(t, x; θ)

    When the tree mixes explicit and implicit terms, an IMEX solver steps each
    with its own stage. The boundary conditions do nothing here; a subclass
    overrides ``apply_boundary_conditions`` to give its own.

    Args:
        terms: The tree of terms f_i, put together with ``+``, ``*`` and ``@``.

    Examples:
        A decay and a push that balance at x = 3:

        >>> import jax.numpy as jnp
        >>> from systemax.core import TermFn, TermModel, implicit
        >>> decay = TermFn(lambda t, state, args: -state)
        >>> push = TermFn(lambda t, state, args: jnp.ones_like(state))
        >>> model = TermModel(terms=decay + 3.0 * push)
        >>> bool(jnp.allclose(model.vector_field(0.0, jnp.array(3.0)), 0.0))
        True

        With an implicit decay, diffrax gets two parts, for an IMEX solver:

        >>> stiff = TermModel(terms=implicit(decay) + 3.0 * push)
        >>> type(stiff.build_terms()).__name__
        'MultiTerm'
    """

    terms: Term

    def vector_field(
        self, t: ArrayLike, state: PyTree, args: PyTree | None = None
    ) -> PyTree:
        """The sum of the terms, ∑_i f_i(t, x; θ).

        Args:
            t: The time t.
            state: The state x.
            args: What else the terms read, or None.

        Returns:
            The change dx/dt, a pytree with the structure of ``state``.
        """
        return self.terms(t, state, args)

    def apply_boundary_conditions(self, state: PyTree) -> PyTree:
        """The state as it is, until a subclass gives its own conditions."""
        return state

    def build_terms(self) -> dfx.AbstractTerm:
        """What diffrax integrates, split by kind with `build_diffrax_terms`.

        Returns:
            One diffrax term, or two for an IMEX solver. Each applies the
            boundary conditions in every evaluation, as `Model.build_terms` does.
        """
        model = paramax.unwrap(self)
        return build_diffrax_terms(
            model.terms, state_fn=model.apply_boundary_conditions
        )
