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


#: Contract methods that read model parameters, and so must see them
#: unwrapped. :meth:`Model.__init_subclass__` wraps whichever of
#: these a subclass defines.
_UNWRAPPED_METHODS = ("vector_field", "diagnose", "apply_boundary_conditions")


def _unwrapping(implementation: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap a contract method so it runs against unwrapped parameters."""

    @functools.wraps(implementation)
    def wrapper(self, *args: Any, **kwargs: Any) -> Any:
        # Call the raw implementation on the unwrapped model rather
        # than the method, which would re-enter this wrapper.
        return implementation(paramax.unwrap(self), *args, **kwargs)

    vars(wrapper)["_unwraps_parameters"] = True
    return wrapper


class _ModelVectorField(eqx.Module):
    """A model's right-hand side, as a pytree the transforms can see through.

    A closure would hide the model's leaves from ``eqx.filter_grad``, and as a
    new function in every call it would miss diffrax's compile cache.
    """

    model: Any

    def __call__(
        self, t: ArrayLike, state: PyTree, args: PyTree | None = None
    ) -> PyTree:
        model = paramax.unwrap(self.model)
        state = model.apply_boundary_conditions(state)
        return model.vector_field(t, state, args)


class _SaveWithBoundaries(eqx.Module):
    """A diffrax ``SaveAt(fn=...)`` that sees the state's boundary conditions."""

    model: Any
    fn: Callable[[Any, PyTree, Any], PyTree]

    def __call__(self, t: Any, state: PyTree, args: Any) -> PyTree:
        state = paramax.unwrap(self.model).apply_boundary_conditions(state)
        return self.fn(t, state, args)


def _with_boundaries(saveat: dfx.SaveAt, model: Any) -> dfx.SaveAt:
    """``saveat``, saving states with the model's boundary conditions."""

    def wrap(sub: dfx.SubSaveAt) -> dfx.SubSaveAt:
        return eqx.tree_at(lambda s: s.fn, sub, _SaveWithBoundaries(model, sub.fn))

    subs = jtu.tree_map(
        wrap, saveat.subs, is_leaf=lambda x: isinstance(x, dfx.SubSaveAt)
    )
    return eqx.tree_at(
        lambda s: s.subs, saveat, subs, is_leaf=lambda x: x is None or x is saveat.subs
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

    diffrax, ``jax.grad`` and the assimilation libraries (vardax, filterax) see
    this interface and never the system behind it.

    Subclasses must implement:
        - ``vector_field``: the right-hand side of the ODE/PDE
        - ``apply_boundary_conditions``: boundary enforcement

    Constrained parameters (built with ``gauss_flows_maps.reparam``'s
    ``Reparametrised(...).parameter``) are unwrapped
    on the way into ``vector_field`` and ``diagnose``, so a constrained
    model behaves exactly like its plain equivalent however it is
    called — through ``integrate``, through ``build_terms``, or by
    evaluating the right-hand side directly, which is what the
    differentiable-model tooling does. Unwrapping happens per call
    rather than once up front so that gradients flow to the *stored*
    unconstrained values, and it is a no-op for a model whose
    parameters are plain arrays.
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
        """Compute the right-hand side (tendency) of the ODE/PDE.

        This method is diffrax-compatible and can be wrapped in an
        ``ODETerm`` for time integration.
        """
        ...

    @abc.abstractmethod
    def apply_boundary_conditions(self, state: PyTree) -> PyTree:
        """Apply boundary conditions to the state."""
        ...

    def build_terms(self) -> dfx.AbstractTerm:
        """Build diffrax term(s) for integration.

        The default wraps ``vector_field`` in an ``ODETerm``, applying
        boundary conditions to the state before each RHS evaluation.
        Override for SDE (``MultiTerm``) or IMEX splitting.

        Constrained parameters are reconstituted per evaluation — see
        the class docstring.
        """
        return dfx.ODETerm(_ModelVectorField(self))

    def integrate(
        self,
        state0: PyTree,
        t0: ArrayLike,
        t1: ArrayLike,
        dt: ArrayLike | None,
        **kw,
    ) -> dfx.Solution:
        """Forward integration using diffrax.

        Boundary conditions are applied to ``state0`` before starting,
        enforced at every RHS evaluation via ``build_terms``, and applied to
        every state that is saved, so ``diagnose`` may read the ghost cells of
        what this returns. Between two steps the integrator does not apply them.

        Repeated calls compile once: with the same model structure, state
        shapes, solver and controller, a call at other times or with other
        values of the parameters reuses the compiled solve.

        Args:
            state0: Initial state.
            t0: Start time.
            t1: End time.
            dt: The time step, or the first one of an adaptive controller, which
                may choose it itself when this is None.
            **kw: Passed to ``diffrax.diffeqsolve``. Supports
                ``solver``, ``saveat``, ``stepsize_controller``.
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
            solution = eqx.tree_at(lambda s: s.ys, solution, filled)
        return solution

    def step(
        self,
        state: PyTree,
        dt: ArrayLike,
        *,
        t0: ArrayLike = 0.0,
        **kw,
    ) -> PyTree:
        """Advance ``state`` by one increment ``dt`` and return the new state.

        A default ``dt`` is left to the caller, since a bare model has no
        step of its own.

        Unlike :meth:`integrate`, which returns a diffrax ``Solution``
        with a leading time axis, ``step`` returns a bare state
        pytree with the same structure as ``state``.

        Args:
            state: Current state pytree.
            dt: Increment to advance by. Used as both the integration
                window (``t0 -> t0 + dt``) and the initial solver step.
            t0: Absolute start time of the step. Autonomous models can
                ignore it; models with time-dependent forcing should
                thread it through. Defaults to ``0.0``.
            **kw: Forwarded to :meth:`integrate` (e.g. ``solver``,
                ``stepsize_controller``).

        Returns:
            The state advanced to ``t0 + dt``.
        """
        sol = self.integrate(
            state,
            t0=t0,
            t1=t0 + dt,
            dt=dt,
            saveat=dfx.SaveAt(t1=True),
            **kw,
        )
        # ``SaveAt(t1=True)`` stacks a length-1 leading time axis onto
        # every leaf; drop it to recover a bare state pytree.
        return jtu.tree_map(lambda leaf: leaf[-1], sol.ys)

    def diagnose(self, state: PyTree) -> PyTree:
        """Compute on-demand diagnostics from state.

        Override to return the quantities by name.

        Overrides receive an already-unwrapped model, because callers
        reach this through :meth:`diagnostics`. Calling ``diagnose``
        directly on a model with constrained parameters is a mistake;
        it raises rather than returning a wrong number, since arithmetic
        on a ``paramax`` wrapper is a type error.
        """
        return {}

    def diagnostics(self, state: PyTree) -> PyTree:
        """Diagnostics with constrained parameters reconstituted.

        The entry point to prefer over :meth:`diagnose`: it applies
        ``paramax.unwrap`` first, so a model carrying wrapped
        parameters reports the same diagnostics as the equivalent model
        carrying plain arrays. A no-op for unwrapped models.
        """
        return paramax.unwrap(self).diagnose(state)

    @property
    def state_signature(self) -> None:
        """No named-dimension signature: states are bare pytrees.

        Part of the :class:`pipekit_cycle.ForwardModel` contract (``step``,
        ``dt``, ``state_signature``). ``None`` means the model does not
        advertise a shape/dtype signature; structural, no pipekit import.
        Override to return a ``pipekit_ops.Signature`` if a model tracks named
        dimensions.
        """
        return None


class TermModel(Model):
    """A :class:`Model` whose RHS is an assembled :class:`Term` tree.

    Instead of hand-writing ``vector_field``, a ``TermModel`` carries a
    composed term (a :class:`Sum` of physics
    contributions). ``vector_field`` evaluates the tree, and
    ``build_terms`` delegates to
    :func:`build_diffrax_terms`, which returns a
    :class:`diffrax.MultiTerm` when the tree mixes explicit and implicit
    summands — so an IMEX solver can route each physics term through the
    appropriate stage.

    Subclasses still own ``apply_boundary_conditions``. The base
    implementation here is a pass-through; override it to enforce BCs.

    Args:
        terms: The assembled right-hand-side term tree.

    Example::

        rhs = AdvectionTerm(grid) + diffusivity * DiffusionTerm(grid)
        model = MyTermModel(terms=rhs)
        sol = model.integrate(state0, t0=0.0, t1=1.0, dt=0.01)
    """

    terms: Term

    def vector_field(
        self, t: ArrayLike, state: PyTree, args: PyTree | None = None
    ) -> PyTree:
        """Evaluate the assembled term tree at ``(t, state, args)``."""
        return self.terms(t, state, args)

    def apply_boundary_conditions(self, state: PyTree) -> PyTree:
        """Pass-through by default; override to enforce boundary conditions."""
        return state

    def build_terms(self) -> dfx.AbstractTerm:
        """Build IMEX-aware diffrax terms from the term tree.

        Boundary conditions are applied before each term-tree evaluation,
        mirroring :meth:`Model.build_terms`. The explicit / implicit
        split (when present) is preserved so an IMEX solver integrates
        each part with the appropriate stage.
        """
        model = paramax.unwrap(self)
        return build_diffrax_terms(
            model.terms, state_fn=model.apply_boundary_conditions
        )
