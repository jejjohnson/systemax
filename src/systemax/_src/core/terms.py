"""The terms of a right-hand side, and how they add up.

A right-hand side is a sum, dx/dt = ∑_i f_i(t, x; θ), and each f_i is a `Term`:
an ``eqx.Module`` that maps ``(t, state, args)`` to a change with the structure
of the state. Terms form a small closed algebra:

- ``a + b`` is a `Sum`;
- ``c * a`` and ``a * c`` are a `Scaled`, whose coefficient has a gradient;
- ``-a`` and ``a - b`` are written with those two;
- ``a @ b`` is a `Compose`, ``a(b(state))``.

Every term has a kind, explicit unless `implicit` marks it. `partition` groups
the summands by kind, and `build_diffrax_terms` gives them to diffrax, so that a
solver such as ``diffrax.KenCarp3`` steps the stiff part implicitly and the rest
explicitly (IMEX). A `TermModel` evaluates the whole tree.

The module came from sesmax-core, which imports it from here.
"""

from __future__ import annotations

import abc
import functools
import operator
from collections.abc import Callable, Iterator
from typing import Any

import diffrax as dfx
import equinox as eqx
import jax.tree_util as jtu
from jaxtyping import ArrayLike, PyTree

from systemax.exceptions import ValidationError


# "explicit", "implicit" or "mixed"
Kind = str

EXPLICIT: Kind = "explicit"
IMPLICIT: Kind = "implicit"
MIXED: Kind = "mixed"


@functools.singledispatch
def add_fields(left: Any, right: Any) -> Any:
    """``left + right`` for one field of a state.

    `Sum` adds the changes of its terms with it, field by field. A package whose
    fields are more than arrays registers how two of them add, such as a field
    that knows its point on a grid and refuses to join one on another point. The
    rule is used when either operand is of the type, and `Sum` passes it the
    operand of that type first.

    Args:
        left: One field, or one leaf of it when its type has no rule.
        right: The same field of another change.

    Returns:
        Their sum.

    Examples:
        Arrays add as they always do:

        >>> import jax.numpy as jnp
        >>> from systemax.core import TermFn, add_fields
        >>> bool(jnp.allclose(add_fields(jnp.ones(2), 0.5), 1.5))
        True

        A type of one's own adds by the rule registered for it:

        >>> class Litres:
        ...     def __init__(self, amount: float) -> None:
        ...         self.amount = amount
        >>> @add_fields.register
        ... def _(left: Litres, right: Litres) -> Litres:
        ...     return Litres(left.amount + right.amount)
        >>> term = TermFn(lambda t, state, args: state)
        >>> (term + term)(0.0, Litres(1.5)).amount == 3.0
        True
    """
    return operator.add(left, right)


def _has_rule(x: Any) -> bool:
    """Whether a package registered how a field of the type of ``x`` adds."""
    return add_fields.dispatch(type(x)) is not add_fields.dispatch(object)


def _add(left: Any, right: Any) -> Any:
    """``left + right``, by the rule of whichever operand has one."""
    if _has_rule(right) and not _has_rule(left):
        # a rule takes its own type first
        left, right = right, left
    return add_fields(left, right)


class Term(eqx.Module):
    """One contribution f(t, x; θ) to a right-hand side dx/dt.

    A subclass gives ``__call__(t, state, args)``, which returns a change with
    the structure of ``state``. Terms combine with ``+``, ``-``, ``*`` by a
    number, and ``@``. A term is explicit unless `implicit` marks it.

    Examples:
        >>> import jax.numpy as jnp
        >>> from systemax.core import Term
        >>> class Decay(Term):
        ...     rate: float
        ...
        ...     def __call__(self, t, state, args=None):
        ...         return -self.rate * state
        >>> decay = Decay(rate=0.5)
        >>> bool(jnp.allclose(decay(0.0, jnp.array(4.0)), -2.0))
        True

        Two terms add up, and a number scales them:

        >>> both = decay + 3.0 * decay
        >>> bool(jnp.allclose(both(0.0, jnp.array(4.0)), -8.0))
        True
    """

    @abc.abstractmethod
    def __call__(
        self, t: ArrayLike, state: PyTree, args: PyTree | None = None
    ) -> PyTree:
        """The contribution f(t, x; θ) of this term.

        Args:
            t: The time t.
            state: The state x.
            args: What else the term reads, such as the parameters θ.

        Returns:
            The change, a pytree with the structure of ``state``.
        """
        ...

    @property
    def kind(self) -> Kind:
        """The stage that steps this term, ``"explicit"`` by default."""
        return EXPLICIT

    # --- algebra ---

    def __add__(self, other: Term) -> Term:
        if other is _ZERO:
            return self
        return Sum.of(self, other)

    def __radd__(self, other: Term) -> Term:
        # the built-in ``sum(terms)`` starts from the integer 0
        if other == 0 or other is _ZERO:
            return self
        return Sum.of(other, self)

    def __mul__(self, coeff: ArrayLike) -> Term:
        return Scaled(self, coeff)

    def __rmul__(self, coeff: ArrayLike) -> Term:
        return Scaled(self, coeff)

    def __neg__(self) -> Term:
        return Scaled(self, -1.0)

    def __sub__(self, other: Term) -> Term:
        return Sum.of(self, Scaled(other, -1.0))

    def __matmul__(self, inner: Term) -> Term:
        """This term applied to what ``inner`` returns: ``self(inner(state))``."""
        return Compose(self, inner)


class TermFn(Term):
    """A plain function as a `Term`, f(t, x; θ) = fn(t, x, θ).

    Args:
        fn: The function of ``(t, state, args)``, which returns a change.
        _kind: The stage that steps it, ``"explicit"`` by default.

    Examples:
        >>> import jax.numpy as jnp
        >>> from systemax.core import TermFn, implicit
        >>> decay = TermFn(lambda t, state, args: -0.5 * state)
        >>> bool(jnp.allclose(decay(0.0, jnp.array(4.0)), -2.0))
        True

        `implicit` moves it to the other stage:

        >>> decay.kind, implicit(decay).kind
        ('explicit', 'implicit')
    """

    fn: Callable[[ArrayLike, PyTree, PyTree | None], PyTree]
    _kind: Kind = eqx.field(static=True, default=EXPLICIT)

    def __call__(
        self, t: ArrayLike, state: PyTree, args: PyTree | None = None
    ) -> PyTree:
        return self.fn(t, state, args)

    @property
    def kind(self) -> Kind:
        return self._kind


class Sum(Term):
    """The sum of terms, ∑_i f_i(t, x; θ).

    Made with ``+`` or with `Sum.of`, which flattens nested sums, so that
    ``(a + b) + c`` and ``a + (b + c)`` are the same tree.

    Args:
        terms: The summands f_i, added leaf by leaf with `add_fields`.

    Examples:
        >>> import jax.numpy as jnp
        >>> from systemax.core import Sum, TermFn
        >>> grow = TermFn(lambda t, state, args: state)
        >>> push = TermFn(lambda t, state, args: jnp.ones_like(state))
        >>> bool(jnp.allclose((grow + push)(0.0, jnp.array(4.0)), 5.0))
        True

        Nested sums are flat:

        >>> len(((grow + push) + grow).terms)
        3

        One term alone stays itself:

        >>> Sum.of(grow) is grow
        True
    """

    terms: tuple[Term, ...]

    @classmethod
    def of(cls, *terms: Term) -> Term:
        """The flat sum of ``terms``, without the terms that are zero.

        Args:
            *terms: The summands, sums among them.

        Returns:
            A `Sum`, or the term itself when only one is left.
        """
        summands: list[Term] = []
        for term in terms:
            if term is _ZERO:
                continue
            if isinstance(term, Sum):
                summands.extend(term.terms)
            else:
                summands.append(term)
        if not summands:
            return _ZERO
        if len(summands) == 1:
            return summands[0]
        return cls(tuple(summands))

    def __call__(
        self, t: ArrayLike, state: PyTree, args: PyTree | None = None
    ) -> PyTree:
        contributions = [term(t, state, args) for term in self.terms]
        # dx/dt = ∑_i f_i(t, x; θ)
        change = contributions[0]
        for contribution in contributions[1:]:
            change = jtu.tree_map(_add, change, contribution, is_leaf=_has_rule)
        return change

    @property
    def kind(self) -> Kind:
        kinds = {term.kind for term in self.terms}
        if len(kinds) == 1:
            return kinds.pop()
        return MIXED


class Scaled(Term):
    """A term times a number, c f(t, x; θ).

    The number is a leaf, so ``jax.grad`` reaches it. The kind is the one of the
    term.

    Args:
        term: The term f.
        coeff: The number c, a Python float or a scalar array.

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> from systemax.core import Scaled, TermFn
        >>> grow = TermFn(lambda t, state, args: state)
        >>> bool(jnp.allclose((3.0 * grow)(0.0, jnp.array(4.0)), 12.0))
        True

        The slope in c is the term itself:

        >>> slope = jax.grad(lambda c: Scaled(grow, c)(0.0, jnp.array(4.0)))(3.0)
        >>> bool(jnp.allclose(slope, 4.0))
        True
    """

    term: Term
    coeff: ArrayLike

    def __call__(
        self, t: ArrayLike, state: PyTree, args: PyTree | None = None
    ) -> PyTree:
        change = self.term(t, state, args)
        # c f(t, x; θ)
        return jtu.tree_map(lambda leaf: self.coeff * leaf, change)

    @property
    def kind(self) -> Kind:
        return self.term.kind


class Compose(Term):
    """One term applied to what another returns, f(t, g(t, x; θ); θ).

    This is composition, not a product point by point: a biharmonic operator is
    ``Compose(laplacian, laplacian)``. The output of the inner term is the state
    of the outer one, so both keep its structure; ``t`` and ``args`` reach both.

    Args:
        outer: The term f, applied second.
        inner: The term g, applied first.

    Examples:
        >>> import jax.numpy as jnp
        >>> from systemax.core import TermFn, implicit
        >>> double = TermFn(lambda t, state, args: 2.0 * state)
        >>> add_one = TermFn(lambda t, state, args: state + 1.0)
        >>> bool(jnp.allclose((double @ add_one)(0.0, jnp.array(3.0)), 8.0))
        True

        One implicit part makes the whole implicit:

        >>> (double @ implicit(add_one)).kind
        'implicit'
    """

    outer: Term
    inner: Term

    def __call__(
        self, t: ArrayLike, state: PyTree, args: PyTree | None = None
    ) -> PyTree:
        # g(t, x; θ)
        inner_change = self.inner(t, state, args)
        # f(t, g(t, x; θ); θ)
        return self.outer(t, inner_change, args)

    @property
    def kind(self) -> Kind:
        # a composition cannot be split, so one implicit part, or a mixed sum
        # that holds one, takes the whole to the implicit stage
        if {self.outer.kind, self.inner.kind} & {IMPLICIT, MIXED}:
            return IMPLICIT
        return EXPLICIT


class _Zero(Term):
    """The term that changes nothing, f(t, x; θ) = 0.

    There is one, ``_ZERO``. Adding it to a term gives that term back.
    """

    def __call__(
        self, t: ArrayLike, state: PyTree, args: PyTree | None = None
    ) -> PyTree:
        # f(t, x; θ) = 0
        return jtu.tree_map(lambda leaf: leaf * 0.0, state)


_ZERO = _Zero()


class _Kinded(Term):
    """A term with another kind, made by `implicit` and `explicit`.

    Args:
        term: The term, evaluated as it is.
        _kind: Its new kind.
    """

    term: Term
    _kind: Kind = eqx.field(static=True)

    def __call__(
        self, t: ArrayLike, state: PyTree, args: PyTree | None = None
    ) -> PyTree:
        return self.term(t, state, args)

    @property
    def kind(self) -> Kind:
        return self._kind


def implicit(term: Term) -> Term:
    """Mark a term for the implicit stage of an IMEX solver.

    Args:
        term: The term, of any kind.

    Returns:
        The same term, implicit.

    Examples:
        >>> from systemax.core import TermFn, explicit, implicit
        >>> decay = TermFn(lambda t, state, args: -state)
        >>> implicit(decay).kind
        'implicit'

        The last mark counts:

        >>> implicit(explicit(decay)).kind
        'implicit'
    """
    return _Kinded(term, IMPLICIT)


def explicit(term: Term) -> Term:
    """Mark a term for the explicit stage of an IMEX solver.

    Args:
        term: The term, of any kind.

    Returns:
        The same term, explicit.

    Examples:
        >>> from systemax.core import TermFn, explicit, implicit
        >>> decay = TermFn(lambda t, state, args: -state)
        >>> explicit(decay).kind
        'explicit'

        The last mark counts:

        >>> explicit(implicit(decay)).kind
        'explicit'
    """
    return _Kinded(term, EXPLICIT)


def _iter_summands(term: Term) -> Iterator[Term]:
    """The summands of a term, one after the other.

    A `Sum` is opened up. A `Scaled` is spread over a mixed sum,
    c (f + g) = c f + c g, so that its implicit summands stay implicit. A scaled
    term of a single kind stays one summand.
    """
    if isinstance(term, Sum):
        for summand in term.terms:
            yield from _iter_summands(summand)
    elif isinstance(term, Scaled) and term.kind == MIXED:
        # c (f + g) = c f + c g
        for summand in _iter_summands(term.term):
            yield Scaled(summand, term.coeff)
    else:
        yield term


def partition(term: Term) -> tuple[Term | None, Term | None]:
    """Split a term into its explicit and its implicit part, f = f_ex + f_im.

    Algorithm:
        1. List the summands, with nested sums opened up and a factor spread
           over a mixed sum: c (f + g) = c f + c g.
        2. Group them by kind.
        3. Add up each group.

    Args:
        term: The term f to split.

    Returns:
        The explicit part f_ex and the implicit part f_im, each None when no
        summand is of that kind.

    Examples:
        >>> import jax.numpy as jnp
        >>> from systemax.core import TermFn, implicit, partition
        >>> slow = TermFn(lambda t, state, args: -state)
        >>> stiff = implicit(TermFn(lambda t, state, args: -50.0 * state))
        >>> slow_part, stiff_part = partition(2.0 * (slow + stiff))
        >>> bool(jnp.allclose(slow_part(0.0, jnp.array(1.0)), -2.0))
        True
        >>> bool(jnp.allclose(stiff_part(0.0, jnp.array(1.0)), -100.0))
        True

        A kind that is not there is None:

        >>> partition(slow)[1] is None
        True
    """
    explicit_terms: list[Term] = []
    implicit_terms: list[Term] = []
    for summand in _iter_summands(term):
        if summand.kind == IMPLICIT:
            implicit_terms.append(summand)
        else:
            explicit_terms.append(summand)

    explicit_part = Sum.of(*explicit_terms) if explicit_terms else None
    implicit_part = Sum.of(*implicit_terms) if implicit_terms else None
    return explicit_part, implicit_part


class _TermVectorField(eqx.Module):
    """A term as the vector field that diffrax calls.

    A pytree rather than a closure, so that a term tree built again for the next
    call finds the compiled solve of the last one.

    Args:
        term: The term to evaluate.
        state_fn: Applied to the state before the term, or None.
    """

    term: Term
    state_fn: Callable[[PyTree], PyTree] | None

    def __call__(
        self, t: ArrayLike, state: PyTree, args: PyTree | None = None
    ) -> PyTree:
        if self.state_fn is not None:
            state = self.state_fn(state)
        return self.term(t, state, args)


def build_diffrax_terms(
    term: Term,
    *,
    state_fn: Callable[[PyTree], PyTree] | None = None,
) -> dfx.AbstractTerm:
    """The diffrax term of a term, split in two when its kinds are mixed.

    Algorithm:
        1. Split the term by kind, f = f_ex + f_im, with `partition`.
        2. Make a vector field of each part, which applies ``state_fn`` first.
        3. Return one ``diffrax.ODETerm`` when there is one part, or a
           ``diffrax.MultiTerm`` of the explicit and the implicit one, in the
           order that ``KenCarp3``, ``KenCarp4``, ``KenCarp5`` and ``Sil3``
           expect.

    Args:
        term: The right-hand side f.
        state_fn: Applied to the state before each part is evaluated, such as
            the boundary conditions, so that both stages see the same state.

    Returns:
        What ``diffrax.diffeqsolve`` takes as its terms.

    Raises:
        ValidationError: If ``term`` has no summands.

    Examples:
        >>> from systemax.core import TermFn, build_diffrax_terms, implicit
        >>> decay = TermFn(lambda t, state, args: -state)
        >>> type(build_diffrax_terms(decay)).__name__
        'ODETerm'

        Two kinds make two parts:

        >>> type(build_diffrax_terms(decay + implicit(decay))).__name__
        'MultiTerm'
    """
    explicit_part, implicit_part = partition(term)

    if explicit_part is not None and implicit_part is not None:
        return dfx.MultiTerm(
            dfx.ODETerm(_TermVectorField(explicit_part, state_fn)),
            dfx.ODETerm(_TermVectorField(implicit_part, state_fn)),
        )
    single = explicit_part if explicit_part is not None else implicit_part
    if single is None:
        raise ValidationError("'term' must have a summand, got none")
    return dfx.ODETerm(_TermVectorField(single, state_fn))
