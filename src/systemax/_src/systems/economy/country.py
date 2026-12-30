"""A country's money: who pays whom, and how the spending of one is another's income."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax.numpy as jnp
import paramax
from jaxtyping import Array, ArrayLike, Float, Real

from systemax._src.core.flow import Flow, FlowModel
from systemax._src.core.pieces import run_by_unit
from systemax._src.core.shapes import common_shape, spread
from systemax._src.core.terms import Term
from systemax._src.core.types import Params, State, as_parameter, as_stock
from systemax._src.rules.chemistry import first_order


class CountryState(State):
    """What each sector has been paid and has not paid on.

    Every payment leaves one account and enters another, so the five add up to
    zero for ever. An account below zero is a debt: the money of one is the debt
    of another.

    Args:
        households: The money that households hold, H. What they owe to the banks is
            not taken off: they own H + B.
        firms: The money of firms, F.
        banks: The account of the banks, B. Its negative is what they have lent
            and not yet got back.
        government: The account of the government, G. Its negative is the public
            debt.
        abroad: The account of the rest of the world, A.

    Examples:
        >>> import jax.numpy as jnp
        >>> from systemax.core import total
        >>> from systemax.systems import CountryState
        >>> state = CountryState(
        ...     households=jnp.array(70.0),
        ...     firms=jnp.array(30.0),
        ...     banks=jnp.array(-20.0),
        ...     government=jnp.array(-90.0),
        ...     abroad=jnp.array(10.0),
        ... )
        >>> bool(total(state) == 0.0)
        True
    """

    households: Float[Array, "*batch"]
    firms: Float[Array, "*batch"]
    banks: Float[Array, "*batch"]
    government: Float[Array, "*batch"]
    abroad: Float[Array, "*batch"]


class CountryParams(Params):
    """The numbers of one country's economy.

    Args:
        public: What the government buys from firms, g, in money per year. A
            choice.
        exports: What other countries buy from firms, x, in money per year. Set
            outside the country.
        lending: What the banks lend to households, L, in money per year. A
            habit.
        tax: The share of wages that goes to the government, θ. A made rule.
        imports: The share of household spending that goes abroad, m. A habit.
        hiring: The years between a sale and the wage it pays for, τ_F. A habit.
        saving: The years for which households keep their money, τ_H. A habit.
        term: The years in which a loan is paid back, τ_B. A made rule.
        pay: What one person earns, w, in money per year. A habit.

    Examples:
        >>> from systemax.systems import CountryParams
        >>> params = CountryParams(
        ...     public=20.0,
        ...     exports=20.0,
        ...     lending=5.0,
        ...     tax=0.3,
        ...     imports=0.3,
        ...     hiring=0.25,
        ...     saving=0.5,
        ...     term=5.0,
        ...     pay=0.04,
        ... )
        >>> params.tax.shape
        ()
    """

    public: Any = eqx.field(converter=as_parameter)
    exports: Any = eqx.field(converter=as_parameter)
    lending: Any = eqx.field(converter=as_parameter)
    tax: Any = eqx.field(converter=as_parameter)
    imports: Any = eqx.field(converter=as_parameter)
    hiring: Any = eqx.field(converter=as_parameter)
    saving: Any = eqx.field(converter=as_parameter)
    term: Any = eqx.field(converter=as_parameter)
    pay: Any = eqx.field(converter=as_parameter)


def _wages(state: CountryState, params: CountryParams) -> Float[Array, "*batch"]:
    """What firms pay for work, Y = F/τ_F in money per year."""
    return first_order(state.firms, 1.0 / params.hiring)


def _taxes(state: CountryState, params: CountryParams) -> Float[Array, "*batch"]:
    """The taxes on wages, θ Y in money per year."""
    return params.tax * _wages(state, params)


def _spending(state: CountryState, params: CountryParams) -> Float[Array, "*batch"]:
    """What households spend, C = H/τ_H in money per year."""
    return first_order(state.households, 1.0 / params.saving)


def _spending_at_home(
    state: CountryState, params: CountryParams
) -> Float[Array, "*batch"]:
    """What households buy in the country, (1 − m) C in money per year."""
    return (1.0 - params.imports) * _spending(state, params)


def _spending_abroad(
    state: CountryState, params: CountryParams
) -> Float[Array, "*batch"]:
    """What households buy from abroad, m C in money per year."""
    return params.imports * _spending(state, params)


def _public(state: CountryState, params: CountryParams) -> Float[Array, "*batch"]:
    """What the government buys, g in money per year."""
    return jnp.broadcast_to(params.public, state.firms.shape)


def _exports(state: CountryState, params: CountryParams) -> Float[Array, "*batch"]:
    """What other countries buy, x in money per year."""
    return jnp.broadcast_to(params.exports, state.firms.shape)


def _lending(state: CountryState, params: CountryParams) -> Float[Array, "*batch"]:
    """What the banks lend, L in money per year."""
    return jnp.broadcast_to(params.lending, state.banks.shape)


def _repaying(state: CountryState, params: CountryParams) -> Float[Array, "*batch"]:
    """What households pay back, −B/τ_B in money per year."""
    return first_order(-state.banks, 1.0 / params.term)


class Country(FlowModel):
    """Five sectors pay each other, and nothing is lost on the way.

    dF/dt = g + x + (1 − m) C − Y
    dH/dt = Y − θ Y − C + L + B/τ_B
    dB/dt = −L − B/τ_B, dG/dt = θ Y − g, dA/dt = m C − x

    with Y = F/τ_F the wages, C = H/τ_H what households spend, and H, F, B, G and
    A the accounts of households, firms, banks, government and abroad. Time is in
    years.

    The spending of one is the income of another, so a payment goes round: more
    public buying raises wages, which raise spending, which raises wages. In the
    end the wages are Y = (g + x)/(1 − (1 − m)(1 − θ)).

    It counts money and not goods. Prices, pay and the number of people who could
    work are fixed, so more public buying or exports always gives more jobs. That
    is false once everyone who wants a job has one. Loans are paid back whatever is
    left, so after far too many of them households hold less than nothing. The
    shares are habits, and people change their habits when a policy changes.

    Args:
        params: The numbers of the country.
        flows: The payments between the sectors, unless others are given.

    Examples:
        The wages that the formula gives, and the jobs they pay for:

        >>> import jax.numpy as jnp
        >>> from systemax.systems import Country, CountryParams
        >>> model = Country(
        ...     CountryParams(
        ...         public=20.0,
        ...         exports=20.0,
        ...         lending=5.0,
        ...         tax=0.3,
        ...         imports=0.3,
        ...         hiring=0.25,
        ...         saving=0.5,
        ...         term=5.0,
        ...         pay=0.04,
        ...     )
        ... )
        >>> state = model.start()
        >>> round(float(model.wages(state)), 2), round(float(model.jobs(state)))
        (78.43, 1961)

        Ten more of public buying every year gives 20 more of wages in the end,
        but not at once:

        >>> years = model.years(state, jnp.full(8, 30.0), jnp.full(8, 5.0))
        >>> more = model.wages(years) - model.wages(state)
        >>> [round(float(more[year]), 1) for year in (0, 1, 7)]
        [13.2, 16.7, 19.6]

    References:
        Godley, W., and Lavoie, M. (2007). Monetary Economics: An Integrated
        Approach to Credit, Money, Income, Production and Wealth. Palgrave
        Macmillan. doi:10.1057/9780230626546
        Nikiforos, M., and Zezza, G. (2017). Stock-flow consistent macroeconomic
        models: a survey. Journal of Economic Surveys 31(5), 1204-1239.
        doi:10.1111/joes.12221
    """

    params: CountryParams
    flows: Term = (
        Flow("firms", "households", _wages)
        + Flow("households", "government", _taxes)
        + Flow("households", "firms", _spending_at_home)
        + Flow("households", "abroad", _spending_abroad)
        + Flow("government", "firms", _public)
        + Flow("abroad", "firms", _exports)
        + Flow("banks", "households", _lending)
        + Flow("households", "banks", _repaying)
    )

    def start(self) -> CountryState:
        """The state in which wages, spending and loans no longer change.

        Y = (g + x)/(1 − (1 − m)(1 − θ)), F = τ_F Y, H = τ_H (1 − θ) Y and
        B = −τ_B L

        The government owes what the others hold, and the account abroad starts
        at zero. These two go on changing, unless taxes pay for the public
        buying.

        Some money has to leak out. With no taxes and no imports the payments go
        round for ever and nothing settles, so the state is not finite.

        Returns:
            The state, in the shape of all the parameters.
        """
        params = paramax.unwrap(self.params)
        kept = 1.0 - params.tax
        # 1 − (1 − m)(1 − θ), in a form that keeps its digits when both are small
        leak = params.tax + params.imports - params.tax * params.imports
        # Y = (g + x)/(1 − (1 − m)(1 − θ))
        wages = (params.public + params.exports) / leak
        households = params.saving * kept * wages
        firms = params.hiring * wages
        banks = -params.term * params.lending
        shape = common_shape(params)
        stocks = dict(
            households=households,
            firms=firms,
            banks=banks,
            government=-(households + firms + banks),
            abroad=0.0,
        )
        return CountryState(
            **{
                name: as_stock(jnp.broadcast_to(stock, shape))
                for name, stock in stocks.items()
            }
        )

    def years(
        self,
        state: CountryState,
        public: Real[ArrayLike, "year *#batch"],
        lending: Real[ArrayLike, "year *#batch"],
        dt: float = 1.0 / 50.0,
    ) -> CountryState:
        """The state after each year, when buying and lending change by the year.

        Args:
            state: The state at the start of the first year.
            public: What the government buys in each year, g, in place of the one
                in the parameters.
            lending: What the banks lend in each year, L, in place of the one in
                the parameters.
            dt: The time step in years, about a week by default. It is stable
                below about 1.5 times the shortest of the times τ.

        Returns:
            The states, with the years along the first axis.
        """
        public, lending = as_stock(public), as_stock(lending)
        state = spread(
            state,
            self.params,
            jnp.zeros(public.shape[1:]),
            jnp.zeros(lending.shape[1:]),
        )
        return run_by_unit(self, state, dt, public=public, lending=lending)

    def wages(self, states: CountryState) -> Float[Array, "*batch"]:
        """What is observed: the wages paid, Y = F/τ_F.

        Args:
            states: The state of one time, or of many along the first axis.

        Returns:
            The wages Y, in money per year.
        """
        return _wages(states, paramax.unwrap(self.params))

    def jobs(self, states: CountryState) -> Float[Array, "*batch"]:
        """What is observed: the people in work, N = Y/w.

        Args:
            states: The state of one time, or of many along the first axis.

        Returns:
            The people N whom the wages pay for.
        """
        # N = Y/w
        return self.wages(states) / paramax.unwrap(self.params).pay
