"""Savings: the cash and shares in an account, and how rough the market is today."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import paramax
from jaxtyping import Array, ArrayLike, Bool, Float, Real

from systemax._src.core.flow import Flow, FlowModel
from systemax._src.core.shapes import common_shape, keep_precision, spread
from systemax._src.core.terms import Term
from systemax._src.core.types import Params, State, as_parameter, as_stock
from systemax._src.rules.chemistry import first_order
from systemax._src.rules.physics import exchange
from systemax.exceptions import ValidationError


# --- the account: cash and shares ---


class AccountState(State):
    """What an account holds, and the fees it has paid.

    A trade swaps cash for shares. The number of shares is kept, and so is the
    money: what leaves the cash is the price of the shares and the fee. The value
    of the shares is no stock, since a price can change with nothing being moved.

    Args:
        cash: The money in the account, C. Below zero it is a debt.
        shares: The shares held of each asset, H, with the assets along the last
            axis. Below zero they are borrowed and sold.
        fees: The money paid in fees so far, F.

    Examples:
        >>> import jax.numpy as jnp
        >>> from systemax.systems import AccountState
        >>> state = AccountState(
        ...     cash=jnp.array(100.0),
        ...     shares=jnp.array([2.0, 5.0]),
        ...     fees=jnp.array(0.0),
        ... )
        >>> state.shares.shape
        (2,)
    """

    cash: Float[Array, "*batch"]
    shares: Float[Array, "*batch asset"]
    fees: Float[Array, "*batch"]


class AccountParams(Params):
    """The numbers of an account.

    Args:
        interest: The interest on cash, r per day, and on a debt too. A made
            rule: the bank sets it. It is a rate that compounds all the time.
        fee: The fee, φ, as a share of the money that a trade moves. A made rule.

    Examples:
        >>> from systemax.systems import AccountParams
        >>> AccountParams(interest=0.0001, fee=0.001).fee.shape
        ()
    """

    interest: Any = eqx.field(converter=as_parameter)
    fee: Any = eqx.field(converter=as_parameter)


def _earning(state: AccountState, params: AccountParams) -> Float[Array, "*batch"]:
    """The interest, r C in money per day."""
    return first_order(state.cash, params.interest)


class Account(FlowModel):
    """Cash earns interest, and a trade swaps cash for shares.

    dC/dt = r C, and a trade of q shares at prices p makes
    H ← H + q, C ← C − p·q − φ p·|q| and F ← F + φ p·|q|

    with C the cash, H the shares and F the fees. Time is in days, and a trade is
    a jump of the state.

    Every trade goes through at the price it is given, whatever its size, so
    this is an account too small to move the market. The prices are inputs:
    the model says nothing about where they go. It is for research, and no
    advice on what to buy.

    Args:
        params: The interest r and the fee φ.
        flows: The interest, unless others are given.

    Examples:
        Two shares at 50, with a fee of 1%:

        >>> import jax.numpy as jnp
        >>> from systemax.systems import Account, AccountParams
        >>> model = Account(AccountParams(interest=0.0, fee=0.01))
        >>> prices = jnp.array([50.0, 20.0])
        >>> state = model.trade(
        ...     model.start(1000.0, 2), prices, jnp.array([2.0, 0.0])
        ... )
        >>> bool(jnp.allclose(state.cash, 899.0)), bool(state.fees == 1.0)
        (True, True)

        The wealth fell by the fee alone:

        >>> bool(jnp.allclose(model.wealth(state, prices), 999.0))
        True
    """

    params: AccountParams
    flows: Term = Flow(None, "cash", _earning)

    def start(self, cash: Real[ArrayLike, "*batch"], assets: int) -> AccountState:
        """The state of a new account, with cash and no shares.

        Args:
            cash: The money paid in, C.
            assets: The number of assets that can be held.

        Returns:
            The state, with no shares and no fees paid, in the shape of all the
            parameters.
        """
        cash = as_stock(cash)
        state = AccountState(
            cash=cash,
            shares=jnp.zeros((*cash.shape, assets), cash.dtype),
            fees=jnp.zeros_like(cash),
        )
        return self._widen(state, jnp.zeros(assets))

    def _widen(self, state: AccountState, inputs: ArrayLike) -> AccountState:
        """The state in the shape of all the accounts that the inputs make."""
        # one asset stands for all, since only the shares have an axis for them
        ones = state.shares[..., 0], jnp.asarray(inputs)[..., 0]
        shape = common_shape(self.params, state.cash, state.fees, *ones)
        return AccountState(
            cash=jnp.broadcast_to(state.cash, shape),
            shares=jnp.broadcast_to(state.shares, (*shape, state.shares.shape[-1])),
            fees=jnp.broadcast_to(state.fees, shape),
        )

    def trade(
        self,
        state: AccountState,
        prices: Real[ArrayLike, "*#batch asset"],
        amounts: Real[ArrayLike, "*#batch asset"],
    ) -> AccountState:
        """The state just after shares are bought or sold.

        Args:
            state: The state just before it.
            prices: The price p of one share of each asset.
            amounts: The shares q bought of each asset, or sold when below zero.

        Returns:
            The state just after it. Nothing stops the cash from going below
            zero.
        """
        params = paramax.unwrap(self.params)
        prices, amounts = jnp.asarray(prices), jnp.asarray(amounts)
        state = self._widen(state, prices * amounts)
        # φ p·|q|
        fee = params.fee * jnp.sum(prices * jnp.abs(amounts), axis=-1)
        return AccountState(
            # C ← C − p·q − φ p·|q|
            cash=state.cash - jnp.sum(prices * amounts, axis=-1) - fee,
            # H ← H + q
            shares=state.shares + amounts,
            # F ← F + φ p·|q|
            fees=state.fees + fee,
        )

    def rebalance(
        self,
        state: AccountState,
        prices: Real[ArrayLike, "*#batch asset"],
        weights: Real[ArrayLike, "*#batch asset"],
    ) -> AccountState:
        """The state after the trades that put a share of the wealth in each asset.

        q_i = w_i W/p_i − H_i, with W the wealth before the trades

        Args:
            state: The state just before it.
            prices: The price p of one share of each asset.
            weights: The share w of the wealth for each asset. What they leave
                out stays in cash. The fee is paid from the cash, so weights that
                sum to one leave a debt of the size of the fee. An asset with a
                price of zero is given up, and its share stays in cash too.

        Returns:
            The state just after it.
        """
        prices = jnp.asarray(prices)
        wealth = self.wealth(state, prices)[..., None]
        # a stand-in for a price of zero, so that no gradient is NaN
        worth = prices > 0.0
        target = weights * wealth / jnp.where(worth, prices, 1.0)
        # q = w W/p − H
        amounts = jnp.where(worth, target, 0.0) - state.shares
        return self.trade(state, prices, amounts)

    def season(
        self,
        state: AccountState,
        prices: Real[ArrayLike, "day *#batch asset"],
        weights: Real[ArrayLike, "day *#batch asset"],
        when: Bool[ArrayLike, " day"],
    ) -> AccountState:
        """The state after each day, with trades on some of the days.

        A price must be known when it is traded at, and so must whatever the
        weights were worked out from. Weights that saw the prices of a later day
        give a result that nobody could have had.

        Algorithm:
            1. Let the cash earn interest for a day.
            2. On a day of trades, put the shares w of the wealth in the assets.

        Args:
            state: The state after the day before the first one.
            prices: The prices p of each day.
            weights: The shares w of the wealth, of each day.
            when: The days on which the account trades.

        Returns:
            The states, with the days along the first axis.
        """
        prices, weights = as_stock(prices), as_stock(weights)
        shape = jnp.broadcast_shapes(prices.shape[1:], weights.shape[1:])
        state = self._widen(state, jnp.zeros(shape))

        def day(
            state: AccountState,
            inputs: tuple[
                Float[Array, "*#batch asset"], Float[Array, "*#batch asset"], Array
            ],
        ) -> tuple[AccountState, AccountState]:
            prices, weights, trades = inputs

            def trade(held: AccountState) -> AccountState:
                return keep_precision(self.rebalance(held, prices, weights), held)

            held = keep_precision(self.step(state, 1.0), state)
            after = jax.lax.cond(trades, trade, lambda held: held, held)
            return after, after

        _, states = jax.lax.scan(day, state, (prices, weights, jnp.asarray(when)))
        return states

    def wealth(
        self, states: AccountState, prices: Real[ArrayLike, "*#batch asset"]
    ) -> Float[Array, "*batch"]:
        """What is observed: what the account is worth, W = C + p·H.

        Args:
            states: The state of one time, or of many along the first axis.
            prices: The prices p at the same time or times. Prices for many days
                and one account need an axis of length one for the accounts when
                there are many: ``prices[:, None]``.

        Returns:
            The wealth W, in money.

        Raises:
            ValidationError: If it is not clear which axes of the prices are
                which: they have more than the assets, and fewer than the shares.
        """
        prices = jnp.asarray(prices)
        if 1 < prices.ndim < states.shares.ndim:
            raise ValidationError(
                f"'prices' must have as many axes as the shares {states.shares.shape},"
                f" or the assets alone, got {prices.shape}"
            )
        # W = C + p·H
        return states.cash + jnp.sum(prices * states.shares, axis=-1)


# --- the roughness: how far prices move in a day ---


class RoughnessState(State):
    """How rough the market is, which nobody sees.

    Args:
        variance: The variance of the return of the next day, v.

    Examples:
        >>> import jax.numpy as jnp
        >>> from systemax.systems import RoughnessState
        >>> RoughnessState(variance=jnp.array(1e-4)).variance.shape
        ()
    """

    variance: Float[Array, "*batch"]


class RoughnessParams(Params):
    """The three numbers of a changing roughness.

    Args:
        usual: The typical size of a day's return in the long run, σ̄, as a
            fraction: 0.01 is 1% a day. A habit. It must be above zero.
        reaction: The share of a surprise that is believed, a, between 0 and 1. A
            habit.
        memory: The days in which the roughness goes back by a share 1 − 1/e to
            the usual one, τ. A habit.

    Examples:
        >>> from systemax.systems import RoughnessParams
        >>> RoughnessParams(usual=0.01, reaction=0.08, memory=50.0).usual.shape
        ()
    """

    usual: Any = eqx.field(converter=as_parameter)
    reaction: Any = eqx.field(converter=as_parameter)
    memory: Any = eqx.field(converter=as_parameter)


def _calming(state: RoughnessState, params: RoughnessParams) -> Float[Array, "*batch"]:
    """What the variance gains from the usual one, (σ̄² − v)/τ per day."""
    return exchange(params.usual**2, state.variance, 1.0 / params.memory)


class Roughness(FlowModel):
    """Rough days follow rough days, and then it calms down.

    dv/dt = (σ̄² − v)/τ, and a day's return y makes v ← v + a (y² − v)

    with v the variance of the return of the next day. A day is a guess, a look
    and a correction, with a the gain, as in data assimilation. The gain is a
    constant here, where a Kalman filter would work it out.

    Seen once a day this is the GARCH(1, 1) model of Bollerslev (1986),
    v_{n+1} = ω + α y_n² + β v_n, with α = a e^{−1/τ}, β = (1 − a) e^{−1/τ} and
    ω = σ̄² (1 − e^{−1/τ}).

    It says how far a price may move and nothing about the direction. The mean
    return is taken as zero. A rise and a fall of the same size count the same,
    although markets are rougher after a fall.

    Args:
        params: The numbers σ̄, a and τ.
        flows: The way back to the usual variance, unless others are given.

    Examples:
        A fall of 5% where 1% is usual:

        >>> from systemax.systems import Roughness, RoughnessParams
        >>> model = Roughness(
        ...     RoughnessParams(usual=0.01, reaction=0.08, memory=50.0)
        ... )
        >>> after = model.look(model.start(), -0.05)
        >>> round(float(model.swing(after)), 4)
        0.0171

        It fades by a share e^{−1} in 50 days:

        >>> import jax.numpy as jnp
        >>> later = model.integrate(after, 0.0, 50.0, 1.0).ys
        >>> excess = (later.variance[-1] - 1e-4) / (after.variance - 1e-4)
        >>> bool(jnp.allclose(excess, jnp.exp(-1.0), rtol=1e-3))
        True

    References:
        Bollerslev, T. (1986). Generalized autoregressive conditional
        heteroskedasticity. Journal of Econometrics 31(3), 307-327.
        doi:10.1016/0304-4076(86)90063-1
    """

    params: RoughnessParams
    flows: Term = Flow(None, "variance", _calming)

    def start(self) -> RoughnessState:
        """The state on a usual day, v = σ̄².

        Returns:
            The state, in the shape of all the parameters.
        """
        params = paramax.unwrap(self.params)
        return spread(RoughnessState(variance=as_stock(params.usual**2)), params)

    def look(
        self, state: RoughnessState, day_return: Real[ArrayLike, "*#batch"]
    ) -> RoughnessState:
        """The state just after a day's return is seen: v + a (y² − v).

        Args:
            state: The state just before it.
            day_return: The return y of the day, as a fraction.

        Returns:
            The state just after it.
        """
        params = paramax.unwrap(self.params)
        state = spread(state, params, day_return)
        # v ← v + a (y² − v)
        surprise = jnp.square(jnp.asarray(day_return)) - state.variance
        return replace(state, variance=state.variance + params.reaction * surprise)

    def season(
        self, state: RoughnessState, returns: Real[ArrayLike, "day *#batch"]
    ) -> RoughnessState:
        """The state on the eve of each day, before its return is seen.

        Entry n is a forecast for day n that has seen the days before it only, so
        it can be scored against the return of day n.

        Each night takes one time step of a day. That is exact to 0.1% for a
        memory of a day or more. Below a day it is wrong (13% at half a day), and
        it is unstable below about 0.3 days.

        Algorithm:
            1. Keep the state as the forecast for the day.
            2. Correct it with the return of that day.
            3. Let it calm down for a night.

        Args:
            state: The state on the eve of the first day.
            returns: The return y of each day, as a fraction.

        Returns:
            The states, with the days along the first axis.
        """
        returns = as_stock(returns)
        state = spread(state, self.params, jnp.zeros(returns.shape[1:]))

        def day(
            state: RoughnessState, day_return: Float[Array, "*#batch"]
        ) -> tuple[RoughnessState, RoughnessState]:
            after = self.step(self.look(state, day_return), 1.0)
            return keep_precision(after, state), state

        _, states = jax.lax.scan(day, state, returns)
        return states

    def swing(self, states: RoughnessState) -> Float[Array, "*batch"]:
        """The typical size of the next day's return, σ = √v.

        Nobody observes it. One return is one draw with this spread.

        Args:
            states: The state of one time, or of many along the first axis.

        Returns:
            The size σ, as a fraction.
        """
        # σ = √v
        return jnp.sqrt(states.variance)
