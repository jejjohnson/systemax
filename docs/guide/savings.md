# Savings

This page is about an account with cash and shares, and about how far prices move in a day. There are two small systems: [`Account`](xref:api#systemax.systems.Account) for what you own, and [`Roughness`](xref:api#systemax.systems.Roughness) for the market. It's for research. Nothing here is advice on what to buy.

```{mermaid}
flowchart LR
    interest --> cash
    cash -- "a trade" --> shares
    cash -- "a fee" --> fees
    usual["usual roughness"] -- "exchange" --> today["roughness today"]
    today -- "a return is drawn" --> surprise
    surprise -- "a share of it is believed" --> today
```

## The account

With $C$ the cash, $H_i$ the shares held of asset $i$ and $r$ the interest:

$$
\frac{dC}{dt} = r C
$$

A trade of $q_i$ shares at the prices $p_i$, with a fee $\varphi$, is a jump:

$$
\begin{aligned}
H_i &\leftarrow H_i + q_i \\
C &\leftarrow C - \sum_i p_i q_i - \varphi \sum_i p_i |q_i|
\end{aligned}
$$

Shares and money are kept, and that balance holds to rounding. The wealth $W = C + \sum_i p_i H_i$ isn't kept. A price can halve overnight with nothing being moved. So the wealth is observed here and is no stock.

| Number | Symbol | Unit | What kind of number |
|---|---|---|---|
| `interest` | $r$ | per day | a made rule |
| `fee` | $\varphi$ | share of the money moved | a made rule |

### What trading often costs

Here ten assets are held in equal parts for ten years. Their prices are pure chance: they move by 1.25% a day, and none is better than another.

```python
import jax
import jax.numpy as jnp

from systemax.systems import Account, AccountParams

days = 2520
moves = 0.0125 * jax.random.normal(jax.random.key(0), (days, 100, 10))
prices = 100.0 * jnp.exp(jnp.cumsum(moves - 0.0125**2 / 2, axis=0))
equal = jnp.full((days, 1, 10), 0.1)
model = Account(AccountParams(interest=0.0, fee=0.002))
for name, every in (("once", days), ("yearly", 252), ("monthly", 21), ("daily", 1)):
    when = jnp.arange(days) % every == 0
    states = model.season(model.start(1000.0, 10), prices, equal, when)
    print(name, round(states.fees[-1].mean().item()))
# once 2
# yearly 5
# monthly 12
# daily 49
```

Of every 1,000 €, going back to equal parts each day costs about 49 € in fees, and once a month about 12 €.

### A look into the future

`season` takes the weights and the prices as they are given. It can't know when they were known. If the weights of a day come from the prices of the next one, a year of these same random prices turns 1,000 € into about 50,000 €. That is with all the money in the next day's best asset, and with the fee. It is the same mistake as scoring a forecast on the data it was tuned on. When a result looks too good, look for this first.

## The roughness

Calm days follow calm days, and rough ones follow rough ones. With $v$ the variance of the next day's return, $\bar\sigma$ the usual size of a return and $\tau$ the memory:

$$
\frac{dv}{dt} = \frac{\bar\sigma^2 - v}{\tau}
$$

When a day's return $y$ is seen, a share $a$ of the surprise is believed:

$$
v \leftarrow v + a (y^2 - v)
$$

It's a forecast and an analysis step, with $a$ as the gain. The way back to the usual roughness is [`exchange`](xref:api#systemax.rules.exchange), the rule that cools a roast. So no new rule was needed.

Seen once a day, this is GARCH(1, 1), the usual model of this in finance ([Bollerslev, 1986](https://doi.org/10.1016/0304-4076(86)90063-1)). Its three numbers follow from these:

$$
\begin{aligned}
\alpha &= a e^{-1/\tau} \\
\beta &= (1 - a) e^{-1/\tau} \\
\omega &= \bar\sigma^2 (1 - e^{-1/\tau})
\end{aligned}
$$

| Number | Symbol | Unit | What kind of number |
|---|---|---|---|
| `usual` | $\bar\sigma$ | per day, as a fraction | a habit |
| `reaction` | $a$ | none, from 0 to 1 | a habit |
| `memory` | $\tau$ | day | a habit |

```python
from systemax.systems import Roughness, RoughnessParams

model = Roughness(RoughnessParams(usual=0.01, reaction=0.08, memory=50.0))
returns = jnp.array([0.004, -0.05, 0.02, 0.001, -0.006])
swings = model.swing(model.season(model.start(), returns))
print([round(100 * swing.item(), 2) for swing in swings])
# [1.0, 0.97, 1.68, 1.7, 1.62]
```

Each number is the forecast for that day, in percent, before its return is seen. The fall of 5% shows from the day after.

### How well records tell the three numbers

We made records with known numbers ($\bar\sigma$ = 1%, $a$ = 0.08, $\tau$ = 50 days) and fitted the model to each. This is the range that the middle 90 of 100 maximum-likelihood fits fell in, so its ends are rough:

| Record | Usual size | Reaction | Memory |
|---|---|---|---|
| 500 days | 0.79% to 1.36% | 0.04 to 0.14 | 6 to 191 days |
| 2,500 days | 0.89% to 1.11% | 0.06 to 0.10 | 28 to 81 days |

Two years of days say little about the memory. This is the best case too, since the records came from the same model.

## How far to trust it

Neither part has been tested on real prices. All records on this page are made up.

- **The direction isn't in it.** `Roughness` says how far a price may move and never which way.
- **A fall and a rise count the same.** Real markets are rougher after a fall.
- **The draws are too tame.** With bell-shaped draws, big days are rarer than in real markets.
- **The account is small.** Every trade goes through at the price it is given. A large one would move the price.
- **Taxes and dividends are left out.** So is the difference between the price to buy and the price to sell.

An equal split is hard to beat. [DeMiguel, Garlappi and Uppal (2009)](https://doi.org/10.1093/rfs/hhm075) compared it with 14 cleverer ways to choose the weights, on seven sets of real data, and none was better on all of them. So it's the rival to put any other weights against.
