# A country's money

Every payment leaves one account and enters another. So the accounts of all sectors add up to zero, always, as the mass of water does in an ocean model. [`Country`](xref:api#systemax.systems.Country) is five accounts and the payments between them.

```{mermaid}
flowchart LR
    firms -- "wages" --> households
    households -- "spending at home" --> firms
    households -- "taxes" --> government
    government -- "public buying" --> firms
    households -- "spending abroad" --> abroad
    abroad -- "exports" --> firms
    banks -- "loans" --> households
    households -- "paid back" --> banks
```

An account below zero is a debt. The government's is the public debt, and the banks' is what they have lent and not yet got back. The money of one is the debt of another. What households owe isn't taken off their own account, so they own $H + B$.

## The payments

With $F$ and $H$ the money of firms and households:

$$
\begin{aligned}
Y &= F/\tau_F \\
C &= H/\tau_H
\end{aligned}
$$

Here $Y$ is the wages that firms pay in a year, and $C$ is what households spend. Both are [`first_order`](xref:api#systemax.rules.first_order), so no new rule was needed. Taxes are a share $\theta$ of the wages, and a share $m$ of the spending goes abroad.

| Number | Symbol | Unit | What kind of number |
|---|---|---|---|
| `public` | $g$ | money per year | a choice |
| `exports` | $x$ | money per year | set outside the country |
| `lending` | $L$ | money per year | a habit |
| `tax` | $\theta$ | share of wages | a made rule |
| `imports` | $m$ | share of spending | a habit |
| `hiring` | $\tau_F$ | year | a habit |
| `saving` | $\tau_H$ | year | a habit |
| `term` | $\tau_B$ | year | a made rule |
| `pay` | $w$ | money per person and year | a habit |

No number here is a law of nature. That is the difference with an ocean model. The balance is as strict, and every rate is weaker.

## Spending goes round

The spending of one is the income of another. More public buying raises wages, wages raise spending, and that raises wages again. Leaks end it: at each turn some goes to taxes and some abroad. In the end:

$$
Y = \frac{g + x}{1 - (1 - m)(1 - \theta)}
$$

Without any leak, so with no taxes and no imports, it never settles.

```python
import jax.numpy as jnp

from systemax.core import total
from systemax.systems import Country, CountryParams

numbers = dict(
    public=20.0,
    exports=20.0,
    lending=5.0,
    tax=0.3,
    imports=0.3,
    hiring=0.25,
    saving=0.5,
    term=5.0,
    pay=0.04,
)
model = Country(CountryParams(**numbers))
start = model.start()
usual = model.wages(start)
twenty = jnp.ones(20)

more = model.years(start, 30.0 * twenty, 5.0 * twenty)
print([round((model.wages(more)[year] - usual).item(), 1) for year in (0, 1, 4, 19)])
# [13.2, 16.7, 19.3, 19.6]
print(bool(jnp.abs(total(more)).max() < 1e-3))
# True
```

Ten more of public buying a year gives about 20 more of wages a year, and two thirds of it comes in the first year.

## A wave of loans comes back

Now the banks lend twice as much for five years, and then as before:

```python
wave = jnp.where(jnp.arange(20) < 5, 10.0, 5.0)
lent = model.years(start, 20.0 * twenty, wave)
print([round((model.wages(lent)[year] - usual).item(), 1) for year in (0, 4, 5, 7, 19)])
# [2.9, 3.3, -0.1, -2.3, -0.3]
```

Wages are higher while the lending grows the debt, and lower for years after, while it is paid back. In the end nothing is left of either. The debt $-B$ is the memory of the system, as heat in the deep ocean is.

## Everybody saves, and nobody has more income

Households now want to keep their money for nine months in place of six:

```python
careful = Country(CountryParams(**{**numbers, "saving": 0.75}))
months = [3, 6, 12, 24]
change = [
    careful.wages(careful.integrate(start, 0.0, month / 12, 0.01).ys)[-1] - usual
    for month in months
]
print([round(step.item(), 1) for step in change])
# [-6.9, -8.1, -6.8, -3.9]
```

What they don't spend is missing from somebody's wages. The dip fades as they come to hold the money that they wanted, and after ten years the wages are back.

## How far to trust it

It hasn't been tested on a real country. All numbers above are made up.

:::{warning}
It counts money and not goods. Prices, pay and the number of people who could work are fixed. So **more public buying or exports always gives more jobs here**, and that is false once everyone who wants a job has one. Don't use it to argue for a policy.
:::

- **Prices don't move.** What a central bank does, and what people expect prices to do, is not in it.
- **People don't change their habits.** They do when a policy changes, and then the shares $\theta$ and $m$ and the times $\tau$ are different numbers.
- **Nobody pays interest.** Not on loans, and not on the public debt.
- **Profits, savings in shares and investment are left out.** Firms pay out all they get as wages.
- **Loans are always paid back.** After far too many of them, households hold less than nothing.
- **A sector is one account.** It can't say who in it is in debt.

The approach is that of [Godley and Lavoie (2007)](https://link.springer.com/book/10.1057/9780230626546). [Nikiforos and Zezza (2017)](https://doi.org/10.1111/joes.12221) review what has been built with it.
