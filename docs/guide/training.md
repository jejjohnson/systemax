# A body in training

[`Training`](xref:api#systemax.systems.Training) follows one person through a season. It answers two questions: how much power they will hold on race day, and how long before the race the last hard session should be.

```{mermaid}
flowchart LR
    session -- "adds a little" --> fitness
    session -- "adds more" --> fatigue
    fitness -- "first_order,<br/>over weeks" --> lost1[lost]
    fatigue -- "first_order,<br/>over days" --> lost2[lost]
    fitness -. "+" .-> power
    fatigue -. "−" .-> power
```

Each session leaves two traces: a lasting gain and a tiredness that fades faster. Both fade by [`first_order`](xref:api#systemax.rules.first_order), the rule that takes a drug out of the blood, so this system needed no new rule.

$$
\begin{aligned}
\frac{dF}{dt} &= -\frac{F}{\tau_1} \\
\frac{dH}{dt} &= -\frac{H}{\tau_2} \\
p &= p_0 + F - H
\end{aligned}
$$

Between sessions the two fade. At a session of load $w$ the state jumps: $F \leftarrow F + k_1 w$ and $H \leftarrow H + k_2 w$. If you know data assimilation, it is the same loop: a forecast for a day, then an update.

| Number | Symbol | Unit | What kind of number |
|---|---|---|---|
| `baseline` | $p_0$ | W | a scale: the power before this season |
| `gain` | $k_1$ | W per unit of load | a habit, fitted to this person's tests |
| `cost` | $k_2$ | W per unit of load | a habit, fitted with `gain` |
| `slow_days` | $\tau_1$ | day | a measured curve: about 42 in the examples here |
| `fast_days` | $\tau_2$ | day | a measured curve: about 7 in the examples here |

Nothing is conserved. One session feeds two stocks at once, so both flows lead out of the system (`None`), and [`total`](xref:api#systemax.core.total) means nothing here.

## Rest before a race

```python
import jax.numpy as jnp

from systemax.systems import Training, TrainingParams

model = Training(
    TrainingParams(baseline=250.0, gain=0.025, cost=0.05, slow_days=42.0, fast_days=7.0)
)
# the race is on day 120, after the same session every day and then rest
for rest in (0, 3, 6, 7, 14, 28):
    diary = jnp.full(120, 60.0).at[120 - rest :].set(0.0)
    power = model.power(model.season(model.start(), diary))
    print(rest, round(power[-1].item(), 1))
# 0 287.6
# 3 291.0
# 6 292.0
# 7 292.0
# 14 289.0
# 28 278.7
```

About a week of rest is best for this person. A single session costs power for the first

$$
t = \frac{\tau_1 \tau_2}{\tau_1 - \tau_2} \ln \frac{k_2}{k_1}
$$

days, 5.8 here, and pays off after that, most of all after 21 days. So in this model training in the last five days before a race only costs.

These numbers are an illustration, the ones [GeoKnowledge](https://github.com/jejjohnson/geoknowledge) uses for the same problem. They are not advice, and nobody's plan should be built on them.

## How far to trust it

It has not been tested on a real person. The arithmetic was checked: the stocks equal the sum of what each session left, a steady season settles where theory says, and the days above come out of the run.

Two things are known to be weak before any test:

- **The five numbers are hard to tell apart.** A test shows $F - H$ and never $F$ or $H$. The table below gives the smallest error that any unbiased fit could have (the Cramér–Rao bound), as a share of each number. It is for a season of 180 days with a load of 60 a day, halved every fourth week, and 12 tests, one every 15 days, that are each off by 5 W. Another season gives other errors, so run it for yours.

  | Known to within | `baseline` | `gain` | `cost` | `slow_days` | `fast_days` |
  |---|---|---|---|---|---|
  | all five fitted | 8% | 79% | 98% | 45% | 163% |
  | both times held | 7% | 13% | 89% | held | held |

  So hold the times with [`frozen`](xref:api#systemax.core.frozen), or put a prior on them, and report how sure the fit is. Even then the fatigue stays poorly known.

- **Every unit of load counts the same.** An easy hour and a hard interval of one load are the same session, and a trained body gains as much as an untrained one.

Sleep, food, illness, heat and altitude are not in it.

:::{dropdown} The code behind the table
```python
import jax
import jax.numpy as jnp

from systemax.systems import Training, TrainingParams

numbers = jnp.array([250.0, 0.025, 0.05, 42.0, 7.0])
day = jnp.arange(180)
loads = jnp.where(day // 7 % 4 == 3, 30.0, 60.0)
tests = jnp.arange(14, 180, 15)


def seen(numbers):
    model = Training(TrainingParams(*numbers))
    return model.power(model.season(model.start(), loads))[tests]


sensitivity = jax.jacrev(seen)(numbers)
for fitted in (jnp.arange(5), jnp.arange(3)):
    columns = sensitivity[:, fitted]
    covariance = 5.0**2 * jnp.linalg.inv(columns.T @ columns)
    error = jnp.sqrt(jnp.diag(covariance)) / numbers[fitted]
    print(jnp.round(100 * error))
# [  8.  79.  98.  45. 163.]
# [ 7. 13. 89.]
```
:::

:::{warning}
Never use it to decide how hard someone should train. A fit that recovers faster than the person does would send them tired into the race, or hurt them.
:::
