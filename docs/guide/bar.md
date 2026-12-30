# A bar

A bar runs on two clocks. The shelf changes from day to day, and the queue changes from minute to minute. So there are two small systems: [`Cellar`](xref:api#systemax.systems.Cellar) for the goods and [`Queue`](xref:api#systemax.systems.Queue) for the counter. While you plan the night, the shelf is a constant. While you plan the week, the night is one number. It is how we keep waves and climate apart.

```{mermaid}
flowchart LR
    delivery --> shelf
    shelf -- "an evening:<br/>min(shelf, wanted)" --> sold
    shelf -- "first_order" --> wasted
    street -- "arrivals" --> counter
    counter -- "limited" --> served
    counter -- "first_order" --> left["gave up"]
```

## The cellar

With $G$ the portions on the shelf, $D$ the portions that guests want in an evening and $\tau$ the shelf life:

$$
\frac{dG}{dt} = -\frac{G}{\tau} \qquad \text{and in an evening} \qquad G \leftarrow G - \min(G, D)
$$

Goods go off by [`first_order`](xref:api#systemax.rules.first_order), the rule that takes a drug out of the blood. What was bought is on the shelf, sold or wasted, and that balance holds to rounding.

| Number | Symbol | Unit | What kind of number |
|---|---|---|---|
| `shelf_life` | $\tau$ | day | a measured curve; it must be about a day or more |

### The till hides what was missed

The till shows the smaller of two numbers, what was wanted and what was there. It is a sensor that saturates. `till` returns that, and `missed` holds what a real bar never learns.

This can go wrong by itself. The owner below fills the shelf each day up to the average of the last seven days at the till:

```python
import equinox as eqx
import jax
import jax.numpy as jnp

from systemax.systems import Cellar, CellarParams

model = Cellar(CellarParams(shelf_life=3.0))
wanted = jax.random.poisson(jax.random.key(1), 40.0, (120,)) * 1.0


@eqx.filter_jit
def day(model, state, wanted, level):
    after = model.season(state, wanted[None], level[None])
    return jax.tree.map(lambda stock: stock[-1], after)


state, sales = model.start(40.0), [40.0] * 7
for evening in wanted:
    before = state.sold
    state = day(model, state, evening, jnp.mean(jnp.array(sales[-7:])))
    sales.append((state.sold - before).item())
print(round(sum(sales[-7:]) / 7), round((state.missed / wanted.sum()).item(), 2))
# 30 0.22
```

About 40 are wanted every day, to the end. The till says 30, and 22% of the guests who asked got nothing. Selling less makes the owner buy less, and buying less makes them sell less.

### How much to have on the shelf

Say a missed portion costs $c_m$ and a wasted one $c_w$. Of what is left over, a share $1 - e^{-1/\tau}$ goes off by the next day. The cost is then lowest when the shelf covers this share of days:

$$
q = \frac{c_m}{c_m + c_w (1 - e^{-1/\tau})}
$$

For 4 € and 1 €, and goods that last three days, it is 93% of days: 50 portions, when 40 are wanted on average. Filling up to the average costs three times as much per day (10.8 € against 3.6 €, over 20,000 simulated days). So a forecast has to give its spread. A best guess alone can't answer the question.

The costs aren't in the model. They belong to whoever asks.

## The queue

With $Q$ the guests at the counter:

$$
\frac{dQ}{dt} = \lambda - \mu \min(Q, n) - \theta \max(Q - n, 0)
$$

| Number | Symbol | Unit | What kind of number |
|---|---|---|---|
| `arrivals` | $\lambda$ | guests per hour | a habit |
| `pace` | $\mu$ | guests per hour, for one bartender | a measured curve |
| `staff` | $n$ | bartenders | a choice |
| `patience` | $1/\theta$ | hour | a habit |

Serving is the one new rule, [`limited`](xref:api#systemax.rules.limited): three bartenders serve three guests at once, however many wait. It is the flow through a narrow strait.

```python
from systemax.systems import Queue, QueueParams

arrivals = jnp.array([20.0, 40.0, 80.0, 130.0, 130.0, 60.0])  # by the hour
for staff in (2, 3, 4, 5):
    model = Queue(QueueParams(arrivals=0.0, pace=30.0, staff=staff, patience=0.25))
    hours = model.evening(model.start(), arrivals)
    minutes = 60 * model.wait(hours).max()
    print(staff, round(hours.left[-1].item()), round(minutes.item(), 1))
# 2 159 11.6
# 3 73 5.5
# 4 17 1.2
# 5 0 0.0
```

Of 460 guests, 159 give up when two people work, and 17 when four do.

## How far to trust it

Neither part has been tested on a real bar. The sales of a till can test the spoiling and the ordering, but never what was missed. The numbers above are made up.

**The queue leaves out chance.** Guests are a flow here and not single people, so nobody waits while the staff can keep up on average. Real guests come in bunches. The exact answer for guests who come at random is known, and this is how far off the model is in the long run, for a pace of 30 and a patience of a quarter of an hour:

| Guests per hour | Bartenders | Waiting, this model | Waiting, exact |
|---|---|---|---|
| 20 | 3 | 0 | 0.01 |
| 80 | 3 | 0 | 1.7 |
| 90 | 3 | 0 | 2.7 |
| 120 | 3 | 7.5 | 7.9 |
| 900 | 30 | 0 | 8.8 |
| 1,200 | 30 | 75.0 | 75.0 |

It's good on a quiet night and in a real rush. It's wrong when the staff can only just keep up, at a small counter and at a large one. So don't use it to find the last bartender you can do without.

**The cellar is one kind of goods, delivered the day it is ordered.** A real order comes on Thursday. A guest who doesn't get one drink often takes another, and a gin and tonic needs both the gin and the tonic. None of that is in it.

Hiring, cash and what guests think of the place are left out too. They move over months.
