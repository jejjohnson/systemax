# systemax

> Small models of systems, built from shared rules, in JAX.

An epidemic and a drug in the body look like different subjects. Both are amounts that move between stocks, and they share a rule: a fixed share moves per unit of time. systemax writes that rule once, as [`first_order`](xref:api#systemax.rules.first_order), and builds both models on it.

```{mermaid}
flowchart LR
    subgraph Epidemic
        well -- "mass_action" --> ill
        ill -- "first_order" --> over
    end
    subgraph Drug
        gut -- "first_order" --> blood
        blood -- "first_order" --> gone
    end
```

## Run one

```python
import diffrax as dfx
import jax.numpy as jnp

from systemax.systems import Epidemic, EpidemicParams

model = Epidemic(EpidemicParams(contact=0.6, recovery=0.4, pool=300.0))
weeks = 7.0 * jnp.arange(9)
found = model.integrate(
    model.start(0.01), 0.0, 56.0, 0.5, saveat=dfx.SaveAt(ts=weeks)
)
print(jnp.round(model.new_cases(found.ys)))
# [24. 53. 54. 28. 11.  4.  1.  0.]
```

These are the new cases in each of eight weeks, for a pool of 300.

## Where to go next

| I want to… | Start here |
|---|---|
| See how rules, flows and systems fit together | [How it fits together](guide/how_it_fits.md) |
| Know what the epidemic and the drug are worth | [The two systems](guide/two_systems.md) |
| Cook a roast, and see where the model stops | [The roast](guide/roast.md) |
| Follow a body in training, and see what tests can't tell | [Training](guide/training.md) |
| Stock a bar and staff its counter | [A bar](guide/bar.md) |
| Keep an account, or follow how rough a market is | [Savings](guide/savings.md) |
| Follow the money of a whole country | [A country's money](guide/country.md) |
| Add a system of my own | [Write a new system](guide/new_system.md) |
| Look up a name | [API reference](xref:api#systemax.core) |
