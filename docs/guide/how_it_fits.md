# How it fits together

There are three layers, and each one knows only what is below it.

```{mermaid}
flowchart BT
    rules["rules<br/>a rate from numbers"]
    core["core<br/>stocks, flows, models"]
    systems["systems<br/>epidemic, drug, training, roast, bar, savings, country"]
    out["argminax, vardax, filterax<br/>fit and assimilate"]
    rules --> systems
    core --> systems
    systems --> out
```

## A rule knows no system

A rule takes amounts and a constant, and returns how much moves per unit of time. Nothing in it says what the amounts are.

```python
from systemax.rules import first_order

first_order(4.0, 0.5)  # 2.0 per unit of time
```

Rayleigh friction on a current is the same rule, as is the loss of methane to OH: a fixed share goes in each unit of time.

The constant belongs to the system, and so does the trust. For a radioactive tracer `first_order` is a law. For the drug it is a measured curve. For an epidemic, the contact rate stands for habits that nobody measured. So each system says in its parameters' docstrings what kind of number it has.

## A flow has two ends

A [`Flow`](xref:api#systemax.core.Flow) takes the rate out of one stock and puts it into another. With $r$ the rate, the source changes by $-r$ and the target by $+r$, so their sum never changes, whatever the rate says. It is the finite-volume idea with boxes for cells: write the flux once, and the budget closes.

An end may be `None`, for what comes from outside the system or leaves it. The epidemic, the drug and the roast avoid that and keep a last stock (`over`, `gone`, or the `oven` that the heat came from), so a test can check that [`total`](xref:api#systemax.core.total) stays the same. The roast has one exception: its `browned` counts a reaction and not heat, so it has no source, and only the stocks of heat are added up. In the body in training nothing is conserved, so its flows do end in `None`.

## A system puts them together

A system is a [`FlowModel`](xref:api#systemax.core.FlowModel): its stocks, its numbers, its flows and what is observed of it. The last part matters as much as the others. Nobody counts the people who are ill today; what is counted is the new cases of a week. That is the observation operator, and it is a method of the system (`new_cases`, `level`, `centre`).

To change one process, give other flows. Here people lose their immunity:

```python
from systemax.core import Flow
from systemax.rules import first_order
from systemax.systems import Epidemic, EpidemicParams


def forgetting(state, params):
    return first_order(state.over, 0.01)


usual = Epidemic(EpidemicParams(contact=0.6, recovery=0.4))
model = Epidemic(usual.params, usual.flows + Flow("over", "well", forgetting))
```

A new flow can change what an observation means. `new_cases` counts the change of `ill` and `over` together, so here it misses everyone who left `over`: such a model needs its own count, for example a stock of infections so far.

## What is left out

- **Fitting.** `eqx.filter_grad` reaches every number of a model, and the optimisers are in argminax. A number that must stay put is [`frozen`](xref:api#systemax.core.frozen).
- **Assimilation.** `step` moves a state forward by one window, as vardax and filterax need.
- **Goals.** "Keep the ill below the number of beds" is a cost around the model, not a part of it.
- **The Earth.** Anything on a grid stays in sesmax. `Term` and `Model` came from sesmax-core, which imports them from here. It adds what a grid needs, such as a rule for how two fields on a grid add (`add_fields`).
