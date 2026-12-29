# Write a new system

A system needs four things: its stocks, its numbers, its flows, and what is observed of it. This page writes a small one, a cup of coffee that cools in a room, and runs it.

```python
from typing import Any

import diffrax as dfx
import equinox as eqx
import jax.numpy as jnp
import paramax
from jaxtyping import Array, Float

from systemax.core import Flow, FlowModel, Params, State, Term, as_parameter
from systemax.rules import first_order


# --- the stocks: heat above the room's, in kJ ---
class CoffeeState(State):
    cup: Float[Array, "*batch"]
    room: Float[Array, "*batch"]


# --- the numbers ---
class CoffeeParams(Params):
    # the rate at which the heat is lost, 1/min: a measured curve
    cooling: Any = eqx.field(converter=as_parameter)
    # the heat that warms the cup by one degree, kJ/°C: a scale
    capacity: Any = eqx.field(converter=as_parameter)


# --- the flows: Newton's cooling is a first-order loss ---
def _cooling(state, params):
    return first_order(state.cup, params.cooling)


class Coffee(FlowModel):
    params: CoffeeParams
    flows: Term = Flow("cup", "room", _cooling)

    # --- what is observed: a thermometer in the cup ---
    def temperature(self, states, room):
        return room + states.cup / paramax.unwrap(self.params).capacity


model = Coffee(CoffeeParams(cooling=0.05, capacity=1.0))
start = CoffeeState(cup=jnp.array(60.0), room=jnp.array(0.0))
minutes = jnp.array([0.0, 10.0, 20.0])
found = model.integrate(start, 0.0, 20.0, 0.1, saveat=dfx.SaveAt(ts=minutes))
levels = model.temperature(found.ys, room=20.0)
print([round(value, 1) for value in levels.tolist()])
# [80.0, 56.4, 42.1]
```

## Choose the time step

`integrate` takes a constant step unless you ask for another. A first-order loss at rate $k$ blows up when the step is above about $3.5 / k$ with the default solver, Tsit5 ($2 / k$ for Euler), as a diffusion scheme does past its limit. A tenth of $1 / k$, for the fastest $k$ in the system, is a good start. Halve it and see that nothing changes. Or let diffrax choose:

```python
found = model.integrate(
    start,
    0.0,
    20.0,
    None,
    stepsize_controller=dfx.PIDController(rtol=1e-6, atol=1e-6),
)
```

## Before it goes into the package

- The new rate law, if there is one, goes into `systemax.rules`, with the paper it comes from.
- Another system never imports this one. What they share moves down.
- It has a test against a known solution, one that nothing is lost, and one of its gradient.
- It says what kind of number each parameter is: a law's constant, a measured curve, or a habit.
- Its evidence comes from GeoBench, with the pass mark fixed before the run.
