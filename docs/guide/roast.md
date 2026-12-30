# The roast

[`Roast`](xref:api#systemax.systems.Roast) is a round piece of food in an oven. It answers three questions: how warm the centre is, when it is safe to eat, and how brown the crust is by then.

```{mermaid}
flowchart LR
    oven -- "exchange" --> crust
    crust -- "exchange" --> middle
    middle -- "exchange" --> centre
    crust -. "its surface sets the pace,<br/>through arrhenius" .-> browned
```

The heat passes through three zones, a coarse column model bent into a ball. Each step is [`exchange`](xref:api#systemax.rules.exchange): heat flows in proportion to the difference in temperature, as a gas crosses the sea surface in proportion to the difference in concentration.

$$
\begin{aligned}
\frac{d (v_i T_i)}{dt} &= k_{i+1/2} (T_{i+1} - T_i) - k_{i-1/2} (T_i - T_{i-1}) \\
\frac{dB}{dt} &= A e^{-E_a / (R T_s)}
\end{aligned}
$$

Here $v_i$ is the share of the piece in zone $i$, $T_s$ the temperature of the surface and $B$ the browning so far: the reaction added up over the cook.

| Number | Symbol | Unit | What kind of number |
|---|---|---|---|
| `radius` | $L$ | m | a scale |
| `spread` | $\alpha$ | m²/s | a measured curve: about 1.3e-7 for meat, and it drifts as the food cooks |
| `transfer` | $u$ | m/s | a habit: it stands for the fan, the tin and the glow of the walls |
| `oven` | $T_o$ | K | a setting |
| `browning` | $A$ | 1/s | a measured curve, fitted to one recipe |
| `barrier` | $E_a$ | J/mol | a measured curve, fitted with $A$ |

`transfer` is the transfer velocity $h / (\rho c)$. With $h$ = 20 W/(m² K), a usual value for an oven, it is about 6e-6 m/s.

## Cook one

```python
import diffrax as dfx
import jax.numpy as jnp

from systemax.systems import Roast, RoastParams

minutes = jnp.arange(181)
for setting in (120, 180, 240):
    params = RoastParams(
        radius=0.05,
        spread=1.3e-7,
        transfer=6e-6,
        oven=setting + 273.15,
        browning=1.0,
        barrier=50000.0,
    )
    model = Roast(params)
    states = model.integrate(
        model.start(278.15),
        0.0,
        10800.0,
        60.0,
        saveat=dfx.SaveAt(ts=60.0 * minutes),
    ).ys
    # the minute the centre reaches 63 °C
    done = jnp.interp(336.15, model.centre(states), minutes)
    brown = jnp.interp(done, minutes, states.browned)
    print(setting, round(done.item()), round(1e4 * brown.item(), 1))
# 120 82 2.0
# 180 58 5.1
# 240 48 11.9
```

A hotter oven is sooner and browner. The browning, the last column in units of 1e-4, is a number to compare two cooks with. It is not a colour, and the two browning numbers here are placeholders: fit them to a recipe before you read anything into it.

The time step has to stay below about $0.05 \, L^2 / \alpha$, which is 16 minutes here and 40 seconds for a piece with a radius of 1 cm. That is the limit of any explicit diffusion scheme: a thinner piece needs a shorter step.

## How far to trust it

It has not been tested on a real roast. What has been checked is the arithmetic:

| Check | Result |
|---|---|
| The minute the centre is done, against the exact series for a ball | within 4 %, for a radius of 5 cm, 120 to 240 °C and a transfer of 3e-6 to 1e-5 m/s |
| The same, with a surface as hot as the oven at once | within 6 % |
| The surface in those same ovens, after the first 15 minutes | within 2 K; before that it can be 20 K off |
| The heat the food gains, against the heat the oven gives | equal |

The two radii where the ball is cut were chosen to come close to that series, so the first rows say how well three zones can do, not that the model is right about food.

Three things it leaves out:

- **Water.** A wet surface stays near 100 °C while it dries. Here it doesn't, so the crust gets too hot and browns too early. Expect this to matter most.
- **Shape.** Everything is a ball: a flat cake or a long joint has other numbers in the exact solution.
- **The rest after the oven.** The centre keeps warming on the counter. That is a second run, from the last state, with the kitchen's temperature as `oven`.

:::{warning} Food safety
Never use it to decide that meat is safe to eat. Use a thermometer.
:::

## Against the entry in GeoKnowledge

GeoKnowledge describes the same problem with a surface that is as hot as the oven from the first second. `transfer=jnp.inf` gives that model. With air around the food, the same roast takes about 1.7 times as long at 180 °C (58 minutes against 34), so the air is as important as the meat.
