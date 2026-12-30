# The two systems

These are the epidemic and the drug; [the roast](roast.md) has a page of its own. Both models were tested on real records in GeoBench before they were written here. The pass mark was fixed before the run: beat the simple rival, and by more than the gain varies from one winter, or one person, to the next.

| | Epidemic | Drug |
|---|---|---|
| The question | how many new flu cases, one to four weeks ahead? | what is the level in the blood of a person measured only a few times? |
| Typical error | **0.86**, on the logarithm of a week's cases | **0.84 mg/L** |
| The rival | "the same as last week": 1.09 | the average of the other people: 1.14 mg/L |
| Verdict | **passed** | **missed** |

The code, the data and the scores are in [geobench #230](https://github.com/jejjohnson/geobench/pull/230).

:::{warning} The drug missed its test
Its average error is lower, and it came closer for 8 of the 12 people. But the gain is not steady: 0.11 with a spread of 0.58 from person to person (the share of the rival's squared error that is removed), and it is much worse for person 10. We didn't tune it to pass. Take it as a worked example and not as a tested tool, and never use it to choose a dose.
:::

The epidemic has a limit too. The usual course of past winters gives 0.81, which is better than the model. So it beats persistence and not climatology, in the words of a sea level forecast.

GeoBench has its own version of both models, in NumPy, which shares no code with this one. The two give the same numbers to five digits (`tests/test_systems.py`), so a mistake in one shows up against the other.

## Epidemic

[`Epidemic`](xref:api#systemax.systems.Epidemic) has three stocks, as shares of the people who can fall ill at all: the well $S$, the ill $I$ and those who are over it $R$.

$$
\begin{aligned}
\frac{dS}{dt} &= -\beta S I \\
\frac{dI}{dt} &= \beta S I - \gamma I \\
\frac{dR}{dt} &= \gamma I
\end{aligned}
$$

| Number | Symbol | Unit | What kind of number |
|---|---|---|---|
| `contact` | $\beta$ | 1/day | a habit: it stands for who meets whom, and changes with the weather, school holidays and fear |
| `recovery` | $\gamma$ | 1/day | a measured curve: how long people stay infectious, taken as one average |
| `pool` | $N$ | the unit of the cases | a scale: the confirmed cases if everyone who can fall ill does |

What is observed is the new cases between one time and the next, $y_n = N (I_n + R_n - I_{n-1} - R_{n-1})$: whoever fell ill since the last count is ill now or over it. It holds only while nobody leaves $R$.

The ratio $R_0 = \beta / \gamma$ says how many people one ill person infects at the start. Below 1 there is no epidemic.

## Drug

[`Drug`](xref:api#systemax.systems.Drug) follows one swallowed dose, in mg for each kilogram of the person: in the gut $G$, in the blood $B$, and gone $X$.

$$
\begin{aligned}
\frac{dG}{dt} &= -k_a G \\
\frac{dB}{dt} &= k_a G - k_e B \\
\frac{dX}{dt} &= k_e B
\end{aligned}
$$

| Number | Symbol | Unit | What kind of number |
|---|---|---|---|
| `absorption` | $k_a$ | 1/h | a measured curve: it differs a lot between people and with food |
| `loss` | $k_e$ | 1/h | a measured curve: it holds while the liver is far from its limit |
| `volume` | $V$ | L/kg | a scale, not a volume that anyone could measure in the body |

What is observed is the level in the blood, $y = B / V$ in mg/L.
