# systemax

[![Tests](https://github.com/jejjohnson/systemax/actions/workflows/ci.yml/badge.svg)](https://github.com/jejjohnson/systemax/actions/workflows/ci.yml)
[![Lint](https://github.com/jejjohnson/systemax/actions/workflows/lint.yml/badge.svg)](https://github.com/jejjohnson/systemax/actions/workflows/lint.yml)
[![Type Check](https://github.com/jejjohnson/systemax/actions/workflows/typecheck.yml/badge.svg)](https://github.com/jejjohnson/systemax/actions/workflows/typecheck.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Small models of systems, built from shared rules, in JAX.

An epidemic and a drug in the body look like different subjects. Both are amounts that move between stocks, and they share a rule: a fixed share moves per unit of time. systemax writes that rule once and builds both models on it.

```python
from systemax.core import Flow
from systemax.rules import first_order, mass_action


# Epidemic: the ill infect the well, and get over it.
def infection(state, params):
    return mass_action(state.well, state.ill, params.contact)


def recovery(state, params):
    return first_order(state.ill, params.recovery)


epidemic = Flow("well", "ill", infection) + Flow("ill", "over", recovery)


# Drug: the dose passes from the gut to the blood, and out of it.
def absorption(state, params):
    return first_order(state.gut, params.absorption)


def loss(state, params):
    return first_order(state.blood, params.loss)


drug = Flow("gut", "blood", absorption) + Flow("blood", "gone", loss)
```

| Module | What it holds |
|---|---|
| `systemax.rules` | rates as plain functions, which know no system |
| `systemax.core` | stocks, flows, and the model that runs them; it came from sesmax-core |
| `systemax.systems` | `Epidemic`, `Drug`, `Training`, `Roast`, a bar's `Cellar` and `Queue`, `Account` and `Roughness` for savings, and a `Country`, ready to run |

Every model runs with diffrax, and `eqx.filter_grad` reaches every number in it, so an optimiser or a filter can fit it. The Earth system stays in [sesmax](https://github.com/jejjohnson/sesmax), above this package.

## How far to trust the models

The epidemic and the drug were tested on real records in GeoBench, with the pass mark fixed before the run ([geobench #230](https://github.com/jejjohnson/geobench/pull/230)). **The epidemic passed its test. The drug missed its own:** its average error was lower than its rival's, but not steadily so from person to person. [The two systems](docs/guide/two_systems.md) has the numbers. **The roast has no such test yet:** it is checked against the exact solution for a heated ball, not against a real oven ([The roast](docs/guide/roast.md)). **Nor has the body in training**, whose five numbers a dozen tests can't tell apart ([Training](docs/guide/training.md)), **the bar**, whose queue is wrong when the staff can only just keep up ([A bar](docs/guide/bar.md)), **savings**, which are for research and no advice ([Savings](docs/guide/savings.md)), **or the country**, where more public buying always gives more jobs ([A country's money](docs/guide/country.md)).

## Install

The package is not on PyPI. In a project managed by uv:

```bash
uv add "systemax @ git+https://github.com/jejjohnson/systemax"
```

## Work on it

```bash
uv sync --all-groups
uv run poe install    # the pre-commit hooks
uv run poe test       # the unit tests
uv run poe docs       # the site (needs mystmd)
uv run poe            # every task
```

[`AGENTS.md`](AGENTS.md) has the rules of the repository, for people and for agents, and [`docs/contributing.md`](docs/contributing.md) how issues are organised.
