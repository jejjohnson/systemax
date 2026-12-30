---
paths:
  - "src/**"
  - "scripts/**"
---

# Code

## What it is built on

Each foundation brings a rule. Breaking one runs fine on your example and fails in someone else's fit or in CI.

| Foundation | The package uses it for | The rule it brings |
|---|---|---|
| **Equinox** | `State`, `Params`, `Term`, `Model` as pytrees | Numbers are leaves, so `eqx.filter_grad` reaches them; names of stocks are static fields. Transform a model with the `eqx.filter_*` functions, since it also holds functions. |
| **diffrax** | `Model.integrate`, the implicit / explicit split | Give times as they are: `integrate` turns them into arrays, so another window does not compile again. A rate is a function at the top of a module, for the same reason. |
| **paramax** | `frozen`, constrained parameters | `Model` unwraps before `vector_field`; a new method that reads `self.params` calls `paramax.unwrap(self.params)`. |
| **jaxtyping** | array annotations, checked in the tests by an import hook | A number that may be a Python float or an array is an `ArrayLike`; what comes back is an `Array`. Both name their dims: `"*batch"` stands for any number of boxes, people or times, and `"*#batch"` for inputs that broadcast. |
| **pytest + `--doctest-modules`** | the suite and every docstring `Examples:` block | An example's expected output is what the code prints. |

## Reuse before you write

| You are about to write… | Use instead |
|---|---|
| `k * x` for a decay, a recovery, a loss or a leak | `first_order` |
| `k * x * y` for a contact or a reaction | `mass_action` |
| `k * (x - y)` for heat, a gas or a tracer between two places | `exchange` |
| `k * min(x, c)` for a service with a few hands, a ward or a berth | `limited` |
| `A * exp(-E / (R * T))` for a constant that grows with temperature | `arrhenius` |
| A right-hand side with the same rate added in one line and taken away in another | `Flow(source, target, rate)`, added with `+` |
| A loop over hours or years in which a parameter changes | `run_by_unit`, in `_src/core/pieces.py` |
| `jnp.broadcast_to` on a state so that many people run at once | `spread`, in `_src/core/shapes.py` |
| A model class with its own `diffeqsolve` | `FlowModel`, `TermModel` or `Model`, and `integrate` / `step` |
| A check that nothing was lost | `total` |
| A parameter that must not move in a fit | `frozen` |
| A fit, a filter, a step scheme | argminax, vardax or filterax, integrix or diffrax |

## The contracts

### 1. Rules

- A rule is a plain function: amounts first, the constant last, a rate back. It holds no constant of its own but one of nature (the gas constant), no system's name and no time step.
- Its docstring gives the equation in Unicode, the units, what it assumes, an example and the paper it comes from.
- It lives in `_src/rules/<science>.py` and is exported from `systemax.rules`.

### 2. Flows

- A `Flow` names its two ends; `None` is the world outside the system. The rate is positive when the amount goes from `source` to `target`.
- The rate reads the state and the parameters, nothing else.

### 3. Systems

- One file per application, `_src/systems/<system>/<application>.py`, with a `State`, a `Params`, private rate functions that call the rules, and a `FlowModel` whose `flows` have a default.
- It says what is observed, as a method that takes saved states (`new_cases`, `level`), and gives a `start`.
- Each parameter's docstring gives its unit and, where the rule is a measured curve or a habit and not a law, says so.
- It imports `core` and `rules` only, never another system.

### 4. Exceptions

- An error derives from `SystemaxError` and from the closest standard exception, and its message names the argument: `'target' must …, got …`.

### The public API

- A public name is in the `__all__` of its public module (`core`, `rules`, `systems`), sorted. The top level exports only the exceptions and `__version__`.
- A new public module joins `SUBMODULES` in `tests/test_public_api.py` and gets a page in `docs/api/`, a `nav` entry in `mkdocs.yml` and a row in `docs/api/index.md`.
- Run `uv run poe capabilities` after any public API change.
- Link prose to the API by the public home, ``[`Flow`](xref:api#systemax.core.Flow)``.

## House style: Python

`python-style` is the house style. Its general rules hold in every package built from this template:

- Python 3.12+, `from __future__ import annotations` in every module, type hints on every public function, `X | None` over `Optional`, specific exceptions with `raise … from …`, pure functions with side effects isolated and explicit.
- Every module opens with a docstring saying what it holds, in one or two sentences.
- Docstrings follow the layout in "The contracts" above; `Examples:` gives two or three cases (typical, edge, composition), each building its own small data, and `References:` names the paper when one defines the method.
- Comments go above the line, never beside it. A mathematical line has its Unicode equation above it (`# x̄ = (1/N) ∑ᵢ xᵢ`), a long function is split into stages with step headers (`# --- whiten ---`), and every other comment says why, not what.
- Names are descriptive (`posterior_precision`, not `Lam`); the symbol lives only in the equation comment.
- One operation per line, no nested calls that hide an intermediate result, 88 columns.
- One package base error; subclasses are named by what failed.
- Extract only real duplicates (code that must change together); code that merely looks alike stays separate.

Its JAX/Equinox rules apply when the package uses JAX: logic under `pkg/_src/` with public modules that only re-export, jaxtyping with the shared dim vocabulary, einx instead of `axis=` / `.T` / `reshape` / `[:, None]`, lineax for solves, arrays in `eqx.Module`s with `__check_init__` and `eqx.error_if`, `key` keyword-only and last, no silent dtype casts, `get_config()` / `from_config()`, and the four tests per public forward function (closed-form oracle, hypothesis properties, gradient check, transform invariance).

Two departures from `python-style`, on purpose: every error inherits the closest standard exception as well as the package base, and the names of the stocks are plain words (`well`, `ill`, `over`), with the symbols only in the docstring's equation.

**CLIs and scripts** use `cyclopts` for arguments and `loguru` for output; never argparse, click, typer, progress `print`s or stdlib `logging`. For a repo script they are in the `dev` group already; for a package CLI they are runtime dependencies and need the usual discussion. `scripts/build_docs.py` shows the pattern: a `cyclopts.App` with `@app.default`, and `loguru` for every message.
