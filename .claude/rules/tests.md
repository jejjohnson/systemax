---
paths:
  - "tests/**"
---

# Tests

## What enforces them

Most rules here are tests, so CI tells you when one breaks. Read a test's docstring before changing what it checks.

| Test | Enforces |
|---|---|
| `tests/test_public_api.py` | `__all__` sorted, unique and importable; `SUBMODULES` is exactly the set of modules; every submodule declares a sorted `__all__`; the `py.typed` marker ships; `__version__` is dotted |
| `tests/test_capabilities.py` | `docs/api/capabilities.md` is current; no name is bound to two different objects |
| `--doctest-modules` on `src/systemax` (`addopts`) | Every docstring `Examples:` block runs and prints what it says |
| `tests/test_layout.py` | Rules and core import no system, one system imports no other, and importing the package loads no Earth library |
| `tests/test_flows.py` | What leaves one stock enters the other, over any number of boxes and times |
| `tests/test_rules.py` | Each rule is its formula, for drawn numbers too; its slopes agree with central differences, and `jit` and `vmap` with a loop |
| `tests/test_systems.py` | Each system against its known solution, GeoBench's own code, finite differences and `vmap`; nothing is made or lost |
| `tests/test_compile_once.py` | A second run at other times or with other numbers does not compile again |
| `tests/test_terms.py`, `tests/test_model.py` | The parts that came from sesmax-core |
| `tests/test_exceptions.py` | The hierarchy: every error is a `SystemaxError` and its stdlib base |
| `tests/test_build_docs.py` | The two-tool docs pipeline: inventory parsing, anchor repair, link checking, the inventory port and the absolute nav URL in `docs/myst.yml`, the files copied to the site root (`ROOT_FILES`) |
| `[tool.coverage.report] fail_under = 90` | Coverage of `src/systemax` in every whole coverage run: CI (on the unit tier) and `uv run poe test-cov` |
| `strict_markers = true` | Only the registered tier markers (`docs`, `slow`, `integration`, `validation`, `proof`) exist |
| `.github/scripts/ci_tiers.py`, loaded in CI | A unit test in a file the pull request changes takes at most 10 s, twice the budget, and no unit test reads a file that a docs-only pull request could change |
| ruff (`select = E, F, I, UP, B, SIM, RUF`), ty | Lint (the whole repo, notebook code cells included), format, types on `src/systemax` and `scripts` |

## Test tiers

The tiers, their names and the workflows are the same in every repository of the stack; the rules are in geostack's [testing strategy](https://github.com/jejjohnson/geostack/blob/main/docs/design/testing_strategy.md). The markers are registered in `pyproject.toml` (`strict_markers = true`):

- **Unmarked (unit):** offline, deterministic, at most 5 s. The job summary lists every test over that, and CI fails one that takes over 10 s in a file the pull request changes. The margin is for slow runners and for compilation, which the first test to need a function pays for.
- **`@pytest.mark.docs`:** reads a README, a docs page, a notebook or a skill card. A docs-only pull request runs only these, so CI fails an unmarked test that opens such a file.
- **`@pytest.mark.slow`:** correct but over 5 s (a large sweep, a long fit). Make it smaller first. For a parametrised test, mark only the expensive cases (`pytest.param(..., marks=pytest.mark.slow)`).
- **`@pytest.mark.integration`:** an end-to-end workflow, or several stack libraries together.
- **`@pytest.mark.validation`:** compares with a reference outside the repository: published numbers, data, another implementation.
- **`@pytest.mark.proof`:** a claim about the code that [noether](https://github.com/pmocz/noether) proves in Lean, in `tests/proofs/`. None here; a repository that has some follows "Proofs" below.

| Event | Tiers |
|---|---|
| Pull request | unit and docs, by what changed |
| Pull request with the `ci:full` label | slow and integration too |
| Pull request that changes the source, `tests/proofs/`, `lean/` or the dependencies | the proofs whose statement changed (see "Proofs") |
| Pull request with the `ci:proof` label | every proof |
| Push to main, or `gh workflow run ci.yml --ref <branch>` | unit, docs, slow, integration |
| Weekly (`full-tests.yml`) | all, on the lowest and the newest Python; the proofs on the lowest only |

A failure on main files an issue labelled `ci-failure`, and the next run that passes the same tests closes it. `uv run --script .github/scripts/ci.py plan origin/main` shows what a branch would run. A change to `pyproject.toml` or `uv.lock` that only reaches the docs tools, the linters, the `poe` tasks or the version counts as docs, so it runs no unit test. What differs from other repositories goes in `[tool.geostack.ci]` in `pyproject.toml`; `ci.yml` and the `ci*.py` scripts are synced from pypackage_template and are never edited in a copy.

## Proofs

A proof holds for every value of the arrays, where a test holds for the ones it tries. It treats numbers as exact, so it says nothing about rounding: keep the numerical test of the same property. To add the first ones to a repository:

- Put the claims in `tests/proofs/test_noether_<area>.py`, starting with `pytest.importorskip("noether")`, and a `conftest.py` beside them that marks its own folder's items `proof` (the hook sees every item of the run, so filter on `item.path`). Say in the docstring whether a claim holds for every array size or for one size.
- Beside each group of claims, put one that is false and must fail (`expect_fail=`).
- Add a `proof` dependency group with `noether-jax` pinned to one version, never in `dev`, and a `test-proofs` task that runs `uv run --script .github/scripts/ci.py run proof`. It needs [elan](https://lean-lang.org/install/) and about 12 GB; the first run downloads Lean's library in about 3 minutes.
- On a pull request, CI traces every claim before and after the change and compares the Lean statements, which takes seconds and no Lean. It proves only the claims whose statement, hand proof or expected outcome changed; a new version of noether proves them all. So a change to a shared helper reaches every claim above it, and a refactoring that computes the same reaches none. `run proof --since origin/main` does the same locally.
- Commit the proofs finished by hand, in `lean/Noether/Proofs/`, and ignore the rest of `lean/` and `.noether/`: `noether init` writes them.

## Tests that assert on random draws

Only hypothesis draws numbers here, in `tests/test_rules.py` and `tests/test_flows.py`: it reports the numbers of a failure, so nothing needs a seed.

- **Incidental randomness** (any draw would do): seed it (`random.Random(0)`, `numpy.random.default_rng(0)`, a fixed key) so a failure reproduces.
- **Sampling behaviour under test** (a Monte Carlo estimate, a statistical property): bound the statistic by its own sampling distribution (a number of standard errors, a test's p-value floor), not by a tolerance tuned on one draw, and say in a comment where the bound comes from.
