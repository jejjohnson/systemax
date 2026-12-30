# AGENTS.md

Standing instructions for **every** coding agent working in this repository (Claude Code, Copilot, Codex, Gemini, …). This is the single source of truth: `CLAUDE.md` and `.github/copilot-instructions.md` point here. Rules that matter only for some files are in `.claude/rules/`: see "Rules by path".

## What this repo is

systemax holds small models of systems, in JAX: how amounts move between stocks. Its first systems are an epidemic, a drug in the body, a body in training, a roast in the oven, a bar, savings and a country's money. It is the shared modelling layer below sesmax, which keeps the Earth system: what does not need a grid lives here.

Three ideas hold it together:

- **A rule knows no system.** `first_order(amount, constant)` is a function of numbers. An epidemic uses it for recovery and a drug for its loss.
- **A flow moves an amount from one stock to another**, so the balance closes whatever the rate says.
- **A system names its stocks, its flows, its numbers and what is observed of it.** One system never imports another.

People build on this package, so new code composes what is here, and anything new lands where the next person will find it.

It is one package, `src/systemax/`. Logic lives in `systemax._src.<layer>`, and each layer has one public module that only re-exports it. The top-level `systemax.__all__` holds the exceptions and `__version__`. Imports only point down this table (`tests/test_layout.py`):

| Module | Owns |
|---|---|
| `exceptions.py` | `SystemaxError` and its subclass `ValidationError` (also a `ValueError`) |
| `rules.py` | the rules, one file per science in `_src/rules/`: `first_order`, `mass_action`, `arrhenius`, `exchange`, `limited` |
| `core.py` | the contract: `State`, `Params`, `Term` and its algebra, `Flow`, `Model`, `TermModel`, `FlowModel`, `total` |
| `systems.py` | the systems, one folder per system and one file per application in `_src/systems/`: `population/epidemic.py`, `body/drug.py`, `body/training.py`, `kitchen/roast.py`, `economy/bar.py`, `economy/savings.py`, `economy/country.py` |

`core` and `rules` do not import each other.

### Boundaries

- **Runtime dependencies** are JAX, jaxtyping, Equinox, diffrax and paramax. No GeoStack library is one of them: a drug must not load a grid. `tests/test_layout.py` checks that importing the package loads neither gridax nor geophysix. A new one needs discussion.
- **No optimiser, filter or time stepper of our own.** Fitting is argminax's, assimilation is vardax's and filterax's, stepping is diffrax's and integrix's. A model here gives them its gradient.
- **Goals stay outside the model.** A cost (keep the ill below the beds, keep the level in range) belongs to who asks the question.
- **No data.** Records of people or patients never go into this repository; the systems are tested on real records in GeoBench.
- **sesmax sits above.** `core/terms.py`, `core/model.py` and `core/types.py` came from sesmax-core (commit 2f8e910), which imports them from here: it registers how two fields on a grid add (`add_fields`) and extends `Model` and `State`. A change to `systemax.core` is a change to every model in sesmax.

Dependencies point one way. When other projects build on this one, list them here and keep their imports working.

## Rules by path

Claude Code loads a rule file when it opens a matching file. With any other agent, read the file before you change anything on its paths.

| Before you change… | Read | It holds |
|---|---|---|
| `src/**`, `scripts/**` | [`.claude/rules/code.md`](.claude/rules/code.md) | What it is built on, Reuse before you write, The contracts, House style: Python |
| `src/**`, `scripts/**`, `docs/**`, `README.md`, `mkdocs.yml` | [`.claude/rules/maths.md`](.claude/rules/maths.md) | Maths notation |
| `tests/**` | [`.claude/rules/tests.md`](.claude/rules/tests.md) | What enforces them, Test tiers, Tests that assert on random draws |
| `docs/**`, `README.md`, `mkdocs.yml` | [`.claude/rules/docs.md`](.claude/rules/docs.md) | Prose and diagrams, Documentation |

## Reuse before you write

Before writing a rule, a flow, a system or a helper, find out whether it exists:

1. **Search the capability index.** [`docs/api/capabilities.md`](docs/api/capabilities.md) lists every public name once, at its public home, grouped by the module that defines it, with a one-line summary. It is generated (`uv run poe capabilities`) and checked by `tests/test_capabilities.py`, so it is current.
2. **Search the private helpers** in the table of `.claude/rules/code.md`: several invariants live in exactly one place each.
3. **If it is missing, add it to the module that owns the concept**, at the lowest layer every caller can reach, not inline in the one caller you have today; a rule that two systems need goes into `rules`, never into one system for the other to import.
4. **One object, one name.** A name means one thing across the package and its submodules (`tests/test_capabilities.py`); a deliberate exception is listed with its reason in `ALLOWED_SHARED_NAMES` in `scripts/capabilities.py`.

The table of what to use instead of the usual hand-written code is in [`.claude/rules/code.md`](.claude/rules/code.md), under the same heading.

## Recipes

The step-by-step recipes for the common jobs are the skills in `.claude/skills/<name>/SKILL.md`, plain Markdown that any agent can follow; the read-only reviewers are in `.claude/agents/`. `add-rule` and `add-system` cover the two things this package grows by. The maintainer's personal skills ([jejagents](https://github.com/jejjohnson/jejagents)) carry the house style in full; where one disagrees with a rule here, the rule wins.

## Working in the repo

Always run Python tools through `uv run` (never the system Python); `git`, `ls` and other non-Python commands need no `uv run`.

```bash
uv run poe                  # list every task (they live in [tool.poe.tasks] in pyproject.toml)
uv run poe install          # uv sync --all-groups + pre-commit hooks
uv run poe test             # the unit tier: unmarked tests + doctests, no coverage
uv run poe test-docs        # the docs tier: tests that read a README, a page or a notebook
uv run poe test-extended    # the slow and integration tests (CI runs them after the merge)
uv run poe test-cov         # every test with coverage and the 90 % gate
uv run poe lint             # ruff check .   (entire repo)
uv run poe format           # ruff format . && ruff check --fix .
uv run poe typecheck        # ty check src/systemax scripts (what CI runs)
uv run poe check            # lint + format-check + typecheck + test-cov
uv run poe capabilities     # regenerate docs/api/capabilities.md
uv run poe docs             # build both docs halves into public/ and check every link
uv run poe docs-check       # strict validation of both halves, no themed render
uv run poe docs-api         # Zensical API reference only (zensical build --strict)
uv run poe docs-serve       # build, then serve public/ at :8000
uv run poe precommit        # every pre-commit hook on every file
uv run poe build            # wheel + sdist into dist/
```

Extra arguments after a task name are passed to its command (`uv run poe test tests/test_systems.py -k drug`).

`addopts` turns coverage on, and a partial run never reaches the 90 % gate, so pass `--no-cov` when running part of the suite:

```bash
uv run pytest --no-cov tests/test_systems.py::test_the_drug_follows_its_exact_solution -v
```

### Before every commit

While you work, run the tests of what you changed, once. Before the pull request, run the checks below once, from the repo root, and fix every failure. While you fix one, re-run only what failed; do not repeat a check that passed on the same files. For a bug that is hard to reproduce or a risky change, check as much as you need to.

1. `uv run poe test` and `uv run poe test-docs`: zero failures (doctests included).
2. `uv run --group lint ruff check .`: the **entire** repo, which includes `tests/`, `scripts/` and the code cells of `docs/notebooks/*.ipynb`. Never lint a subdirectory: `ruff check src/systemax/` misses errors CI catches.
3. `uv run --group lint ruff format --check .`
4. `uv run poe typecheck` (`ty check src/systemax scripts`, as CI runs it).
5. After changing a public API: `uv run poe capabilities`, and the `docs/api` page.
6. After changing docs, docstrings, `mkdocs.yml` or `docs/myst.yml`: `uv run poe docs` (or at least `uv run poe docs-api` when only docstrings changed).
7. After changing a dependency: `uv lock`, and commit `uv.lock`.

If a check cannot run where you are, say which one and leave it to CI.

## How to work

- State your assumptions. If a request has several readings, name them; if something is unclear, stop and ask; say so when a simpler approach exists.
- Do what was asked, with the least code that solves it, in the style of the file you are in. If you notice other work worth doing, list it at the end and leave it alone.
- A bug fix or a feature comes with the test that would have caught it.

## Review guidelines

Every reviewer reads this section: the geostack plugin's `review` skill and its seven reviewers, this repository's own reviewers in `.claude/agents/`, Codex, and GitHub Copilot, which gets a copy in `.github/instructions/code-review.instructions.md` (`uv run poe review-guidelines` writes it; a test fails when it is stale). When a review misses something that a later review or a person catches, add it here with the PR linked.

### Stack-wide checks

The same in every repository of the stack; the plugin's reviewers hold the full checklists.

- Reuse: nothing the diff adds re-implements a name in this repository, its dependencies or a lower layer of the stack.
- Behaviour: no caller gets a different result unless the PR says so; edge cases (empty, length one, `None`, batch shapes, dtypes, `jit` / `vmap` / `grad`) are handled.
- Numerics: the code matches its maths term by term, uses the stable forms (`logsumexp`, `log1p`, solves over inverses), and keeps gradients finite.
- Tests: each new name, branch and error has a test that would fail on a wrong answer, checked against a known value, and light enough for every push.
- Docs: docstrings, comments and pages say what the code does, in the `style-python` and `style-math` styles, and the PR body's claims are true of the diff.
- Style: names, typing, module layout, errors and JAX idioms match the neighbouring code; nothing a linter already reports.
- API and boundaries: a removed or renamed public name is marked breaking; imports point down the stack; every import is declared.

### Commands a reviewer may run

- `uv run poe check` runs lint, format, types and every test with the coverage gate; a single file runs with `uv run pytest tests/test_<module>.py -o addopts=`.

### Conventions no linter sees

- A rate is a function at the top of a module, not a lambda made in a constructor: diffrax compiles again for every new function object.
- The grade of a rule (law, measured curve or habit) is stated where a system uses it, in the parameter's docstring, never in the rule.
- A stock that people or matter leave to is still a stock (`over`, `gone`), so that `total` stays constant and a test can check it.

### Known traps

- A constrained parameter is a paramax wrapper until it is unwrapped. `vector_field`, `diagnose` and `apply_boundary_conditions` are unwrapped by `Model`; any other method that reads `self.params` calls `paramax.unwrap` itself.
- A constant time step above about 3.5 / k is unstable for a first-order loss at rate k with the default Tsit5 (2 / k for Euler). Check it before calling a result a property of the system.

### Do not flag

- Removing or renaming a public name without a deprecation window: the stack takes breaking changes with `!` and a `BREAKING CHANGE:` footer instead.

## Git, commits and pull requests

- **Never** push to or merge into `main` unless explicitly told to ("push to main", "merge to main"). Work on a feature branch and commit locally; never run `git push` unless asked. "Merge the branch" means push the feature branch, not merge into `main`. Confirm before any action that affects a shared branch.
- Commit messages and PR titles follow [Conventional Commits](https://www.conventionalcommits.org/) with a lowercase subject (`feat(systems): add …`); CI validates PR titles (`conventional-commits.yml`). Types: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `revert`. Breaking changes use `!` and a `BREAKING CHANGE:` footer.
- **No AI attribution.** No `Co-Authored-By:` trailer for an AI on any commit and no "Generated with …" line in a PR description, unless the maintainer asks for one; keep human co-authors' trailers. The one standing request is the PR template's short "Who did the work" section, which names the model and harness when an agent did the work and is deleted otherwise.
- **PR descriptions are for a human who did not watch the work:** why first, a small before/after table, what stays the same, one or two bullets on how it was tested. Label behaviour as "Today (bug): …" and "After this PR: …". Link review comments rather than naming reviewers.
- Write one `Closes #N` line per issue.
- Releases are cut by release-please (`release-please-config.json`): it bumps the version and writes `CHANGELOG.md` from the `feat`, `fix`, `perf` and `revert` commits; don't bump versions by hand.
- **Never replace or remove an existing PR title or description.** An agent called for a small follow-up tends to write a fresh description scoped to its own work and silently discard the rest: read the existing description first and only append checklist items or update their status. Change the title only to fix a Conventional Commits violation.
- Code review follows [`CODE_REVIEW.md`](CODE_REVIEW.md); issues follow the label taxonomy and epic model in [`docs/contributing.md`](docs/contributing.md).
- After you fix a review comment, resolve its thread. Fix it in code and push the fix first; do not post a reply. Don't resolve threads you didn't address. Where GraphQL is refused (Claude's cloud sessions), use the GitHub tools the session offers for review threads.

## Plans

Plans and scratch design notes go in `.plans/` (gitignored, never committed); track work in GitHub issues. Draft a whole wave of issues from `docs/templates/wave-backlog.md` (see `docs/contributing.md`).
