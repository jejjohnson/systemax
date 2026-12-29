---
applyTo: "**"
---

# Code Review Instructions

When performing code review, use `/CODE_REVIEW.md` as the source of truth for:

- Review checklist (reuse and boundaries, the package's contracts, public API and documentation, tests, modern Python and dependencies, security)
- Package-specific checks (validation at the boundary, no mutation of inputs, the fit / apply lifecycle, typed and chained errors, doctest output)
- Output format and priority levels
- Suggestion type emojis and review tone

Read "Reuse before you write" in `/AGENTS.md` and "The contracts" in `/.claude/rules/code.md` first, and check every function, class or module the diff adds against `docs/api/capabilities.md`.

Key principles:
- Sacrifice *cleverness* for *clarity*. Sacrifice *brevity* for *explicitness*.
- Don't worry about formatting — CI (ruff format, pre-commit) handles that automatically.
- Be **constructive** and **specific**. Acknowledge good patterns with 👍.
- Every suggestion must include a concrete alternative, not just criticism.

<!-- review-guidelines:start (copied from AGENTS.md by scripts/review_guidelines.py; edit it there) -->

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

<!-- review-guidelines:end -->
