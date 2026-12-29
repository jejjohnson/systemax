---
name: systemax-review
description: Review a change or pull request in this repository against its own rules — CODE_REVIEW.md, the contracts in .claude/rules/code.md, reuse of what the package already provides, and correctness (flows, balances, units, time steps, gradients, doctest accuracy). Use when asked to review a diff, branch or PR in this repo.
---

# Review a change

1. **Get the diff** as `CODE_REVIEW.md` describes, or from the PR. Note which modules, tests and docs it touches.
2. **Reuse** — run the `reuse-reviewer` subagent on the diff: a rate law written out inside a system is the main way this package drifts from itself.
3. **Correctness** — run the `correctness-reviewer` subagent in parallel with step 2: signs and ends of flows, balances, units, time steps, unwrapped parameters, gradients, doctest accuracy, test tolerances.
4. **Contracts** — for each module touched, the rules under "The contracts" in `.claude/rules/code.md`: a rule is a plain function with a source, a flow names its two ends, a system imports only `core` and `rules` and says what is observed, an error derives from `SystemaxError` and its standard base.
5. **Checklist** — the rest of `CODE_REVIEW.md` (public API, API page and `docs/api/index.md` row, capability index, MyST prose, tests and tiers), skipping what ruff, ty or the tests already enforce.
6. **House style** — the `python-style` review checklist if the skill is installed, otherwise "House style" in `.claude/rules/code.md`: docstring layout with a Unicode equation, comments above the line with the equation above each mathematical line, descriptive names, maths in the `eman-style-math` notation, `cyclopts` and `loguru` in new CLIs and scripts.
7. **Verify claims** — for anything you flag as a bug, run it (`uv run python -c "..."`) and report what it printed.

Report in the format `CODE_REVIEW.md` gives (overview, suggestions with priority, file, lines and a concrete change, summary).
