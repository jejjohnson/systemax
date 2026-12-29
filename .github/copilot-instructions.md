# Copilot Instructions

Read [`AGENTS.md`](../AGENTS.md) at the repository root first: it is the single source of truth for every coding agent working here (the module map, "reuse before you write", the contracts, the tests that enforce them, commands, the pre-commit checklist, the two-tool docs, git and PR rules). Rules that matter only for some files are in `.claude/rules/`; `AGENTS.md` has the table of which file to read before you change what.

The essentials, in case you only read this file:

- One package, `src/systemax/`: `core` (stocks, flows, models), `rules` (rates as plain functions) and `systems` (epidemic, drug). `core` and `rules` import no system, and no system imports another. Search [`docs/api/capabilities.md`](../docs/api/capabilities.md) before writing a helper.
- Keep the contracts in `.claude/rules/code.md`:
  - a **rule** takes amounts and a constant and returns a rate; it knows no system and cites its source;
  - a **flow** names the stock an amount leaves and the one it enters, so the balance closes;
  - a **system** names its stocks, numbers, flows and what is observed;
  - every exception derives from `SystemaxError` and its stdlib base.

The rules for every project:

- Every docstring `Examples:` block runs (`--doctest-modules`): the expected output must be what the code prints.
- Before the pull request, from the repo root: `uv run poe test`, `uv run poe test-docs`, `uv run --group lint ruff check .`, `uv run --group lint ruff format --check .`, `uv run poe typecheck`; `uv run poe capabilities` after a public API change. Lint the whole repo, never a subdirectory.
- When you suggest a change, propose the code; when you fix a bug, add the test that reproduces it. Don't nitpick what ruff and the formatter handle.
- House style (`.claude/rules/code.md`, `maths.md` and `docs.md`): the maintainer's `python-style` for Python (comments above the line, a Unicode equation above each mathematical line, descriptive names), `eman-style-math` for maths (Unicode in code and docstrings, macros in MyST and MkDocs pages), `cyclopts` and `loguru` for new CLIs and scripts, Markdown never hard-wrapped, Mermaid rather than ASCII diagrams.
- Partial test runs need `--no-cov` (the 90 % coverage gate fails a subset).
- Never push or merge to `main` unless told to; never replace an existing PR description, only append to it.
- No AI attribution: no `Co-Authored-By:` trailer for an AI and no "Generated with …" line, unless asked. PR descriptions open with why, then a small before/after table; one `Closes #N` line per issue.
- Step-by-step recipes (add a rule, a system, a guide page or a notebook; pre-PR check; review) are plain Markdown in `.claude/skills/<name>/SKILL.md`, and the two review checklists in `.claude/agents/`; follow them as written.
- Path-scoped standards live in `.github/instructions/`; code review follows [`CODE_REVIEW.md`](../CODE_REVIEW.md).
