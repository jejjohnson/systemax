---
name: add-rule
description: Add a rule to systemax.rules — a rate law as a plain function of amounts and a constant, with its equation, units, assumptions and source, and its tests. Use when asked to add a rate law such as saturation, logistic growth, a threshold or Arrhenius, or when a system is about to write one inline.
---

# Add a rule

Read "1. Rules" under "The contracts" in `.claude/rules/code.md` first.

1. **Look for it.** Search `docs/api/capabilities.md`. With one amount held fixed, `mass_action` is `first_order`; a rule that is another one times a number is not a new rule.
2. **Check that it is a rule.** It needs no system's name, no time step and no constant of its own. A rule on a grid (diffusion, advection) is gridax's, and radiation is radtrax's.
3. **Find its source.** The paper that states it, with its DOI, checked against Crossref. Read what it assumes and write that in the docstring.
4. **Write it** in `src/systemax/_src/rules/<science>.py`: amounts first, the constant last, `Float[ArrayLike, "*#batch"]` in and `Float[Array, "*batch"]` out, one operation per line with its equation above it. Keep the gradient finite at zero.
5. **Export it** from `src/systemax/rules.py`, sorted.
6. **Test it** in `tests/test_rules.py`: values worked out by hand, its limits (a saturating rule is first order for small amounts), a property on drawn numbers, and a row in `CASES`, which checks its slopes and that `jit` and `vmap` agree.
7. Run `uv run poe capabilities`, then the `pre-pr-check` skill.
