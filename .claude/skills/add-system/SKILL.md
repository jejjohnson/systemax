---
name: add-system
description: Add an application to systemax.systems — its stocks, numbers, flows and observation, as a FlowModel built on shared rules, with tests against a known solution, its balance and its gradient, and its evidence from GeoBench. Use when asked to add, port or write a model of a new system (a cake, a bar, an account, a body in training).
---

# Add a system

Read "2. Flows" and "3. Systems" under "The contracts" in `.claude/rules/code.md`, and `docs/guide/new_system.md`, which writes one from start to finish.

1. **Find its card.** The problem (state, balance, rates, observation, boundary, lever and goal) is described in geoknowledge. Build what the card says, and ask when it doesn't say.
2. **Pick its place**: `src/systemax/_src/systems/<system>/<application>.py`. The systems so far are `population`, `body`, `kitchen` and `economy`. Anything on a grid belongs in sesmax.
3. **Name the stocks** in plain words, with a last stock for what leaves, so `total` stays the same.
4. **List the flows** and find a rule for each. A missing one is added first (`add-rule`).
5. **Write** the `State`, the `Params` (each docstring gives the unit, and says whether the number is a law's constant, a measured curve or a habit), private rate functions at the top of the module, and the `FlowModel` with default flows, `start` and the observation. Follow `epidemic.py`.
6. **Export** the three classes from `src/systemax/systems.py`, sorted.
7. **Test** in `tests/test_systems.py`: a known solution, the total, the gradient against finite differences, `vmap`, and the numbers of another implementation if there is one. Halve the time step to be sure of it.
8. **Say how far to trust it** in `docs/guide/two_systems.md`, or a page of its own: what GeoBench measured, including a miss. With no test yet, say that.
9. Run `uv run poe capabilities`, then the `pre-pr-check` skill.
