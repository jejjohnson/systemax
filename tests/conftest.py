"""Shared pytest configuration.

The comparisons run in float64, and jaxtyping checks every annotated array at
run time through its import hook.
"""

from __future__ import annotations

import jax
from jaxtyping import install_import_hook


jax.config.update("jax_enable_x64", True)
# Installed before pytest imports systemax for doctest collection.
install_import_hook("systemax", "beartype.beartype")
