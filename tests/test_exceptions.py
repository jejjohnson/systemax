"""The exception hierarchy, which callers catch."""

from __future__ import annotations

from systemax import SystemaxError, ValidationError


def test_the_error_is_the_package_s_and_a_value_error() -> None:
    assert issubclass(ValidationError, SystemaxError)
    assert issubclass(ValidationError, ValueError)
