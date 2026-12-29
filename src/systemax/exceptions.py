"""The errors `systemax` raises.

Every one derives from [`SystemaxError`][systemax.SystemaxError], so one
``except`` clause catches the whole package, and from the closest standard
exception, so code written against the standard library keeps working.
"""

from __future__ import annotations


__all__ = ["SystemaxError", "ValidationError"]


class SystemaxError(Exception):
    """Base class of every exception raised by ``systemax``.

    Examples:
        >>> from systemax import SystemaxError, ValidationError
        >>> issubclass(ValidationError, SystemaxError)
        True
    """


class ValidationError(SystemaxError, ValueError):
    """An argument that cannot be right. Also a `ValueError`.

    Examples:
        >>> from systemax.core import Flow
        >>> Flow(
        ...     None, None, lambda state, params: 1.0
        ... )  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ...
        ValidationError: 'source' or 'target' must name a stock, got None for both

        Code that knows only the standard library catches it too:

        >>> from systemax import ValidationError
        >>> issubclass(ValidationError, ValueError)
        True
    """
