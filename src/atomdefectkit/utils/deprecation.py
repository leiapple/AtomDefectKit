"""Helpers for renamed keyword arguments."""

from __future__ import annotations

import functools
import warnings


def renamed_kwargs(**renames: str):
    """Accept old keyword names for one release, with a ``DeprecationWarning``.

    Example::

        @renamed_kwargs(Cij="elastic_constants")
        def f(elastic_constants): ...

    Passing both the old and the new name raises ``TypeError``.

    Args:
        **renames: Old keyword name mapped to the new one.
    """

    def decorator(function):
        @functools.wraps(function)
        def wrapper(*args, **kwargs):
            for old, new in renames.items():
                if old not in kwargs:
                    continue
                if new in kwargs:
                    raise TypeError(f"{function.__qualname__}() got both {old!r} and {new!r}; use {new!r}.")
                warnings.warn(
                    f"{function.__qualname__}(): {old!r} is deprecated; use {new!r}.",
                    DeprecationWarning,
                    stacklevel=2,
                )
                kwargs[new] = kwargs.pop(old)
            return function(*args, **kwargs)

        return wrapper

    return decorator
