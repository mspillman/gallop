"""Shared typed token parsers for the text-based IO readers."""

from __future__ import annotations

import math


def parse_float(token: str, *, filename: str, line_no: int, field: str) -> float:
    """Parse one finite floating-point token with file and line context.

    Args:
        token: Raw text token to parse.
        filename: Source file name included in error messages.
        line_no: One-based source line number included in error messages.
        field: Human-readable field description included in error messages.

    Returns:
        The parsed finite float value.

    Raises:
        ValueError: If the token is not a float or is non-finite.
    """
    try:
        value = float(token)
    except ValueError as exc:
        raise ValueError(
            f"{filename}:{line_no}: invalid {field} value {token!r}"
        ) from exc
    if not math.isfinite(value):
        raise ValueError(f"{filename}:{line_no}: non-finite {field} value {token!r}")
    return value


def parse_int(token: str, *, filename: str, line_no: int, field: str) -> int:
    """Parse one integer token with file and line context.

    Args:
        token: Raw text token to parse.
        filename: Source file name included in error messages.
        line_no: One-based source line number included in error messages.
        field: Human-readable field description included in error messages.

    Returns:
        The parsed integer value.

    Raises:
        ValueError: If the token is not an integer.
    """
    try:
        return int(token)
    except ValueError as exc:
        raise ValueError(
            f"{filename}:{line_no}: invalid {field} value {token!r}"
        ) from exc
