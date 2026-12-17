"""Shared text-parser numeric token helper tests."""

from __future__ import annotations

import pytest

from gallop.io.parsing import parse_float, parse_int


def test_parse_float_returns_finite_values() -> None:
    """Finite decimal, scientific and signed tokens parse to floats."""
    assert parse_float("1.5", filename="f", line_no=2, field="x") == 1.5
    assert parse_float("-2e3", filename="f", line_no=2, field="x") == -2000.0


@pytest.mark.parametrize(
    ("token", "message"),
    [
        ("not-a-number", "f:2: invalid x value 'not-a-number'"),
        ("nan", "f:2: non-finite x value 'nan'"),
        ("inf", "f:2: non-finite x value 'inf'"),
        ("-inf", "f:2: non-finite x value '-inf'"),
    ],
)
def test_parse_float_reports_invalid_and_non_finite_tokens(
    token: str, message: str
) -> None:
    """Invalid or non-finite float tokens raise a contextual ValueError."""
    with pytest.raises(ValueError) as exc_info:
        parse_float(token, filename="f", line_no=2, field="x")
    assert str(exc_info.value) == message


def test_parse_int_returns_and_rejects_tokens_with_context() -> None:
    """Integer tokens parse cleanly while fractional or text tokens raise ValueError."""
    assert parse_int("42", filename="g", line_no=7, field="count") == 42
    with pytest.raises(ValueError) as exc_info:
        parse_int("1.5", filename="g", line_no=7, field="count")
    assert str(exc_info.value) == "g:7: invalid count value '1.5'"
    with pytest.raises(ValueError) as exc_info:
        parse_int("many", filename="g", line_no=7, field="count")
    assert str(exc_info.value) == "g:7: invalid count value 'many'"
