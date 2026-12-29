"""Shared Streamlit option and numeric widget helpers."""

from __future__ import annotations

from typing import TypeVar

import streamlit as st

_Option = TypeVar("_Option")


def get_options(value: _Option, options: list[_Option]) -> list[_Option]:
    """Return the saved option first without mutating the caller's option list."""
    remaining = list(options)
    if value in remaining:
        remaining.remove(value)
    else:
        st.warning(f"Unknown option loaded from settings file: {value}")
    return [value, *remaining]


def _clamp_int(value: int, minimum: int, maximum: int) -> int:
    """Clamp an integer widget value into an inclusive range."""
    return max(minimum, min(int(value), maximum))


def _clamp_float(value: float, minimum: float, maximum: float) -> float:
    """Clamp a floating-point widget value into an inclusive range."""
    return max(minimum, min(float(value), maximum))
