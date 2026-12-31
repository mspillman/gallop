"""GALLOP package with lazy public submodule imports.

Importing :mod:`gallop` itself loads only package metadata; subpackages and
modules such as :mod:`gallop.core` and :mod:`gallop.report` are imported when
first accessed or explicitly imported. This keeps the numerical core usable
without optional UI dependencies installed.
"""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "0.2.0"
__author__ = "Mark Spillman"

__all__ = [
    "api",
    "app",
    "config",
    "core",
    "io",
    "optim",
    "report",
    "tuning",
]


def __getattr__(name: str) -> Any:
    """Import and return a public GALLOP subpackage on first access."""
    if name in __all__:
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Return public attributes, including lazily imported subpackages."""
    return sorted(set(globals()) | set(__all__))
