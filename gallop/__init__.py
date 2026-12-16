"""GALLOP package with lazy public submodule imports.

Importing :mod:`gallop` itself loads only package metadata; submodules such as
:mod:`gallop.files` and :mod:`gallop.optim` are imported when first accessed or
explicitly imported. This keeps the numerical core usable without optional UI
dependencies installed.
"""
from __future__ import annotations

import importlib
from typing import Any

__version__ = "0.1.13"
__author__ = 'Mark Spillman'

__all__ = [
    "backends",
    "chi2",
    "cli",
    "files",
    "intensities",
    "multiGPU",
    "optim",
    "structure",
    "tensor_prep",
    "z_matrix",
    "zm_to_cart",
]


def __getattr__(name: str) -> Any:
    """Import and return a public GALLOP submodule on first access."""
    if name in __all__:
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Return public attributes, including lazily imported submodules."""
    return sorted(set(globals()) | set(__all__))
