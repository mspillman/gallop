"""Input parsers, validated data models and the parser registry."""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "CifAtomSite",
    "CifData",
    "DataSource",
    "PARSERS",
    "Parser",
    "PxrdData",
    "UnknownSourceError",
    "ZMatrixData",
    "cif",
    "dash",
    "get_parser",
    "gsas",
    "parse_pxrd_data",
    "parse_source_name",
    "results",
    "shelx",
    "topas",
    "zmatrix",
]

_SUBMODULES = {"cif", "dash", "gsas", "results", "shelx", "topas", "zmatrix"}
_MODEL_NAMES = {"CifAtomSite", "CifData", "DataSource", "PxrdData", "ZMatrixData"}
_REGISTRY_NAMES = {
    "PARSERS",
    "Parser",
    "get_parser",
    "parse_pxrd_data",
    "parse_source_name",
}


def __getattr__(name: str) -> Any:
    """Lazily import and return a public IO model, parser helper or submodule."""
    if name in _SUBMODULES:
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    if name in _MODEL_NAMES:
        module = importlib.import_module(".models", __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    if name in _REGISTRY_NAMES:
        module = importlib.import_module(".registry", __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    if name == "UnknownSourceError":
        module = importlib.import_module("gallop.errors")
        value = module.UnknownSourceError
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Return public attributes, including lazily imported IO interface names."""
    return sorted(set(globals()) | set(__all__))
