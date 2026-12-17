"""
Public interface for the Streamlit user-interface helpers.

Submodules and helper functions are imported lazily so the launcher and other
package modules can be imported without the optional UI stack installed.
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "browse_solved_zips",
    "display_info",
    "files",
    "get_itertext",
    "improve_GPU_memory_use",
    "instructions",
    "launcher",
    "plots",
    "results",
    "settings",
    "sidebar",
    "sidebar_ui",
    "structure",
    "text",
]

_SUBMODULES = {
    "files",
    "launcher",
    "plots",
    "results",
    "settings",
    "sidebar_ui",
    "structure",
    "text",
}
_EXPORTS = {
    "browse_solved_zips": ("results", "browse_solved_zips"),
    "display_info": ("sidebar_ui", "display_info"),
    "get_itertext": ("text", "get_itertext"),
    "improve_GPU_memory_use": ("sidebar_ui", "improve_GPU_memory_use"),
    "instructions": ("text", "instructions"),
    "sidebar": ("sidebar_ui", "sidebar"),
}


def __getattr__(name: str) -> Any:
    """Lazily import and return one public Streamlit helper or submodule."""
    if name in _SUBMODULES:
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    if name in _EXPORTS:
        module_name, attribute = _EXPORTS[name]
        module = importlib.import_module(f".{module_name}", __name__)
        value = getattr(module, attribute)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Return public attributes, including lazily imported interface names."""
    return sorted(set(globals()) | set(__all__))
