"""
Public interface for the Streamlit user-interface helpers.

Submodules and helper functions are imported lazily so the launcher and other
package modules can be imported without the optional UI stack installed.
"""

from __future__ import annotations

import importlib
import sys
import types
from typing import Any

__all__ = [
    "browse_solved_zips",
    "display_info",
    "files",
    "get_itertext",
    "improve_GPU_memory_use",
    "instructions",
    "plots",
    "settings",
    "sidebar",
    "structure",
]

_SUBMODULES = (
    "files",
    "plots",
    "results",
    "settings",
    "structure",
    "text",
)
_EXPORTS = {
    "browse_solved_zips": ("results", "browse_solved_zips"),
    "display_info": ("sidebar", "display_info"),
    "get_itertext": ("text", "get_itertext"),
    "improve_GPU_memory_use": ("sidebar", "improve_GPU_memory_use"),
    "instructions": ("text", "instructions"),
}


class _StreamlitPackage(types.ModuleType):
    """Module type that keeps the sidebar callable export accessible."""

    def __getattribute__(self, name: str) -> Any:
        """Return the sidebar callable even after its submodule is imported."""
        if name == "sidebar":
            module = importlib.import_module(".sidebar", "gallop.app.streamlit")
            return module.sidebar
        return super().__getattribute__(name)


def __getattr__(name: str) -> Any:
    """Lazily import and return one public Streamlit helper or submodule."""
    if name in _SUBMODULES:
        value: Any = importlib.import_module(f".{name}", __name__)
    elif name in _EXPORTS:
        module_name, attribute = _EXPORTS[name]
        module = importlib.import_module(f".{module_name}", __name__)
        value = getattr(module, attribute)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Return the public interface names exported by this package."""
    return sorted(__all__)


sys.modules[__name__].__class__ = _StreamlitPackage
