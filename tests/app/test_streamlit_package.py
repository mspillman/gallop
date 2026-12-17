"""Lazy export semantics of the Streamlit application package."""

from __future__ import annotations

import importlib
import inspect

import pytest

pytest.importorskip("streamlit")


pytestmark = pytest.mark.ui


def test_streamlit_package_exports_sidebar_callable_and_module_attributes() -> None:
    """The package exposes callable helpers and lazily loaded submodules."""
    package = importlib.import_module("gallop.app.streamlit")
    assert callable(package.sidebar)
    assert callable(package.display_info)
    assert callable(package.improve_GPU_memory_use)
    assert callable(package.browse_solved_zips)
    assert callable(package.get_itertext)
    assert callable(package.instructions)
    for module_name in (
        "files",
        "launcher",
        "plots",
        "results",
        "settings",
        "sidebar_ui",
        "structure",
        "text",
    ):
        assert inspect.ismodule(getattr(package, module_name))
    assert set(package.__all__) <= set(dir(package))
    with pytest.raises(AttributeError):
        getattr(package, "missing_attribute")
