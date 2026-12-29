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
    assert callable(package.improve_gpu_memory_use)
    assert callable(package.browse_solved_zips)
    assert callable(package.get_itertext)
    for module_name in (
        "files",
        "launcher",
        "plots",
        "reporter",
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


def test_warmup_forwards_profile_objective(monkeypatch: pytest.MonkeyPatch) -> None:
    """The warm-up passes configured profile tensors into the chi-squared evaluation."""
    from types import SimpleNamespace

    import torch

    import gallop.app.streamlit.sidebar_ui as sidebar_ui

    captured: dict[str, object] = {}
    profile_sentinel = {"profile": torch.ones(3), "n_points": 3}
    inputs_sentinel = object()

    class _FakeSwarm:
        """Minimal Swarm stub returning one particle of initial coordinates."""

        def __init__(self, **kwargs: object) -> None:
            """Ignore construction arguments for the warm-up test."""
            del kwargs

        def get_initial_positions(self) -> tuple[object, object]:
            """Return minimal shapes understood by the fake input builder."""
            import numpy as np

            return np.zeros((1, 7)), np.zeros((1, 1))

    monkeypatch.setattr(sidebar_ui.optim.swarm, "Swarm", _FakeSwarm)
    monkeypatch.setattr(
        sidebar_ui.chisqd_inputs,
        "build_chisqd_inputs",
        lambda *args, **kwargs: inputs_sentinel,
    )
    monkeypatch.setattr(
        sidebar_ui.chisqd_inputs,
        "get_profile_tensors",
        lambda *args, **kwargs: profile_sentinel,
    )

    def fake_get_chisqd(inputs: object, **kwargs: object) -> torch.Tensor:
        """Record the profile argument and return a sentinel tensor."""
        del inputs
        captured.update(kwargs)
        return torch.ones(1)

    monkeypatch.setattr(sidebar_ui.chisqd, "get_chisqd", fake_get_chisqd)
    runner = SimpleNamespace(
        settings=SimpleNamespace(
            backend="reference",
            geometry_backend=None,
            intensities_backend=None,
            allow_compile=False,
            compile_mode="default",
            triton_block_s=128,
            include_dw_factors=True,
        ),
        structure=SimpleNamespace(),
        device=torch.device("cpu"),
        n_reflections=8,
        request=SimpleNamespace(profile=True, step=2),
    )
    sidebar_ui.improve_gpu_memory_use(runner)
    assert captured["profile"] is not None
