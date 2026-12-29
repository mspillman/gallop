"""Sidebar reset control tests using stubbed Streamlit widgets."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from gallop.api.results import run_settings_to_settings
from gallop.config import RunSettings, UIState

pytest.importorskip("streamlit")
pytest.importorskip("streamlit.testing.v1")

from streamlit.testing.v1 import AppTest  # noqa: E402

from gallop.app.streamlit import sidebar_ui  # noqa: E402
from gallop.app.streamlit.settings import storage as settings_storage  # noqa: E402

pytestmark = pytest.mark.ui


@contextmanager
def _noop_context(*args: Any, **kwargs: Any) -> Iterator[None]:
    """Act as a Streamlit context manager without rendering."""
    del args, kwargs
    yield


class _NoopColumn:
    """Reusable column stand-in supporting repeated context entry."""

    def __enter__(self) -> _NoopColumn:
        """Enter the column context."""
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        """Exit the column context without suppressing exceptions."""
        del exc_type, exc, tb
        return None


def test_reset_app_state_clears_session_and_reruns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resetting clears all session state before requesting a rerun."""
    events: list[str] = []
    fake_state = Mock()
    fake_state.clear.side_effect = lambda: events.append("clear")
    monkeypatch.setattr(sidebar_ui.st, "session_state", fake_state)
    monkeypatch.setattr(sidebar_ui.st, "rerun", lambda: events.append("rerun"))

    sidebar_ui.reset_app_state()

    assert events == ["clear", "rerun"]


def test_sidebar_reset_button_clears_state_without_shell_commands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pressing the reset button resets session state instead of spawning processes."""
    monkeypatch.setattr(
        sidebar_ui.settings,
        "load_settings",
        lambda: (RunSettings(), UIState(), "Default.json"),
    )
    monkeypatch.setattr(
        sidebar_ui.settings,
        "get_all_settings",
        lambda run, ui: (run, ui),
    )
    monkeypatch.setattr(sidebar_ui.settings, "save_settings", lambda *args: None)
    monkeypatch.setattr(sidebar_ui.st.sidebar, "write", lambda *args: None)
    monkeypatch.setattr(sidebar_ui.st.sidebar, "button", lambda label: True)
    events: list[str] = []
    fake_state = Mock()
    fake_state.clear.side_effect = lambda: events.append("clear")
    monkeypatch.setattr(sidebar_ui.st, "session_state", fake_state)
    monkeypatch.setattr(sidebar_ui.st, "rerun", lambda: events.append("rerun"))

    run_settings, ui_state, filename = sidebar_ui.sidebar()

    assert events == ["clear", "rerun"]
    assert isinstance(run_settings, RunSettings)
    assert isinstance(ui_state, UIState)
    assert filename == "Default.json"


def test_app_reset_clears_session_state(
    repo_root: Path,
    app_cwd: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Clicking reset in the full app clears session keys and rerenders cleanly."""
    monkeypatch.setattr(settings_storage, "_platform_data_root", lambda: tmp_path)
    app_path = repo_root / "src" / "gallop" / "app" / "streamlit" / "main.py"
    app = AppTest.from_file(str(app_path), default_timeout=20)
    app.run()
    assert not app.exception
    app.session_state["custom_key"] = "value"
    reset_buttons = [
        button for button in app.sidebar.button if button.label == "Reset GALLOP"
    ]
    assert len(reset_buttons) == 1
    reset_buttons[0].click()
    app.run()
    assert not app.exception
    assert "custom_key" not in app.session_state
    assert app.sidebar.radio[0].value == "GALLOP"
    assert not (app_cwd / "reset.py").exists()
    assert not (app_cwd / "reset.bat").exists()


def test_improve_gpu_memory_use_runs_single_particle_pass_without_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The memory-saving pass builds one particle on the resolved device without grad."""
    calls: dict[str, Any] = {}
    external = np.zeros((1, 2))
    internal = np.zeros((1, 1))

    def fake_swarm(**kwargs: Any) -> Any:
        """Record Swarm construction and return an object producing initial positions."""
        calls["swarm"] = kwargs
        return SimpleNamespace(
            get_initial_positions=lambda method="latin", mdb=None: (external, internal)
        )

    def fake_build_inputs(struct: Any, **kwargs: Any) -> str:
        """Record tensor-input construction arguments."""
        calls["build_inputs"] = {"struct": struct, **kwargs}
        return "inputs"

    def fake_get_chisqd(inputs: Any, **kwargs: Any) -> str:
        """Record the chi-squared evaluation input and forwarded backend policy."""
        calls["get_chisqd"] = inputs
        calls["get_chisqd_kwargs"] = kwargs
        return "chisqd"

    monkeypatch.setattr(sidebar_ui.optim.swarm, "Swarm", fake_swarm)
    monkeypatch.setattr(
        sidebar_ui.chisqd_inputs, "build_chisqd_inputs", fake_build_inputs
    )
    monkeypatch.setattr(sidebar_ui.chisqd, "get_chisqd", fake_get_chisqd)
    run_settings = RunSettings(
        run={"device": "cpu"},
        calculation={"include_dw_factors": True},
        backend={
            "backend": "reference",
            "geometry_backend": "reference",
            "intensities_backend": "reference",
            "allow_compile": False,
            "compile_mode": "reduce-overhead",
            "triton_block_s": 64,
        },
    )
    before = run_settings.model_dump()
    settings = run_settings_to_settings(run_settings)
    struct = SimpleNamespace(hkl=[0] * 10)
    runner = SimpleNamespace(
        structure=struct,
        settings=settings,
        device=torch.device("cpu"),
        n_reflections=10,
        request=SimpleNamespace(profile=False, step=1),
    )
    result = sidebar_ui.improve_gpu_memory_use(runner)
    assert result is None
    assert calls["swarm"]["crystal"] is struct
    assert calls["swarm"]["n_particles"] == 1
    assert calls["swarm"]["n_swarms"] == 1
    assert calls["swarm"]["settings"] == settings
    assert calls["build_inputs"]["struct"] is struct
    assert calls["build_inputs"]["n_samples"] == 1
    assert calls["build_inputs"]["device"] == torch.device("cpu")
    assert calls["build_inputs"]["dtype"] == torch.float32
    assert calls["build_inputs"]["n_reflections"] == 10
    assert calls["build_inputs"]["requires_grad"] is False
    assert calls["build_inputs"]["include_dw_factors"] is True
    assert calls["get_chisqd"] == "inputs"
    assert calls["get_chisqd_kwargs"] == {
        "profile": None,
        "backend": settings.backend,
        "geometry_backend": settings.geometry_backend,
        "intensities_backend": settings.intensities_backend,
        "allow_compile": False,
        "compile_mode": "reduce-overhead",
        "triton_block_s": 64,
    }
    assert run_settings.model_dump() == before


def test_display_info_renders_tables_and_maps_dof_and_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Info tables show optimiser parameters, resolution, cell and adjusted DoF totals."""
    expanders: list[str] = []
    tables: list[Any] = []

    def record_expander(label: str, expanded: bool = False) -> Any:
        """Record one info expander label."""
        del expanded
        expanders.append(label)
        return _noop_context()

    def fake_columns(*args: Any) -> tuple[_NoopColumn, _NoopColumn]:
        """Return two reusable columns."""
        del args
        return _NoopColumn(), _NoopColumn()

    monkeypatch.setattr(sidebar_ui.st, "markdown", lambda *args: None)
    monkeypatch.setattr(sidebar_ui.st, "columns", fake_columns)
    monkeypatch.setattr(sidebar_ui.st, "expander", record_expander)
    monkeypatch.setattr(sidebar_ui.st, "table", lambda frame: tables.append(frame))
    run_settings = RunSettings(
        run={"device": "cpu"},
        pso={"n_swarms": 2, "swarm_size": 5},
        calculation={"reflection_percentage": 50.0},
    )
    structure = SimpleNamespace(
        wavelength=1.5418,
        dspacing=np.array([4.0, 2.0, 1.0, 0.5]),
        space_group=SimpleNamespace(symbol="P 1"),
        lattice=SimpleNamespace(
            a=5.0, b=6.0, c=7.0, alpha=90.0, beta=90.0, gamma=90.0, volume=210.0
        ),
        zmatrices=[
            SimpleNamespace(
                filename="/data/zm1.zmatrix",
                degrees_of_freedom=7,
                rotation_degrees_of_freedom=4,
            ),
            SimpleNamespace(
                filename="zm2.zmatrix",
                degrees_of_freedom=5,
                rotation_degrees_of_freedom=3,
            ),
        ],
    )
    sidebar_ui.display_info(structure, run_settings, 2, "DASH")
    assert expanders == [
        "GALLOP parameters used",
        "Data",
        "Unit Cell",
        "Degrees of freedom",
    ]
    assert len(tables) == 4
    parameter_values = tables[0].values.ravel().tolist()
    data_values = tables[1].values.ravel().tolist()
    dof_values = tables[3].values.ravel().tolist()
    assert "cpu" in parameter_values
    assert "2.0" in data_values
    assert "6" in dof_values
    assert "5" in dof_values
    assert "11" in dof_values
    assert "zm1.zmatrix" in dof_values


def test_display_info_handles_missing_resolution_cell_and_space_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing optional structure metadata renders unavailable placeholders safely."""
    tables: list[Any] = []

    def fake_columns(*args: Any) -> tuple[_NoopColumn, _NoopColumn]:
        """Return two reusable columns."""
        del args
        return _NoopColumn(), _NoopColumn()

    monkeypatch.setattr(sidebar_ui.st, "markdown", lambda *args: None)
    monkeypatch.setattr(sidebar_ui.st, "columns", fake_columns)
    monkeypatch.setattr(sidebar_ui.st, "expander", _noop_context)
    monkeypatch.setattr(sidebar_ui.st, "table", lambda frame: tables.append(frame))
    structure = SimpleNamespace(
        wavelength=1.5418,
        dspacing=None,
        space_group=None,
        lattice=None,
        zmatrices=[],
    )
    sidebar_ui.display_info(structure, RunSettings(run={"device": "cpu"}), 2, "DASH")
    data_values = tables[1].values.ravel().tolist()
    cell_values = tables[2].values.ravel().tolist()
    assert data_values.count("unavailable") >= 1
    assert cell_values.count("unavailable") >= 7


def test_display_info_auto_device_uses_cuda_name_when_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Auto device label reports the active CUDA device name when CUDA is available."""
    tables: list[Any] = []

    def fake_columns(*args: Any) -> tuple[_NoopColumn, _NoopColumn]:
        """Return two reusable columns."""
        del args
        return _NoopColumn(), _NoopColumn()

    def fake_get_device_name(index: int) -> str:
        """Return a deterministic GPU name."""
        del index
        return "0 = NVIDIA Test"

    monkeypatch.setattr(sidebar_ui.st, "markdown", lambda *args: None)
    monkeypatch.setattr(sidebar_ui.st, "columns", fake_columns)
    monkeypatch.setattr(sidebar_ui.st, "expander", _noop_context)
    monkeypatch.setattr(sidebar_ui.st, "table", lambda frame: tables.append(frame))
    monkeypatch.setattr(sidebar_ui.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(sidebar_ui.torch.cuda, "get_device_name", fake_get_device_name)
    structure = SimpleNamespace(
        wavelength=1.5418,
        dspacing=np.array([4.0, 2.0]),
        space_group=SimpleNamespace(symbol="P 1"),
        lattice=SimpleNamespace(
            a=5.0, b=6.0, c=7.0, alpha=90.0, beta=90.0, gamma=90.0, volume=210.0
        ),
        zmatrices=[],
    )
    sidebar_ui.display_info(structure, RunSettings(), 2, "DASH")
    assert "NVIDIA Test" in tables[0].values.ravel().tolist()
