"""Headless Streamlit application render, guard, error and example-run tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from gallop.config import RunSettings, UIState, save_settings_document

pytest.importorskip("streamlit")
pytest.importorskip("streamlit.testing.v1")

import streamlit as st  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from gallop import optim  # noqa: E402
from gallop.api import runner as runner_module  # noqa: E402
from gallop.app.streamlit import settings as ui_settings  # noqa: E402
from gallop.app.streamlit import structure as streamlit_structure  # noqa: E402
from gallop.app.streamlit.settings import storage as settings_storage  # noqa: E402
from gallop.core.backends import active_run_cache  # noqa: E402

pytestmark = pytest.mark.ui


def _prepare_app_environment(
    repo_root: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Path:
    """Isolate HOME/caches/user settings and write a tiny CPU reference configuration."""
    home = tmp_path / "home"
    home.mkdir()
    for directory in ("mpl", "triton", "cuda_cache"):
        (tmp_path / directory).mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton"))
    monkeypatch.setenv("CUDA_CACHE_PATH", str(tmp_path / "cuda_cache"))
    monkeypatch.setenv("CUDA_CACHE_DISABLE", "1")
    monkeypatch.setattr(settings_storage, "_platform_data_root", lambda: tmp_path)
    user_dir = tmp_path / "gallop" / "user_settings"
    user_dir.mkdir(parents=True)
    tiny_run = RunSettings(
        run={"n_GALLOP_runs": 1, "n_GALLOP_iters": 1, "device": "cpu"},
        optimiser={
            "n_LO_iters": 100,
            "n_cooldown": 2,
            "find_lr": False,
            "optim": "Adam",
            "loss": "sum",
            "learning_rate_schedule": "1cycle",
        },
        pso={
            "n_swarms": 1,
            "swarm_size": 1,
            "global_update": False,
            "randomise_worst": False,
            "inertia_type": "ranked",
        },
        backend={
            "geometry_backend": "reference",
            "intensities_backend": "reference",
            "allow_compile": False,
        },
    )
    save_settings_document(user_dir / "Default.json", tiny_run, UIState())
    return repo_root / "src" / "gallop" / "app" / "streamlit" / "main.py"


def _find_radio(app: AppTest, label: str) -> Any:
    """Return the radio widget with the requested label."""
    for widget in app.radio:
        if widget.label == label:
            return widget
    raise AssertionError(f"radio not found: {label}")


def _find_number_input(app: AppTest, label: str) -> Any:
    """Return the number input widget with the requested label."""
    for widget in app.number_input:
        if widget.label == label:
            return widget
    raise AssertionError(f"number input not found: {label}")


def _find_checkbox(app: AppTest, label: str) -> Any:
    """Return the checkbox widget with the requested label."""
    for widget in app.checkbox:
        if widget.label == label:
            return widget
    raise AssertionError(f"checkbox not found: {label}")


def _find_selectbox(app: AppTest, label: str) -> Any:
    """Return the selectbox widget with the requested label."""
    for widget in app.selectbox:
        if widget.label == label:
            return widget
    raise AssertionError(f"selectbox not found: {label}")


def _set_example_tiny_configuration(app: AppTest) -> None:
    """Select the packaged example and confirm the tiny CPU settings values."""
    _find_radio(app, "Upload files or select from examples").set_value("Use examples")
    app.run()
    assert not app.exception
    _find_selectbox(app, "Select example structure").set_value("Famotidine form B")
    _find_number_input(app, "Number of swarms").set_value(1)
    _find_number_input(app, "Number of particles per swarm").set_value(1)
    _find_number_input(app, "Total number of iterations per run").set_value(1)
    _find_number_input(
        app, "Number of local-optimisation (LO) steps per GALLOP iteration"
    ).set_value(100)
    _find_number_input(app, "Cooldown iters").set_value(2)
    _find_checkbox(app, "Find learning rate").set_value(False)
    _find_selectbox(app, "Device to perform local optimisation (LO)").set_value("CPU")
    app.run()
    assert not app.exception


def test_app_renders_gallop_panel_and_previous_results_browser(
    repo_root: Path,
    app_cwd: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The app renders the main settings panel and switches to the results browser."""
    del app_cwd
    app_path = _prepare_app_environment(repo_root, monkeypatch, tmp_path)
    app = AppTest.from_file(str(app_path), default_timeout=30)
    app.run()
    assert not app.exception
    assert app.sidebar.radio[0].value == "GALLOP"
    assert (
        _find_radio(app, "Upload files or select from examples").value == "Upload files"
    )
    app.sidebar.radio[0].set_value("View previous results")
    app.run()
    assert not app.exception
    assert app.sidebar.radio[0].value == "View previous results"
    assert all(
        radio.label != "Upload files or select from examples" for radio in app.radio
    )


def test_app_toggling_bounded_options_with_defaults_stays_valid(
    repo_root: Path,
    app_cwd: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Enabling PSO and shadowing options with tiny defaults clamps to valid bounds."""
    del app_cwd
    app_path = _prepare_app_environment(repo_root, monkeypatch, tmp_path)
    app = AppTest.from_file(str(app_path), default_timeout=30)
    app.run()
    assert not app.exception
    _find_checkbox(
        app, "Periodically randomise the worst performing particles"
    ).set_value(True)
    _find_checkbox(app, "Periodic all-swarm global update").set_value(True)
    _find_checkbox(app, "Use torsion shadowing").set_value(True)
    app.run()
    assert not app.exception
    assert _find_number_input(app, "Randomisation frequency").value == 1
    assert _find_number_input(app, "All-swarm global update frequency").value == 1
    assert _find_number_input(app, "Number of shadowing iterations").value == 1
    _find_checkbox(app, "Limit velocity").set_value(False)
    app.run()
    assert not app.exception
    _find_checkbox(app, "Limit velocity").set_value(True)
    app.run()
    assert not app.exception
    assert _find_number_input(app, "Maximum absolute velocity").proto.min > 0


def test_app_reports_small_one_cycle_lo_steps_without_exception(
    repo_root: Path,
    app_cwd: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Selecting too few LO steps for 1cycle displays a UI error instead of crashing."""
    del app_cwd
    app_path = _prepare_app_environment(repo_root, monkeypatch, tmp_path)
    app = AppTest.from_file(str(app_path), default_timeout=30)
    app.run()
    assert not app.exception
    _find_number_input(
        app, "Number of local-optimisation (LO) steps per GALLOP iteration"
    ).set_value(2)
    app.run()
    assert not app.exception
    errors = [str(element.value) for element in app.error]
    assert any("1cycle" in error for error in errors)


def test_app_solve_without_zmatrices_shows_message_and_skips_structure(
    repo_root: Path,
    app_cwd: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Clicking Solve with no Z-matrices shows guidance and never constructs a structure."""
    del app_cwd
    constructed: list[Any] = []

    class GuardCrystal:
        """Fail if the app attempts to construct a Crystal on the empty-input path."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            """Record and reject any structure construction attempt."""
            del args, kwargs
            constructed.append(True)
            raise AssertionError("Crystal should not be constructed")

    monkeypatch.setattr(runner_module, "Crystal", GuardCrystal)
    app_path = _prepare_app_environment(repo_root, monkeypatch, tmp_path)
    app = AppTest.from_file(str(app_path), default_timeout=30)
    app.run()
    solve_buttons = [button for button in app.button if button.label == "Solve"]
    assert len(solve_buttons) == 1
    solve_buttons[0].click()
    app.run()
    assert not app.exception
    assert constructed == []
    rendered = [str(element.value) for element in app.markdown]
    assert any("No files uploaded" in item for item in rendered)


@pytest.mark.slow
def test_app_example_run_produces_download_archive_on_cpu(
    repo_root: Path,
    app_cwd: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A tiny packaged Famotidine run on CPU produces one archive, download link and cleanup."""
    app_path = _prepare_app_environment(repo_root, monkeypatch, tmp_path)
    app = AppTest.from_file(str(app_path), default_timeout=120)
    app.run()
    assert not app.exception
    _set_example_tiny_configuration(app)
    solve_buttons = [button for button in app.button if button.label == "Solve"]
    assert len(solve_buttons) == 1
    solve_buttons[0].click()
    app.run(timeout=120)
    assert not app.exception
    archives = list((app_cwd / "GALLOP_results").glob("*/*.zip"))
    assert len(archives) == 1
    assert archives[0].name.startswith("Famotidine_run_1_")
    assert not list(app_cwd.glob("Famotidine_GALLOP_Settings.json"))
    assert not list(app_cwd.glob("*_chisqd_*"))
    download_links = [
        str(element.value)
        for element in app.markdown
        if "data:file/zip;base64," in str(element.value)
    ]
    assert len(download_links) == 1
    assert "download='" in download_links[0]
    assert "Famotidine_run_1_" in download_links[0]
    assert ".zip'" in download_links[0]


def test_app_reports_missing_data_file_as_configuration_error(
    repo_root: Path,
    app_cwd: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A missing input data file displays configuration guidance instead of crashing."""
    app_path = _prepare_app_environment(repo_root, monkeypatch, tmp_path)
    original_build = streamlit_structure.build_run_request

    def build_with_missing_file(*args: Any, **kwargs: Any) -> Any:
        """Return a valid request whose data file path does not exist."""
        request = original_build(*args, **kwargs)
        return request.model_copy(update={"data_file": str(tmp_path / "missing.sdi")})

    monkeypatch.setattr(
        streamlit_structure, "build_run_request", build_with_missing_file
    )
    app = AppTest.from_file(str(app_path), default_timeout=60)
    app.run()
    _set_example_tiny_configuration(app)
    solve_buttons = [button for button in app.button if button.label == "Solve"]
    solve_buttons[0].click()
    app.run(timeout=60)
    assert not app.exception
    errors = [str(element.value) for element in app.error]
    assert "A configuration error occurred:" in errors
    texts = [str(element.value) for element in app.text]
    assert any("missing.sdi" in item for item in texts)
    assert not list(app_cwd.glob("GALLOP_results/*/*.zip"))


@pytest.mark.parametrize(
    ("device", "backend", "expected_fragment"),
    [
        ("cuda:0", "auto", "CUDA"),
        ("cpu", "fused", "fused"),
    ],
)
def test_app_reports_runner_setup_validation_errors_without_propagating(
    repo_root: Path,
    app_cwd: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    device: str,
    backend: str,
    expected_fragment: str,
) -> None:
    """Device and backend validation errors during Runner setup render cleanly."""
    app_path = _prepare_app_environment(repo_root, monkeypatch, tmp_path)
    invalid_settings = RunSettings(
        run={"n_GALLOP_runs": 1, "n_GALLOP_iters": 1, "device": device},
        optimiser={
            "n_LO_iters": 100,
            "n_cooldown": 2,
            "find_lr": False,
            "optim": "Adam",
            "loss": "sum",
            "learning_rate_schedule": "1cycle",
        },
        pso={
            "n_swarms": 1,
            "swarm_size": 1,
            "global_update": False,
            "randomise_worst": False,
            "inertia_type": "ranked",
        },
        backend={"backend": backend, "allow_compile": False},
    )

    def fake_get_all_settings(
        loaded_run: RunSettings, loaded_ui: UIState
    ) -> tuple[RunSettings, UIState]:
        """Return the invalid settings regardless of widget defaults."""
        del loaded_run, loaded_ui
        return invalid_settings, UIState()

    monkeypatch.setattr(ui_settings, "get_all_settings", fake_get_all_settings)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    app = AppTest.from_file(str(app_path), default_timeout=60)
    app.run()
    _find_radio(app, "Upload files or select from examples").set_value("Use examples")
    app.run()
    solve_buttons = [button for button in app.button if button.label == "Solve"]
    solve_buttons[0].click()
    app.run(timeout=60)
    assert not app.exception
    errors = [str(element.value) for element in app.error]
    assert "A configuration error occurred:" in errors
    texts = [str(element.value) for element in app.text]
    assert any(expected_fragment in item for item in texts)
    assert not list(app_cwd.glob("GALLOP_results/*/*.zip"))


def test_app_reports_native_cuda_oom_error_without_propagating(
    repo_root: Path,
    app_cwd: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A native torch.cuda.OutOfMemoryError displays the GPU memory guidance."""
    app_path = _prepare_app_environment(repo_root, monkeypatch, tmp_path)

    def failing_minimise(*args: Any, **kwargs: Any) -> Any:
        """Raise a native CUDA out-of-memory error."""
        del args, kwargs
        raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate")

    recorded_errors: list[str] = []
    recorded_writes: list[str] = []
    original_error = st.error
    original_write = st.write

    def capture_error(error_message: str, *args: Any, **kwargs: Any) -> Any:
        """Record an error message before rendering it."""
        recorded_errors.append(str(error_message))
        return original_error(error_message, *args, **kwargs)

    def capture_write(*args: Any) -> Any:
        """Record written guidance text before rendering it."""
        recorded_writes.append(" ".join(str(arg) for arg in args))
        return original_write(*args)

    monkeypatch.setattr(st, "error", capture_error)
    monkeypatch.setattr(st, "write", capture_write)
    monkeypatch.setattr(optim.local, "minimise", failing_minimise)
    app = AppTest.from_file(str(app_path), default_timeout=60)
    app.run()
    _set_example_tiny_configuration(app)
    solve_buttons = [button for button in app.button if button.label == "Solve"]
    solve_buttons[0].click()
    app.run(timeout=60)
    assert not app.exception
    assert "GPU memory error! Reset GALLOP, then:" in recorded_errors
    assert any("Try reducing number of particles" in item for item in recorded_writes)
    assert "CUDA out of memory. Tried to allocate" in [
        str(element.value) for element in app.text
    ]
    assert not list(app_cwd.glob("GALLOP_results/*/*.zip"))


@pytest.mark.parametrize(
    ("message", "expected_error"),
    [
        ("out of memory", "GPU memory error! Reset GALLOP, then:"),
        ("unexpected failure", "An unknown error occurred:"),
    ],
)
def test_app_reports_learning_rate_search_errors_without_propagating(
    repo_root: Path,
    app_cwd: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    message: str,
    expected_error: str,
) -> None:
    """Runtime errors from the learning-rate search are displayed and skip archive output."""
    app_path = _prepare_app_environment(repo_root, monkeypatch, tmp_path)

    def failing_find_learning_rate(*args: Any, **kwargs: Any) -> Any:
        """Raise the configured runtime failure."""
        del args, kwargs
        raise RuntimeError(message)

    recorded_errors: list[str] = []
    original_error = st.error

    def capture_error(error_message: str, *args: Any, **kwargs: Any) -> Any:
        """Record an error message before rendering it."""
        recorded_errors.append(str(error_message))
        return original_error(error_message, *args, **kwargs)

    monkeypatch.setattr(st, "error", capture_error)
    monkeypatch.setattr(optim.local, "find_learning_rate", failing_find_learning_rate)
    app = AppTest.from_file(str(app_path), default_timeout=60)
    app.run()
    _set_example_tiny_configuration(app)
    _find_checkbox(app, "Find learning rate").set_value(True)
    app.run()
    assert not app.exception
    solve_buttons = [button for button in app.button if button.label == "Solve"]
    solve_buttons[0].click()
    app.run(timeout=60)
    assert not app.exception
    assert expected_error in recorded_errors
    assert message in [str(element.value) for element in app.text]
    assert not list(app_cwd.glob("GALLOP_results/*/*.zip"))


def test_app_reports_configuration_value_errors_without_propagating(
    repo_root: Path,
    app_cwd: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Value errors raised by the runner display configuration guidance instead of crashing."""
    app_path = _prepare_app_environment(repo_root, monkeypatch, tmp_path)
    message = "particle split must be positive"

    def failing_minimise(*args: Any, **kwargs: Any) -> Any:
        """Raise a configuration value error."""
        del args, kwargs
        raise ValueError(message)

    recorded_errors: list[str] = []
    original_error = st.error

    def capture_error(error_message: str, *args: Any, **kwargs: Any) -> Any:
        """Record an error message before rendering it."""
        recorded_errors.append(str(error_message))
        return original_error(error_message, *args, **kwargs)

    monkeypatch.setattr(st, "error", capture_error)
    monkeypatch.setattr(optim.local, "minimise", failing_minimise)
    app = AppTest.from_file(str(app_path), default_timeout=60)
    app.run()
    _set_example_tiny_configuration(app)
    solve_buttons = [button for button in app.button if button.label == "Solve"]
    solve_buttons[0].click()
    app.run(timeout=60)
    assert not app.exception
    assert "A configuration error occurred:" in recorded_errors
    assert message in [str(element.value) for element in app.text]
    assert not list(app_cwd.glob("GALLOP_results/*/*.zip"))


@pytest.mark.parametrize(
    ("message", "expected_error", "expected_guidance"),
    [
        (
            "CUDA out of memory",
            "GPU memory error! Reset GALLOP, then:",
            "Try reducing number of particles",
        ),
        ("unexpected failure", "An unknown error occurred:", None),
    ],
)
def test_app_reports_minimiser_runtime_errors_without_propagating(
    repo_root: Path,
    app_cwd: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    message: str,
    expected_error: str,
    expected_guidance: str | None,
) -> None:
    """Runtime errors from the local optimiser are displayed as Streamlit errors."""
    app_path = _prepare_app_environment(repo_root, monkeypatch, tmp_path)

    def failing_minimise(*args: Any, **kwargs: Any) -> Any:
        """Raise the configured runtime failure."""
        del args, kwargs
        raise RuntimeError(message)

    recorded_errors: list[str] = []
    recorded_writes: list[str] = []
    original_error = st.error

    def capture_error(error_message: str, *args: Any, **kwargs: Any) -> Any:
        """Record an error message before rendering it."""
        recorded_errors.append(str(error_message))
        return original_error(error_message, *args, **kwargs)

    def capture_write(*args: Any) -> Any:
        """Record written guidance text before rendering it."""
        recorded_writes.append(" ".join(str(arg) for arg in args))
        return original_write(*args)

    original_write = st.write
    monkeypatch.setattr(st, "error", capture_error)
    monkeypatch.setattr(st, "write", capture_write)
    monkeypatch.setattr(optim.local, "minimise", failing_minimise)
    app = AppTest.from_file(str(app_path), default_timeout=60)
    app.run()
    _set_example_tiny_configuration(app)
    solve_buttons = [button for button in app.button if button.label == "Solve"]
    solve_buttons[0].click()
    app.run(timeout=60)
    assert not app.exception
    assert expected_error in recorded_errors
    if expected_guidance is not None:
        assert any(expected_guidance in item for item in recorded_writes)
    text_messages = [str(element.value) for element in app.text]
    assert message in text_messages
    assert not list(app_cwd.glob("GALLOP_results/*/*.zip"))


def test_app_skips_multi_gpu_backend_when_device_count_is_zero(
    repo_root: Path,
    app_cwd: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A configured multi-GPU split is ignored when CUDA reports zero devices."""
    app_path = _prepare_app_environment(repo_root, monkeypatch, tmp_path)
    multi_settings = RunSettings(
        run={
            "n_GALLOP_runs": 1,
            "n_GALLOP_iters": 1,
            "device": "multi",
            "particle_division": [(0, 100.0)],
        },
        optimiser={
            "n_LO_iters": 100,
            "n_cooldown": 2,
            "find_lr": False,
            "optim": "Adam",
            "loss": "sum",
            "learning_rate_schedule": "1cycle",
        },
        pso={
            "n_swarms": 1,
            "swarm_size": 1,
            "global_update": False,
            "randomise_worst": False,
            "inertia_type": "ranked",
        },
        backend={
            "geometry_backend": "reference",
            "intensities_backend": "reference",
            "allow_compile": False,
        },
    )

    def fake_get_all_settings(
        loaded_run: RunSettings, loaded_ui: UIState
    ) -> tuple[RunSettings, UIState]:
        """Return the configured multi-device settings regardless of widget defaults."""
        del loaded_run
        return multi_settings, loaded_ui

    def fake_device_count() -> int:
        """Report zero available CUDA devices."""
        return 0

    multi_calls: list[Any] = []
    pool_calls: list[Any] = []
    minimise_calls: list[dict[str, Any]] = []

    class GuardMultiGpu:
        """Fail if the multi-GPU backend is constructed."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            """Record and reject a multi-GPU backend construction."""
            del args, kwargs
            multi_calls.append(True)
            raise AssertionError("multi-GPU backend should be skipped")

    class GuardContext:
        """Fail if a multiprocessing pool is requested for the run."""

        def Pool(self, processes: int) -> Any:
            """Record and reject pool creation."""
            del processes
            pool_calls.append(True)
            raise AssertionError("multiprocessing pool should not be created")

    def guard_get_context(method: str) -> Any:
        """Return the pool guard context for any spawn request."""
        del method
        return GuardContext()

    def fake_minimise(struct: Any, **kwargs: Any) -> Any:
        """Record the local-minimiser call and stop the run with a sentinel error."""
        del struct
        assert active_run_cache("static") is not None
        minimise_calls.append(kwargs)
        raise RuntimeError("stop after local minimiser entry")

    monkeypatch.setattr(ui_settings, "get_all_settings", fake_get_all_settings)
    monkeypatch.setattr(torch.cuda, "device_count", fake_device_count)
    monkeypatch.setattr(runner_module, "MultiGpuBackend", GuardMultiGpu)
    monkeypatch.setattr(runner_module.mp, "get_context", guard_get_context)
    monkeypatch.setattr(optim.local, "minimise", fake_minimise)
    app = AppTest.from_file(str(app_path), default_timeout=60)
    app.run()
    _find_radio(app, "Upload files or select from examples").set_value("Use examples")
    app.run()
    assert not app.exception
    solve_buttons = [button for button in app.button if button.label == "Solve"]
    solve_buttons[0].click()
    app.run(timeout=60)
    assert not app.exception
    assert multi_calls == []
    assert pool_calls == []
    assert len(minimise_calls) == 1
    assert minimise_calls[0]["settings"].device == "multi"
    assert minimise_calls[0]["device"] == torch.device("cpu")
    assert not list(app_cwd.glob("GALLOP_results/*/*.zip"))
