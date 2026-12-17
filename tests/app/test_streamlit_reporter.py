"""Streamlit Reporter learning-rate plot and progress-hook tests."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from types import SimpleNamespace
from zipfile import ZipFile

from gallop.api.metadata import FALLBACK_NOTE_SEPARATOR
from gallop.api.runner import LearningRateSearch, ProgressUpdate
from gallop.config import RunSettings, UIState
from gallop.result import RunResult

pytest.importorskip("streamlit")

from gallop.app.streamlit import reporter as reporter_module  # noqa: E402
from gallop.app.streamlit.reporter import StreamlitReporter  # noqa: E402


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


class _FakePlaceholder:
    """Streamlit placeholder stand-in recording text and created columns."""

    def __init__(self) -> None:
        """Create an empty placeholder record."""
        self.texts: list[str] = []
        self.columns_specs: list[list[int]] = []

    def __enter__(self) -> _FakePlaceholder:
        """Enter the placeholder context."""
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        """Exit the placeholder context without suppressing exceptions."""
        del exc_type, exc, tb
        return None

    def text(self, value: str) -> None:
        """Record a placeholder status line."""
        self.texts.append(value)

    def columns(self, spec: list[int]) -> tuple[_NoopColumn, _NoopColumn]:
        """Record a column split request and return inert columns."""
        self.columns_specs.append(spec)
        return _NoopColumn(), _NoopColumn()


@pytest.mark.parametrize(
    ("find_lr_auto_mult", "initial_mult", "expected_mult"),
    [(True, 0.5, 0.75), (False, 0.5, 0.5)],
)
def test_learning_rate_plots_and_updates_learning_rate_and_mult(
    monkeypatch: pytest.MonkeyPatch,
    find_lr_auto_mult: bool,
    initial_mult: float,
    expected_mult: float,
) -> None:
    """A successful sweep updates the learning rate and only updates mult when automatic."""
    writes: list[str] = []
    plotted: list[object] = []
    errors: list[str] = []
    axes = [Mock(), Mock()]

    def fake_columns(spec: object) -> tuple[_NoopColumn, _NoopColumn]:
        """Return inert column contexts."""
        del spec
        return _NoopColumn(), _NoopColumn()

    def fake_make_callback() -> object:
        """Return an inert progress callback factory result."""

        def callback(iteration: int, total: int, value: float) -> None:
            """Accept progress updates without rendering."""
            del iteration, total, value

        return callback

    def fake_subplots(*args: Any, **kwargs: Any) -> tuple[object, list[Mock]]:
        """Return a mock figure and two mock axes."""
        del args, kwargs
        return Mock(), axes

    def record_write(*args: Any) -> None:
        """Capture diagnostic text written by the learning-rate plot."""
        writes.append(" ".join(str(arg) for arg in args))

    monkeypatch.setattr(reporter_module.st, "columns", fake_columns)
    monkeypatch.setattr(
        reporter_module, "make_local_progress_callback", fake_make_callback
    )
    monkeypatch.setattr(reporter_module.plt, "subplots", fake_subplots)
    monkeypatch.setattr(reporter_module.st, "expander", _noop_context)
    monkeypatch.setattr(reporter_module.st, "write", record_write)
    monkeypatch.setattr(reporter_module.st, "warning", errors.append)
    monkeypatch.setattr(
        reporter_module.st, "pyplot", lambda figure: plotted.append(figure)
    )
    run_settings = RunSettings(
        optimiser={
            "find_lr": True,
            "find_lr_auto_mult": find_lr_auto_mult,
            "mult": initial_mult,
        }
    )
    reporter = StreamlitReporter(run_settings, UIState())
    reporter.prepare_learning_rate()
    reporter.learning_rate(
        LearningRateSearch(
            trial_values=np.array([-2.0, -1.0, 0.0]),
            losses=np.array([10.0, 5.0, 2.0]),
            multiplication_factor=0.75,
            learning_rate=0.03,
        )
    )
    assert run_settings.optimiser.lr == 0.03
    assert run_settings.optimiser.mult == expected_mult
    assert errors == []
    assert len(plotted) == 1
    assert axes[0].plot.call_count == 1
    assert axes[1].plot.call_count == 5
    assert any("Learning rate:" in item for item in writes)
    assert any("Mult:" in item for item in writes) is find_lr_auto_mult


def test_prepare_learning_rate_skips_when_search_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No learning-rate widgets are created when the search is disabled."""
    columns_calls: list[object] = []

    def fake_columns(spec: object) -> tuple[_NoopColumn, _NoopColumn]:
        """Record any column creation attempt."""
        columns_calls.append(spec)
        return _NoopColumn(), _NoopColumn()

    monkeypatch.setattr(reporter_module.st, "columns", fake_columns)
    reporter = StreamlitReporter(RunSettings(optimiser={"find_lr": False}), UIState())
    reporter.prepare_learning_rate()
    assert columns_calls == []


def test_local_progress_forwards_to_active_callback_and_reports_warnings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Local progress samples reach the active callback and warnings use Streamlit."""
    samples: list[tuple[int, int, float]] = []
    warnings: list[str] = []

    def fake_make_callback() -> Any:
        """Return a recorder callback for local progress samples."""

        def callback(iteration: int, total: int, value: float) -> None:
            """Record one progress sample."""
            samples.append((iteration, total, value))

        return callback

    monkeypatch.setattr(
        reporter_module, "make_local_progress_callback", fake_make_callback
    )
    monkeypatch.setattr(reporter_module.st, "warning", warnings.append)
    reporter = StreamlitReporter(RunSettings(optimiser={"find_lr": True}), UIState())
    reporter.prepare_learning_rate()
    reporter.local_progress(2, 10, 1.5)
    reporter.warn("check this warning")
    assert samples == [(2, 10, 1.5)]
    assert warnings == ["check this warning"]


def _install_reporter_widgets(
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Any]:
    """Patch Streamlit placeholders and widget containers for reporter tests."""
    captured: dict[str, Any] = {
        "placeholders": [],
        "writes": [],
        "tables": [],
        "warnings": [],
        "markdown": [],
        "samples": [],
        "plot_calls": [],
    }

    def fake_empty() -> _FakePlaceholder:
        """Create and record one placeholder."""
        placeholder = _FakePlaceholder()
        captured["placeholders"].append(placeholder)
        return placeholder

    def fake_tabs(labels: list[str]) -> tuple[Any, Any, Any]:
        """Record requested tab labels and return three inert contexts."""
        captured["tabs"] = list(labels)
        return _noop_context(), _noop_context(), _noop_context()

    def fake_make_callback() -> Any:
        """Return a recorder local-progress callback."""

        def callback(iteration: int, total: int, value: float) -> None:
            """Record one local-progress sample."""
            captured["samples"].append((iteration, total, value))

        return callback

    def record_plot(kind: str) -> Any:
        """Build a plot stub recording calls for the named plot kind."""

        def plot(*args: Any, **kwargs: Any) -> None:
            """Record one plot call."""
            del args, kwargs
            captured["plot_calls"].append(kind)

        return plot

    monkeypatch.setattr(reporter_module.st, "empty", fake_empty)
    monkeypatch.setattr(reporter_module.st, "tabs", fake_tabs)
    monkeypatch.setattr(
        reporter_module.st, "write", lambda *args: captured["writes"].append(args)
    )
    monkeypatch.setattr(
        reporter_module.st, "table", lambda frame: captured["tables"].append(frame)
    )
    monkeypatch.setattr(
        reporter_module.st,
        "warning",
        lambda message: captured["warnings"].append(message),
    )
    monkeypatch.setattr(
        reporter_module.st,
        "markdown",
        lambda message, **kwargs: captured["markdown"].append((message, kwargs)),
    )
    monkeypatch.setattr(
        reporter_module, "make_local_progress_callback", fake_make_callback
    )
    monkeypatch.setattr(reporter_module.plots, "plot_swarms", record_plot("swarms"))
    monkeypatch.setattr(
        reporter_module.plots, "plot_structure", record_plot("structure")
    )
    monkeypatch.setattr(reporter_module.plots, "plot_profile", record_plot("profile"))
    return captured


def _sample_result(
    iteration: int = 0,
    fallback_note: str | list[str] | None = None,
) -> RunResult:
    """Build a minimal typed result for reporter finish assertions."""
    metadata: dict[str, Any] = (
        {} if fallback_note is None else {"fallback_note": fallback_note}
    )
    return RunResult(
        external=np.zeros((1, 1), dtype=np.float32),
        internal=np.zeros((1, 1), dtype=np.float32),
        chisqd=np.array([2.5], dtype=np.float32),
        iteration=iteration,
        metadata=metadata,
    )


def test_progress_begin_finish_tracks_placeholders_cif_and_fallback_dedupe(
    monkeypatch: pytest.MonkeyPatch, app_cwd: Path
) -> None:
    """Reporter lifecycle creates placeholders once per run and dedupes fallback warnings."""
    captured = _install_reporter_widgets(monkeypatch)
    saved_settings: list[str] = []
    monkeypatch.setattr(
        reporter_module,
        "save_settings_document",
        lambda path, run_settings, ui_state: saved_settings.append(str(path)),
    )
    monkeypatch.setattr(
        reporter_module.files,
        "get_zipname",
        lambda structure, run_settings, run_index: (
            "GALLOP_results/test.zip",
            "test.zip",
        ),
    )
    download_calls: list[tuple[Any, ...]] = []
    monkeypatch.setattr(
        reporter_module.files,
        "get_download_link",
        lambda *args: download_calls.append(args),
    )
    cif_path = app_cwd / "result_chisqd_1.cif"
    cif_path.write_text("cif", encoding="utf-8")
    cif_calls: list[tuple[int, int]] = []

    def fake_cif(
        structure: Any,
        result: RunResult,
        start_time: float,
        n_reflections: int,
    ) -> Path:
        """Record the CIF write request and return the explicit archive path."""
        del structure, start_time, n_reflections
        cif_calls.append((result.iteration, result.chisqd.shape[0]))
        return cif_path

    monkeypatch.setattr(reporter_module, "write_best_result_cif", fake_cif)
    reporter = StreamlitReporter(RunSettings(optimiser={"find_lr": False}), UIState())
    runner = SimpleNamespace(
        structure=SimpleNamespace(name="TestStructure"),
        use_multi_gpu=False,
        n_reflections=2,
    )
    reporter.attach_runner(runner)  # type: ignore[arg-type]
    begin = ProgressUpdate(
        run_index=0,
        total_runs=2,
        iteration=0,
        total_iterations=2,
        message="Run 1 of 2, GALLOP iteration 1 of 2",
    )
    reporter.progress(begin)
    assert len(captured["placeholders"]) == 4
    assert captured["placeholders"][1].texts == ["GALLOP iteration 1"]
    assert saved_settings == [str(app_cwd / "TestStructure_GALLOP_Settings.json")]
    reporter.local_progress(1, 10, 0.5)
    assert captured["samples"] == [(1, 10, 0.5)]
    finish = ProgressUpdate(
        run_index=0,
        total_runs=2,
        iteration=0,
        total_iterations=2,
        message="Run 1 of 2, GALLOP iteration 1 of 2",
        result=_sample_result(fallback_note="worker fallback note"),
        elapsed_seconds=6.0,
    )
    reporter.progress(finish)
    assert captured["plot_calls"] == ["swarms", "structure", "profile"]
    assert cif_calls == [(0, 1)]
    assert download_calls and download_calls[0][-1] == [str(cif_path)]
    assert captured["warnings"] == ["worker fallback note"]
    assert len(captured["tables"]) == 1
    # Repeating the same fallback note does not display another warning.
    reporter.progress(finish)
    assert captured["warnings"] == ["worker fallback note"]
    assert len(captured["tables"]) == 2
    changed = ProgressUpdate(
        run_index=0,
        total_runs=2,
        iteration=0,
        total_iterations=2,
        message="Run 1 of 2, GALLOP iteration 1 of 2",
        result=_sample_result(fallback_note="another fallback note"),
        elapsed_seconds=12.0,
    )
    reporter.progress(changed)
    assert captured["warnings"] == ["worker fallback note", "another fallback note"]
    # A new run creates a fresh set of placeholders and saves settings only once.
    reporter.progress(
        ProgressUpdate(
            run_index=1,
            total_runs=2,
            iteration=0,
            total_iterations=2,
            message="Run 2 of 2, GALLOP iteration 1 of 2",
        )
    )
    assert len(captured["placeholders"]) == 8
    assert saved_settings == [str(app_cwd / "TestStructure_GALLOP_Settings.json")]
    assert captured["placeholders"][5].texts == ["GALLOP iteration 1"]


@pytest.mark.parametrize(
    "fallback_payload",
    [
        FALLBACK_NOTE_SEPARATOR.join(["first note", "second note"]),
        ["first note", "second note"],
    ],
)
def test_progress_finish_renders_each_fallback_note_as_separate_warning(
    monkeypatch: pytest.MonkeyPatch,
    app_cwd: Path,
    fallback_payload: str | list[str],
) -> None:
    """Joined or list fallback notes each render as their own warning once."""
    captured = _install_reporter_widgets(monkeypatch)
    monkeypatch.setattr(reporter_module, "save_settings_document", lambda *args: None)
    monkeypatch.setattr(
        reporter_module.files,
        "get_zipname",
        lambda structure, run_settings, run_index: (
            "GALLOP_results/test.zip",
            "test.zip",
        ),
    )
    monkeypatch.setattr(reporter_module.files, "get_download_link", lambda *args: None)
    cif_path = app_cwd / "result_chisqd_1.cif"

    def fake_cif(
        structure: Any,
        result: RunResult,
        start_time: float,
        n_reflections: int,
    ) -> Path:
        """Write the result CIF and return its explicit path."""
        del structure, result, start_time, n_reflections
        cif_path.write_text("cif", encoding="utf-8")
        return cif_path

    monkeypatch.setattr(reporter_module, "write_best_result_cif", fake_cif)
    reporter = StreamlitReporter(RunSettings(optimiser={"find_lr": False}), UIState())
    runner = SimpleNamespace(
        structure=SimpleNamespace(name="TestStructure"),
        use_multi_gpu=False,
        n_reflections=2,
    )
    reporter.attach_runner(runner)  # type: ignore[arg-type]
    reporter.progress(
        ProgressUpdate(
            run_index=0,
            total_runs=1,
            iteration=0,
            total_iterations=1,
            message="Run 1 of 1, GALLOP iteration 1 of 1",
        )
    )
    finish = ProgressUpdate(
        run_index=0,
        total_runs=1,
        iteration=0,
        total_iterations=1,
        message="Run 1 of 1, GALLOP iteration 1 of 1",
        result=_sample_result(fallback_note=fallback_payload),
        elapsed_seconds=1.0,
    )
    reporter.progress(finish)
    assert captured["warnings"] == ["first note", "second note"]
    reporter.progress(finish)
    assert captured["warnings"] == ["first note", "second note"]


def test_progress_finish_archives_explicit_cif_and_animation_html(
    monkeypatch: pytest.MonkeyPatch, app_cwd: Path
) -> None:
    """Finishing an animated run archives its explicit CIF and animation HTML."""
    captured = _install_reporter_widgets(monkeypatch)

    def fake_structure_plot(
        result: RunResult, structure: Any, ui_state: UIState, iteration: int
    ) -> None:
        """Emulate animation plotting by writing the expected iteration HTML file."""
        del result, structure, ui_state
        (app_cwd / f"plot_iter_{iteration + 1}_both_anim.html").write_text(
            "anim", encoding="utf-8"
        )

    monkeypatch.setattr(reporter_module.plots, "plot_structure", fake_structure_plot)
    cif_path = app_cwd / "result_chisqd_1.cif"

    def fake_cif(
        structure: Any,
        result: RunResult,
        start_time: float,
        n_reflections: int,
    ) -> Path:
        """Write the explicit result CIF and return its path."""
        del structure, result, start_time, n_reflections
        cif_path.write_text("cif", encoding="utf-8")
        return cif_path

    monkeypatch.setattr(reporter_module, "write_best_result_cif", fake_cif)
    reporter = StreamlitReporter(
        RunSettings(optimiser={"find_lr": False}),
        UIState(animate_structure=True),
    )
    runner = SimpleNamespace(
        structure=SimpleNamespace(name="AnimatedStructure"),
        use_multi_gpu=False,
        n_reflections=2,
    )
    reporter.attach_runner(runner)  # type: ignore[arg-type]
    reporter.progress(
        ProgressUpdate(
            run_index=0,
            total_runs=1,
            iteration=0,
            total_iterations=1,
            message="Run 1 of 1, GALLOP iteration 1 of 1",
        )
    )
    reporter.progress(
        ProgressUpdate(
            run_index=0,
            total_runs=1,
            iteration=0,
            total_iterations=1,
            message="Run 1 of 1, GALLOP iteration 1 of 1",
            result=_sample_result(),
            elapsed_seconds=1.0,
        )
    )
    archives = list((app_cwd / "GALLOP_results").glob("*/*.zip"))
    assert len(archives) == 1
    with ZipFile(archives[0]) as archive:
        names = set(archive.namelist())
    assert "AnimatedStructure_GALLOP_Settings.json" in names
    assert "result_chisqd_1.cif" in names
    assert "plot_iter_1_both_anim.html" in names
    assert not cif_path.exists()
    assert not (app_cwd / "plot_iter_1_both_anim.html").exists()
    assert any(
        "data:file/zip;base64," in str(message)
        for message, _kwargs in captured["markdown"]
    )
