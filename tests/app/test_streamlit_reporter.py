"""Streamlit Reporter learning-rate plot and progress-hook tests."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from gallop.api.runner import LearningRateSearch
from gallop.config import RunSettings, UIState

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
