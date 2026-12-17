"""Solved-result archive browser tests."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("streamlit")

from gallop.app.streamlit import results  # noqa: E402


pytestmark = pytest.mark.ui


@contextmanager
def _noop_context(*args: Any, **kwargs: Any) -> Iterator[None]:
    """Act as a Streamlit expander context without rendering."""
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


def test_browse_solved_zips_reports_missing_results_directory(
    monkeypatch: pytest.MonkeyPatch, app_cwd: Path
) -> None:
    """Without a GALLOP_results directory the browser shows a single message."""
    del app_cwd
    sidebar_markdown: list[str] = []
    sidebar_writes: list[str] = []
    monkeypatch.setattr(
        results.st.sidebar,
        "markdown",
        lambda message: sidebar_markdown.append(message),
    )
    monkeypatch.setattr(
        results.st.sidebar,
        "write",
        lambda message: sidebar_writes.append(message),
    )
    results.browse_solved_zips()
    assert sidebar_markdown == ["**Files**"]
    assert sidebar_writes == ["No results directory found!"]


def test_browse_solved_zips_groups_dates_and_lists_newest_zips_first(
    monkeypatch: pytest.MonkeyPatch, app_cwd: Path
) -> None:
    """Dates are grouped descending by month, and zips render newest first with anchors."""
    old_dir = app_cwd / "GALLOP_results" / "2025-Dec-31"
    new_dir = app_cwd / "GALLOP_results" / "2026-Jan-02"
    old_dir.mkdir(parents=True)
    new_dir.mkdir(parents=True)
    old_zip = old_dir / "old.zip"
    new_zip = old_dir / "new.zip"
    only_zip = new_dir / "only.zip"
    for archive, content in ((old_zip, b"old"), (new_zip, b"new"), (only_zip, b"only")):
        archive.write_bytes(content)
    os.utime(old_zip, (1000, 1000))
    os.utime(new_zip, (2000, 2000))
    os.utime(only_zip, (3000, 3000))

    sidebar_expanders: list[str] = []
    content_expanders: list[str] = []
    anchors: list[str] = []
    times: list[str] = []
    sidebar_markdown: list[str] = []
    sidebar_writes: list[str] = []

    def record_sidebar_expander(label: str, expanded: bool = False) -> Any:
        """Record a sidebar month grouping expander."""
        del expanded
        sidebar_expanders.append(label)
        return _noop_context()

    def record_expander(label: str, expanded: bool = False) -> Any:
        """Record a selected date expander."""
        del expanded
        content_expanders.append(label)
        return _noop_context()

    def fake_columns(*args: Any) -> tuple[_NoopColumn, _NoopColumn]:
        """Return two reusable columns for each archive row."""
        del args
        return _NoopColumn(), _NoopColumn()

    def fake_checkbox(label: str, value: bool = False, key: str = "") -> bool:
        """Select every rendered date checkbox."""
        del label, value, key
        return True

    def record_markdown(message: str, **kwargs: Any) -> None:
        """Capture rendered download anchors."""
        del kwargs
        anchors.append(message)

    def record_write(message: str) -> None:
        """Capture rendered archive times."""
        times.append(message)

    monkeypatch.setattr(
        results.st.sidebar, "markdown", lambda message: sidebar_markdown.append(message)
    )
    monkeypatch.setattr(
        results.st.sidebar, "write", lambda message: sidebar_writes.append(message)
    )
    monkeypatch.setattr(results.st.sidebar, "expander", record_sidebar_expander)
    monkeypatch.setattr(results.st, "expander", record_expander)
    monkeypatch.setattr(results.st, "columns", fake_columns)
    monkeypatch.setattr(results.st, "checkbox", fake_checkbox)
    monkeypatch.setattr(results.st, "markdown", record_markdown)
    monkeypatch.setattr(results.st, "write", record_write)

    results.browse_solved_zips()

    assert sidebar_markdown == ["**Files**"]
    assert sidebar_writes == ["Show results from:"]
    assert sidebar_expanders == ["2026-Jan", "2025-Dec"]
    assert content_expanders == ["2026-Jan-02", "2025-Dec-31"]
    assert len(anchors) == 3
    assert all("data:file/zip;base64," in anchor for anchor in anchors)
    assert "only.zip" in anchors[0]
    assert "new.zip" in anchors[1]
    assert "old.zip" in anchors[2]
    assert len(times) == 3


def test_browse_solved_zips_ignores_nonconforming_entries(
    monkeypatch: pytest.MonkeyPatch, app_cwd: Path
) -> None:
    """Non-date files and directories under GALLOP_results are silently ignored."""
    results_root = app_cwd / "GALLOP_results"
    (results_root / "not-a-date").mkdir(parents=True)
    (results_root / "stray.zip").write_bytes(b"zip")
    valid_dir = results_root / "2026-Jan-02"
    valid_dir.mkdir()
    (valid_dir / "valid.zip").write_bytes(b"valid")
    writes: list[str] = []
    content_expanders: list[str] = []
    anchors: list[str] = []
    monkeypatch.setattr(results.st.sidebar, "markdown", lambda message: None)
    monkeypatch.setattr(
        results.st.sidebar, "write", lambda message: writes.append(message)
    )
    monkeypatch.setattr(
        results.st.sidebar,
        "expander",
        lambda label, expanded=False: _noop_context(label, expanded),
    )
    monkeypatch.setattr(
        results.st,
        "expander",
        lambda label, expanded=False: (
            content_expanders.append(label) or _noop_context()
        ),
    )
    monkeypatch.setattr(
        results.st,
        "columns",
        lambda spec: (_NoopColumn(), _NoopColumn()),
    )
    monkeypatch.setattr(results.st, "checkbox", lambda label, value=False, key="": True)
    monkeypatch.setattr(
        results.st,
        "markdown",
        lambda message, **kwargs: anchors.append(message),
    )
    monkeypatch.setattr(results.st, "write", lambda message: None)
    results.browse_solved_zips()
    assert writes == ["Show results from:"]
    assert content_expanders == ["2026-Jan-02"]
    assert len(anchors) == 1
    assert "valid.zip" in anchors[0]
