"""Structure plotting CIF filtering tests."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import gemmi
import numpy as np
import pytest

from gallop.config import RunSettings, UIState

pytest.importorskip("streamlit")

from gallop.app.streamlit import plots  # noqa: E402

pytestmark = pytest.mark.ui


class _FakeView:
    """Minimal py3Dmol view recording model additions and rendering a script wrapper."""

    def __init__(self) -> None:
        """Initialise the recorded model list."""
        self.models: list[tuple[str, str, dict[str, Any]]] = []

    def addModel(self, model: str, fmt: str, options: dict[str, Any]) -> None:
        """Record one added model string and its format/options."""
        self.models.append((model, fmt, options))

    def setStyle(self, style: dict[str, Any]) -> None:
        """Accept a rendering style."""
        del style

    def addUnitCell(self) -> None:
        """Accept a unit-cell overlay request."""

    def zoomTo(self) -> None:
        """Accept a zoom request."""

    def render(self) -> None:
        """Accept a render request."""

    def js(self) -> Any:
        """Return script wrapper attributes around the recorded models."""
        return SimpleNamespace(startjs="<script>", endjs="</script>")


def _install_plot_stubs(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[_FakeView, list[str], list[str]]:
    """Patch py3Dmol and Streamlit output for structure-plot assertions."""
    view = _FakeView()
    html_calls: list[str] = []
    writes: list[str] = []

    def fake_view() -> _FakeView:
        """Return the shared fake py3Dmol view."""
        return view

    def record_html(html: str, **kwargs: Any) -> None:
        """Capture rendered HTML and its sizing options."""
        del kwargs
        html_calls.append(html)

    def record_write(*args: Any) -> None:
        """Capture status text written by plot helpers."""
        writes.append(" ".join(str(arg) for arg in args))

    monkeypatch.setattr(plots.py3Dmol, "view", fake_view)
    monkeypatch.setattr(plots.st.components.v1, "html", record_html)
    monkeypatch.setattr(plots.st, "write", record_write)
    return view, html_calls, writes


CIF_TEXT = (
    "data_structure\n"
    "_cell_length_a 5.0\n"
    "_diffrn_radiation_wavelength 1.5418\n"
    "loop_\n"
    "_atom_site_type_symbol\n"
    "_atom_site_label\n"
    "_atom_site_fract_x\n"
    "_atom_site_fract_y\n"
    "_atom_site_fract_z\n"
    "C C1 0.1 0.2 0.3\n"
    "\n"
    "   \n"
    "H H1 0.4 0.5 0.6\n"
    "O O1 0.7 0.8 0.9\n"
)

REORDERED_ATOM_SITE_CIF_TEXT = (
    "data_structure\n"
    "loop_\n"
    "_atom_site_label\n"
    "_atom_site_fract_x\n"
    "_atom_site_type_symbol\n"
    "C1 0.1 C\n"
    "H1 0.4 H\n"
    "O1 0.7 O\n"
)

ONLY_HYDROGEN_ATOM_SITE_CIF_TEXT = (
    "data_structure\n"
    "_cell_length_a 5.0\n"
    "loop_\n"
    "_atom_site_type_symbol\n"
    "_atom_site_label\n"
    "_atom_site_fract_x\n"
    "_atom_site_fract_y\n"
    "_atom_site_fract_z\n"
    "H H1 0.4 0.5 0.6\n"
    "H H2 0.1 0.2 0.3\n"
)


def test_filter_structure_cif_handles_blank_and_non_atom_records() -> None:
    """Blank lines and non-atom records do not break hydrogen filtering."""
    filtered = plots.filter_structure_cif(CIF_TEXT, hide_H=True)
    document = gemmi.cif.read_string(filtered)
    block = document.sole_block()
    site_types = [
        gemmi.cif.as_string(value).strip()
        for value in block.find_values("_atom_site_type_symbol")
    ]
    assert site_types == ["C", "O"]
    assert block.find_pair_item("_diffrn_radiation_wavelength") is not None
    assert block.find_pair_item("_cell_length_a") is not None


def test_filter_structure_cif_keeps_hydrogens_when_hiding_is_disabled() -> None:
    """Disabling hydrogen hiding returns the CIF text unchanged."""
    assert plots.filter_structure_cif(CIF_TEXT, hide_H=False) == CIF_TEXT


def test_filter_structure_cif_handles_cif_without_atom_sites() -> None:
    """A CIF without an atom-site loop is returned without modification errors."""
    text = "data_structure\n_cell_length_a 5.0\n\n   \n"
    filtered = plots.filter_structure_cif(text, hide_H=True)
    block = gemmi.cif.read_string(filtered).sole_block()
    assert block.find_pair_item("_cell_length_a") is not None


def test_filter_structure_cif_uses_type_symbol_column_index() -> None:
    """Hydrogen filtering reads the type-symbol column when it is not first."""
    filtered = plots.filter_structure_cif(REORDERED_ATOM_SITE_CIF_TEXT, hide_H=True)
    block = gemmi.cif.read_string(filtered).sole_block()
    labels = [
        gemmi.cif.as_string(value).strip()
        for value in block.find_values("_atom_site_label")
    ]
    site_types = [
        gemmi.cif.as_string(value).strip()
        for value in block.find_values("_atom_site_type_symbol")
    ]
    assert labels == ["C1", "O1"]
    assert site_types == ["C", "O"]


def test_filter_structure_cif_handles_loop_with_only_hydrogen_rows() -> None:
    """An atom-site loop containing only hydrogens yields no remaining sites."""
    filtered = plots.filter_structure_cif(ONLY_HYDROGEN_ATOM_SITE_CIF_TEXT, hide_H=True)
    block = gemmi.cif.read_string(filtered).sole_block()
    assert list(block.find_values("_atom_site_type_symbol")) == []
    assert block.find_pair_item("_cell_length_a") is not None


def test_plot_swarms_labels_blocks_by_subswarm_and_renders_chart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Particle labels count subswarms from one while preserving the chi-squared values."""
    captured: dict[str, Any] = {}
    original_dataframe = plots.pd.DataFrame
    charts: list[Any] = []

    def fake_dataframe(data: Any = None, *args: Any, **kwargs: Any) -> Any:
        """Record the plotting frame before constructing it."""
        captured["data"] = data
        return original_dataframe(data, *args, **kwargs)

    def fake_altair_chart(chart: Any) -> None:
        """Capture the rendered Altair chart."""
        charts.append(chart)

    def noop_disable_max_rows() -> None:
        """Disable the global data-transformer side effect during the test."""

    monkeypatch.setattr(plots.pd, "DataFrame", fake_dataframe)
    monkeypatch.setattr(plots.st, "altair_chart", fake_altair_chart)
    monkeypatch.setattr(plots.st, "write", lambda *args: None)
    monkeypatch.setattr(
        plots.alt.data_transformers, "disable_max_rows", noop_disable_max_rows
    )
    chisqd = np.array([1.0, 2.0, 3.0, 4.0])
    plots.plot_swarms(chisqd, RunSettings(pso={"n_swarms": 2, "swarm_size": 2}))
    assert list(captured["data"]["chi^2"]) == [1.0, 2.0, 3.0, 4.0]
    assert list(captured["data"]["swarm"]) == [1, 1, 2, 2]
    assert len(charts) == 1


def test_plot_structure_filters_hydrogens_removes_temp_file_and_emits_js(
    monkeypatch: pytest.MonkeyPatch, app_cwd: Path
) -> None:
    """Non-animation plotting writes a temp CIF, filters H, removes the file and renders JS."""
    view, html_calls, writes = _install_plot_stubs(monkeypatch)

    def fake_write_best_result_cif(
        Crystal: Any, result: Any, *, filename_root: str = "plot"
    ) -> str:
        """Write the fixture CIF to the working directory and return its path."""
        del Crystal, result, filename_root
        path = app_cwd / "plot.cif"
        path.write_text(CIF_TEXT, encoding="utf-8")
        return str(path)

    monkeypatch.setattr(plots, "write_best_result_cif", fake_write_best_result_cif)
    plots.plot_structure(
        SimpleNamespace(iteration=0),
        SimpleNamespace(),
        UIState(animate_structure=False),
        i=0,
        hide_H=True,
    )
    assert not (app_cwd / "plot.cif").exists()
    assert len(view.models) == 1
    model_text = view.models[0][0]
    assert "H1" not in model_text
    assert "C1" in model_text
    assert len(html_calls) == 1
    assert "<script>" in html_calls[0]
    assert any("H hidden for clarity" in item for item in writes)


def test_plot_structure_animation_saves_trajectory_and_filters_last_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Animation plotting forwards interval/cifs to trajectory saving and shows the final frame."""
    view, html_calls, _ = _install_plot_stubs(monkeypatch)
    frames = [CIF_TEXT, CIF_TEXT.replace("O O1", "O O2")]
    saved: dict[str, Any] = {}

    def fake_trajectory_frames(
        Crystal: Any, result: Any, *, decimals: int
    ) -> list[str]:
        """Return the fixture CIF frames."""
        del Crystal, result, decimals
        return frames

    def fake_save_animation(
        result: Any,
        Crystal: Any,
        *,
        cifs: list[str],
        filename_root: str,
        interval: int,
    ) -> None:
        """Record the animation save arguments."""
        del result, Crystal
        saved.update(cifs=cifs, filename_root=filename_root, interval=interval)

    monkeypatch.setattr(plots, "trajectory_cif_frames", fake_trajectory_frames)
    monkeypatch.setattr(plots, "save_animation_from_trajectory", fake_save_animation)
    plots.plot_structure(
        SimpleNamespace(iteration=0),
        SimpleNamespace(),
        UIState(animate_structure=True),
        i=0,
        hide_H=True,
        interval=45,
    )
    assert saved == {"cifs": frames, "filename_root": "plot", "interval": 45}
    assert len(view.models) == 1
    model_text = view.models[0][0]
    assert "O2" in model_text
    assert "H1" not in model_text
    assert len(html_calls) == 1


def test_plot_profile_reports_unsupported_non_dash_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Profile plotting writes only the unsupported notice for non-DASH structures."""
    writes: list[str] = []
    monkeypatch.setattr(plots.st, "write", lambda message: writes.append(str(message)))
    plots.plot_profile(SimpleNamespace(source="SHELX"), SimpleNamespace(), 0)
    assert writes == ["Profile plotting is currently only supported with DASH data"]


def test_plot_profile_handles_missing_source_and_incomplete_dash_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing source and incomplete DASH fields render notices instead of crashing."""
    writes: list[str] = []
    monkeypatch.setattr(plots.st, "write", lambda message: writes.append(str(message)))
    plots.plot_profile(SimpleNamespace(source=None), SimpleNamespace(), 0)
    assert writes == ["Profile plotting is currently only supported with DASH data"]
    writes.clear()
    structure = SimpleNamespace(
        source="DASH",
        ignore_H_atoms=False,
        profile=[],
        pawley_chisq=None,
        single_crystal=True,
    )
    result = SimpleNamespace(
        best_chisqd_with_h=None,
        profile_chisqd=None,
        calculated_profile=None,
    )
    plots.plot_profile(structure, result, i=0)
    assert writes == ["Profile data is incomplete for DASH profile plotting"]


def test_plot_profile_writes_dash_statistics_and_profile_html(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DASH profile plotting writes rounded statistics, two axes and rendered profile HTML."""
    writes: list[str] = []
    html_calls: list[str] = []
    axes = [Mock(), Mock()]
    figure = Mock()

    def fake_subplots(*args: Any, **kwargs: Any) -> tuple[Any, list[Any]]:
        """Return a mock figure and two axes while recording the gridspec request."""
        del args
        captured_gridspec["gridspec_kw"] = kwargs.get("gridspec_kw")
        return figure, axes

    captured_gridspec: dict[str, Any] = {}

    def record_write(*args: Any) -> None:
        """Capture status statistics written by profile plotting."""
        writes.append(" ".join(str(arg) for arg in args))

    def record_html(html: str, **kwargs: Any) -> None:
        """Capture profile HTML and sizing options."""
        del kwargs
        html_calls.append(html)

    monkeypatch.setattr(plots.plt, "subplots", fake_subplots)
    monkeypatch.setattr(plots.mpld3, "fig_to_html", lambda fig: "<html>profile</html>")
    monkeypatch.setattr(plots.st, "write", record_write)
    monkeypatch.setattr(plots.st.components.v1, "html", record_html)
    structure = SimpleNamespace(
        source="DASH",
        ignore_H_atoms=True,
        profile=np.array([[1.0, 10.0, 1.0], [2.0, 20.0, 1.0]]),
        pawley_chisq=10.0,
    )
    result = SimpleNamespace(
        best_chisqd_with_h=1.23456,
        profile_chisqd=5.0,
        calculated_profile=np.array([9.0, 18.0]),
    )
    plots.plot_profile(structure, result, i=0)
    joined = "\n".join(writes)
    assert "Stats with H-atoms included:" in joined
    assert "1.235" in joined
    assert "5.0" in joined
    assert "0.5" in joined
    assert axes[0].plot.call_count == 2
    assert axes[1].plot.call_count == 1
    assert html_calls == ["<html>profile</html>"]
