"""Pure UI settings-option and typed-settings merge tests."""

from __future__ import annotations

import pytest

from gallop.config import RunSettings, UIState

pytest.importorskip("streamlit")

from gallop.app.streamlit import files, settings as ui_settings  # noqa: E402


pytestmark = pytest.mark.ui


def test_ui_warning_uses_streamlit_single_message_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unknown loaded options call Streamlit's warning with one formatted message."""
    captured: list[str] = []
    monkeypatch.setattr(
        ui_settings.st, "warning", lambda message: captured.append(message)
    )
    options = ui_settings.get_options("DiffGrad", ["Adam", "Yogi"])
    assert options[0] == "DiffGrad"
    assert captured == ["Unknown option loaded from settings file: DiffGrad"]


def test_settings_labels_cover_all_typed_fields() -> None:
    """The settings-import selection list includes every section and UI field."""
    assert set(files.settings_labels) >= set(files._FIELD_SECTIONS)
    assert set(files.settings_labels) >= set(UIState.model_fields)


def test_apply_selected_settings_copies_new_typed_fields() -> None:
    """Selected fields from uploaded settings update new section fields and UI state."""
    current_run = RunSettings()
    current_ui = UIState()
    uploaded_run = RunSettings(
        run={"n_GALLOP_runs": 2},
        structure={"temperature": 150.0},
        pso={"pso_perm": True},
        backend={"triton_block_s": 64},
    )
    uploaded_ui = UIState(animate_structure=True)
    selection = [
        "n_GALLOP_runs",
        "temperature",
        "pso_perm",
        "triton_block_s",
        "animate_structure",
    ]
    merged_run, merged_ui = files.apply_selected_settings(
        current_run, current_ui, uploaded_run, uploaded_ui, selection
    )
    assert merged_run.run.n_GALLOP_runs == 2
    assert merged_run.structure.temperature == 150.0
    assert merged_run.pso.pso_perm is True
    assert merged_run.backend.triton_block_s == 64
    assert merged_ui.animate_structure is True
