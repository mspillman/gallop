"""Composition of all Streamlit settings sidebar panels."""

from __future__ import annotations

from gallop.app.streamlit.settings.general import general_settings
from gallop.app.streamlit.settings.local import local_settings
from gallop.app.streamlit.settings.pso import pso_settings
from gallop.config import RunSettings, UIState


def get_all_settings(
    loaded_run: RunSettings, loaded_ui: UIState
) -> tuple[RunSettings, UIState]:
    """Render all sidebar sections and return updated typed settings."""
    run_settings = loaded_run.model_copy(deep=True)
    ui_state = loaded_ui.model_copy(deep=True)
    run_settings, ui_state = general_settings(
        run_settings, ui_state, loaded_run, loaded_ui
    )
    run_settings, ui_state = local_settings(
        run_settings, ui_state, loaded_run, loaded_ui
    )
    run_settings, ui_state = pso_settings(run_settings, ui_state, loaded_run, loaded_ui)
    return run_settings, ui_state
