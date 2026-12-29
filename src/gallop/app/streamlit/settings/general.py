"""Streamlit general run-settings panel."""

from __future__ import annotations

import streamlit as st

from gallop.config import RunSettings, UIState


def general_settings(
    run_settings: RunSettings,
    ui_state: UIState,
    loaded_run: RunSettings,
    loaded_ui: UIState,
) -> tuple[RunSettings, UIState]:
    """Render and return the general run settings."""
    with st.sidebar.expander(label="General", expanded=False):
        standard, optional = st.tabs(["Standard", "Optional"])
        with standard:
            run_settings.run.n_GALLOP_runs = max(
                1,
                int(
                    st.number_input(
                        "Total number of GALLOP runs",
                        min_value=1,
                        max_value=None,
                        value=int(loaded_run.run.n_GALLOP_runs),
                        step=1,
                        format=None,
                        key=None,
                    )
                ),
            )
            run_settings.run.n_GALLOP_iters = max(
                1,
                int(
                    st.number_input(
                        "Total number of iterations per run",
                        min_value=1,
                        max_value=None,
                        value=int(loaded_run.run.n_GALLOP_iters),
                        step=1,
                        format=None,
                        key=None,
                    )
                ),
            )
            run_settings.run.seed = max(
                -1,
                int(
                    st.number_input(
                        "Set random seed (integer >= 0), or use -1 to randomise",
                        min_value=-1,
                        max_value=None,
                        value=loaded_run.run.seed,
                        step=1,
                        format=None,
                        key=None,
                    )
                ),
            )
            if run_settings.run.seed != -1:
                st.write(
                    "Note that setting the seed does not guarantee "
                    "reproducibility due to some CUDA algorithms being "
                    "non-deterministic. See link for more information: "
                    "https://pytorch.org/docs/stable/notes/randomness.html"
                )
            ui_state.animate_structure = st.checkbox(
                "Save animation of trajectory of best particle during local optimisation (LO)",
                value=loaded_ui.animate_structure,
            )
            if ui_state.animate_structure:
                st.write(
                    "Note: animation will slow down the local optimisation"
                    " and web app significantly."
                )
        with optional:
            structure_name = st.text_input(
                "Crystal name (optional)",
                value=loaded_ui.structure_name,
                max_chars=None,
                key=None,
                type="default",
            )
            st.caption(
                "If no name is entered, output file names will be "
                "derived from Pawley fit filenames"
            )
            ui_state.structure_name = structure_name.replace(" ", "_")
            run_settings.structure.temperature = max(
                0.0,
                float(
                    st.number_input(
                        "Data collection temperature / K",
                        min_value=0.0,
                        max_value=None,
                        value=loaded_run.structure.temperature,
                        step=100.0,
                        format=None,
                        key=None,
                    )
                ),
            )
            st.caption("(If > 0.0, temp will be added to CIF)")
    return run_settings, ui_state
