"""
Streamlit Reporter implementation that renders Runner progress and results.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
import os
import time

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from gallop.api.metadata import fallback_note_list
from gallop.api.runner import LearningRateSearch, ProgressUpdate, Runner
from gallop.app.streamlit import files, plots, text
from gallop.config import RunSettings, UIState, save_settings_document
from gallop.io.results import write_best_result_cif


def make_local_progress_callback() -> Callable[[int, int, float], None]:
    """Build Streamlit progress widgets and return a local-iteration callback."""
    col1, col2, col3 = st.columns([10, 1, 1])
    with col1:
        progress_bar = st.progress(0.0)
    with col2:
        st.write(r"$\chi^{2}_{min}$")
    with col3:
        result_slot = st.empty()

    def callback(iteration: int, total_iterations: int, min_chisqd: float) -> None:
        """Update the local-optimiser progress bar and minimum chi-squared display."""
        progress_bar.progress(iteration / total_iterations)
        if iteration == 1 or iteration % 10 == 0:
            with result_slot:
                st.write(str(min_chisqd)[:6])

    return callback


class StreamlitReporter:
    """Render Runner progress, learning-rate plots, archives and result plots."""

    def __init__(self, run_settings: RunSettings, ui_state: UIState) -> None:
        """Create a reporter bound to the current settings and UI state."""
        self.run_settings = run_settings
        self.ui_state = ui_state
        self.runner: Runner | None = None
        self._settings_saved = False
        self._run_index: int | None = None
        self._result_info: list[list[float]] = []
        self._zipname = ""
        self._zip_filename = ""
        self._run_placeholder: Any = None
        self._iter_placeholder: Any = None
        self._progress_placeholder: Any = None
        self._result_placeholder: Any = None
        self._active_local_progress: Callable[[int, int, float], None] | None = None
        self._learning_rate_columns: tuple[Any, Any] | None = None
        self._seen_fallback_notes: set[str] = set()

    def attach_runner(self, runner: Runner) -> None:
        """Attach the Runner whose structure and resolved state should be rendered."""
        self.runner = runner

    def warn(self, message: str) -> None:
        """Display a non-fatal Runner warning in the Streamlit app."""
        st.warning(message)

    def local_progress(
        self, iteration: int, total_iterations: int, min_chisqd: float
    ) -> None:
        """Forward a local-optimiser progress sample to the active widget callback."""
        callback = self._active_local_progress
        if callback is not None:
            callback(iteration, total_iterations, min_chisqd)

    def prepare_learning_rate(self) -> None:
        """Render the learning-rate search status and prepare its progress callback."""
        if not self.run_settings.optimiser.find_lr:
            return
        col1, col2 = st.columns(2)
        self._learning_rate_columns = (col1, col2)
        with col1:
            st.write("Finding the learning rate")
            if not self.run_settings.optimiser.find_lr_auto_mult:
                st.write(
                    "Using multiplication_factor",
                    self.run_settings.optimiser.mult,
                )
        self._active_local_progress = make_local_progress_callback()

    def learning_rate(self, result: LearningRateSearch) -> None:
        """Plot a completed learning-rate sweep and update saved settings."""
        self._active_local_progress = None
        columns = self._learning_rate_columns
        if columns is None:
            col1, col2 = st.columns(2)
            with col1:
                st.write("Finding the learning rate")
            columns = (col1, col2)
        _, col2 = columns
        lrs = result.trial_values.copy()
        losses = result.losses.copy()
        lrs -= lrs.min()
        losses -= losses.min()
        lrs /= lrs.max()
        losses /= losses.max()
        with col2:
            with st.expander(label=" ", expanded=False):
                minpoint = np.argmin(losses)
                fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(10, 2))
                ax[0].plot(result.trial_values, result.losses)
                ax[1].plot(
                    lrs[minpoint:] - lrs[minpoint:].min(),
                    lrs[minpoint:] - lrs[minpoint:].min(),
                    ":",
                    alpha=0.5,
                    c="k",
                )
                ax[1].plot(
                    lrs[minpoint:] - lrs[minpoint:].min(),
                    0.5 * (lrs[minpoint:] - lrs[minpoint:].min()),
                    "-.",
                    alpha=0.5,
                    c="k",
                )
                ax[1].plot(
                    lrs[minpoint:] - lrs[minpoint:].min(),
                    0.25 * (lrs[minpoint:] - lrs[minpoint:].min()),
                    "--",
                    alpha=0.5,
                    c="k",
                )
                ax[1].plot(lrs[minpoint:] - lrs[minpoint:].min(), losses[minpoint:])
                gradient = (losses[-1] - losses[minpoint]) / (lrs[-1] - lrs[minpoint])
                ax[1].plot(
                    lrs[minpoint:] - lrs[minpoint:].min(),
                    gradient * (lrs[minpoint:] - lrs[minpoint:].min()),
                    c="r",
                )
                ax[0].set_xlabel("learning rate")
                ax[1].set_xlabel("normalised learning rate")
                ax[0].set_ylabel("sum of $\\chi^{2}$ vals")
                ax[1].set_ylabel("rescaled sum")
                ax[1].legend(
                    ["y=x", "y=0.5x", "y=0.25x", "rescaled sum", "approx"],
                    loc=2,
                    prop={"size": 8},
                )
                st.pyplot(fig)
                self.run_settings.optimiser.lr = result.learning_rate
                st.write("Learning rate:", np.around(result.learning_rate, 4))
                if self.run_settings.optimiser.find_lr_auto_mult:
                    self.run_settings.optimiser.mult = float(
                        result.multiplication_factor
                    )
                    st.write("Mult:", np.around(result.multiplication_factor, 4))

    def progress(self, update: ProgressUpdate) -> None:
        """Render either the start or completion of one GALLOP iteration."""
        if update.result is None:
            self._begin_iteration(update)
        else:
            self._finish_iteration(update)

    def _begin_iteration(self, update: ProgressUpdate) -> None:
        """Prepare per-run placeholders, status text and local progress widgets."""
        if self._run_index != update.run_index:
            self._start_run(update)
        self._ensure_settings_document()
        assert self._iter_placeholder is not None
        self._iter_placeholder.text(
            text.get_itertext(update.iteration, self.run_settings)
        )
        runner = self.runner
        if runner is not None and runner.use_multi_gpu:
            self._active_local_progress = None
            return
        assert self._progress_placeholder is not None
        with self._progress_placeholder:
            self._active_local_progress = make_local_progress_callback()

    def _start_run(self, update: ProgressUpdate) -> None:
        """Create run-level empty containers and compute the run archive name."""
        assert self.runner is not None
        self._run_index = update.run_index
        self._result_info = []
        self._zipname, self._zip_filename = files.get_zipname(
            self.runner.structure, self.run_settings, update.run_index
        )
        self._run_placeholder = st.empty()
        self._iter_placeholder = st.empty()
        self._progress_placeholder = st.empty()
        self._result_placeholder = st.empty()
        with self._run_placeholder:
            if update.run_index + 1 == update.total_runs:
                st.write(f"Run {update.run_index + 1} of {update.total_runs}.")
            else:
                st.write(f"Run {update.run_index + 1} of {update.total_runs}...")

    def _ensure_settings_document(self) -> None:
        """Write the settings document once before the first archived result."""
        if self._settings_saved:
            return
        assert self.runner is not None
        settings_file = self.runner.structure.name + "_GALLOP_Settings.json"
        save_settings_document(
            os.path.join(os.getcwd(), settings_file),
            self.run_settings,
            self.ui_state,
        )
        self._settings_saved = True

    def _finish_iteration(self, update: ProgressUpdate) -> None:
        """Render plots and tables, archive the result CIF and show download link."""
        assert self.runner is not None
        assert update.result is not None
        assert self._result_placeholder is not None
        result = update.result
        chisqd = result.chisqd
        self._result_info.append([float(chisqd.min()), update.elapsed_seconds / 60.0])
        result_info_df = pd.DataFrame(
            self._result_info, columns=["best chisqd", "time / min"]
        )
        result_info_df.index = np.arange(1, len(result_info_df) + 1)
        col1, col2 = self._result_placeholder.columns([1, 2])
        with col2:
            swarm_plot, structure_plot, profile_plot = st.tabs(
                ["Swarms", "View structure", "View Profile"]
            )
            with swarm_plot:
                plots.plot_swarms(chisqd, self.run_settings)
            with structure_plot:
                plots.plot_structure(
                    result, self.runner.structure, self.ui_state, update.iteration
                )
            with profile_plot:
                plots.plot_profile(self.runner.structure, result, update.iteration)
        start_time = time.time() - update.elapsed_seconds
        cif_path = write_best_result_cif(
            self.runner.structure,
            result,
            start_time,
            self.runner.n_reflections,
        )
        with col1:
            files.get_download_link(
                update.run_index,
                update.iteration,
                self._zipname,
                result,
                self.ui_state,
                self._zip_filename,
                self.runner.structure,
                [str(cif_path)],
            )
            st.table(result_info_df.iloc[::-1])
        for note in fallback_note_list(result.metadata.get("fallback_note")):
            if note in self._seen_fallback_notes:
                continue
            self._seen_fallback_notes.add(note)
            st.warning(note)
