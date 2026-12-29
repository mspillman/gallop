"""
Provides functions for the web app focussed on plotting
"""

from pathlib import Path

import altair as alt
import gemmi
import matplotlib.pyplot as plt
import mpld3
import numpy as np
import pandas as pd
import py3Dmol
import streamlit as st

from gallop.config import RunSettings, UIState
from gallop.core.crystal import Crystal
from gallop.io.results import trajectory_cif_frames, write_best_result_cif
from gallop.report import save_animation_from_trajectory
from gallop.result import RunResult


def plot_swarms(chisqd: np.ndarray, run_settings: RunSettings) -> None:
    """Plot per-particle chi-squared values grouped by subswarm."""
    st.write("")
    st.write("")
    labels = np.ones_like(chisqd)
    pso = run_settings.pso
    for j in range(pso.n_swarms):
        begin = j * pso.swarm_size
        end = (j + 1) * pso.swarm_size
        labels[begin:end] *= j
        labels[begin:end] += 1
    chisqd_info = pd.DataFrame({"chi^2": chisqd, "swarm": labels})
    alt.data_transformers.disable_max_rows()

    chart = alt.layer(
        alt.Chart(chisqd_info).mark_tick().encode(x="chi^2:Q", y="swarm:O")
    ).interactive()

    st.altair_chart(chart)


def filter_structure_cif(cif_text: str, hide_H: bool) -> str:
    """Return CIF text with hydrogen atom-site rows removed when hide_H is true."""
    if not hide_H:
        return cif_text
    document = gemmi.cif.read_string(cif_text)
    for block in document:
        item = block.find_loop_item("_atom_site_type_symbol")
        if item is None:
            continue
        loop = item.loop
        if loop is None:
            continue
        width = loop.width()
        if width < 1:
            continue
        tags = list(loop.tags)
        type_symbol_column = next(
            (
                index
                for index, tag in enumerate(tags)
                if tag.lower() == "_atom_site_type_symbol"
            ),
            None,
        )
        if type_symbol_column is None:
            continue
        values = list(loop.values)
        rows = [values[index : index + width] for index in range(0, len(values), width)]
        kept_rows = [
            row
            for row in rows
            if row and gemmi.cif.as_string(row[type_symbol_column]).strip() != "H"
        ]
        columns = [[row[column] for row in kept_rows] for column in range(width)]
        loop.set_all_values(columns)
    return document.as_string()


def plot_structure(
    result: RunResult,
    crystal: Crystal,
    ui_state: UIState,
    i: int,
    hide_H: bool = True,
    interval: int = 30,
) -> None:
    """Render the current best structure or trajectory animation in py3Dmol."""
    if hide_H:
        st.write(f"Iteration {i + 1}. H hidden for clarity")
    else:
        st.write(f"Iteration {i + 1}")
    animation = ui_state.animate_structure
    if not animation:
        cif_path = write_best_result_cif(crystal, result, filename_root="plot")
        try:
            cif_text = Path(cif_path).read_text(encoding="utf-8")
        finally:
            Path(cif_path).unlink(missing_ok=True)
        cif = filter_structure_cif(cif_text, hide_H)
    else:
        cifs = trajectory_cif_frames(crystal, result, decimals=3)
        save_animation_from_trajectory(
            result, crystal, cifs=cifs, filename_root="plot", interval=interval
        )
        cif = filter_structure_cif(cifs[-1], hide_H)
    view = py3Dmol.view()
    view.addModel(
        cif,
        "cif",
        {"doAssembly": True, "normalizeAssembly": True, "duplicateAssemblyAtoms": True},
    )
    view.setStyle({"sphere": {"scale": 0.15}, "stick": {"radius": 0.25}})
    view.addUnitCell()
    view.zoomTo()
    view.render()
    t = view.js()
    html = t.startjs + "\n" + t.endjs + "\n"

    st.components.v1.html(html, width=600, height=400)


def plot_profile(struct: Crystal, result: RunResult, i: int) -> None:
    """Plot observed and calculated profiles and residuals when DASH profile data is available."""
    source = struct.source
    if source is not None and source.lower() == "dash":
        if struct.ignore_H_atoms:
            st.write("Stats with H-atoms included:")
        best_chisqd_with_h = result.best_chisqd_with_h
        profile_chisqd = result.profile_chisqd
        profile = struct.profile
        calculated_profile = result.calculated_profile
        pawley_chisqd = struct.pawley_chisq
        if (
            best_chisqd_with_h is None
            or profile_chisqd is None
            or calculated_profile is None
            or not isinstance(profile, np.ndarray)
            or not isinstance(pawley_chisqd, (int, float))
        ):
            st.write("Profile data is incomplete for DASH profile plotting")
            return
        st.write("$\\chi^{2}_{int}$ = " + str(np.around(best_chisqd_with_h, 3)))
        st.write("$\\chi^{2}_{prof}$ = " + str(np.around(profile_chisqd, 3)))
        ratio = np.around(profile_chisqd / float(pawley_chisqd), 3)
        st.write(
            "$\\frac{\\chi^{2}_{prof}}" + "{\\chi^{2}_{Pawley}}$ =" + " " + str(ratio)
        )

        fig, ax = plt.subplots(
            2, 1, gridspec_kw={"height_ratios": [4, 1]}, figsize=(6, 4)
        )

        ax[0].plot(profile[:, 0], profile[:, 1])
        ax[0].plot(profile[:, 0], calculated_profile)
        ax[1].plot(
            profile[:, 0],
            (profile[:, 1] - calculated_profile) / profile[:, 2],
        )

        ax[0].title.set_text(
            f"Iteration {i + 1}, " + "Profile χ² = " + str(np.around(profile_chisqd, 3))
        )
        ax[0].set_ylabel("Intensity")
        ax[0].legend(["Obs", "Calc"])
        ax[1].set_xlabel("2θ")
        ax[1].set_ylabel("ΔI/σ")
        # st.pyplot(fig)
        fig_html = mpld3.fig_to_html(fig)
        st.components.v1.html(fig_html, width=600, height=450)
    else:
        st.write("Profile plotting is currently only supported with DASH data")
