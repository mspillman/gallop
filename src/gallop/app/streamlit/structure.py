# coding: utf-8
# Copyright (c) Mark Spillman.
# Distributed under the terms of the GPL v3 License.
"""
Provides functions for the web app for working with gallop structures
"""

from typing import Any
from collections.abc import Callable
import os
import numpy as np
import streamlit as st
import torch
import matplotlib.pyplot as plt

from gallop.api.results import run_settings_to_settings
from gallop.config import RunSettings, UIState
from gallop.io.zmatrix import add_zmatrix, read_fragment
from gallop import optim


def get_name(
    run_settings: RunSettings,
    ui_state: UIState,
    pawley_program: str,
    sdi: str | None,
    gpx: str | None,
    out: str | None,
    cif: str | None,
    ins: str | None,
) -> str:
    """Derive the structure name from UI state or the input filename."""
    del run_settings
    name = ui_state.structure_name
    if name == "Enter_structure_name" or len(name) == 0:
        if pawley_program == "DASH":
            structure_name = os.path.split(sdi)[-1].split(".sdi")[0]
        elif pawley_program == "GSAS-II":
            structure_name = os.path.split(gpx)[-1].split(".gpx")[0]
        elif pawley_program == "TOPAS (experimental)":
            structure_name = os.path.split(out)[-1].split(".out")[0]
        else:
            if cif is None and ins is None:
                raise ValueError(
                    "You must supply cell and space group info via a cif or ins file"
                )
            if cif is not None:
                structure_name = os.path.split(cif)[-1].split(".cif")[0]
            else:
                structure_name = os.path.split(ins)[-1].split(".ins")[0]
        name = structure_name
    return name


def add_data(
    struct: Any,
    run_settings: RunSettings,
    pawley_program: str,
    sdi: str | None,
    gpx: str | None,
    out: str | None,
    cif: str | None,
    ins: str | None,
    hkl: str | None,
) -> None:
    """Load Pawley or SHELX data into the structure for the selected program.

    GSAS-II ``.gpx`` inputs are Python pickle streams, so opening an untrusted
    ``.gpx`` file can execute arbitrary code; only trusted files should be used.
    """
    cutoff = run_settings.calculation.percentage_cutoff
    if pawley_program == "DASH":
        struct.add_data(sdi, source="DASH", percentage_cutoff=cutoff)
    elif pawley_program == "GSAS-II":
        struct.add_data(gpx, source="GSAS", percentage_cutoff=cutoff)
    elif pawley_program == "TOPAS (experimental)":
        struct.add_data(out, source="TOPAS", percentage_cutoff=cutoff)
    else:
        if cif is not None:
            struct.add_data(cif, hklfile=hkl, source="SHELX")
        else:
            struct.add_data(ins, hklfile=hkl, source="SHELX")


def add_zmatrices(struct: Any, zms: list[Any], run_settings: RunSettings) -> None:
    """Add Z-matrices, enforcing the hydrogen-atom torsion rule."""
    ignore_h = run_settings.structure.ignore_H_atoms
    for z in sorted(zms):
        check = read_fragment(z)
        if ignore_h and not check.H_atom_torsion_defs:
            add_zmatrix(struct, z)
        elif ignore_h and check.H_atom_torsion_defs:
            st.markdown(
                "**Problem with z-matrix " + z + " - H-atoms used to "
                "define refineable torsion angles. Please generate a new ZM "
                "to allow H-atoms to be ignored or refresh the page and "
                "uncheck the ignore H atoms box.**"
            )
            st.write("Attempting to continue with H-atoms included")
            struct.ignore_H_atoms = False
            add_zmatrix(struct, z)
        else:
            add_zmatrix(struct, z)


def _add_ui_restraint(struct: Any, fields: list[str], restraint_type: str) -> None:
    """Parse one comma-separated UI restraint string and add it to the structure."""
    if restraint_type == "distance" and len(fields) >= 4:
        struct.add_restraint(
            {
                "type": "distance",
                "atom1": fields[0],
                "atom2": fields[1],
                "value": float(fields[2]),
                "weight": float(fields[3]),
            }
        )
    elif restraint_type == "angle" and len(fields) >= 6:
        struct.add_restraint(
            {
                "type": "angle",
                "atom1": fields[0],
                "atom2": fields[1],
                "atom3": fields[2],
                "atom4": fields[3],
                "value": float(fields[4]),
                "weight": float(fields[5]),
            }
        )
    elif restraint_type == "angle" and len(fields) == 5:
        struct.add_restraint(
            {
                "type": "angle",
                "atom1": fields[1],
                "atom2": fields[0],
                "atom3": fields[1],
                "atom4": fields[2],
                "value": float(fields[3]),
                "weight": float(fields[4]),
            }
        )
    elif restraint_type == "torsion" and len(fields) >= 6:
        struct.add_restraint(
            {
                "type": "torsion",
                "atom1": fields[0],
                "atom2": fields[1],
                "atom3": fields[2],
                "atom4": fields[3],
                "value": float(fields[4]),
                "weight": float(fields[5]),
            }
        )


def apply_ui_restraints(struct: Any, ui_state: UIState) -> None:
    """Apply validated UI restraint rows to the Crystal before minimisation."""
    groups = (
        (ui_state.use_distance_restraints, ui_state.distance_restraints, "distance"),
        (ui_state.use_angle_restraints, ui_state.angle_restraints, "angle"),
        (ui_state.use_torsion_restraints, ui_state.torsion_restraints, "torsion"),
    )
    for enabled, rows, restraint_type in groups:
        if not enabled or rows is None:
            continue
        for raw in rows.values():
            fields = [part.strip() for part in raw.replace(" ", "").split(",")]
            if fields and fields != [""]:
                _add_ui_restraint(struct, fields, restraint_type)


def reflection_count(struct: Any, run_settings: RunSettings) -> int:
    """Return the reflection subset size selected by the UI percentage."""
    n_refs = int(
        np.ceil(
            (run_settings.calculation.reflection_percentage / 100.0) * len(struct.hkl)
        )
    )
    return min(n_refs, len(struct.hkl))


def minimiser_device(run_settings: RunSettings) -> torch.device | None:
    """Translate the validated run device setting into a torch device or auto."""
    device = run_settings.run.device
    if device == "auto":
        return None
    if device == "cpu":
        return torch.device("cpu")
    if device == "multi":
        division = run_settings.run.particle_division
        if not division:
            raise ValueError("multi-device requires particle_division")
        return torch.device(f"cuda:{int(division[0][0])}")
    return torch.device(device)


def get_swarm(struct: Any, run_settings: RunSettings) -> Any:
    """Construct a Swarm from the current typed UI settings."""
    pso = run_settings.pso
    n_particles = pso.swarm_size * pso.n_swarms
    inertia: float | str = (
        pso.inertia if pso.inertia_type.value == "constant" else pso.inertia_type.value
    )
    return optim.swarm.Swarm(
        Crystal=struct,
        settings=run_settings_to_settings(run_settings),
        n_particles=int(n_particles),
        n_swarms=int(pso.n_swarms),
        global_update=pso.global_update,
        global_update_freq=pso.global_update_freq,
        inertia_bounds=pso.inertia_bounds,
        inertia=inertia,
        c1=pso.c1,
        c2=pso.c2,
        limit_velocity=pso.limit_velocity,
        vmax=pso.vmax,
    )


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


def find_learning_rate(
    run_settings: RunSettings,
    ui_state: UIState,
    struct: Any,
    external: Any,
    internal: Any,
    use_profile: bool,
    step: int,
) -> tuple[RunSettings, float, bool]:
    """Run the learning-rate finder and display its diagnostic plot."""
    col1, col2 = st.columns(2)
    with col1:
        st.write("Finding the learning rate")
    if not run_settings.optimiser.find_lr_auto_mult:
        st.write("Using multiplication_factor", run_settings.optimiser.mult)
    failed = False
    learning_rate = run_settings.optimiser.lr
    try:
        if run_settings.run.device == "multi":
            division = run_settings.run.particle_division or []
            percentage = division[0][1] / 100.0
            end = int(np.ceil(len(external) * percentage))
        else:
            end = len(external)
        lr = optim.local.find_learning_rate(
            struct,
            external=external[0:end],
            internal=internal[0:end],
            multiplication_factor=(
                None
                if run_settings.optimiser.find_lr_auto_mult
                else run_settings.optimiser.mult
            ),
            min_lr=-4,
            max_lr=np.log10(0.15),
            plot=False,
            logplot=False,
            settings=run_settings_to_settings(run_settings),
            n_reflections=reflection_count(struct, run_settings),
            device=minimiser_device(run_settings),
            profile=use_profile,
            step=step,
            save_trajectories=ui_state.animate_structure,
            verbose=False,
            use_progress_bar=False,
            progress_callback=make_local_progress_callback(),
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if lr is not None:
            lrs = lr[0].copy()
            losses = lr[1].copy()
            lrs -= lrs.min()
            losses -= losses.min()
            lrs /= lrs.max()
            losses /= losses.max()
            with col2:
                with st.expander(label=" ", expanded=False):
                    minpoint = np.argmin(losses)
                    fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(10, 2))
                    ax[0].plot(lr[0], lr[1])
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
                    gradient = (losses[-1] - losses[minpoint]) / (
                        lrs[-1] - lrs[minpoint]
                    )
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
                    learning_rate = float(lr[3])
                    st.write("Learning rate:", np.around(learning_rate, 4))
                    if run_settings.optimiser.find_lr_auto_mult:
                        run_settings.optimiser.mult = float(lr[2])
                        st.write("Mult:", np.around(lr[2], 4))
    except RuntimeError as e:
        if "memory" in str(e):
            st.error("GPU memory error! Reset GALLOP, then:")
            st.write(
                "Try reducing total number of particles, the number "
                "of reflections or use the Reduce performance option "
                "in Local optimiser settings."
            )
            st.write("Error code below:")
            st.write("")
            st.text(str(e))
        else:
            st.error("An unknown error occured")
            st.write("")
            st.text(str(e))
        failed = True
    run_settings.optimiser.lr = learning_rate
    return run_settings, learning_rate, failed
