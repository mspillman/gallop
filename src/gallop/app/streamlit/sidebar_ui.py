"""
Sidebar controls and structure/parameter display tables for the Streamlit app.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import streamlit as st
import torch

from gallop import optim
from gallop.api.runner import Runner
from gallop.config import RunSettings, UIState
from gallop.core import chisqd, chisqd_inputs
from gallop.core.crystal import Crystal

from . import settings


def improve_gpu_memory_use(runner: Runner) -> None:
    """
    Warm the configured geometry, intensity and profile chi-squared path.

    The ``Warm up kernels before the run`` option uses this best-effort
    warm-up before the run starts: it front-loads kernel and tensor-allocation
    work without building a gradient graph, at a small start-up cost, and does
    not alter run settings or backend selection. The configured backend policy
    (backend, stage overrides, compile policy, block size) and profile
    objective (when enabled) are forwarded so the warm-up matches the run and
    never triggers compilation when it is disabled.
    """
    runner_settings = runner.settings
    swarm = optim.swarm.Swarm(
        crystal=runner.structure,
        settings=runner_settings,
        n_particles=1,
        n_swarms=1,
    )
    external, internal = swarm.get_initial_positions()
    inputs = chisqd_inputs.build_chisqd_inputs(
        runner.structure,
        external=external,
        internal=internal,
        n_samples=external.shape[0],
        device=runner.device,
        dtype=torch.float32,
        n_reflections=runner.n_reflections,
        verbose=False,
        include_dw_factors=runner_settings.include_dw_factors,
        requires_grad=False,
    )
    profile_tensors = (
        chisqd_inputs.get_profile_tensors(
            runner.structure,
            runner.request.step,
            torch.float32,
            runner.device,
            n_reflections=runner.n_reflections,
        )
        if runner.request.profile
        else None
    )
    chisqd_result = chisqd.get_chisqd(
        inputs,
        profile=profile_tensors,
        backend=runner_settings.backend,
        geometry_backend=runner_settings.geometry_backend,
        intensities_backend=runner_settings.intensities_backend,
        allow_compile=runner_settings.allow_compile,
        compile_mode=runner_settings.compile_mode,
        triton_block_s=runner_settings.triton_block_s,
    )
    del inputs, profile_tensors, chisqd_result


def reset_app_state() -> None:
    """Clear the Streamlit session state and rerun the app from the top."""
    st.session_state.clear()
    st.rerun()


def sidebar() -> tuple[RunSettings, UIState, str]:
    """Render the sidebar reset control and return typed settings and filename."""
    loaded_run, loaded_ui, filename = settings.load_settings()
    run_settings, ui_state = settings.get_all_settings(loaded_run, loaded_ui)
    settings.save_settings(run_settings, ui_state, filename)

    st.sidebar.write("")
    if st.sidebar.button("Reset GALLOP"):
        reset_app_state()

    return run_settings, ui_state, filename


def display_info(
    struct: Crystal,
    run_settings: RunSettings,
    n_reflections: int,
    pawley_program: str,
) -> None:
    """Display structure, cell and degree-of-freedom information in Streamlit tables."""
    # Display info about GALLOP and the structure in collapsible tables
    st.markdown("**GALLOP and structure information**")
    if run_settings.run.device == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
        if device_name == "cuda":
            device_name = torch.cuda.get_device_name(0).split(" = ")[-1]
    else:
        device_name = run_settings.run.device

    col1, col2 = st.columns([2, 2])
    with col1:
        with st.expander(label="GALLOP parameters used", expanded=False):
            gallop_info = [
                ["Number of swarms", str(run_settings.pso.n_swarms)],
                ["Particles per swarm", str(run_settings.pso.swarm_size)],
                [
                    "Total particles",
                    str(run_settings.pso.n_swarms * run_settings.pso.swarm_size),
                ],
                ["Local optimiser", run_settings.optimiser.optim.value],
                ["Local optimiser hardware", device_name],
            ]
            gallop_info = pd.DataFrame(gallop_info, columns=["Parameter", "Value"])
            gallop_info.index = [""] * len(gallop_info)
            st.table(gallop_info)
    with col2:
        with st.expander(label="Data", expanded=False):
            dspacing = struct.dspacing
            if dspacing is not None and 0 < n_reflections <= len(dspacing):
                resolution = str(dspacing[n_reflections - 1])
            else:
                resolution = "unavailable"
            data_info = [
                ["Wavelength", str(struct.wavelength)],
                [
                    "Percentage of reflections used",
                    str(run_settings.calculation.reflection_percentage),
                ],
                ["Number of reflections", str(n_reflections)],
                ["Data resolution", resolution],
                ["Pawley Refinement Software", pawley_program],
            ]
            data_info = pd.DataFrame(data_info, columns=["Parameter", "Value"])
            data_info.index = [""] * len(data_info)
            st.table(data_info)

    col1, col2 = st.columns([2, 2])
    with col1:
        with st.expander(label="Unit Cell", expanded=False):
            resolved_space_group = struct.space_group
            space_group = (
                resolved_space_group.symbol
                if resolved_space_group is not None
                else "unavailable"
            )
            lattice = struct.lattice
            if lattice is not None:
                cell_values = [
                    ["a", str(np.around(lattice.a, 3))],
                    ["b", str(np.around(lattice.b, 3))],
                    ["c", str(np.around(lattice.c, 3))],
                    ["alpha", str(np.around(lattice.alpha, 3))],
                    ["beta", str(np.around(lattice.beta, 3))],
                    ["gamma", str(np.around(lattice.gamma, 3))],
                    ["Volume", str(np.around(lattice.volume, 3))],
                ]
            else:
                cell_values = [
                    ["a", "unavailable"],
                    ["b", "unavailable"],
                    ["c", "unavailable"],
                    ["al", "unavailable"],
                    ["be", "unavailable"],
                    ["ga", "unavailable"],
                    ["Volume", "unavailable"],
                ]
            cell_info = [*cell_values, ["Space Group", space_group]]
            cell_info = pd.DataFrame(cell_info, columns=["Parameter", "Value"])
            cell_info.index = [""] * len(cell_info)
            st.table(cell_info)

    with col2:
        with st.expander(label="Degrees of freedom", expanded=False):
            zm_info = []
            dof_tot = 0
            for zm in struct.zmatrices:
                filename = os.path.split(zm.filename)[-1]
                dof = zm.degrees_of_freedom
                if zm.rotation_degrees_of_freedom == 4:
                    # Quaternions store four components but contribute three DoF.
                    dof -= 1
                zm_info.append([filename, str(dof)])
                dof_tot += dof
            zm_info.append(["TOTAL:", str(dof_tot)])
            zm_info = pd.DataFrame(zm_info, columns=["Filename", "DoF"])
            zm_info.index = [""] * len(zm_info)
            st.table(zm_info)
