"""
Sidebar controls and structure/parameter display tables for the Streamlit app.
"""

from typing import Any
import logging
import os
import sys

import numpy as np
import pandas as pd
import streamlit as st
import torch

from gallop import optim
from gallop.api.results import run_settings_to_settings
from gallop.config import RunSettings, UIState
from gallop.core import chisqd, chisqd_inputs

from . import settings
from .structure import minimiser_device, reflection_count

logger = logging.getLogger(__name__)


def improve_GPU_memory_use(
    struct: Any, run_settings: RunSettings, ui_state: UIState
) -> None:
    """
    This function improves the use of GPU memory, at the expense of worse
    performance in terms of number of chisqd evaluations per second.
    This works by initialising the JIT compilation to optimise for gradient-free
    chisqd calcs, which slows down the backward pass used to find the gradients,
    but reduces the memory requirements a little. Doesn't result in massive
    benefits so not really recommended unless you really need an extra few
    particles.
    """
    del ui_state
    swarm = optim.swarm.Swarm(
        Crystal=struct,
        settings=run_settings_to_settings(run_settings),
        n_particles=1,
        n_swarms=1,
    )
    external, internal = swarm.get_initial_positions()
    tensors = chisqd_inputs.get_all_required_tensors(
        struct,
        external=external,
        internal=internal,
        n_samples=external.shape[0],
        device=minimiser_device(run_settings),
        dtype=torch.float32,
        n_reflections=reflection_count(struct, run_settings),
        verbose=False,
        include_dw_factors=run_settings.calculation.include_dw_factors,
        requires_grad=False,
    )
    chisqd_result = chisqd.get_chisqd(**tensors)
    del tensors, chisqd_result


def sidebar() -> tuple[RunSettings, UIState, str]:
    """Render the sidebar reset control and return typed settings and filename."""
    loaded_run, loaded_ui, filename = settings.load_settings()
    run_settings, ui_state = settings.get_all_settings(loaded_run, loaded_ui)
    settings.save_settings(run_settings, ui_state, filename)

    st.sidebar.write("")
    reset = st.sidebar.button("Reset GALLOP")
    # This code for resetting streamlit is a bit of an ugly hack, but it
    # works. If there's a more elegant way to do it, it's not easy to find!
    # The code writes out a short script - batch on Windows, otherwise a .py
    # which is then called. This kills the running streamlit process, and then
    # starts a new one.
    # Need parent directory of GALLOP folder to check if it's been run from a
    # file, or if GALLOP is installed.
    if reset:
        filedir = os.path.dirname(sys.argv[0])
        logger.info("Reset script directory: %s", filedir)
        # Windows
        if os.name == "nt":
            lines = [
                'taskkill /IM "streamlit.exe" /F /T\n',
                "streamlit run " + os.path.join(filedir, "main.py"),
            ]
            with open(os.path.join(filedir, "reset.bat"), "w") as reset_script:
                reset_script.writelines(lines)
            reset_script.close()
            os.system("START /B " + os.path.join(filedir, "reset.bat"))
        # Linux
        else:
            script = str(os.path.join(filedir, "main.py"))
            lines = [
                "import os\n",
                "import time\n",
                'os.system("pkill -f streamlit")\n',
                "time.sleep(1)\n",
                f"# comment {script}\n",
                f'os.system("streamlit run {script}")\n',
            ]
            with open(os.path.join(filedir, "reset.py"), "w") as reset_script:
                reset_script.writelines(lines)
            reset_script.close()
            os.system("python3 " + os.path.join(filedir, "reset.py") + " &>/dev/null")

    return run_settings, ui_state, filename


def display_info(
    struct: Any,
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
            data_info = [
                ["Wavelength", str(struct.wavelength)],
                [
                    "Percentage of reflections used",
                    str(run_settings.calculation.reflection_percentage),
                ],
                ["Number of reflections", str(n_reflections)],
                [
                    "Data resolution",
                    str(struct.dspacing[n_reflections - 1]),
                ],
                ["Pawley Refinement Software", pawley_program],
            ]
            data_info = pd.DataFrame(data_info, columns=["Parameter", "Value"])
            data_info.index = [""] * len(data_info)
            st.table(data_info)

    col1, col2 = st.columns([2, 2])
    with col1:
        with st.expander(label="Unit Cell", expanded=False):
            space_group = struct.space_group.symbol
            cell_info = [
                ["a", str(np.around(struct.lattice.a, 3))],
                ["b", str(np.around(struct.lattice.b, 3))],
                ["c", str(np.around(struct.lattice.c, 3))],
                ["al", str(np.around(struct.lattice.alpha, 3))],
                ["be", str(np.around(struct.lattice.beta, 3))],
                ["ga", str(np.around(struct.lattice.gamma, 3))],
                ["Volume", str(np.around(struct.lattice.volume, 3))],
                ["Space Group", space_group],
            ]
            # ["International number", struct.sg_number]]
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
                    dof -= 1
                zm_info.append([filename, str(dof)])
                dof_tot += dof
            zm_info.append(["TOTAL:", str(dof_tot)])
            zm_info = pd.DataFrame(zm_info, columns=["Filename", "DoF"])
            zm_info.index = [""] * len(zm_info)
            st.table(zm_info)
