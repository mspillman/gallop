# coding: utf-8
# Copyright (c) Mark Spillman.
# Distributed under the terms of the GPL v3 License.
"""
GALLOP web app, built with Streamlit.
"""

import time
import os
from dataclasses import replace

import torch
import streamlit as st
import numpy as np
import pandas as pd
from gallop.app import streamlit as su
from gallop import optim
from gallop.api.multigpu import MultiGpuBackend
from gallop.api.results import run_settings_to_settings
from gallop.config import save_settings_document
from gallop.core import crystal

st.set_page_config(
    page_title="GALLOP Web App",
    page_icon=":gem:",
    layout="centered",
    initial_sidebar_state="auto",
)

# Top section
st.title("GALLOP")
st.sidebar.title("Options")
function = st.sidebar.radio(
    "Choose function",
    [
        "GALLOP",
        "View previous results",
    ],
    key="function",
)
# Re-enable this in a future update, once help files are written!
# "Instructions"])

if "View" in function:
    su.browse_solved_zips()

# elif "Instructions" in function:
#    su.instructions()

elif function == "GALLOP":
    # First get the settings for the runs
    st.sidebar.markdown("**Settings**")
    run_settings, ui_state, _filename = su.sidebar()

    # Now we upload the files needed for GALLOP - DASH fit files and Z-matrices
    (
        uploaded_files,
        sdi,
        gpx,
        out,
        hkl,
        ins,
        cif,
        json_settings,
        zms,
        dbf,
        load_settings_from_file,
        pawley_program,
        clear_files,
        use_profile,
        step,
    ) = su.files.get_files()

    st.text("")
    st.text("")
    all_files = st.button("Solve")

    if all_files and len(zms) == 0:
        st.write("No files uploaded. Upload files or select from examples")
    elif all_files and len(zms) > 0:
        if load_settings_from_file and json_settings is not None:
            uploaded_run, uploaded_ui, selection = json_settings
            run_settings, ui_state = su.files.apply_selected_settings(
                run_settings, ui_state, uploaded_run, uploaded_ui, selection
            )

        st.text("")
        st.text("")
        # All files prepared, now need to construct the GALLOP structure object
        # and get the settings for the GALLOP runs.

        # If the structure name hasn't been changed, use the Pawley files to
        # give it a meaningful name
        ui_state.structure_name = su.structure.get_name(
            run_settings, ui_state, pawley_program, sdi, gpx, out, cif, ins
        )
        struct = crystal.Crystal(
            name=ui_state.structure_name,
            ignore_H_atoms=run_settings.structure.ignore_H_atoms,
        )
        if run_settings.structure.temperature > 0.0:
            struct.temperature = run_settings.structure.temperature

        su.structure.add_data(
            struct, run_settings, pawley_program, sdi, gpx, out, cif, ins, hkl
        )
        su.structure.add_zmatrices(struct, zms, run_settings)
        try:
            su.structure.apply_ui_restraints(struct, ui_state)
        except ValueError as exc:
            st.error(f"Invalid restraint: {exc}")
            st.stop()
        min_settings = run_settings_to_settings(run_settings)
        n_reflections = su.structure.reflection_count(struct, run_settings)
        device = su.structure.minimiser_device(run_settings)

        if ui_state.memory_opt:
            su.improve_GPU_memory_use(struct, run_settings, ui_state)
            st.write(
                "Attempting to reduce GPU memory use at the expense of "
                "reduced Local Optimisation speed"
            )

        # Create the swarm object and generate initial positions for the particles
        swarm = su.structure.get_swarm(struct, run_settings)
        external, internal = swarm.get_initial_positions(MDB=dbf)
        external = np.array(external)
        internal = np.array(internal)
        failed = False

        su.files.remove_uploaded_files(clear_files, uploaded_files)

        su.display_info(struct, run_settings, n_reflections, pawley_program)

        st.write("")
        st.write("")
        st.markdown("**Progress**")
        if run_settings.optimiser.find_lr:
            run_settings, learning_rate, failed = su.structure.find_learning_rate(
                run_settings, ui_state, struct, external, internal, use_profile, step
            )
        else:
            learning_rate = run_settings.optimiser.lr

        if not failed:
            # Now dump all of the settings used to a JSON so it can be inspected
            # or read in at a later stage. This will be included with the zip
            # that the user downloads to get their CIFs.
            settings_file = struct.name + "_GALLOP_Settings.json"
            save_settings_document(
                os.path.join(os.getcwd(), settings_file), run_settings, ui_state
            )

            # Outer loop over the number of independent runs requested
            nruns = int(run_settings.run.n_GALLOP_runs)
            torsion_shadowing = run_settings.optimiser.torsion_shadowing
            GPU_split = run_settings.run.particle_division
            n_GPUs = torch.cuda.device_count()
            multi_gpu_backend = None
            if GPU_split is not None and n_GPUs >= len(GPU_split):
                multi_gpu_backend = MultiGpuBackend(
                    devices=tuple(
                        (int(gpu), float(weight)) for gpu, weight in GPU_split
                    ),
                    n_reflections=n_reflections,
                    dtype=torch.float32,
                    learning_rate=learning_rate,
                    save_trajectories=ui_state.animate_structure,
                    profile=use_profile,
                    step=step,
                )
            for run in range(nruns):
                if run > 0:
                    # New swarm and starting positions for each independent run
                    swarm = su.structure.get_swarm(struct, run_settings)
                    external, internal = swarm.get_initial_positions(MDB=dbf)
                    external = np.array(external)
                    internal = np.array(internal)
                st.write("")
                result_info = []
                start_time = time.time()
                run_placeholder = st.empty()  # Which run is currently active
                iter_placeholder = st.empty()  # Which iteration of run N
                progress_bar_placeholder = st.empty()
                result_placeholder = st.empty()
                if multi_gpu_backend is not None:
                    import torch.multiprocessing as mp

                    mp.set_start_method("spawn", force=True)  # For use with CUDA on
                    # Unix systems
                    pool = mp.Pool(processes=len(GPU_split))

                with run_placeholder:
                    if run + 1 == nruns:
                        st.write(f"Run {run + 1} of {nruns}.")
                    else:
                        st.write(f"Run {run + 1} of {nruns}...")

                zipname, filename = su.files.get_zipname(struct, run_settings, run)
                current_settings = replace(
                    min_settings, torsion_shadowing=torsion_shadowing
                )

                # Inner loop over GALLOP iterations
                for i in range(int(run_settings.run.n_GALLOP_iters)):
                    itertext = su.get_itertext(i, run_settings)
                    iter_placeholder.text(itertext)
                    # Run the local optimisation component of GALLOP
                    with progress_bar_placeholder:
                        try:
                            if multi_gpu_backend is not None:
                                result = multi_gpu_backend.minimise(
                                    i,
                                    struct,
                                    external,
                                    internal,
                                    current_settings,
                                    pool=pool,
                                    start_time=start_time,
                                )

                            else:
                                result = optim.local.minimise(
                                    struct,
                                    external=external,
                                    internal=internal,
                                    settings=current_settings,
                                    n_reflections=n_reflections,
                                    device=device,
                                    dtype=torch.float32,
                                    learning_rate=learning_rate,
                                    n_iterations=run_settings.optimiser.n_LO_iters,
                                    n_cooldown=run_settings.optimiser.n_cooldown,
                                    learning_rate_schedule=(
                                        run_settings.optimiser.learning_rate_schedule.value
                                    ),
                                    optimizer=run_settings.optimiser.optim.value,
                                    loss=run_settings.optimiser.loss.value,
                                    include_dw_factors=(
                                        run_settings.calculation.include_dw_factors
                                    ),
                                    torsion_shadowing=torsion_shadowing,
                                    Z_prime=run_settings.optimiser.Z_prime,
                                    restraint_weight_type=(
                                        run_settings.optimiser.restraint_weight_type.value
                                    ),
                                    include_PO=run_settings.calculation.include_PO,
                                    PO_axis=run_settings.calculation.PO_axis,
                                    profile=use_profile,
                                    step=step,
                                    save_trajectories=ui_state.animate_structure,
                                    save_CIF=True,
                                    use_progress_bar=False,
                                    progress_callback=su.structure.make_local_progress_callback(),
                                    run=i,
                                    start_time=start_time,
                                )
                        except RuntimeError as e:
                            if "memory" in str(e):
                                st.error("GPU memory error! Reset GALLOP, then:")
                                st.write(
                                    "Try reducing number of particles, the "
                                    "number of reflections or use the Reduce "
                                    "performance option in Local optimiser "
                                    "settings."
                                )
                                st.write("Error code below:")
                                st.write("")
                                st.text(str(e))
                            else:
                                st.error("An unknown error occurred:")
                                st.text(str(e))
                            break
                    chisqd = result.chisqd

                    result_info.append(
                        [chisqd.min().item(), (time.time() - start_time) / 60]
                    )
                    result_info_df = pd.DataFrame(
                        result_info, columns=["best chisqd", "time / min"]
                    )
                    result_info_df.index = np.arange(1, len(result_info_df) + 1)

                    # Now display some output to the user, including a link to
                    # download the CIFs
                    col1, col2 = result_placeholder.columns([1, 2])
                    with col1:
                        # Zip and then delete the cifs, then make a download
                        # link for the zip file
                        su.files.get_download_link(
                            run,
                            i,
                            zipname,
                            result,
                            run_settings,
                            ui_state,
                            filename,
                            struct,
                        )
                        st.table(result_info_df.iloc[::-1])
                    with col2:
                        swarm_plot, structure_plot, profile_plot = st.tabs(
                            ["Swarms", "View structure", "View Profile"]
                        )
                        # Show the swarms
                        with swarm_plot:
                            su.plots.plot_swarms(chisqd, run_settings)
                        # Display the structure
                        with structure_plot:
                            su.plots.plot_structure(result, struct, ui_state, i)
                        # If using DASH data, plot the diffraction data
                        with profile_plot:
                            su.plots.plot_profile(struct, result, i)

                    # Perform the PSO update and get the new starting points
                    external, internal = swarm.update_position(
                        result=result, verbose=False
                    )

                    # Now optionally randomise the worst performing particles if
                    # requested by the user.
                    if run_settings.pso.randomise_worst:
                        if (i + 1) % run_settings.pso.randomise_freq == 0:
                            pcnt = run_settings.pso.randomise_percentage / 100.0
                            to_randomise = swarm.best_chisqd >= np.percentile(
                                swarm.best_chisqd, 100.0 - pcnt
                            )
                            external[to_randomise] = np.random.uniform(
                                -1, 1, size=external[to_randomise].shape
                            )
                            internal[to_randomise] = np.random.uniform(
                                -np.pi, np.pi, size=internal[to_randomise].shape
                            )
                            swarm.best_chisqd[to_randomise] = np.inf
                            swarm.velocity[to_randomise] *= 0
                    # If using torsion shadowing, check if the number of assigned
                    # iterations has passed, and if so, disable shadowing.
                    if (i + 1) == run_settings.optimiser.shadow_iters and (
                        torsion_shadowing
                    ):
                        torsion_shadowing = False
                        current_settings = replace(
                            current_settings, torsion_shadowing=False
                        )
                        # Add a little random noise to the internal DoF as they
                        # will all be the same. This is roughly +/- 10 deg
                        internal += np.random.uniform(
                            -0.157, 0.157, size=internal.shape
                        )

                if multi_gpu_backend is not None:
                    pool.close()
                    pool.join()
