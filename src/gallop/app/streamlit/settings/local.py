"""Streamlit local-optimiser and restraint settings panel."""

from __future__ import annotations

import streamlit as st

from gallop.app.streamlit.settings.local_devices import select_device
from gallop.app.streamlit.settings.local_optimiser import render_optimiser_controls
from gallop.app.streamlit.settings.local_restraints import render_restraint_family
from gallop.app.streamlit.settings.widgets import (
    _clamp_int,
    get_options,
)
from gallop.config import (
    LearningRateSchedule,
    Loss,
    Optimizer,
    RestraintWeightType,
    RunSettings,
    UIState,
)


def local_settings(
    run_settings: RunSettings,
    ui_state: UIState,
    loaded_run: RunSettings,
    loaded_ui: UIState,
) -> tuple[RunSettings, UIState]:
    """Render and return the local optimiser and restraint settings."""
    # Local optimiser settings
    with st.sidebar.expander(label="Local Optimiser", expanded=False):
        standard, advanced = st.tabs(["Standard", "Advanced"])
        with standard:
            options = get_options(
                loaded_run.optimiser.optim.value,
                [member.value for member in Optimizer],
            )
            run_settings.optimiser.optim = Optimizer(st.selectbox("Algorithm", options))
            run_settings.optimiser.n_LO_iters = max(
                1,
                int(
                    st.number_input(
                        "Number of local-optimisation (LO) steps per GALLOP iteration",
                        min_value=1,
                        max_value=None,
                        value=loaded_run.optimiser.n_LO_iters,
                        step=1,
                        format=None,
                        key=None,
                    )
                ),
            )
            run_settings.structure.ignore_H_atoms = st.checkbox(
                "Remove H atoms for speed",
                value=loaded_run.structure.ignore_H_atoms,
                key=None,
            )
            selected_device, division = select_device(loaded_run)
            run_settings.run.device = selected_device
            run_settings.run.particle_division = division
            run_settings.calculation.include_PO = st.checkbox(
                "Include March-Dollase preferred-orientation (PO) correction",
                value=loaded_run.calculation.include_PO,
                key="include_PO",
            )
            if run_settings.calculation.include_PO:
                PO_axis = ",".join(
                    str(value) for value in loaded_run.calculation.PO_axis
                )
                PO_axis = st.text_input(
                    "Miller indices for the preferred-orientation (PO) axis (separated by commas)",
                    value=PO_axis,
                    max_chars=None,
                    key=None,
                    type="default",
                )
                try:
                    PO_axis_split = PO_axis.replace(" ", "").split(",")
                    run_settings.calculation.PO_axis = (
                        int(PO_axis_split[0]),
                        int(PO_axis_split[1]),
                        int(PO_axis_split[2]),
                    )
                except (IndexError, ValueError):
                    st.write("Invalid PO axis!")
        with advanced:
            (
                find_lr,
                find_lr_auto_mult,
                mult,
                lr,
                learning_rate_schedule,
                n_cooldown,
                loss,
                reflection_percentage,
                percentage_cutoff,
                include_dw_factors,
                memory_opt,
            ) = render_optimiser_controls(run_settings, loaded_run, loaded_ui)
            torsion_shadowing = st.checkbox(
                "Use torsion shadowing", value=loaded_run.optimiser.torsion_shadowing
            )
            if torsion_shadowing:
                Z_prime = max(
                    1,
                    int(
                        st.number_input(
                            "Enter Z' of structure",
                            min_value=1,
                            max_value=None,
                            value=max(1, int(loaded_run.optimiser.Z_prime)),
                            step=1,
                            format=None,
                            key=None,
                        )
                    ),
                )
                n_GALLOP_iters = int(run_settings.run.n_GALLOP_iters)
                shadow_iters = _clamp_int(
                    int(
                        st.number_input(
                            "Number of shadowing iterations",
                            min_value=0,
                            max_value=n_GALLOP_iters,
                            value=_clamp_int(
                                int(loaded_run.optimiser.shadow_iters),
                                0,
                                n_GALLOP_iters,
                            ),
                            step=1,
                            format=None,
                            key=None,
                        )
                    ),
                    0,
                    n_GALLOP_iters,
                )
            else:
                Z_prime = loaded_run.optimiser.Z_prime
                shadow_iters = loaded_run.optimiser.shadow_iters
            use_distance_restraints, n_distance_restraints, distance_restraints = (
                render_restraint_family(ui_state, loaded_ui, "distance")
            )
            use_angle_restraints, n_angle_restraints, angle_restraints = (
                render_restraint_family(ui_state, loaded_ui, "angle")
            )
            use_torsion_restraints, n_torsion_restraints, torsion_restraints = (
                render_restraint_family(ui_state, loaded_ui, "torsion")
            )
            options = get_options(
                loaded_run.optimiser.restraint_weight_type.value,
                ["min_chisqd", "chisqd", "constant"],
            )
            restraint_weight_type = st.selectbox("Restraint weight type", options)

    run_settings.optimiser.find_lr = find_lr
    run_settings.optimiser.find_lr_auto_mult = find_lr_auto_mult
    run_settings.optimiser.mult = mult
    run_settings.optimiser.lr = lr
    run_settings.optimiser.learning_rate_schedule = LearningRateSchedule(
        learning_rate_schedule
    )
    run_settings.optimiser.n_cooldown = n_cooldown
    run_settings.optimiser.loss = Loss(loss)
    run_settings.calculation.reflection_percentage = reflection_percentage
    run_settings.calculation.include_dw_factors = include_dw_factors
    ui_state.memory_opt = memory_opt
    run_settings.calculation.percentage_cutoff = percentage_cutoff
    run_settings.optimiser.torsion_shadowing = torsion_shadowing
    run_settings.optimiser.Z_prime = Z_prime
    run_settings.optimiser.shadow_iters = shadow_iters
    ui_state.use_distance_restraints = use_distance_restraints
    ui_state.n_distance_restraints = n_distance_restraints
    ui_state.distance_restraints = distance_restraints
    ui_state.use_angle_restraints = use_angle_restraints
    ui_state.n_angle_restraints = n_angle_restraints
    ui_state.angle_restraints = angle_restraints
    ui_state.use_torsion_restraints = use_torsion_restraints
    ui_state.n_torsion_restraints = n_torsion_restraints
    ui_state.torsion_restraints = torsion_restraints
    run_settings.optimiser.restraint_weight_type = RestraintWeightType(
        restraint_weight_type
    )
    return run_settings, ui_state
