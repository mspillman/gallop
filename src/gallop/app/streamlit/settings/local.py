"""Streamlit local-optimiser and restraint settings panel."""

from __future__ import annotations

from collections import defaultdict

import streamlit as st
import torch

from gallop.app.streamlit.settings.constants import (
    MEMORY_OPT_LABEL,
    MIN_ONE_CYCLE_COOLDOWN,
    MIN_ONE_CYCLE_LO_ITERS,
    MIN_ONE_CYCLE_OUTSIDE_COOLDOWN_ITERS,
    MIN_POSITIVE_WIDGET_VALUE,
)
from gallop.app.streamlit.settings.widgets import (
    _clamp_float,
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
                        "Number of LO steps per GALLOP iteration",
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
            GPUs = []
            for i in range(torch.cuda.device_count()):
                GPUs.append(str(i) + " = " + torch.cuda.get_device_name(i))
            if len(GPUs) > 1:
                GPUs.append("Multiple GPUs")
            if torch.cuda.is_available():
                device_options = ["Auto", "CPU"] + GPUs
                current_device = loaded_run.run.device
                if current_device == "auto":
                    loaded_device = "Auto"
                elif current_device == "cpu":
                    loaded_device = "CPU"
                elif current_device == "multi":
                    loaded_device = "Multiple GPUs"
                elif current_device.startswith("cuda:"):
                    index = current_device.split(":", 1)[1]
                    loaded_device = next(
                        (label for label in GPUs if label.startswith(f"{index} = ")),
                        "Auto",
                    )
                else:
                    loaded_device = "Auto"
            else:
                device_options = ["CPU"]
                loaded_device = "CPU"
            options = get_options(loaded_device, device_options)
            selected_device = st.selectbox("Device to perform LO", options)
            if selected_device == "Multiple GPUs":
                st.write("Note: no progress bars in multi-GPU mode")
                selected_gpus = st.multiselect(
                    "Select GPUs to use",
                    [label for label in GPUs if label != "Multiple GPUs"],
                    default=[label for label in GPUs if label != "Multiple GPUs"],
                )
                division_values = []
                existing = loaded_run.run.particle_division or []
                for i, name in enumerate(selected_gpus):
                    default_percentage = (
                        existing[i][1]
                        if i < len(existing)
                        else 100.0 / float(len(selected_gpus))
                    )
                    division_values.append(
                        (
                            int(name.split(" = ")[0]),
                            _clamp_float(
                                st.number_input(
                                    "Enter % of particles to run on " + name,
                                    min_value=MIN_POSITIVE_WIDGET_VALUE,
                                    max_value=100.0,
                                    value=_clamp_float(
                                        float(default_percentage),
                                        MIN_POSITIVE_WIDGET_VALUE,
                                        100.0,
                                    ),
                                    step=5.0,
                                ),
                                MIN_POSITIVE_WIDGET_VALUE,
                                100.0,
                            ),
                        )
                    )
                if abs(sum(item[1] for item in division_values) - 100.0) > 1e-6:
                    st.error("Percentages do not sum to 100 %")
                else:
                    run_settings.run.particle_division = division_values
                    run_settings.run.device = "multi"
            else:
                run_settings.run.particle_division = None
                if selected_device == "Auto":
                    run_settings.run.device = "auto"
                elif selected_device == "CPU":
                    run_settings.run.device = "cpu"
                else:
                    run_settings.run.device = f"cuda:{selected_device.split(' = ')[0]}"
            run_settings.calculation.include_PO = st.checkbox(
                "Include PO correction",
                value=loaded_run.calculation.include_PO,
                key="include_PO",
            )
            if run_settings.calculation.include_PO:
                PO_axis = ",".join(
                    str(value) for value in loaded_run.calculation.PO_axis
                )
                PO_axis = st.text_input(
                    "Miller Indices for PO axis (separated by commas)",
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
            find_lr = st.checkbox(
                "Find learning rate", value=loaded_run.optimiser.find_lr, key=None
            )
            if find_lr:
                find_lr_auto_mult = st.checkbox(
                    "Automatically set multiplication factor",
                    value=loaded_run.optimiser.find_lr_auto_mult,
                    key=None,
                )
                if not find_lr_auto_mult:
                    mult = max(
                        0.01,
                        float(
                            st.number_input(
                                "Multiplication factor",
                                min_value=0.01,
                                max_value=None,
                                value=max(0.01, float(loaded_run.optimiser.mult)),
                                step=0.01,
                                format=None,
                                key=None,
                            )
                        ),
                    )
                else:
                    mult = max(0.01, float(loaded_run.optimiser.mult))
                lr = max(MIN_POSITIVE_WIDGET_VALUE, float(loaded_run.optimiser.lr))
            else:
                lr = max(
                    MIN_POSITIVE_WIDGET_VALUE,
                    float(
                        st.number_input(
                            "Learning rate",
                            min_value=MIN_POSITIVE_WIDGET_VALUE,
                            max_value=None,
                            value=max(
                                MIN_POSITIVE_WIDGET_VALUE,
                                float(loaded_run.optimiser.lr),
                            ),
                            step=0.01,
                            format="%.4f",
                            key=None,
                        )
                    ),
                )
                find_lr_auto_mult = loaded_run.optimiser.find_lr_auto_mult
                mult = max(0.01, float(loaded_run.optimiser.mult))
            options = get_options(
                loaded_run.optimiser.learning_rate_schedule.value,
                ["1cycle", "sqrt", "constant"],
            )
            learning_rate_schedule = st.selectbox("Learning rate schedule", options)
            n_LO_iters = int(run_settings.optimiser.n_LO_iters)
            if learning_rate_schedule == "1cycle":
                if n_LO_iters < MIN_ONE_CYCLE_LO_ITERS:
                    st.error(
                        "The 1cycle learning-rate schedule requires at least "
                        f"{MIN_ONE_CYCLE_COOLDOWN} cooldown iteration and at "
                        f"least {MIN_ONE_CYCLE_OUTSIDE_COOLDOWN_ITERS} iterations "
                        "outside cooldown; using "
                        f"{MIN_ONE_CYCLE_LO_ITERS} LO steps per GALLOP iteration "
                        "for this schedule."
                    )
                    n_LO_iters = MIN_ONE_CYCLE_LO_ITERS
                    run_settings.optimiser.n_LO_iters = n_LO_iters
                min_cooldown = MIN_ONE_CYCLE_COOLDOWN
                max_cooldown = n_LO_iters - MIN_ONE_CYCLE_OUTSIDE_COOLDOWN_ITERS
                n_cooldown = _clamp_int(
                    int(
                        st.number_input(
                            "Cooldown iters",
                            min_value=min_cooldown,
                            max_value=max_cooldown,
                            value=_clamp_int(
                                int(loaded_run.optimiser.n_cooldown),
                                min_cooldown,
                                max_cooldown,
                            ),
                            step=1,
                            format=None,
                            key=None,
                        )
                    ),
                    min_cooldown,
                    max_cooldown,
                )
            else:
                n_cooldown = _clamp_int(
                    int(loaded_run.optimiser.n_cooldown), 0, n_LO_iters
                )

            options = get_options(
                loaded_run.optimiser.loss.value, ["sum", "xlogx", "sse"]
            )
            loss = st.selectbox("Loss function to minimise", options)
            reflection_percentage = _clamp_float(
                st.number_input(
                    "% of reflections to include",
                    min_value=0.1,
                    max_value=100.0,
                    value=_clamp_float(
                        float(loaded_run.calculation.reflection_percentage),
                        0.1,
                        100.0,
                    ),
                    step=10.0,
                    format=None,
                    key=None,
                ),
                0.1,
                100.0,
            )

            percentage_cutoff = _clamp_float(
                st.number_input(
                    "% correlation to ignore",
                    min_value=0.0,
                    max_value=100.0,
                    value=_clamp_float(
                        float(loaded_run.calculation.percentage_cutoff), 0.0, 100.0
                    ),
                    step=20.0,
                    format=None,
                    key=None,
                ),
                0.0,
                100.0,
            )
            include_dw_factors = st.checkbox(
                "Include DW factors in chisqd calcs",
                value=loaded_run.calculation.include_dw_factors,
                key=None,
            )
            memory_opt = st.checkbox(
                MEMORY_OPT_LABEL,
                value=loaded_ui.memory_opt,
                key=None,
            )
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
            use_distance_restraints = st.checkbox(
                "Use distance restraints",
                value=loaded_ui.use_distance_restraints,
            )
            if use_distance_restraints:
                n_distance_restraints = int(
                    st.number_input(
                        "Enter number of distance restraints to use",
                        min_value=0,
                        max_value=None,
                        value=loaded_ui.n_distance_restraints,
                        step=1,
                        format=None,
                        key=None,
                    )
                )
                distance_restraints = loaded_ui.distance_restraints
                st.write(
                    "Enter the atom labels, distance and \
                        weight (separated by commas, e.g. C1,C2,1.54,0.5)"
                )
                if distance_restraints is None:
                    distance_restraints = defaultdict(str)
                for i in range(n_distance_restraints):
                    # st.write()
                    r = st.text_input(
                        f"Distance restraint {i + 1}:",
                        key=f"dr_{i + 1}",
                        value=distance_restraints[str(i)],
                    )
                    distance_restraints[str(i)] = r
            else:
                distance_restraints = None
                n_distance_restraints = 0

            use_angle_restraints = st.checkbox(
                "Use angle restraints", value=loaded_ui.use_angle_restraints
            )
            if use_angle_restraints:
                n_angle_restraints = int(
                    st.number_input(
                        "Enter number of angle restraints to use",
                        min_value=0,
                        max_value=None,
                        value=loaded_ui.n_angle_restraints,
                        step=1,
                        format=None,
                        key=None,
                    )
                )
                angle_restraints = loaded_ui.angle_restraints
                st.write(
                    "Enter the four atom labels, angle and weight "
                    "(separated by commas, e.g. C1,C2,C3,C4,121.1,0.5)"
                )
                if angle_restraints is None:
                    angle_restraints = defaultdict(str)
                for i in range(n_angle_restraints):
                    # st.write()
                    r = st.text_input(
                        f"Angle restraint {i + 1}:",
                        key=f"ar_{i + 1}",
                        value=angle_restraints[str(i)],
                    )
                    angle_restraints[str(i)] = r
            else:
                angle_restraints = None
                n_angle_restraints = 0

            use_torsion_restraints = st.checkbox(
                "Use torsion restraints", value=loaded_ui.use_torsion_restraints
            )
            if use_torsion_restraints:
                n_torsion_restraints = int(
                    st.number_input(
                        "Enter number of torsion restraints to use",
                        min_value=0,
                        max_value=None,
                        value=loaded_ui.n_torsion_restraints,
                        step=1,
                        format=None,
                        key=None,
                    )
                )
                torsion_restraints = loaded_ui.torsion_restraints
                st.write(
                    "Enter the atom labels, torsion angle and \
                        weight (separated by commas, e.g. C1,C2,C3,C4,121.1,0.5)"
                )
                if torsion_restraints is None:
                    torsion_restraints = defaultdict(str)
                for i in range(n_torsion_restraints):
                    # st.write()
                    r = st.text_input(
                        f"Torsion restraint {i + 1}:",
                        key=f"tr_{i + 1}",
                        value=torsion_restraints[str(i)],
                    )
                    torsion_restraints[str(i)] = r
            else:
                torsion_restraints = None
                n_torsion_restraints = 0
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
