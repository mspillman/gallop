"""
Provides functions for the web app focussed on user settings
"""

import sys
from collections import defaultdict
from pathlib import Path
from typing import TypeVar

import streamlit as st
import torch

# GALLOP related
import gallop
from gallop.config import (
    InertiaType,
    LearningRateSchedule,
    Loss,
    Optimizer,
    RestraintWeightType,
    RunSettings,
    UIState,
    load_settings_document,
    save_settings_document,
)
from gallop.optim.schedules import (
    MIN_ONE_CYCLE_COOLDOWN,
    MIN_ONE_CYCLE_WARMUP_ITERATIONS,
)

_Option = TypeVar("_Option")


def get_options(value: _Option, options: list[_Option]) -> list[_Option]:
    """Return the saved option first without mutating the caller's option list."""
    remaining = list(options)
    if value in remaining:
        remaining.remove(value)
    else:
        st.warning(f"Unknown option loaded from settings file: {value}")
    return [value, *remaining]


DEFAULT_SETTINGS_FILENAME = "Default.json"
MEMORY_OPT_LABEL = "Reduce local optimisation speed to improve GPU memory use"
MIN_ONE_CYCLE_OUTSIDE_COOLDOWN_ITERS = MIN_ONE_CYCLE_WARMUP_ITERATIONS
MIN_ONE_CYCLE_LO_ITERS = MIN_ONE_CYCLE_COOLDOWN + MIN_ONE_CYCLE_OUTSIDE_COOLDOWN_ITERS
MIN_POSITIVE_WIDGET_VALUE = 0.0001


def _clamp_int(value: int, minimum: int, maximum: int) -> int:
    """Clamp an integer widget value into an inclusive range."""
    return max(minimum, min(int(value), maximum))


def _clamp_float(value: float, minimum: float, maximum: float) -> float:
    """Clamp a floating-point widget value into an inclusive range."""
    return max(minimum, min(float(value), maximum))


def _platform_data_root() -> Path:
    """Return the platform-specific root for per-user application data.

    The root is derived from the home directory; environment overrides such as
    LOCALAPPDATA or XDG_DATA_HOME are not consulted.
    """
    home = Path.home()
    if sys.platform == "win32":
        return home / "AppData" / "Local"
    if sys.platform == "darwin":
        return home / "Library" / "Application Support"
    return home / ".local" / "share"


def user_settings_dir() -> Path:
    """Return the user-writable directory holding saved settings documents."""
    return _platform_data_root() / "gallop" / "user_settings"


def packaged_default_settings_path() -> Path:
    """Return the path of the read-only shipped default settings document."""
    package_dir = Path(gallop.__file__).resolve().parent
    return package_dir / "user_settings" / DEFAULT_SETTINGS_FILENAME


def settings_path(filename: str) -> Path:
    """Return the user-directory path for one settings document filename."""
    name = Path(filename).name
    if name in {"", ".", ".."}:
        raise ValueError(f"invalid settings filename: {filename!r}")
    return user_settings_dir() / name


def _load_settings_path(filename: str) -> Path:
    """Resolve a load path, falling back to the shipped default when absent."""
    candidate = settings_path(filename)
    if candidate.is_file() or filename != DEFAULT_SETTINGS_FILENAME:
        return candidate
    return packaged_default_settings_path()


def _available_settings_filenames() -> list[str]:
    """List the shipped default and user-saved settings filenames."""
    directory = user_settings_dir()
    user_files: list[str] = []
    if directory.is_dir():
        user_files = sorted(
            path.name for path in directory.glob("*.json") if path.is_file()
        )
    if DEFAULT_SETTINGS_FILENAME in user_files:
        user_files.remove(DEFAULT_SETTINGS_FILENAME)
    return [DEFAULT_SETTINGS_FILENAME, *user_files]


def load_settings() -> tuple[RunSettings, UIState, str]:
    """Render the load-settings sidebar form and return typed settings and filename."""
    all_settings = RunSettings()
    ui_state = UIState()
    filename = DEFAULT_SETTINGS_FILENAME
    with st.sidebar.expander(label="Load settings", expanded=False):
        with st.form(key="loadsettings"):
            settings_files = get_options(
                DEFAULT_SETTINGS_FILENAME, _available_settings_filenames()
            )
            filename = st.selectbox(
                "Choose settings file to load",
                settings_files,
                key="load_settings",
            )
            st.form_submit_button(label="Load")
            try:
                all_settings, ui_state = load_settings_document(
                    _load_settings_path(filename)
                )
                st.success(f"Loaded settings from {filename}")
            except (OSError, ValueError) as exc:
                st.error(f"Could not load settings from {filename}: {exc}")
    return all_settings, ui_state, filename


def save_settings(run_settings: RunSettings, ui_state: UIState, filename: str) -> None:
    """Render the save-settings sidebar form and write the JSON document."""
    with st.sidebar.expander(label="Save settings", expanded=False):
        settings_name = st.text_input(
            "Enter name to save",
            value=filename,
            max_chars=None,
            key=None,
            type="default",
        )
        if settings_name != "":
            if st.button("Save"):
                if not settings_name.endswith(".json"):
                    settings_name = settings_name + ".json"
                try:
                    document_path = settings_path(settings_name)
                    document_path.parent.mkdir(parents=True, exist_ok=True)
                    save_settings_document(document_path, run_settings, ui_state)
                except (OSError, ValueError) as exc:
                    st.error(f"Could not save settings to {settings_name}: {exc}")
                else:
                    st.success("Saved")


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
                "Save animation of trajectory of best particle during LO",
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


def pso_settings(
    run_settings: RunSettings,
    ui_state: UIState,
    loaded_run: RunSettings,
    loaded_ui: UIState,
) -> tuple[RunSettings, UIState]:
    """Render and return the particle-swarm settings."""
    # Particle Swarm settings
    with st.sidebar.expander(label="Particle Swarm", expanded=False):
        standard, advanced = st.tabs(["Standard", "Advanced"])
        with standard:
            run_settings.pso.n_swarms = max(
                1,
                int(
                    st.number_input(
                        "Number of swarms",
                        min_value=1,
                        max_value=None,
                        value=max(1, int(loaded_run.pso.n_swarms)),
                        step=1,
                        format=None,
                        key=None,
                    )
                ),
            )
            run_settings.pso.swarm_size = max(
                1,
                int(
                    st.number_input(
                        "Number of particles per swarm",
                        min_value=1,
                        max_value=None,
                        value=max(1, int(loaded_run.pso.swarm_size)),
                        step=100,
                        format=None,
                        key=None,
                    )
                ),
            )
            st.write(
                "Total particles =",
                run_settings.pso.n_swarms * run_settings.pso.swarm_size,
            )
            run_settings.pso.global_update = st.checkbox(
                "Periodic all-swarm global update",
                value=loaded_run.pso.global_update,
                key=None,
            )
            n_GALLOP_iters = int(run_settings.run.n_GALLOP_iters)
            if run_settings.pso.global_update:
                run_settings.pso.global_update_freq = _clamp_int(
                    int(
                        st.number_input(
                            "All-swarm global update frequency",
                            min_value=1,
                            max_value=n_GALLOP_iters,
                            value=_clamp_int(
                                int(loaded_run.pso.global_update_freq),
                                1,
                                n_GALLOP_iters,
                            ),
                            step=1,
                            format=None,
                            key=None,
                        )
                    ),
                    1,
                    n_GALLOP_iters,
                )
            else:
                run_settings.pso.global_update_freq = n_GALLOP_iters
            run_settings.pso.randomise_worst = st.checkbox(
                "Periodically randomise the worst performing particles",
                value=loaded_run.pso.randomise_worst,
                key=None,
            )
            if run_settings.pso.randomise_worst:
                run_settings.pso.randomise_percentage = _clamp_float(
                    st.number_input(
                        "Percentage of worst performing particles to randomise",
                        min_value=0.0,
                        max_value=100.0,
                        value=_clamp_float(
                            float(loaded_run.pso.randomise_percentage), 0.0, 100.0
                        ),
                        step=10.0,
                        format=None,
                        key=None,
                    ),
                    0.0,
                    100.0,
                )
                run_settings.pso.randomise_freq = _clamp_int(
                    int(
                        st.number_input(
                            "Randomisation frequency",
                            min_value=1,
                            max_value=n_GALLOP_iters,
                            value=_clamp_int(
                                int(loaded_run.pso.randomise_freq),
                                1,
                                n_GALLOP_iters,
                            ),
                            step=1,
                            format=None,
                            key=None,
                        )
                    ),
                    1,
                    n_GALLOP_iters,
                )

            else:
                run_settings.pso.randomise_percentage = (
                    loaded_run.pso.randomise_percentage
                )
                run_settings.pso.randomise_freq = n_GALLOP_iters + 1
        with advanced:
            c1 = max(
                0.0,
                float(
                    st.number_input(
                        "c1 (social component)",
                        min_value=0.0,
                        max_value=None,
                        value=max(0.0, float(loaded_run.pso.c1)),
                        step=0.1,
                    )
                ),
            )
            c2 = max(
                0.0,
                float(
                    st.number_input(
                        "c2 (cognitive component)",
                        min_value=0.0,
                        max_value=None,
                        value=max(0.0, float(loaded_run.pso.c2)),
                        step=0.1,
                    )
                ),
            )
            options = get_options(
                loaded_run.pso.inertia_type.value,
                ["ranked", "random", "constant"],
            )
            inertia_type = st.selectbox("Inertia type", options)
            if inertia_type == "constant":
                inertia = max(
                    0.0,
                    float(
                        st.number_input(
                            "Inertia",
                            min_value=0.0,
                            max_value=None,
                            value=max(0.0, float(loaded_run.pso.inertia)),
                            step=0.01,
                            format=None,
                            key=None,
                        )
                    ),
                )
                inertia_bounds = loaded_run.pso.inertia_bounds
            else:
                lower = max(
                    0.0,
                    float(
                        st.number_input(
                            "Lower inertia bound",
                            min_value=0.0,
                            max_value=None,
                            value=max(0.0, float(loaded_run.pso.inertia_bounds[0])),
                            step=0.05,
                        )
                    ),
                )
                upper = max(
                    lower,
                    float(
                        st.number_input(
                            "Upper inertia bound",
                            min_value=lower,
                            max_value=None,
                            value=max(lower, float(loaded_run.pso.inertia_bounds[1])),
                            step=0.05,
                        )
                    ),
                )
                inertia_bounds = (lower, upper)
                inertia = max(0.0, float(loaded_run.pso.inertia))
            limit_velocity = st.checkbox(
                "Limit velocity", value=loaded_run.pso.limit_velocity, key=None
            )
            if limit_velocity:
                vmax = max(
                    MIN_POSITIVE_WIDGET_VALUE,
                    float(
                        st.number_input(
                            "Maximum absolute velocity",
                            min_value=MIN_POSITIVE_WIDGET_VALUE,
                            max_value=None,
                            value=max(
                                MIN_POSITIVE_WIDGET_VALUE,
                                float(loaded_run.pso.vmax),
                            ),
                            step=0.05,
                        )
                    ),
                )
            else:
                vmax = max(MIN_POSITIVE_WIDGET_VALUE, float(loaded_run.pso.vmax))
    run_settings.pso.c1 = c1
    run_settings.pso.c2 = c2
    run_settings.pso.inertia_type = InertiaType(inertia_type)
    run_settings.pso.inertia = inertia
    run_settings.pso.inertia_bounds = inertia_bounds
    run_settings.pso.limit_velocity = limit_velocity
    run_settings.pso.vmax = vmax
    return run_settings, ui_state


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
