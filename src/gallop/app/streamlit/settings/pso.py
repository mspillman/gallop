"""Streamlit particle-swarm settings panel."""

from __future__ import annotations

import streamlit as st

from gallop.app.streamlit.settings.constants import MIN_POSITIVE_WIDGET_VALUE
from gallop.app.streamlit.settings.widgets import (
    _clamp_float,
    _clamp_int,
    get_options,
)
from gallop.config import InertiaType, RunSettings, UIState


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
