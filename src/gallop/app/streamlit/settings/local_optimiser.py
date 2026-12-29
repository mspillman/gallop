"""Learning-rate and calculation controls for the Streamlit local settings panel."""

from __future__ import annotations

from typing import NamedTuple

import streamlit as st

from gallop.app.streamlit.settings.constants import (
    MEMORY_OPT_LABEL,
    MIN_ONE_CYCLE_COOLDOWN,
    MIN_ONE_CYCLE_LO_ITERS,
    MIN_ONE_CYCLE_OUTSIDE_COOLDOWN_ITERS,
    MIN_POSITIVE_WIDGET_VALUE,
)
from gallop.app.streamlit.settings.widgets import _clamp_float, _clamp_int, get_options
from gallop.config import RunSettings, UIState


class OptimiserControlValues(NamedTuple):
    """Raw values collected from the learning-rate and calculation widgets."""

    find_lr: bool
    find_lr_auto_mult: bool
    mult: float
    lr: float
    learning_rate_schedule: str
    n_cooldown: int
    loss: str
    reflection_percentage: float
    percentage_cutoff: float
    include_dw_factors: bool
    memory_opt: bool


def render_optimiser_controls(
    run_settings: RunSettings,
    loaded_run: RunSettings,
    loaded_ui: UIState,
) -> OptimiserControlValues:
    """Render learning-rate and calculation widgets and return their values."""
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
        n_cooldown = _clamp_int(int(loaded_run.optimiser.n_cooldown), 0, n_LO_iters)

    options = get_options(loaded_run.optimiser.loss.value, ["sum", "xlogx", "sse"])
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
    return OptimiserControlValues(
        find_lr=find_lr,
        find_lr_auto_mult=find_lr_auto_mult,
        mult=mult,
        lr=lr,
        learning_rate_schedule=learning_rate_schedule,
        n_cooldown=n_cooldown,
        loss=loss,
        reflection_percentage=reflection_percentage,
        percentage_cutoff=percentage_cutoff,
        include_dw_factors=include_dw_factors,
        memory_opt=memory_opt,
    )
