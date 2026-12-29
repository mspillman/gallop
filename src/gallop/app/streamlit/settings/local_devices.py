"""Device selector helpers for the Streamlit local-optimiser settings panel."""

from __future__ import annotations

import streamlit as st
import torch

from gallop.app.streamlit.settings.constants import MIN_POSITIVE_WIDGET_VALUE
from gallop.app.streamlit.settings.widgets import _clamp_float, get_options
from gallop.config import RunSettings


def gpu_labels() -> list[str]:
    """Return display labels for available CUDA devices plus the multi-GPU option."""
    labels = [
        f"{index} = {torch.cuda.get_device_name(index)}"
        for index in range(torch.cuda.device_count())
    ]
    if len(labels) > 1:
        labels.append("Multiple GPUs")
    return labels


def device_to_label(device: str, labels: list[str]) -> str:
    """Map a configured device value to its UI selector label."""
    if device == "auto":
        return "Auto"
    if device == "cpu":
        return "CPU"
    if device == "multi":
        return "Multiple GPUs"
    if device.startswith("cuda:"):
        index = device.split(":", 1)[1]
        return next(
            (label for label in labels if label.startswith(f"{index} = ")),
            "Auto",
        )
    return "Auto"


def label_to_device(label: str) -> str:
    """Map a UI device selector label to its configured device value."""
    if label == "Auto":
        return "auto"
    if label == "CPU":
        return "cpu"
    return f"cuda:{label.split(' = ')[0]}"


def select_device(
    loaded_run: RunSettings,
) -> tuple[str, list[tuple[int, float]] | None]:
    """Render the device selector and return the configured device and particle split."""
    labels = gpu_labels()
    if torch.cuda.is_available():
        device_options = ["Auto", "CPU"] + labels
        loaded_device = device_to_label(loaded_run.run.device, labels)
    else:
        device_options = ["CPU"]
        loaded_device = "CPU"
    options = get_options(loaded_device, device_options)
    selected_device = st.selectbox("Device to perform local optimisation (LO)", options)
    if selected_device != "Multiple GPUs":
        return label_to_device(selected_device), None
    st.write("Note: no progress bars in multi-GPU mode")
    available = [label for label in labels if label != "Multiple GPUs"]
    selected_gpus = st.multiselect(
        "Select GPUs to use",
        available,
        default=available,
    )
    existing = loaded_run.run.particle_division or []
    division_values: list[tuple[int, float]] = []
    for index, name in enumerate(selected_gpus):
        default_percentage = (
            existing[index][1]
            if index < len(existing)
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
        return loaded_run.run.device, loaded_run.run.particle_division
    return "multi", division_values
