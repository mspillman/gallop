"""Restraint-entry controls for the Streamlit local-optimiser settings panel."""

from __future__ import annotations

from collections import defaultdict

import streamlit as st

from gallop.config import UIState


def render_restraint_family(
    clipped_ui: UIState,
    loaded_ui: UIState,
    family: str,
) -> tuple[bool, int, dict[str, str] | None]:
    """Render one restraint family and return enabled flag, count and edited rows.

    Args:
        clipped_ui: Mutable in-progress UI state receiving edited fields.
        loaded_ui: Loaded UI state supplying initial widget values.
        family: One of ``distance``, ``angle`` or ``torsion``.

    Returns:
        Tuple ``(enabled, count, rows)`` where rows is None when disabled.
    """
    labels = {
        "distance": (
            "Use distance restraints",
            "Enter number of distance restraints to use",
            "Distance restraint",
            "dr_",
            "Enter the atom labels, distance and weight (separated by commas, "
            "e.g. C1,C2,1.54,0.5)",
            "use_distance_restraints",
            "n_distance_restraints",
            "distance_restraints",
        ),
        "angle": (
            "Use angle restraints",
            "Enter number of angle restraints to use",
            "Angle restraint",
            "ar_",
            "Enter the four atom labels, angle and weight (separated by commas, "
            "e.g. C1,C2,C3,C4,121.1,0.5)",
            "use_angle_restraints",
            "n_angle_restraints",
            "angle_restraints",
        ),
        "torsion": (
            "Use torsion restraints",
            "Enter number of torsion restraints to use",
            "Torsion restraint",
            "tr_",
            "Enter the atom labels, torsion angle and weight (separated by commas, "
            "e.g. C1,C2,C3,C4,121.1,0.5)",
            "use_torsion_restraints",
            "n_torsion_restraints",
            "torsion_restraints",
        ),
    }
    if family not in labels:
        raise ValueError(f"unknown restraint family {family!r}")
    (
        enable_label,
        count_label,
        row_label,
        key_prefix,
        prompt,
        use_attr,
        count_attr,
        rows_attr,
    ) = labels[family]
    use_flag = bool(st.checkbox(enable_label, value=getattr(loaded_ui, use_attr)))
    clipped = getattr(clipped_ui, rows_attr)
    if not use_flag:
        setattr(clipped_ui, use_attr, False)
        setattr(clipped_ui, count_attr, 0)
        setattr(clipped_ui, rows_attr, None)
        return False, 0, None
    count = int(
        st.number_input(
            count_label,
            min_value=0,
            max_value=None,
            value=getattr(loaded_ui, count_attr),
            step=1,
            format=None,
            key=None,
        )
    )
    rows = clipped if clipped is not None else defaultdict(str)
    st.write(prompt)
    for index in range(count):
        value = st.text_input(
            f"{row_label} {index + 1}:",
            key=f"{key_prefix}{index + 1}",
            value=rows[str(index)],
        )
        rows[str(index)] = value
    setattr(clipped_ui, use_attr, True)
    setattr(clipped_ui, count_attr, count)
    setattr(clipped_ui, rows_attr, rows)
    return True, count, rows
