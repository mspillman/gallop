"""Streamlit restraint-row parsing and application tests."""

from __future__ import annotations

from unittest.mock import Mock

import pytest

from gallop.config import UIState

pytest.importorskip("streamlit")

from gallop.app.streamlit import structure  # noqa: E402


pytestmark = pytest.mark.ui


def test_six_field_angle_restraint_maps_four_atoms_value_and_weight() -> None:
    """A six-field angle row supplies four distinct atoms plus value and weight."""
    target = Mock()

    structure._add_ui_restraint(
        target, ["C1", "C2", "C3", "C4", "121.1", "0.5"], "angle"
    )

    target.add_restraint.assert_called_once_with(
        {
            "type": "angle",
            "atom1": "C1",
            "atom2": "C2",
            "atom3": "C3",
            "atom4": "C4",
            "value": 121.1,
            "weight": 0.5,
        }
    )


def test_five_field_angle_restraint_is_rejected() -> None:
    """A five-field angle row is rejected rather than duplicating an atom."""
    target = Mock()

    with pytest.raises(ValueError, match="requires 6 fields"):
        structure._add_ui_restraint(target, ["C1", "C2", "C3", "121.1", "0.5"], "angle")
    target.add_restraint.assert_not_called()


def test_restraint_rejects_empty_atom_fields_and_non_numeric_values() -> None:
    """Malformed restraint rows raise descriptive validation errors."""
    target = Mock()
    with pytest.raises(ValueError, match="empty"):
        structure._add_ui_restraint(target, ["C1", "", "1.5", "0.5"], "distance")
    with pytest.raises(ValueError, match="numbers"):
        structure._add_ui_restraint(target, ["C1", "C2", "far", "0.5"], "distance")
    with pytest.raises(ValueError, match="requires 4 fields"):
        structure._add_ui_restraint(
            target, ["C1", "C2", "C3", "C4", "180.0", "0.1"], "distance"
        )


def test_apply_ui_restraints_parses_enabled_rows() -> None:
    """Enabled UI restraint rows are split, trimmed and added to the structure."""
    target = Mock()
    ui_state = UIState(
        use_distance_restraints=True,
        distance_restraints={"0": "C1, O1, 1.54, 0.5"},
        use_angle_restraints=True,
        angle_restraints={"0": "C1, C2, C3, C4, 120.0, 0.2"},
    )

    structure.apply_ui_restraints(target, ui_state)

    assert target.add_restraint.call_count == 2
    distance = target.add_restraint.call_args_list[0].args[0]
    angle = target.add_restraint.call_args_list[1].args[0]
    assert distance == {
        "type": "distance",
        "atom1": "C1",
        "atom2": "O1",
        "value": 1.54,
        "weight": 0.5,
    }
    assert angle["atom4"] == "C4"
    assert angle["value"] == 120.0


def test_apply_ui_restraints_reports_invalid_row() -> None:
    """Applying a malformed enabled restraint row raises a validation error."""
    target = Mock()
    ui_state = UIState(
        use_angle_restraints=True,
        angle_restraints={"0": "C1,C2,C3,120.0,0.2"},
    )
    with pytest.raises(ValueError, match="requires 6 fields"):
        structure.apply_ui_restraints(target, ui_state)
    target.add_restraint.assert_not_called()
