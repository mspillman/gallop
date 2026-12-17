"""Streamlit restraint-row parsing, request building and naming tests."""

from __future__ import annotations

from unittest.mock import Mock

import pytest

from gallop.config import RunRequest, RunSettings, UIState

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


def test_get_name_derives_name_from_selected_program_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Derived structure names strip the selected program extension or use a URI-like path."""
    del monkeypatch
    cases = [
        ("DASH", "/data/Verap.sdi", None, None, None, None, "Verap"),
        ("GSAS-II", None, "/data/MyProject.gpx", None, None, None, "MyProject"),
        (
            "TOPAS (experimental)",
            None,
            None,
            "/data/TopasRun.out",
            None,
            None,
            "TopasRun",
        ),
        (
            "SHELX (experimental)",
            None,
            None,
            None,
            "/data/SX.cif",
            "/data/SX.ins",
            "SX",
        ),
        ("SHELX (experimental)", None, None, None, None, "/data/Only.ins", "Only"),
    ]
    for program, sdi, gpx, out, cif, ins, expected in cases:
        name = structure.get_name(
            RunSettings(), UIState(), program, sdi, gpx, out, cif, ins
        )
        assert name == expected


def test_get_name_prefers_explicit_name_and_derives_for_placeholder() -> None:
    """An explicit name wins over filenames; placeholder names fall back to derivation."""
    assert (
        structure.get_name(
            RunSettings(),
            UIState(structure_name="My Structure"),
            "DASH",
            "/data/Verap.sdi",
            None,
            None,
            None,
            None,
        )
        == "My Structure"
    )
    assert (
        structure.get_name(
            RunSettings(),
            UIState(structure_name="Enter_structure_name"),
            "DASH",
            "/data/Verap.sdi",
            None,
            None,
            None,
            None,
        )
        == "Verap"
    )
    assert (
        structure.get_name(
            RunSettings(),
            UIState(structure_name=""),
            "DASH",
            "/data/Verap.sdi",
            None,
            None,
            None,
            None,
        )
        == "Verap"
    )


def test_get_name_requires_shelx_cif_or_ins() -> None:
    """SHELX inputs without either a CIF or INS file raise a clear error."""
    with pytest.raises(ValueError, match="cif or ins"):
        structure.get_name(
            RunSettings(),
            UIState(),
            "SHELX (experimental)",
            None,
            None,
            None,
            None,
            None,
        )


@pytest.mark.parametrize(
    ("program", "filename", "expected_source"),
    [
        ("DASH", "example.sdi", "DASH"),
        ("GSAS-II", "example.gpx", "GSAS"),
        ("TOPAS (experimental)", "example.out", "TOPAS"),
    ],
)
def test_build_run_request_forwards_program_source_and_cutoff(
    program: str, filename: str, expected_source: str
) -> None:
    """Each Pawley program maps to its registered source and configured cutoff."""
    run_settings = RunSettings(calculation={"percentage_cutoff": 35.0})
    request = structure.build_run_request(
        run_settings,
        UIState(structure_name="Example"),
        program,
        filename,
        filename,
        filename,
        None,
        None,
        None,
        ["b.zmatrix", "a.zmatrix"],
        use_profile=True,
        step=4,
        dbf="bias.dbf",
    )
    assert isinstance(request, RunRequest)
    assert request.source == expected_source
    assert request.data_file == filename
    assert request.hkl_file is None
    assert request.percentage_cutoff == 35.0
    assert request.name == "Example"
    assert request.zmatrices == ["b.zmatrix", "a.zmatrix"]
    assert request.profile is True
    assert request.step == 4
    assert request.mdb_file == "bias.dbf"
    assert request.save_cif is False
    assert request.use_progress_bar is False


def test_build_run_request_shelx_prefers_cif_over_ins_and_forwards_hkl() -> None:
    """SHELX requests load cell/space-group data from a CIF when both CIF and INS exist."""
    run_settings = RunSettings(calculation={"percentage_cutoff": 35.0})
    ui_state = UIState(structure_name="SX")
    request = structure.build_run_request(
        run_settings,
        ui_state,
        "SHELX (experimental)",
        None,
        None,
        None,
        "structure.cif",
        "structure.ins",
        "data.hkl",
        ["mol.zmatrix"],
        use_profile=False,
        step=1,
        dbf=None,
    )
    assert request.data_file == "structure.cif"
    assert request.hkl_file == "data.hkl"
    assert request.source == "SHELX"
    assert request.percentage_cutoff is None
    request = structure.build_run_request(
        run_settings,
        ui_state,
        "SHELX (experimental)",
        None,
        None,
        None,
        None,
        "structure.ins",
        "data.hkl",
        ["mol.zmatrix"],
        use_profile=False,
        step=1,
        dbf=None,
    )
    assert request.data_file == "structure.ins"
    assert request.hkl_file == "data.hkl"
    assert request.source == "SHELX"
    assert request.percentage_cutoff is None


def test_build_run_request_forwards_animation_and_template_name() -> None:
    """UI animation state becomes trajectory saving and blank names derive from input."""
    request = structure.build_run_request(
        RunSettings(),
        UIState(animate_structure=True),
        "DASH",
        "/data/Verap.sdi",
        None,
        None,
        None,
        None,
        None,
        ["mol.zmatrix"],
        use_profile=False,
        step=1,
        dbf=None,
    )
    assert request.name == "Verap"
    assert request.save_trajectories is True
    assert request.zmatrices == ["mol.zmatrix"]


def test_build_run_request_rejects_missing_program_input() -> None:
    """A selected Pawley program without its input file raises a clear error."""
    with pytest.raises(ValueError, match=r"\.sdi"):
        structure.build_run_request(
            RunSettings(),
            UIState(structure_name="Example"),
            "DASH",
            None,
            None,
            None,
            None,
            None,
            None,
            ["mol.zmatrix"],
            use_profile=False,
            step=1,
            dbf=None,
        )
