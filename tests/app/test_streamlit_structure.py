"""Streamlit restraint-row parsing and application tests."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from gallop.api.results import run_settings_to_settings
from gallop.config import RunSettings, UIState

pytest.importorskip("streamlit")

from gallop.app.streamlit import structure  # noqa: E402


pytestmark = pytest.mark.ui


@contextmanager
def _noop_context(*args: Any, **kwargs: Any) -> Iterator[None]:
    """Act as a Streamlit context manager without rendering."""
    del args, kwargs
    yield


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
def test_add_data_forwards_program_source_and_cutoff(
    program: str, filename: str, expected_source: str
) -> None:
    """Each Pawley program loads through its registered source and percentage cutoff."""
    target = Mock()
    run_settings = RunSettings(calculation={"percentage_cutoff": 35.0})
    structure.add_data(
        target, run_settings, program, filename, filename, filename, None, None, None
    )
    target.add_data.assert_called_once_with(
        filename, source=expected_source, percentage_cutoff=35.0
    )


def test_add_data_shelx_prefers_cif_over_ins_and_forwards_hkl() -> None:
    """SHELX loads cell/space-group data from a CIF when both CIF and INS exist."""
    target = Mock()
    run_settings = RunSettings()
    structure.add_data(
        target,
        run_settings,
        "SHELX (experimental)",
        None,
        None,
        None,
        "structure.cif",
        "structure.ins",
        "data.hkl",
    )
    target.add_data.assert_called_once_with(
        "structure.cif", hklfile="data.hkl", source="SHELX"
    )
    target.reset_mock()
    structure.add_data(
        target,
        run_settings,
        "SHELX (experimental)",
        None,
        None,
        None,
        None,
        "structure.ins",
        "data.hkl",
    )
    target.add_data.assert_called_once_with(
        "structure.ins", hklfile="data.hkl", source="SHELX"
    )


def test_add_zmatrices_sorts_and_warns_for_hydrogen_torsion_definitions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hydrogen torsion definitions disable H removal after adding sorted Z-matrices."""
    added: list[str] = []
    warnings: list[str] = []

    def fake_read_fragment(path: str) -> object:
        """Return a stand-in fragment that flags only one Z-matrix as H-dependent."""
        return SimpleNamespace(H_atom_torsion_defs=path == "b.zmatrix")

    def fake_add_zmatrix(target: object, path: str) -> None:
        """Record one added Z-matrix path."""
        del target
        added.append(path)

    def record_markdown(message: str) -> None:
        """Capture a rendered markdown warning."""
        warnings.append(message)

    def record_write(message: str) -> None:
        """Capture a rendered status write."""
        warnings.append(message)

    monkeypatch.setattr(structure, "read_fragment", fake_read_fragment)
    monkeypatch.setattr(structure, "add_zmatrix", fake_add_zmatrix)
    monkeypatch.setattr(structure.st, "markdown", record_markdown)
    monkeypatch.setattr(structure.st, "write", record_write)
    target = SimpleNamespace(ignore_H_atoms=True)
    structure.add_zmatrices(
        target,
        ["c.zmatrix", "b.zmatrix", "a.zmatrix"],
        RunSettings(structure={"ignore_H_atoms": True}),
    )
    assert added == ["a.zmatrix", "b.zmatrix", "c.zmatrix"]
    assert target.ignore_H_atoms is False
    assert any(
        "H-atoms used to define refineable torsion angles" in item for item in warnings
    )


def test_add_zmatrices_adds_directly_when_hydrogen_removal_is_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With hydrogen removal disabled, Z-matrices are added without warnings or flipping."""
    added: list[str] = []
    warnings: list[str] = []

    def fake_read_fragment(path: str) -> object:
        """Return a stand-in fragment that flags the Z-matrix as H-dependent."""
        del path
        return SimpleNamespace(H_atom_torsion_defs=True)

    def fake_add_zmatrix(target: object, path: str) -> None:
        """Record one added Z-matrix path."""
        del target
        added.append(path)

    def record_message(message: str) -> None:
        """Capture a rendered warning."""
        warnings.append(message)

    monkeypatch.setattr(structure, "read_fragment", fake_read_fragment)
    monkeypatch.setattr(structure, "add_zmatrix", fake_add_zmatrix)
    monkeypatch.setattr(structure.st, "markdown", record_message)
    monkeypatch.setattr(structure.st, "write", record_message)
    target = SimpleNamespace(ignore_H_atoms=False)
    structure.add_zmatrices(
        target,
        ["b.zmatrix"],
        RunSettings(structure={"ignore_H_atoms": False}),
    )
    assert added == ["b.zmatrix"]
    assert target.ignore_H_atoms is False
    assert warnings == []


def test_apply_ui_restraints_parses_torsion_rows_and_skips_blank_or_disabled_rows() -> (
    None
):
    """Enabled torsion rows map four atoms plus value and weight; blank rows are skipped."""
    target = Mock()
    ui_state = UIState(
        use_distance_restraints=False,
        distance_restraints={"0": "C1, O1, 1.54, 0.5"},
        use_torsion_restraints=True,
        torsion_restraints={"0": "C1, C2, C3, C4, 180.0, 0.1", "1": "  "},
    )
    structure.apply_ui_restraints(target, ui_state)
    target.add_restraint.assert_called_once_with(
        {
            "type": "torsion",
            "atom1": "C1",
            "atom2": "C2",
            "atom3": "C3",
            "atom4": "C4",
            "value": 180.0,
            "weight": 0.1,
        }
    )


@pytest.mark.parametrize(
    ("percentage", "expected"),
    [(0.1, 1), (25.0, 3), (50.0, 5), (100.0, 10)],
)
def test_reflection_count_rounds_up_and_clamps_to_hkl_length(
    percentage: float, expected: int
) -> None:
    """The selected reflection count rounds up and never exceeds available reflections."""
    target = SimpleNamespace(hkl=[0] * 10)
    run_settings = RunSettings(calculation={"reflection_percentage": percentage})
    assert structure.reflection_count(target, run_settings) == expected


def test_minimiser_device_maps_cpu_auto_and_multi_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concrete devices resolve through the core device policy, including the first split GPU."""
    requested: list[str] = []

    def fake_resolve_device(device: str) -> torch.device:
        """Record the requested device and return a CPU device for assertions."""
        requested.append(device)
        return torch.device("cpu")

    monkeypatch.setattr(structure, "resolve_device", fake_resolve_device)
    assert structure.minimiser_device(RunSettings()) == torch.device("cpu")
    assert structure.minimiser_device(
        RunSettings(run={"device": "cpu"})
    ) == torch.device("cpu")
    multi_settings = RunSettings(
        run={"device": "multi", "particle_division": [(1, 60.0), (0, 40.0)]}
    )
    assert structure.minimiser_device(multi_settings) == torch.device("cpu")
    assert requested == ["auto", "cpu", "cuda:1"]


def test_get_swarm_forwards_typed_pso_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Swarm construction receives computed particle counts, inertia and frozen settings."""
    calls: list[dict[str, object]] = []

    def fake_swarm(**kwargs: object) -> object:
        """Record the Swarm constructor arguments and return a sentinel object."""
        calls.append(kwargs)
        return sentinel

    sentinel = object()
    monkeypatch.setattr(structure.optim.swarm, "Swarm", fake_swarm)
    run_settings = RunSettings(
        pso={
            "n_swarms": 3,
            "swarm_size": 4,
            "global_update": True,
            "global_update_freq": 4,
            "inertia_type": "ranked",
            "inertia_bounds": (0.1, 0.5),
            "c1": 1.25,
            "c2": 1.75,
            "limit_velocity": False,
            "vmax": 0.5,
        },
        backend={"triton_block_s": 64},
    )
    target = object()
    assert structure.get_swarm(target, run_settings) is sentinel
    captured = calls[0]
    assert captured["Crystal"] is target
    assert captured["settings"] == run_settings_to_settings(run_settings)
    assert captured["n_particles"] == 12
    assert captured["n_swarms"] == 3
    assert captured["inertia"] == "ranked"
    assert captured["inertia_bounds"] == (0.1, 0.5)
    assert captured["c1"] == 1.25
    assert captured["c2"] == 1.75
    assert captured["limit_velocity"] is False
    assert captured["vmax"] == 0.5
    assert captured["global_update"] is True
    assert captured["global_update_freq"] == 4

    constant_settings = RunSettings(
        pso={
            "inertia_type": "constant",
            "inertia": 0.55,
            "n_swarms": 2,
            "swarm_size": 5,
        }
    )
    structure.get_swarm(target, constant_settings)
    assert calls[1]["inertia"] == 0.55
    assert calls[1]["n_particles"] == 10


def test_find_learning_rate_reports_memory_and_unknown_runtime_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Runtime failures in the learning-rate finder are reported without propagating."""

    def fake_columns(spec: object) -> tuple[object, object]:
        """Return inert column contexts."""
        del spec
        return _noop_context(), _noop_context()

    def fake_make_callback() -> object:
        """Return an inert progress callback factory result."""
        return lambda iteration, total, value: None

    monkeypatch.setattr(structure.st, "columns", fake_columns)
    monkeypatch.setattr(structure, "make_local_progress_callback", fake_make_callback)
    errors: list[str] = []
    writes: list[str] = []
    texts: list[str] = []
    monkeypatch.setattr(structure.st, "error", lambda message: errors.append(message))
    monkeypatch.setattr(structure.st, "write", lambda *args: writes.append(str(args)))
    monkeypatch.setattr(structure.st, "text", lambda message: texts.append(message))
    monkeypatch.setattr(
        structure,
        "resolve_device",
        lambda device: torch.device("cpu"),
    )
    run_settings = RunSettings(run={"device": "cpu"})
    target = SimpleNamespace(hkl=[0] * 10)
    external = [0.0] * 4
    internal = [0.0] * 4
    for message, expected_error in (
        ("out of memory", "GPU memory error! Reset GALLOP, then:"),
        ("unexpected failure", "An unknown error occured"),
    ):

        def failing_find_learning_rate(struct: object, **kwargs: object) -> object:
            """Raise the configured runtime failure."""
            del struct, kwargs
            raise RuntimeError(message)

        monkeypatch.setattr(
            structure.optim.local, "find_learning_rate", failing_find_learning_rate
        )
        returned_settings, learning_rate, failed = structure.find_learning_rate(
            run_settings.model_copy(deep=True),
            UIState(),
            target,
            external,
            internal,
            False,
            1,
        )
        assert failed is True
        assert learning_rate == run_settings.optimiser.lr
        assert returned_settings.optimiser.lr == run_settings.optimiser.lr
        assert errors[-1] == expected_error
        assert texts[-1] == message
    assert any("Try reducing" in item for item in writes)


@pytest.mark.parametrize(
    ("find_lr_auto_mult", "initial_mult", "expected_mult"),
    [(True, 0.5, 0.75), (False, 0.5, 0.5)],
)
def test_find_learning_rate_plots_and_updates_learning_rate_and_mult(
    monkeypatch: pytest.MonkeyPatch,
    find_lr_auto_mult: bool,
    initial_mult: float,
    expected_mult: float,
) -> None:
    """A successful sweep updates the learning rate and only updates mult when automatic."""
    captured: dict[str, object] = {}
    writes: list[str] = []
    plotted: list[object] = []
    errors: list[str] = []
    axes = [Mock(), Mock()]

    def fake_columns(spec: object) -> tuple[object, object]:
        """Return inert column contexts."""
        del spec
        return _NoopColumn(), _NoopColumn()

    def fake_make_callback() -> object:
        """Return an inert progress callback."""

        def callback(iteration: int, total: int, value: float) -> None:
            """Accept progress updates without rendering."""
            del iteration, total, value

        return callback

    def fake_find_learning_rate(struct: object, **kwargs: object) -> object:
        """Record arguments and return deterministic learning-rate trial arrays."""
        del struct
        captured.update(kwargs)
        return (
            np.array([-2.0, -1.0, 0.0]),
            np.array([10.0, 5.0, 2.0]),
            0.75,
            0.03,
        )

    def fake_subplots(*args: Any, **kwargs: Any) -> tuple[object, list[Mock]]:
        """Return a mock figure and two mock axes."""
        del args, kwargs
        return Mock(), axes

    def fake_is_available() -> bool:
        """Report that CUDA is unavailable during the test."""
        return False

    def record_write(*args: Any) -> None:
        """Capture diagnostic text written by the learning-rate plot."""
        writes.append(" ".join(str(arg) for arg in args))

    monkeypatch.setattr(structure.st, "columns", fake_columns)
    monkeypatch.setattr(structure, "make_local_progress_callback", fake_make_callback)
    monkeypatch.setattr(
        structure.optim.local, "find_learning_rate", fake_find_learning_rate
    )
    monkeypatch.setattr(structure.plt, "subplots", fake_subplots)
    monkeypatch.setattr(structure.st, "expander", _noop_context)
    monkeypatch.setattr(structure.st, "write", record_write)
    monkeypatch.setattr(structure.st, "error", lambda message: errors.append(message))
    monkeypatch.setattr(structure.st, "pyplot", lambda figure: plotted.append(figure))
    monkeypatch.setattr(structure.torch.cuda, "is_available", fake_is_available)
    run_settings = RunSettings(
        run={"device": "cpu"},
        optimiser={
            "find_lr": True,
            "find_lr_auto_mult": find_lr_auto_mult,
            "mult": initial_mult,
        },
    )
    target = SimpleNamespace(hkl=[0] * 10)
    returned, learning_rate, failed = structure.find_learning_rate(
        run_settings,
        UIState(),
        target,
        [0.0] * 4,
        [0.0] * 4,
        False,
        1,
    )
    assert failed is False
    assert learning_rate == 0.03
    assert returned.optimiser.lr == 0.03
    assert returned.optimiser.mult == expected_mult
    assert captured["multiplication_factor"] == (
        None if find_lr_auto_mult else initial_mult
    )
    assert errors == []
    assert len(plotted) == 1
    assert axes[0].plot.call_count == 1
    assert any("Learning rate:" in item for item in writes)
    assert any("Mult:" in item for item in writes) is find_lr_auto_mult


class _NoopColumn:
    """Reusable column stand-in supporting repeated context entry."""

    def __enter__(self) -> _NoopColumn:
        """Enter the column context."""
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        """Exit the column context without suppressing exceptions."""
        del exc_type, exc, tb
        return None
