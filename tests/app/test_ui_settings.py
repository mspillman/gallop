"""UI settings schema, widget-mapping and settings-merge tests."""

from __future__ import annotations

import ast
import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import streamlit as st
import torch

from gallop.config import (
    BackendSettings,
    CalculationSettings,
    LocalOptimiserSettings,
    ParticleSwarmSettings,
    RunControlSettings,
    RunSettings,
    StructureSettings,
    UIState,
    load_settings_document,
)

pytest.importorskip("streamlit")

from gallop.app.streamlit import files  # noqa: E402
from gallop.app.streamlit import settings as ui_settings

pytestmark = pytest.mark.ui

_SECTION_MODELS = {
    "run": RunControlSettings,
    "structure": StructureSettings,
    "calculation": CalculationSettings,
    "optimiser": LocalOptimiserSettings,
    "pso": ParticleSwarmSettings,
    "backend": BackendSettings,
}


@contextmanager
def _noop_context(*args: Any, **kwargs: Any) -> Iterator[None]:
    """Act as a Streamlit container context manager without rendering."""
    del args, kwargs
    yield


def _install_settings_widgets(
    monkeypatch: pytest.MonkeyPatch,
    *,
    numbers: dict[str, Any] | None = None,
    checkboxes: dict[str, bool] | None = None,
    selectboxes: dict[str, Any] | None = None,
    texts: dict[str, str] | None = None,
    multiselects: dict[str, list[Any]] | None = None,
) -> dict[str, list[str]]:
    """Patch Streamlit widgets used by the settings panels and capture messages."""
    number_overrides = numbers or {}
    checkbox_overrides = checkboxes or {}
    select_overrides = selectboxes or {}
    text_overrides = texts or {}
    multiselect_overrides = multiselects or {}
    captured: dict[str, Any] = {
        "warnings": [],
        "errors": [],
        "writes": [],
        "bounds": {},
    }

    def fake_tabs(*args: Any, **kwargs: Any) -> tuple[Any, Any]:
        """Return two inert tab contexts."""
        del args, kwargs
        return _noop_context(), _noop_context()

    def fake_number_input(label: str, *args: Any, **kwargs: Any) -> Any:
        """Return a configured numeric value or default after checking widget bounds."""
        del args
        default = kwargs.get("value", 0)
        value = number_overrides.get(label, default)
        minimum = kwargs.get("min_value")
        maximum = kwargs.get("max_value")
        if minimum is not None and value < minimum:
            raise ValueError(f"{label}: value {value} is below min_value {minimum}")
        if maximum is not None and value > maximum:
            raise ValueError(f"{label}: value {value} is above max_value {maximum}")
        captured["bounds"][label] = (minimum, maximum, value)
        return value

    def fake_checkbox(
        label: str, value: bool = False, *args: Any, **kwargs: Any
    ) -> bool:
        """Return a configured checkbox state or the supplied default."""
        del args, kwargs
        return checkbox_overrides.get(label, value)

    def fake_selectbox(
        label: str, options: list[Any], *args: Any, **kwargs: Any
    ) -> Any:
        """Return a configured option or the first offered option."""
        del args, kwargs
        if label in select_overrides:
            return select_overrides[label]
        return options[0]

    def fake_text_input(label: str, *args: Any, **kwargs: Any) -> str:
        """Return configured text or the widget default value."""
        del args
        if label in text_overrides:
            return text_overrides[label]
        return str(kwargs.get("value", ""))

    def fake_multiselect(
        label: str,
        options: list[Any],
        default: list[Any] | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> list[Any]:
        """Return configured multiselect choices or the default selection."""
        del options, args, kwargs
        if label in multiselect_overrides:
            return list(multiselect_overrides[label])
        return list(default or [])

    def record_warning(message: str) -> None:
        """Capture a warning message."""
        captured["warnings"].append(message)

    def record_error(message: str) -> None:
        """Capture an error message."""
        captured["errors"].append(message)

    def record_write(*args: Any) -> None:
        """Capture text written by a settings panel."""
        captured["writes"].append(" ".join(str(arg) for arg in args))

    monkeypatch.setattr(st.sidebar, "expander", _noop_context)
    monkeypatch.setattr(st, "tabs", fake_tabs)
    monkeypatch.setattr(st, "number_input", fake_number_input)
    monkeypatch.setattr(st, "checkbox", fake_checkbox)
    monkeypatch.setattr(st, "selectbox", fake_selectbox)
    monkeypatch.setattr(st, "text_input", fake_text_input)
    monkeypatch.setattr(st, "multiselect", fake_multiselect)
    monkeypatch.setattr(st, "warning", record_warning)
    monkeypatch.setattr(st, "error", record_error)
    monkeypatch.setattr(st, "write", record_write)
    monkeypatch.setattr(st, "caption", lambda *args: None)
    return captured


def _configure_cuda(
    monkeypatch: pytest.MonkeyPatch, *, available: bool, device_count: int
) -> None:
    """Stub CUDA availability and device enumeration for deterministic device mapping."""

    def fake_is_available() -> bool:
        """Report the configured CUDA availability."""
        return available

    def fake_device_count() -> int:
        """Report the configured CUDA device count."""
        return device_count

    def fake_get_device_name(index: int) -> str:
        """Return a deterministic device label for each GPU index."""
        return f"GPU{index}"

    monkeypatch.setattr(torch.cuda, "is_available", fake_is_available)
    monkeypatch.setattr(torch.cuda, "device_count", fake_device_count)
    monkeypatch.setattr(torch.cuda, "get_device_name", fake_get_device_name)


def _attribute_chain(node: ast.AST) -> list[str] | None:
    """Return the dotted attribute chain rooted at a bare name, when present."""
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, ast.Attribute):
        base = _attribute_chain(node.value)
        if base is None:
            return None
        return [*base, node.attr]
    return None


def _settings_section_aliases(tree: ast.AST, run_roots: set[str]) -> dict[str, str]:
    """Map local variable names assigned directly from a run settings section."""
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            target, value = node.target, node.value
        else:
            continue
        if not isinstance(target, ast.Name):
            continue
        chain = _attribute_chain(value)
        if chain is None or len(chain) != 2:
            continue
        root, section = chain
        if root in run_roots and section in _SECTION_MODELS:
            aliases[target.id] = section
    return aliases


def test_ui_warning_uses_streamlit_single_message_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unknown loaded options call Streamlit's warning with one formatted message."""
    captured: list[str] = []
    monkeypatch.setattr(st, "warning", lambda message: captured.append(message))
    options = ui_settings.get_options("DiffGrad", ["Adam", "Yogi"])
    assert options[0] == "DiffGrad"
    assert captured == ["Unknown option loaded from settings file: DiffGrad"]


def test_get_options_moves_existing_value_first_without_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A known saved option is moved to the front without mutating the caller list."""
    warnings: list[str] = []
    monkeypatch.setattr(st, "warning", lambda message: warnings.append(message))
    source_options = ["Adam", "Yogi", "DiffGrad"]
    options = ui_settings.get_options("Yogi", source_options)
    assert options == ["Yogi", "Adam", "DiffGrad"]
    assert source_options == ["Adam", "Yogi", "DiffGrad"]
    assert warnings == []


def test_packaged_default_document_matches_typed_settings_schema() -> None:
    """The shipped settings document lists exactly the typed run and UI fields."""
    default_path = ui_settings.packaged_default_settings_path()
    raw = json.loads(default_path.read_text(encoding="utf-8"))
    assert set(raw) == {"run_settings", "ui_state"}
    assert set(raw["run_settings"]) == set(_SECTION_MODELS)
    for section_name, model in _SECTION_MODELS.items():
        assert set(raw["run_settings"][section_name]) == set(model.model_fields)
    assert set(raw["ui_state"]) == set(UIState.model_fields)
    assert {
        "backend",
        "geometry_backend",
        "intensities_backend",
        "triton_block_s",
        "allow_compile",
        "compile_mode",
    } <= set(raw["run_settings"]["backend"])
    assert {
        "pso_representation",
        "pso_quat_correct",
        "pso_haar_init",
        "pso_asu",
        "pso_perm",
        "pso_clamp_frac",
    } <= set(raw["run_settings"]["pso"])
    loaded_run, loaded_ui = load_settings_document(default_path)
    assert loaded_run == RunSettings()
    assert loaded_ui == UIState()


def test_field_section_map_and_labels_cover_every_typed_field() -> None:
    """Every typed field is selectable in settings files and no unknown label exists."""
    expected_pairs = {
        (section_name, field_name)
        for section_name, model in _SECTION_MODELS.items()
        for field_name in model.model_fields
    }
    assert set(files._FIELD_SECTIONS.values()) == expected_pairs
    assert len(files._FIELD_SECTIONS) == len(expected_pairs)
    expected_labels = set(files._FIELD_SECTIONS) | set(UIState.model_fields)
    assert set(files.settings_labels) == expected_labels
    assert len(files.settings_labels) == len(expected_labels)


def test_ui_modules_only_read_declared_settings_fields(repo_root: Path) -> None:
    """Settings field accesses, including section aliases, match the typed models."""
    run_roots = {"run_settings", "loaded_run"}
    ui_roots = {"ui_state", "loaded_ui"}
    allowed_model_methods = {"model_copy", "model_dump"}
    problems: list[str] = []
    app_directory = repo_root / "src" / "gallop" / "app" / "streamlit"
    for path in sorted(app_directory.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        aliases = _settings_section_aliases(tree, run_roots)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Attribute):
                continue
            chain = _attribute_chain(node)
            if chain is None or len(chain) < 2:
                continue
            root, first = chain[0], chain[1]
            if root in run_roots:
                if first in allowed_model_methods:
                    continue
                if first not in _SECTION_MODELS:
                    problems.append(f"{path.name}: unknown settings section {first!r}")
                    continue
                if len(chain) >= 3:
                    field_name = chain[2]
                    if field_name not in _SECTION_MODELS[first].model_fields:
                        problems.append(
                            f"{path.name}: unknown field {first}.{field_name}"
                        )
            elif root in ui_roots:
                if (
                    first not in UIState.model_fields
                    and first not in allowed_model_methods
                ):
                    problems.append(f"{path.name}: unknown UI state field {first!r}")
            elif root in aliases:
                section = aliases[root]
                if first not in _SECTION_MODELS[section].model_fields:
                    problems.append(
                        f"{path.name}: unknown field {section}.{first} "
                        f"via alias {root!r}"
                    )
    assert not problems, "Undeclared settings fields:\n" + "\n".join(problems)


def test_apply_selected_settings_copies_new_typed_fields() -> None:
    """Selected fields from uploaded settings update new section fields and UI state."""
    current_run = RunSettings()
    current_ui = UIState()
    uploaded_run = RunSettings(
        run={"n_GALLOP_runs": 2},
        structure={"temperature": 150.0},
        pso={"pso_perm": True},
        backend={"triton_block_s": 64},
    )
    uploaded_ui = UIState(animate_structure=True)
    selection = [
        "n_GALLOP_runs",
        "temperature",
        "pso_perm",
        "triton_block_s",
        "animate_structure",
    ]
    merged_run, merged_ui = files.apply_selected_settings(
        current_run, current_ui, uploaded_run, uploaded_ui, selection
    )
    assert merged_run.run.n_GALLOP_runs == 2
    assert merged_run.structure.temperature == 150.0
    assert merged_run.pso.pso_perm is True
    assert merged_run.backend.triton_block_s == 64
    assert merged_ui.animate_structure is True


def test_apply_selected_settings_copies_backend_and_pso_fields_and_drops_unselected() -> (
    None
):
    """Backend and PSO selections copy exactly while unselected fields stay unchanged."""
    current_run = RunSettings()
    current_ui = UIState()
    uploaded_run = RunSettings(
        pso={
            "pso_representation": "sincos",
            "pso_quat_correct": False,
            "pso_haar_init": False,
            "pso_asu": False,
            "pso_perm": True,
            "pso_clamp_frac": 0.25,
        },
        backend={
            "backend": "reference",
            "geometry_backend": "reference",
            "intensities_backend": "reference",
            "triton_block_s": 32,
            "allow_compile": False,
            "compile_mode": "reduce-overhead",
        },
    )
    selection = [
        "pso_representation",
        "pso_quat_correct",
        "pso_haar_init",
        "pso_asu",
        "pso_perm",
        "pso_clamp_frac",
        "backend",
        "geometry_backend",
        "intensities_backend",
        "triton_block_s",
        "allow_compile",
        "compile_mode",
    ]
    before_run = current_run.model_dump()
    before_ui = current_ui.model_dump()
    merged_run, merged_ui = files.apply_selected_settings(
        current_run, current_ui, uploaded_run, current_ui, selection
    )
    assert merged_run.pso == uploaded_run.pso
    assert merged_run.backend == uploaded_run.backend
    assert merged_run.run == current_run.run
    assert merged_ui == current_ui
    assert current_run.model_dump() == before_run
    assert current_ui.model_dump() == before_ui

    merged_filtered, _ = files.apply_selected_settings(
        current_run, current_ui, uploaded_run, current_ui, ["pso_perm", "unknown"]
    )
    assert merged_filtered.pso.pso_perm is True
    assert merged_filtered.pso.pso_representation == "angles"
    assert merged_filtered.backend == current_run.backend


def test_general_settings_does_not_seed_random_state_during_widget_render(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rendering seed widgets must not seed RNG state; Runner seeds at run start."""
    seeded: list[int] = []
    from gallop import optim

    monkeypatch.setattr(
        optim,
        "seed_everything",
        lambda seed, change_backend=False: seeded.append(seed),
    )
    loaded_run = RunSettings()
    loaded_ui = UIState()
    _install_settings_widgets(
        monkeypatch,
        numbers={"Set random seed (integer >= 0), or use -1 to randomise": 123},
    )
    run_settings, _ = ui_settings.general_settings(
        loaded_run.model_copy(deep=True),
        loaded_ui.model_copy(deep=True),
        loaded_run,
        loaded_ui,
    )
    assert run_settings.run.seed == 123
    assert seeded == []


def test_general_settings_updates_run_controls_temperature_and_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """General widgets map onto typed run, structure and UI state fields."""
    loaded_run = RunSettings()
    loaded_ui = UIState(structure_name="My Structure")
    _install_settings_widgets(
        monkeypatch,
        numbers={
            "Total number of GALLOP runs": 3,
            "Total number of iterations per run": 12,
            "Data collection temperature / K": 150.0,
        },
        checkboxes={
            "Save animation of trajectory of best particle during local optimisation (LO)": True,
        },
        texts={"Crystal name (optional)": "My Crystal"},
    )
    run_settings, ui_state = ui_settings.general_settings(
        loaded_run.model_copy(deep=True),
        loaded_ui.model_copy(deep=True),
        loaded_run,
        loaded_ui,
    )
    assert run_settings.run.n_GALLOP_runs == 3
    assert run_settings.run.n_GALLOP_iters == 12
    assert run_settings.run.seed == -1
    assert run_settings.structure.temperature == 150.0
    assert ui_state.structure_name == "My_Crystal"
    assert ui_state.animate_structure is True


@pytest.mark.parametrize(
    ("loaded_device", "expected_device"),
    [("auto", "auto"), ("cpu", "cpu"), ("cuda:1", "cuda:1")],
)
def test_local_settings_maps_device_options_to_run_device(
    monkeypatch: pytest.MonkeyPatch, loaded_device: str, expected_device: str
) -> None:
    """Loaded device labels map through the widget options back to canonical values."""
    loaded_run = RunSettings(
        run={"device": loaded_device},
        optimiser={"n_LO_iters": 10, "n_cooldown": 2},
    )
    loaded_ui = UIState()
    _configure_cuda(monkeypatch, available=True, device_count=2)
    _install_settings_widgets(monkeypatch)
    run_settings, _ = ui_settings.local_settings(
        loaded_run.model_copy(deep=True),
        loaded_ui.model_copy(deep=True),
        loaded_run,
        loaded_ui,
    )
    assert run_settings.run.device == expected_device
    assert run_settings.run.particle_division is None


def test_local_settings_maps_multiple_gpus_to_particle_division(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Selecting multiple GPUs maps selected indices and widget percentages to settings."""
    loaded_run = RunSettings(
        run={"device": "auto"},
        optimiser={"n_LO_iters": 10, "n_cooldown": 2},
    )
    loaded_ui = UIState()
    _configure_cuda(monkeypatch, available=True, device_count=2)
    captured = _install_settings_widgets(
        monkeypatch,
        selectboxes={"Device to perform local optimisation (LO)": "Multiple GPUs"},
        numbers={
            "Enter % of particles to run on 0 = GPU0": 70.0,
            "Enter % of particles to run on 1 = GPU1": 30.0,
        },
    )
    run_settings, _ = ui_settings.local_settings(
        loaded_run.model_copy(deep=True),
        loaded_ui.model_copy(deep=True),
        loaded_run,
        loaded_ui,
    )
    assert run_settings.run.device == "multi"
    assert run_settings.run.particle_division == [(0, 70.0), (1, 30.0)]
    assert (
        captured["bounds"]["Enter % of particles to run on 0 = GPU0"][0]
        == ui_settings.MIN_POSITIVE_WIDGET_VALUE
    )
    assert captured["errors"] == []


def test_local_settings_reports_invalid_particle_division_without_raising(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Percentages summing away from 100 display an error and preserve prior settings."""
    loaded_run = RunSettings(
        run={
            "device": "multi",
            "particle_division": [[0, 60.0], [1, 40.0]],
        },
        optimiser={"n_LO_iters": 10, "n_cooldown": 2},
    )
    loaded_ui = UIState()
    _configure_cuda(monkeypatch, available=True, device_count=2)
    captured = _install_settings_widgets(
        monkeypatch,
        numbers={
            "Enter % of particles to run on 0 = GPU0": 60.0,
            "Enter % of particles to run on 1 = GPU1": 20.0,
        },
    )
    run_settings, _ = ui_settings.local_settings(
        loaded_run.model_copy(deep=True),
        loaded_ui.model_copy(deep=True),
        loaded_run,
        loaded_ui,
    )
    assert captured["errors"] == ["Percentages do not sum to 100 %"]
    assert run_settings.run.device == "multi"
    assert run_settings.run.particle_division == [(0, 60.0), (1, 40.0)]


def test_local_settings_parses_comma_separated_po_axis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A valid preferred-orientation axis string becomes a three-integer tuple."""
    loaded_run = RunSettings(
        calculation={"include_PO": True, "PO_axis": (0, 0, 1)},
        optimiser={"n_LO_iters": 10, "n_cooldown": 2},
    )
    loaded_ui = UIState()
    _configure_cuda(monkeypatch, available=False, device_count=0)
    _install_settings_widgets(
        monkeypatch,
        checkboxes={
            "Include March-Dollase preferred-orientation (PO) correction": True
        },
        texts={
            "Miller indices for the preferred-orientation (PO) axis (separated by commas)": "1, 0, -1"
        },
    )
    run_settings, _ = ui_settings.local_settings(
        loaded_run.model_copy(deep=True),
        loaded_ui.model_copy(deep=True),
        loaded_run,
        loaded_ui,
    )
    assert run_settings.calculation.include_PO is True
    assert run_settings.calculation.PO_axis == (1, 0, -1)


def test_local_settings_keeps_existing_po_axis_when_input_invalid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid preferred-orientation digits leave the loaded axis and display a hint."""
    loaded_run = RunSettings(
        calculation={"include_PO": True, "PO_axis": (0, 1, 0)},
        optimiser={"n_LO_iters": 10, "n_cooldown": 2},
    )
    loaded_ui = UIState()
    _configure_cuda(monkeypatch, available=False, device_count=0)
    captured = _install_settings_widgets(
        monkeypatch,
        checkboxes={
            "Include March-Dollase preferred-orientation (PO) correction": True
        },
        texts={
            "Miller indices for the preferred-orientation (PO) axis (separated by commas)": "one,0,0"
        },
    )
    run_settings, _ = ui_settings.local_settings(
        loaded_run.model_copy(deep=True),
        loaded_ui.model_copy(deep=True),
        loaded_run,
        loaded_ui,
    )
    assert run_settings.calculation.PO_axis == (0, 1, 0)
    assert "Invalid PO axis!" in captured["writes"]


def test_local_settings_preserves_enabled_restraint_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enabled restraint rows are collected into UI state while disabled groups clear."""
    loaded_run = RunSettings(optimiser={"n_LO_iters": 10, "n_cooldown": 2})
    loaded_ui = UIState(
        use_distance_restraints=True,
        n_distance_restraints=1,
        distance_restraints={"0": "C1, O1, 1.54, 0.5"},
    )
    _configure_cuda(monkeypatch, available=True, device_count=0)
    _install_settings_widgets(
        monkeypatch,
        numbers={"Enter number of distance restraints to use": 1},
        checkboxes={"Use distance restraints": True},
        texts={"Distance restraint 1:": "C1, O1, 1.54, 0.5"},
    )
    _, ui_state = ui_settings.local_settings(
        loaded_run.model_copy(deep=True),
        loaded_ui.model_copy(deep=True),
        loaded_run,
        loaded_ui,
    )
    assert ui_state.use_distance_restraints is True
    assert ui_state.n_distance_restraints == 1
    assert ui_state.distance_restraints == {"0": "C1, O1, 1.54, 0.5"}
    assert ui_state.use_angle_restraints is False
    assert ui_state.angle_restraints is None
    assert ui_state.n_angle_restraints == 0


def test_pso_settings_applies_fallback_bookkeeping_when_updates_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Disabled global updates, randomisation and velocity limits use safe defaults."""
    loaded_run = RunSettings(
        run={"n_GALLOP_iters": 7},
        pso={
            "global_update": False,
            "randomise_worst": False,
            "inertia_type": "ranked",
            "inertia_bounds": (0.2, 0.6),
            "limit_velocity": False,
        },
    )
    loaded_ui = UIState()
    _install_settings_widgets(monkeypatch)
    run_settings, _ = ui_settings.pso_settings(
        loaded_run.model_copy(deep=True),
        loaded_ui.model_copy(deep=True),
        loaded_run,
        loaded_ui,
    )
    assert run_settings.pso.global_update_freq == 7
    assert run_settings.pso.randomise_percentage == 0
    assert run_settings.pso.randomise_freq == 8
    assert run_settings.pso.inertia_type.value == "ranked"
    assert run_settings.pso.inertia == 0.7
    assert run_settings.pso.inertia_bounds == (0.2, 0.6)
    assert run_settings.pso.limit_velocity is False
    assert run_settings.pso.vmax == 1.0


def test_pso_settings_preserves_enabled_frequencies_and_constant_inertia(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enabled global updates, randomisation and constant inertia keep configured values."""
    loaded_run = RunSettings(
        run={"n_GALLOP_iters": 7},
        pso={
            "global_update": True,
            "global_update_freq": 5,
            "randomise_worst": True,
            "randomise_percentage": 25.0,
            "randomise_freq": 4,
            "inertia_type": "constant",
            "inertia": 0.55,
            "limit_velocity": True,
            "vmax": 0.9,
        },
    )
    loaded_ui = UIState()
    _install_settings_widgets(monkeypatch)
    run_settings, _ = ui_settings.pso_settings(
        loaded_run.model_copy(deep=True),
        loaded_ui.model_copy(deep=True),
        loaded_run,
        loaded_ui,
    )
    assert run_settings.pso.global_update_freq == 5
    assert run_settings.pso.randomise_percentage == 25.0
    assert run_settings.pso.randomise_freq == 4
    assert run_settings.pso.inertia_type.value == "constant"
    assert run_settings.pso.inertia == 0.55
    assert run_settings.pso.inertia_bounds == (0.4, 0.9)
    assert run_settings.pso.vmax == 0.9


@pytest.mark.parametrize("n_lo_iters", [1, 2])
def test_local_settings_rejects_one_cycle_with_too_few_lo_steps(
    monkeypatch: pytest.MonkeyPatch, n_lo_iters: int
) -> None:
    """The 1cycle schedule clamps small LO runs to the runtime minimum with a UI error."""
    loaded_run = RunSettings(
        optimiser={
            "n_LO_iters": n_lo_iters,
            "n_cooldown": 0,
            "learning_rate_schedule": "constant",
        }
    )
    loaded_ui = UIState()
    _configure_cuda(monkeypatch, available=False, device_count=0)
    captured = _install_settings_widgets(
        monkeypatch, selectboxes={"Learning rate schedule": "1cycle"}
    )
    run_settings, _ = ui_settings.local_settings(
        loaded_run.model_copy(deep=True),
        loaded_ui.model_copy(deep=True),
        loaded_run,
        loaded_ui,
    )
    assert run_settings.optimiser.learning_rate_schedule.value == "1cycle"
    assert run_settings.optimiser.n_LO_iters == ui_settings.MIN_ONE_CYCLE_LO_ITERS
    assert run_settings.optimiser.n_cooldown == ui_settings.MIN_ONE_CYCLE_COOLDOWN
    assert captured["bounds"]["Cooldown iters"] == (1, 1, 1)
    assert len(captured["errors"]) == 1
    assert "1cycle" in captured["errors"][0]
    assert "3" in captured["errors"][0]
    assert "outside cooldown" in captured["errors"][0]
    RunSettings.model_validate(run_settings.model_dump())


def test_local_settings_accepts_minimum_one_cycle_lo_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Three LO steps with one cooldown step matches the authoritative 1cycle contract."""
    loaded_run = RunSettings(
        optimiser={
            "n_LO_iters": 3,
            "n_cooldown": 1,
            "learning_rate_schedule": "1cycle",
        }
    )
    loaded_ui = UIState()
    _configure_cuda(monkeypatch, available=False, device_count=0)
    captured = _install_settings_widgets(monkeypatch)
    run_settings, _ = ui_settings.local_settings(
        loaded_run.model_copy(deep=True),
        loaded_ui.model_copy(deep=True),
        loaded_run,
        loaded_ui,
    )
    assert captured["errors"] == []
    assert run_settings.optimiser.n_LO_iters == 3
    assert run_settings.optimiser.n_cooldown == 1
    assert captured["bounds"]["Cooldown iters"] == (1, 1, 1)
    RunSettings.model_validate(run_settings.model_dump())


def test_local_settings_accepts_four_lo_steps_for_one_cycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Four LO steps subclass the 1cycle contract and allow two cooldown iterations."""
    loaded_run = RunSettings(
        optimiser={
            "n_LO_iters": 4,
            "n_cooldown": 2,
            "learning_rate_schedule": "1cycle",
        }
    )
    loaded_ui = UIState()
    _configure_cuda(monkeypatch, available=False, device_count=0)
    captured = _install_settings_widgets(monkeypatch)
    run_settings, _ = ui_settings.local_settings(
        loaded_run.model_copy(deep=True),
        loaded_ui.model_copy(deep=True),
        loaded_run,
        loaded_ui,
    )
    assert captured["errors"] == []
    assert run_settings.optimiser.n_LO_iters == 4
    assert run_settings.optimiser.n_cooldown == 2
    assert captured["bounds"]["Cooldown iters"] == (1, 2, 2)


@pytest.mark.parametrize(("n_lo_iters", "loaded_cooldown"), [(4, 3), (3, 2)])
def test_local_settings_clamps_out_of_contract_one_cycle_cooldown(
    monkeypatch: pytest.MonkeyPatch, n_lo_iters: int, loaded_cooldown: int
) -> None:
    """Loaded cooldowns leaving fewer than two outside-cooldown steps clamp to a valid maximum."""
    loaded_run = RunSettings(
        optimiser={
            "n_LO_iters": n_lo_iters,
            "n_cooldown": loaded_cooldown,
            "learning_rate_schedule": "constant",
        }
    )
    loaded_ui = UIState()
    _configure_cuda(monkeypatch, available=False, device_count=0)
    captured = _install_settings_widgets(
        monkeypatch, selectboxes={"Learning rate schedule": "1cycle"}
    )
    run_settings, _ = ui_settings.local_settings(
        loaded_run.model_copy(deep=True),
        loaded_ui.model_copy(deep=True),
        loaded_run,
        loaded_ui,
    )
    expected_max = n_lo_iters - 2
    assert captured["errors"] == []
    assert run_settings.optimiser.n_cooldown == expected_max
    assert captured["bounds"]["Cooldown iters"] == (1, expected_max, expected_max)
    RunSettings.model_validate(run_settings.model_dump())


def test_local_settings_clamps_non_one_cycle_cooldown_to_lo_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lowering LO steps under a non-1cycle schedule clamps the retained cooldown."""
    loaded_run = RunSettings(
        optimiser={
            "n_LO_iters": 10,
            "n_cooldown": 5,
            "learning_rate_schedule": "constant",
        }
    )
    loaded_ui = UIState()
    _configure_cuda(monkeypatch, available=False, device_count=0)
    _install_settings_widgets(
        monkeypatch,
        numbers={"Number of local-optimisation (LO) steps per GALLOP iteration": 2},
    )
    run_settings, _ = ui_settings.local_settings(
        loaded_run.model_copy(deep=True),
        loaded_ui.model_copy(deep=True),
        loaded_run,
        loaded_ui,
    )
    assert run_settings.optimiser.n_LO_iters == 2
    assert run_settings.optimiser.n_cooldown == 2
    RunSettings.model_validate(run_settings.model_dump())


def test_local_settings_uses_positive_widget_minima_and_clamps_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Learning rate, multiplication factor and reflection widgets stay in model bounds."""
    loaded_run = RunSettings(
        optimiser={
            "n_LO_iters": 10,
            "n_cooldown": 2,
            "learning_rate_schedule": "constant",
            "find_lr": True,
            "find_lr_auto_mult": False,
            "mult": 0.001,
            "lr": 0.00001,
        },
        calculation={"reflection_percentage": 0.05},
    )
    loaded_ui = UIState()
    _configure_cuda(monkeypatch, available=False, device_count=0)
    captured = _install_settings_widgets(monkeypatch)
    run_settings, _ = ui_settings.local_settings(
        loaded_run.model_copy(deep=True),
        loaded_ui.model_copy(deep=True),
        loaded_run,
        loaded_ui,
    )
    assert captured["bounds"]["Multiplication factor"][0] == 0.01
    assert captured["bounds"]["Multiplication factor"][2] == 0.01
    assert captured["bounds"]["% of reflections to include"][2] == 0.1
    assert run_settings.optimiser.mult == 0.01
    assert run_settings.optimiser.lr == ui_settings.MIN_POSITIVE_WIDGET_VALUE
    assert run_settings.calculation.reflection_percentage == 0.1


def test_local_settings_learning_rate_widget_requires_positive_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The learning-rate widget uses a positive minimum matching model validation."""
    loaded_run = RunSettings(
        optimiser={
            "n_LO_iters": 10,
            "n_cooldown": 2,
            "learning_rate_schedule": "constant",
            "find_lr": False,
        }
    )
    loaded_ui = UIState()
    _configure_cuda(monkeypatch, available=False, device_count=0)
    captured = _install_settings_widgets(monkeypatch)
    run_settings, _ = ui_settings.local_settings(
        loaded_run.model_copy(deep=True),
        loaded_ui.model_copy(deep=True),
        loaded_run,
        loaded_ui,
    )
    minimum, maximum, value = captured["bounds"]["Learning rate"]
    assert minimum == ui_settings.MIN_POSITIVE_WIDGET_VALUE
    assert maximum is None
    assert value == pytest.approx(0.05)
    assert run_settings.optimiser.lr == pytest.approx(0.05)
    RunSettings.model_validate(run_settings.model_dump())


def test_pso_settings_toggling_enabled_defaults_clamps_frequencies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enabling periodic updates with default loaded values clamps to the iteration count."""
    loaded_run = RunSettings(run={"n_GALLOP_iters": 7})
    loaded_ui = UIState()
    captured = _install_settings_widgets(
        monkeypatch,
        checkboxes={
            "Periodic all-swarm global update": True,
            "Periodically randomise the worst performing particles": True,
        },
    )
    run_settings, _ = ui_settings.pso_settings(
        loaded_run.model_copy(deep=True),
        loaded_ui.model_copy(deep=True),
        loaded_run,
        loaded_ui,
    )
    assert run_settings.pso.global_update_freq == 7
    assert run_settings.pso.randomise_freq == 7
    assert captured["bounds"]["All-swarm global update frequency"][1] == 7
    assert captured["bounds"]["Randomisation frequency"][1] == 7
    assert run_settings.pso.randomise_percentage == 0.0
    RunSettings.model_validate(run_settings.model_dump())


def test_pso_settings_clamps_inertia_upper_to_lower_and_positive_vmax_min(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Raising the inertia lower bound lifts the upper default and keeps vmax positive."""
    loaded_run = RunSettings(pso={"inertia_bounds": (0.2, 0.6), "limit_velocity": True})
    loaded_ui = UIState()
    captured = _install_settings_widgets(
        monkeypatch, numbers={"Lower inertia bound": 0.8}
    )
    run_settings, _ = ui_settings.pso_settings(
        loaded_run.model_copy(deep=True),
        loaded_ui.model_copy(deep=True),
        loaded_run,
        loaded_ui,
    )
    upper_bounds = captured["bounds"]["Upper inertia bound"]
    assert upper_bounds == (0.8, None, 0.8)
    assert run_settings.pso.inertia_bounds == (0.8, 0.8)
    vmax_bounds = captured["bounds"]["Maximum absolute velocity"]
    assert vmax_bounds[0] == ui_settings.MIN_POSITIVE_WIDGET_VALUE
    assert run_settings.pso.vmax > 0.0


def test_get_all_settings_toggling_bounded_fields_with_defaults_is_valid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rendering every panel after enabling bounded options keeps a valid settings model."""
    loaded_run = RunSettings(run={"n_GALLOP_iters": 1})
    loaded_ui = UIState()
    _configure_cuda(monkeypatch, available=True, device_count=0)
    _install_settings_widgets(
        monkeypatch,
        checkboxes={
            "Periodic all-swarm global update": True,
            "Periodically randomise the worst performing particles": True,
            "Use torsion shadowing": True,
            "Limit velocity": True,
        },
    )
    run_settings, _ = ui_settings.get_all_settings(loaded_run, loaded_ui)
    assert run_settings.pso.global_update_freq == 1
    assert run_settings.pso.randomise_freq == 1
    assert run_settings.optimiser.shadow_iters == 1
    RunSettings.model_validate(run_settings.model_dump())


def test_get_all_settings_returns_independent_copy_with_default_widgets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rendering every settings section returns updated copies equal to the loaded models."""
    loaded_run = RunSettings(
        optimiser={"n_LO_iters": 10, "n_cooldown": 2, "shadow_iters": 0},
    )
    loaded_ui = UIState()
    _configure_cuda(monkeypatch, available=True, device_count=0)
    _install_settings_widgets(monkeypatch)
    run_settings, ui_state = ui_settings.get_all_settings(loaded_run, loaded_ui)
    assert run_settings == loaded_run
    assert ui_state == loaded_ui
    assert run_settings is not loaded_run
    assert ui_state is not loaded_ui
