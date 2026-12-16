"""Configuration-model validation, round-trip and environment-binding tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import TypeAdapter, ValidationError

from gallop.config import (
    AngleRestraint,
    DistanceRestraint,
    Restraint,
    RunRequest,
    RunSettings,
    RunSummary,
    TorsionRestraint,
    UIState,
    load_settings_file,
    split_settings_mapping,
)
from gallop.core.backends.selector import Backend


def test_run_settings_has_no_legacy_chisqd_form_switches() -> None:
    """Identity is canonical; legacy chi-squared oracle switches are absent."""
    fields = set(RunSettings.model_fields)
    assert "chisqd_form" not in fields
    assert "profile_chisqd_form" not in fields


def test_run_settings_json_round_trip_identity() -> None:
    """A fully-populated RunSettings round-trips through JSON without losing fields."""
    settings = RunSettings(
        backend=Backend.REFERENCE,
        geometry_backend=Backend.REFERENCE,
        intensities_backend=Backend.REFERENCE,
        triton_block_s=64,
        allow_compile=False,
        compile_mode="reduce-overhead",
        device="CUDA:0",
        PO_axis="1, 2, 3",
        optim="diffgrad",
        loss="xlogx",
        learning_rate_schedule="sqrt",
        inertia_type="random",
        restraint_weight_type="min_chi2",
        particle_division=[(0, 50.0), (1, 50.0)],
        pso_representation="sincos",
        pso_quat_correct=False,
        pso_haar_init=False,
        pso_asu=False,
        pso_perm=True,
        pso_clamp_frac=0.25,
        restraints=[
            {
                "type": "distance",
                "atom1": "C1",
                "atom2": "O1",
                "value": 1.5,
                "weight": 0.5,
            }
        ],
    )
    dumped = settings.model_dump(mode="json")
    restored = RunSettings.model_validate(dumped)
    assert restored == settings
    assert restored.device == "cuda:0"
    assert restored.PO_axis == (1, 2, 3)
    assert restored.optim.value == "DiffGrad"
    assert restored.restraints[0].type == "distance"


def test_run_settings_rejects_unknown_and_out_of_range_fields(
    tmp_path: Path,
) -> None:
    """Unknown keys and invalid field values fail with clear validation errors."""
    with pytest.raises(ValidationError):
        RunSettings(unknown_key=1)
    with pytest.raises(ValidationError):
        RunSettings(triton_block_s=0)
    with pytest.raises(ValidationError):
        RunSettings(compile_mode="max-autotune")
    with pytest.raises(ValidationError):
        RunSettings(pso_clamp_frac=0.0)
    with pytest.raises(ValidationError):
        RunSettings(particle_division=[(0, 40.0), (1, 40.0)])
    with pytest.raises(ValidationError):
        RunSettings(inertia_bounds=(0.9, 0.4))
    with pytest.raises(ValidationError):
        RunSettings(device="not-a-device")

    invalid_json = tmp_path / "bad.json"
    invalid_json.write_text('{"n_GALLOP_iters": 0}', encoding="utf-8")
    with pytest.raises(ValidationError):
        RunSettings.from_json_file(invalid_json)
    invalid_shape = tmp_path / "not_object.json"
    invalid_shape.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        RunSettings.from_json_file(invalid_shape)


def test_run_settings_env_prefix_binds_new_names_not_legacy_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """pydantic-settings reads GALLOP_<FIELD> and ignores removed legacy switches."""
    monkeypatch.setenv("GALLOP_BACKEND", "reference")
    monkeypatch.setenv("GALLOP_TRITON_BLOCK_S", "64")
    monkeypatch.setenv("GALLOP_TRITON", "0")
    settings = RunSettings()
    assert settings.backend is Backend.REFERENCE
    assert settings.triton_block_s == 64
    monkeypatch.delenv("GALLOP_BACKEND")
    monkeypatch.delenv("GALLOP_TRITON_BLOCK_S")
    assert RunSettings().backend == "auto"


def test_restraint_union_discriminates_distance_angle_and_torsion() -> None:
    """The restraint union validates each shape and rejects malformed records."""
    distance = TypeAdapter(Restraint).validate_python(
        {"type": "distance", "atom1": "C1", "atom2": "O1", "value": 1.5, "weight": 0.5}
    )
    assert isinstance(distance, DistanceRestraint)
    angle = TypeAdapter(Restraint).validate_python(
        {
            "type": "angle",
            "atom1": "C1",
            "atom2": "C2",
            "atom3": "C3",
            "atom4": "O1",
            "value": 120.0,
            "weight": 0.2,
        }
    )
    assert isinstance(angle, AngleRestraint)
    torsion = TypeAdapter(Restraint).validate_python(
        {
            "type": "torsion",
            "atom1": "C1",
            "atom2": "C2",
            "atom3": "C3",
            "atom4": "O1",
            "value": 180.0,
            "weight": 0.1,
            "zm1": 1,
        }
    )
    assert isinstance(torsion, TorsionRestraint)
    with pytest.raises(ValidationError):
        TypeAdapter(Restraint).validate_python(
            {"type": "distance", "atom1": "C1", "value": 1.5, "weight": 0.5}
        )
    with pytest.raises(ValidationError):
        TypeAdapter(Restraint).validate_python(
            {
                "type": "unknown",
                "atom1": "C1",
                "atom2": "O1",
                "value": 1.5,
                "weight": 0.5,
            }
        )
    with pytest.raises(ValidationError):
        TypeAdapter(Restraint).validate_python(
            {
                "type": "distance",
                "atom1": "C1",
                "atom2": "O1",
                "value": 1.5,
                "weight": 0.0,
            }
        )


def test_default_settings_file_splits_into_run_settings_and_ui_state() -> None:
    """The shipped combined settings file validates after splitting scientific and UI fields."""
    default_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "gallop"
        / "user_settings"
        / "Default.json"
    )
    run_settings, ui_state = load_settings_file(default_path)
    assert run_settings.device == "auto"
    assert run_settings.n_GALLOP_iters == 100
    assert ui_state.distance_restraints is None
    raw = run_settings.model_dump(mode="json")
    raw["animate_structure"] = False
    split_run, split_ui = split_settings_mapping(raw)
    assert split_run == run_settings
    assert split_ui.animate_structure is False
    with pytest.raises(ValidationError):
        UIState(extra_field=True)


def test_run_request_and_summary_contract_validation() -> None:
    """RunRequest embeds RunSettings and RunSummary keeps small scalar report fields."""
    request = RunRequest(
        settings=RunSettings(n_GALLOP_iters=5, backend="auto"),
        data_file="Famotidine.sdi",
        zmatrices=["FOGVIG03_1.zmatrix"],
    )
    assert request.settings.n_GALLOP_iters == 5
    assert request.source == "DASH"
    summary = RunSummary(
        iteration=3,
        best_chisqd=12.5,
        mean_chisqd=40.0,
        elapsed_seconds=1.25,
        resolved_backend="fused",
    )
    assert summary.resolved_backend == "fused"
    with pytest.raises(ValidationError):
        RunRequest(data_file="x", unknown=True)
    with pytest.raises(ValidationError):
        RunSummary(
            iteration=1, best_chisqd=1.0, mean_chisqd=1.0, elapsed_seconds=1.0, extra=1
        )
