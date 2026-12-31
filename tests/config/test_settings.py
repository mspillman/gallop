"""Configuration-model composition, validation, round-trip and environment tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import TypeAdapter, ValidationError

from gallop.config import (
    AngleRestraint,
    BackendSettings,
    CalculationSettings,
    DistanceRestraint,
    LocalOptimiserSettings,
    ParticleSwarmSettings,
    Restraint,
    RunControlSettings,
    RunRequest,
    RunSettings,
    RunSummary,
    StructureSettings,
    TorsionRestraint,
)
from gallop.core.backends.selector import Backend


def test_run_settings_has_section_composition_and_no_legacy_switches() -> None:
    """RunSettings composes six section models and has no flat legacy fields."""
    fields = set(RunSettings.model_fields)
    assert fields == {"run", "structure", "calculation", "optimiser", "pso", "backend"}
    assert "chisqd_form" not in fields
    assert "profile_chisqd_form" not in fields
    settings = RunSettings()
    assert isinstance(settings.run, RunControlSettings)
    assert isinstance(settings.structure, StructureSettings)
    assert isinstance(settings.calculation, CalculationSettings)
    assert isinstance(settings.optimiser, LocalOptimiserSettings)
    assert isinstance(settings.pso, ParticleSwarmSettings)
    assert isinstance(settings.backend, BackendSettings)


def test_run_settings_grouped_json_round_trip_identity() -> None:
    """A fully-populated grouped RunSettings round-trips through JSON without losing fields."""
    settings = RunSettings(
        run={
            "n_GALLOP_runs": 2,
            "n_GALLOP_iters": 17,
            "seed": 42,
            "device": "CUDA:0",
            "particle_division": [[0, 50.0], [1, 50.0]],
        },
        structure={"temperature": 100.0, "ignore_H_atoms": False},
        calculation={
            "PO_axis": "1, 2, 3",
            "reflection_percentage": 80.0,
            "dw_annealing_enabled": True,
            "dw_annealing_schedule": "cosine",
            "dw_annealing_start_boost": 25.0,
            "dw_annealing_end_boost": 2.5,
        },
        optimiser={
            "optim": "diffgrad",
            "n_LO_iters": 120,
            "n_cooldown": 20,
            "loss": "xlogx",
            "learning_rate_schedule": "sqrt",
            "restraint_weight_type": "min_chisqd",
            "restraints": [
                {
                    "type": "distance",
                    "atom1": "C1",
                    "atom2": "O1",
                    "value": 1.5,
                    "weight": 0.5,
                }
            ],
        },
        pso={
            "inertia_type": "random",
            "pso_representation": "sincos",
            "pso_quat_correct": False,
            "pso_haar_init": False,
            "pso_asu": False,
            "pso_perm": True,
            "pso_clamp_frac": 0.25,
            "particle_count_mode": "auto_throughput",
            "auto_max_particles": 40000,
            "auto_memory_fraction": 0.7,
            "auto_probe_seconds": 12.5,
        },
        backend={
            "backend": Backend.REFERENCE,
            "geometry_backend": "reference",
            "intensities_backend": "reference",
            "triton_block_s": 64,
            "triton_block_mode": "auto",
            "intensity_triton_blocks": "auto",
            "allow_compile": False,
            "compile_mode": "reduce-overhead",
        },
    )
    dumped = settings.model_dump(mode="json")
    assert set(dumped) == {
        "run",
        "structure",
        "calculation",
        "optimiser",
        "pso",
        "backend",
    }
    restored = RunSettings.model_validate(dumped)
    assert restored == settings
    assert restored.run.device == "cuda:0"
    assert restored.calculation.PO_axis == (1, 2, 3)
    assert restored.calculation.dw_annealing_enabled is True
    assert restored.calculation.dw_annealing_schedule == "cosine"
    assert restored.calculation.dw_annealing_start_boost == pytest.approx(25.0)
    assert restored.calculation.dw_annealing_end_boost == pytest.approx(2.5)
    assert restored.optimiser.optim.value == "DiffGrad"
    assert restored.optimiser.restraints[0].type == "distance"
    assert restored.backend.backend is Backend.REFERENCE
    assert restored.pso.particle_count_mode == "auto_throughput"
    assert restored.pso.auto_max_particles == 40000
    assert restored.pso.auto_memory_fraction == pytest.approx(0.7)
    assert restored.pso.auto_probe_seconds == pytest.approx(12.5)
    assert restored.backend.triton_block_mode == "auto"
    assert restored.backend.intensity_triton_blocks == "auto"


def test_tuning_settings_defaults_use_auto_particles_and_triton() -> None:
    """Particle and CUDA kernel block tuning modes both default to Auto with manual overrides."""
    settings = RunSettings()
    assert settings.pso.particle_count_mode == "auto_throughput"
    assert settings.pso.auto_max_particles == 0
    assert settings.pso.auto_memory_fraction == pytest.approx(0.8)
    assert settings.pso.auto_probe_seconds == pytest.approx(30.0)
    assert settings.backend.triton_block_s == 128
    assert settings.backend.triton_block_mode == "auto"
    assert settings.backend.intensity_triton_blocks == "auto"
    manual = RunSettings(
        pso={"particle_count_mode": "manual"},
        backend={"triton_block_mode": "manual", "intensity_triton_blocks": "default"},
    )
    assert manual.pso.particle_count_mode == "manual"
    assert manual.backend.triton_block_mode == "manual"
    assert manual.backend.intensity_triton_blocks == "default"


def test_tuning_settings_env_variables_bind_into_sections(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Flat GALLOP_* environment names bind the tuning fields into pso and backend."""
    monkeypatch.setenv("GALLOP_PARTICLE_COUNT_MODE", "auto_throughput")
    monkeypatch.setenv("GALLOP_AUTO_MAX_PARTICLES", "20000")
    monkeypatch.setenv("GALLOP_AUTO_MEMORY_FRACTION", "0.65")
    monkeypatch.setenv("GALLOP_AUTO_PROBE_SECONDS", "12.5")
    monkeypatch.setenv("GALLOP_TRITON_BLOCK_MODE", "auto")
    monkeypatch.setenv("GALLOP_INTENSITY_TRITON_BLOCKS", "auto")
    settings = RunSettings()
    assert settings.pso.particle_count_mode == "auto_throughput"
    assert settings.pso.auto_max_particles == 20000
    assert settings.pso.auto_memory_fraction == pytest.approx(0.65)
    assert settings.pso.auto_probe_seconds == pytest.approx(12.5)
    assert settings.backend.triton_block_mode == "auto"
    assert settings.backend.intensity_triton_blocks == "auto"


def test_tuning_settings_parse_from_grouped_json_file(tmp_path: Path) -> None:
    """Grouped JSON files parse tuning fields into the pso and backend sections."""
    path = tmp_path / "tuning.json"
    path.write_text(
        json.dumps(
            {
                "pso": {
                    "particle_count_mode": "auto_throughput",
                    "auto_max_particles": 5000,
                    "auto_memory_fraction": 0.5,
                    "auto_probe_seconds": 5.0,
                },
                "backend": {
                    "triton_block_mode": "auto",
                    "intensity_triton_blocks": "auto",
                },
            }
        ),
        encoding="utf-8",
    )
    settings = RunSettings.from_json_file(path)
    assert settings.pso.particle_count_mode == "auto_throughput"
    assert settings.pso.auto_max_particles == 5000
    assert settings.pso.auto_memory_fraction == pytest.approx(0.5)
    assert settings.pso.auto_probe_seconds == pytest.approx(5.0)
    assert settings.backend.triton_block_mode == "auto"
    assert settings.backend.intensity_triton_blocks == "auto"


def test_tuning_settings_accept_boundary_values() -> None:
    """Tuning fields accept their inclusive and positive boundary values."""
    settings = RunSettings(
        pso={
            "auto_max_particles": 0,
            "auto_memory_fraction": 1.0,
            "auto_probe_seconds": 0.1,
        },
        backend={"triton_block_mode": "auto", "intensity_triton_blocks": "auto"},
    )
    assert settings.pso.auto_max_particles == 0
    exact_cap = RunSettings(
        pso={"swarm_size": 1000, "auto_max_particles": 1000},
    )
    assert exact_cap.pso.auto_max_particles == 1000
    assert settings.pso.auto_memory_fraction == pytest.approx(1.0)
    assert settings.pso.auto_probe_seconds == pytest.approx(0.1)
    assert settings.backend.triton_block_mode == "auto"
    assert settings.backend.intensity_triton_blocks == "auto"


@pytest.mark.parametrize(
    ("section", "payload"),
    [
        ("pso", {"particle_count_mode": "auto"}),
        ("pso", {"particle_count_mode": "manual_throughput"}),
        ("pso", {"auto_max_particles": -1}),
        ("pso", {"auto_max_particles": 500, "swarm_size": 1000}),
        ("pso", {"auto_memory_fraction": 0.0}),
        ("pso", {"auto_memory_fraction": -0.1}),
        ("pso", {"auto_memory_fraction": 1.01}),
        ("pso", {"auto_probe_seconds": 0.0}),
        ("pso", {"auto_probe_seconds": -5.0}),
        ("pso", {"auto_probe_seconds": float("inf")}),
        ("pso", {"auto_probe_seconds": float("nan")}),
        ("backend", {"triton_block_mode": "default"}),
        ("backend", {"triton_block_mode": "auto_tuned"}),
        ("backend", {"intensity_triton_blocks": "manual"}),
        ("backend", {"intensity_triton_blocks": "auto_triton"}),
    ],
)
def test_tuning_settings_reject_invalid_modes_and_limits(
    section: str, payload: dict[str, object]
) -> None:
    """Invalid tuning modes, negative limits and out-of-range fractions fail validation."""
    with pytest.raises(ValidationError):
        RunSettings(**{section: payload})


def test_dw_annealing_settings_defaults_validation_and_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DW annealing defaults are off and valid settings round-trip through env binding."""
    settings = RunSettings()
    assert settings.calculation.dw_annealing_enabled is False
    assert settings.calculation.dw_annealing_schedule == "linear"
    assert settings.calculation.dw_annealing_start_boost == pytest.approx(20.0)
    assert settings.calculation.dw_annealing_end_boost == pytest.approx(0.0)
    enabled = RunSettings(
        calculation={
            "dw_annealing_enabled": True,
            "dw_annealing_schedule": "cosine",
            "dw_annealing_start_boost": 40.0,
            "dw_annealing_end_boost": 5.0,
        }
    )
    assert enabled.calculation.dw_annealing_schedule == "cosine"
    assert enabled.calculation.dw_annealing_start_boost == pytest.approx(40.0)
    assert enabled.calculation.dw_annealing_end_boost == pytest.approx(5.0)
    monkeypatch.setenv("GALLOP_DW_ANNEALING_ENABLED", "true")
    monkeypatch.setenv("GALLOP_DW_ANNEALING_SCHEDULE", "cosine")
    monkeypatch.setenv("GALLOP_DW_ANNEALING_START_BOOST", "15.5")
    monkeypatch.setenv("GALLOP_DW_ANNEALING_END_BOOST", "1.5")
    from_env = RunSettings()
    assert from_env.calculation.dw_annealing_enabled is True
    assert from_env.calculation.dw_annealing_schedule == "cosine"
    assert from_env.calculation.dw_annealing_start_boost == pytest.approx(15.5)
    assert from_env.calculation.dw_annealing_end_boost == pytest.approx(1.5)
    for name in (
        "GALLOP_DW_ANNEALING_ENABLED",
        "GALLOP_DW_ANNEALING_SCHEDULE",
        "GALLOP_DW_ANNEALING_START_BOOST",
        "GALLOP_DW_ANNEALING_END_BOOST",
    ):
        monkeypatch.delenv(name)
    with pytest.raises(ValidationError, match="end_boost"):
        RunSettings(
            calculation={
                "dw_annealing_start_boost": 5.0,
                "dw_annealing_end_boost": 10.0,
            }
        )
    with pytest.raises(ValidationError):
        RunSettings(calculation={"dw_annealing_schedule": "exponential"})
    with pytest.raises(ValidationError):
        RunSettings(calculation={"dw_annealing_start_boost": -1.0})
    with pytest.raises(ValidationError):
        RunSettings(calculation={"dw_annealing_end_boost": -1.0})
    with pytest.raises(ValidationError):
        RunSettings(calculation={"dw_annealing_start_boost": 501.0})
    with pytest.raises(ValidationError):
        RunSettings(calculation={"dw_annealing_start_boost": float("inf")})
    with pytest.raises(ValidationError):
        RunSettings(calculation={"dw_annealing_start_boost": float("nan")})


def test_run_settings_rejects_nested_unknown_and_invalid_values(
    tmp_path: Path,
) -> None:
    """Unknown keys, invalid nested fields and cross-section constraints fail clearly."""
    with pytest.raises(ValidationError):
        RunSettings(unknown_key=1)
    with pytest.raises(ValidationError):
        RunSettings(run={"unknown_key": 1})
    with pytest.raises(ValidationError):
        RunSettings(backend={"triton_block_s": 0})
    with pytest.raises(ValidationError):
        RunSettings(backend={"compile_mode": "max-autotune"})
    with pytest.raises(ValidationError):
        RunSettings(pso={"pso_clamp_frac": 0.0})
    with pytest.raises(ValidationError):
        RunSettings(run={"particle_division": [[0, 40.0], [1, 40.0]]})
    with pytest.raises(ValidationError, match="positive"):
        RunSettings(
            run={"device": "multi", "particle_division": [[0, 0.0], [1, 100.0]]}
        )
    with pytest.raises(ValidationError, match="positive"):
        RunSettings(
            run={"device": "multi", "particle_division": [[0, -10.0], [1, 110.0]]}
        )
    with pytest.raises(ValidationError):
        RunSettings(pso={"inertia_bounds": [0.9, 0.4]})
    with pytest.raises(ValidationError):
        RunSettings(run={"device": "not-a-device"})
    with pytest.raises(ValidationError, match="n_cooldown"):
        RunSettings(optimiser={"n_LO_iters": 10, "n_cooldown": 20})
    with pytest.raises(ValidationError):
        RunSettings(calculation={"PO_axis": "1, 2"})

    invalid_json = tmp_path / "bad.json"
    invalid_json.write_text('{"optimiser": {"n_LO_iters": 0}}', encoding="utf-8")
    with pytest.raises(ValidationError):
        RunSettings.from_json_file(invalid_json)
    invalid_shape = tmp_path / "not_object.json"
    invalid_shape.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        RunSettings.from_json_file(invalid_shape)


@pytest.mark.parametrize(
    "weights",
    [
        [[0, float("nan")], [1, float("nan")]],
        [[0, float("inf")], [1, 0.0]],
        [[0, float("-inf")], [1, float("inf")]],
    ],
)
def test_run_settings_rejects_non_finite_particle_division_weights(
    weights: list[list[float]],
) -> None:
    """Non-finite particle_division weights fail validation instead of passing positivity."""
    with pytest.raises(ValidationError, match="finite"):
        RunSettings(run={"device": "multi", "particle_division": weights})


def test_run_settings_env_prefix_binds_flat_section_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """pydantic-settings maps flat GALLOP_<FIELD> names into the owning sections."""
    monkeypatch.setenv("GALLOP_BACKEND", "reference")
    monkeypatch.setenv("GALLOP_TRITON_BLOCK_S", "64")
    monkeypatch.setenv("GALLOP_N_GALLOP_ITERS", "7")
    monkeypatch.setenv("GALLOP_LOSS", "xlogx")
    monkeypatch.setenv("GALLOP_PO_AXIS", "1, 0, 0")
    monkeypatch.setenv("GALLOP_PSO_PERM", "1")
    settings = RunSettings()
    assert settings.backend.backend is Backend.REFERENCE
    assert settings.backend.triton_block_s == 64
    assert settings.run.n_GALLOP_iters == 7
    assert settings.optimiser.loss.value == "xlogx"
    assert settings.calculation.PO_axis == (1, 0, 0)
    assert settings.pso.pso_perm is True
    for name in (
        "GALLOP_BACKEND",
        "GALLOP_TRITON_BLOCK_S",
        "GALLOP_N_GALLOP_ITERS",
        "GALLOP_LOSS",
        "GALLOP_PO_AXIS",
        "GALLOP_PSO_PERM",
    ):
        monkeypatch.delenv(name)
    assert RunSettings().backend.backend == "auto"


def test_restraint_rejects_non_finite_value_and_weight() -> None:
    """Restraint target values and weights must be finite numbers."""
    with pytest.raises(ValidationError):
        TypeAdapter(Restraint).validate_python(
            {
                "type": "distance",
                "atom1": "C1",
                "atom2": "O1",
                "value": float("nan"),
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
                "weight": float("inf"),
            }
        )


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
            "zm2": 1,
            "zm3": 1,
            "zm4": 1,
        }
    )
    assert isinstance(torsion, TorsionRestraint)
    with pytest.raises(ValidationError, match="Z-matrix selectors"):
        TypeAdapter(Restraint).validate_python(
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


def test_default_settings_document_matches_run_settings_defaults() -> None:
    """The shipped document contains canonical run settings and launch options."""
    from gallop.config import packaged_default_settings_path

    default_path = packaged_default_settings_path()
    raw = json.loads(default_path.read_text(encoding="utf-8"))
    assert raw["run_settings"] == RunSettings().model_dump(mode="json")
    assert raw["launch_options"]["save_trajectories"] is False
    assert raw["launch_options"]["memory_opt"] is False


def test_run_request_and_summary_contract_validation() -> None:
    """RunRequest embeds grouped RunSettings and RunSummary keeps scalar report fields."""
    request = RunRequest(
        settings=RunSettings(run={"n_GALLOP_iters": 5}, backend={"backend": "auto"}),
        data_file="Famotidine.sdi",
        zmatrices=["FOGVIG03_1.zmatrix"],
    )
    assert request.settings.run.n_GALLOP_iters == 5
    assert request.settings.backend.backend == "auto"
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


def test_run_settings_rejects_invalid_schedule_cooldown_and_multi_device_states() -> (
    None
):
    """1cycle cooldown boundaries and multi-device combinations fail with clear validation errors."""
    with pytest.raises(ValidationError, match="n_cooldown"):
        RunSettings(optimiser={"n_LO_iters": 5, "n_cooldown": 0})
    with pytest.raises(ValidationError, match="n_cooldown"):
        RunSettings(optimiser={"n_LO_iters": 2, "n_cooldown": 1})
    with pytest.raises(ValidationError, match="n_cooldown"):
        RunSettings(optimiser={"n_LO_iters": 5, "n_cooldown": 4})
    with pytest.raises(ValidationError, match="n_cooldown"):
        RunSettings(optimiser={"n_LO_iters": 5, "n_cooldown": 5})
    single_cooldown = RunSettings(optimiser={"n_LO_iters": 5, "n_cooldown": 1})
    assert single_cooldown.optimiser.n_cooldown == 1
    assert (
        single_cooldown.optimiser.n_LO_iters - single_cooldown.optimiser.n_cooldown == 4
    )
    minimal_window = RunSettings(optimiser={"n_LO_iters": 3, "n_cooldown": 1})
    assert (
        minimal_window.optimiser.n_LO_iters - minimal_window.optimiser.n_cooldown == 2
    )
    valid = RunSettings(optimiser={"n_LO_iters": 5, "n_cooldown": 3})
    assert valid.optimiser.n_LO_iters - valid.optimiser.n_cooldown == 2
    pso_converge_compatible = RunSettings(
        optimiser={
            "n_LO_iters": 6,
            "n_cooldown": min(100, max(1, 6 // 5)),
            "learning_rate_schedule": "1cycle",
        }
    )
    assert pso_converge_compatible.optimiser.n_cooldown == 1
    non_cycle = RunSettings(
        optimiser={"n_LO_iters": 5, "n_cooldown": 4, "learning_rate_schedule": "sqrt"}
    )
    assert non_cycle.optimiser.n_cooldown == 4
    with pytest.raises(ValidationError, match="particle_division"):
        RunSettings(run={"device": "multi"})
    settings = RunSettings()
    with pytest.raises(ValidationError):
        settings.backend.triton_block_s = 0
    with pytest.raises(ValidationError):
        settings.run.n_GALLOP_iters = 0


@pytest.mark.parametrize(
    ("n_lo_iters", "n_cooldown"),
    [(3, 1), (4, 2), (5, 3), (500, 498)],
)
def test_one_cycle_accepts_contract_boundaries(
    n_lo_iters: int, n_cooldown: int
) -> None:
    """The 1cycle contract accepts boundaries leaving at least two non-cooldown steps."""
    settings = RunSettings(
        optimiser={
            "n_LO_iters": n_lo_iters,
            "n_cooldown": n_cooldown,
            "learning_rate_schedule": "1cycle",
        }
    )
    assert settings.optimiser.n_LO_iters == n_lo_iters
    assert settings.optimiser.n_cooldown == n_cooldown


@pytest.mark.parametrize(
    ("n_lo_iters", "n_cooldown"),
    [(3, 2), (4, 3), (3, 0), (2, 1), (4, 4)],
)
def test_one_cycle_rejects_cooldown_violating_contract(
    n_lo_iters: int, n_cooldown: int
) -> None:
    """1cycle validation rejects non-positive cooldown or fewer than two outside-cooldown steps."""
    with pytest.raises(ValidationError, match="n_cooldown"):
        RunSettings(
            optimiser={
                "n_LO_iters": n_lo_iters,
                "n_cooldown": n_cooldown,
                "learning_rate_schedule": "1cycle",
            }
        )


def test_legacy_pydantic_settings_env_names_are_ignored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Removed legacy GALLOP_* names leave every settings default unchanged."""
    monkeypatch.setenv("GALLOP_TRITON", "0")
    monkeypatch.setenv("GALLOP_TRITON_INTENSITIES", "0")
    monkeypatch.setenv("GALLOP_COMPILE_INTENSITIES", "0")
    monkeypatch.setenv("GALLOP_CHISQD_IDENTITY", "0")
    settings = RunSettings()
    assert settings.backend.backend == "auto"
    assert settings.backend.geometry_backend is None
    assert settings.backend.intensities_backend is None
    assert settings.backend.triton_block_s == 128
    assert settings.backend.allow_compile is True
    assert settings.backend.compile_mode == "default"
    assert settings.pso.pso_representation == "angles"
    assert settings.pso.pso_quat_correct is True
    assert settings.pso.pso_haar_init is True
    assert settings.pso.pso_asu is True
    assert settings.pso.pso_perm is False
    assert settings.pso.pso_clamp_frac == pytest.approx(0.10)
    assert settings.optimiser.optim.value == "Adam"
    assert settings.optimiser.loss.value == "sum"
    assert settings.optimiser.n_LO_iters == 500
    assert settings.optimiser.n_cooldown == 100
    assert settings.optimiser.restraints == []
    assert settings.run.device == "auto"
    assert settings.run.n_GALLOP_iters == 100
