"""Run-result and configuration-conversion tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from gallop.api import RunSummary as ApiRunSummary
from gallop.api.results import RunResult, RunSummary, run_settings_to_settings
from gallop.config import DistanceRestraint, RunSettings
from gallop.core import chisqd, chisqd_inputs
from gallop.core.backends.selector import Backend, BackendUnavailableError
from gallop.core.crystal import Crystal
from gallop.io.zmatrix import add_zmatrix
from gallop.optim.settings import Settings


def test_default_run_settings_and_optimiser_settings_agree() -> None:
    """Default Settings equal the conversion of default RunSettings so defaults cannot drift."""
    default_settings = Settings()
    converted = run_settings_to_settings(RunSettings())
    assert converted == default_settings
    for field in Settings.__dataclass_fields__:
        assert getattr(converted, field) == getattr(default_settings, field), field


def test_run_settings_conversion_maps_all_runtime_fields() -> None:
    """Grouped RunSettings converts once into a frozen Settings with all runtime fields."""
    run = RunSettings(
        run={
            "n_GALLOP_runs": 2,
            "n_GALLOP_iters": 17,
            "seed": 42,
            "particle_division": [[0, 60.0], [1, 40.0]],
        },
        optimiser={
            "optim": "diffgrad",
            "loss": "xlogx",
            "learning_rate_schedule": "sqrt",
            "restraint_weight_type": "min_chisqd",
            "n_LO_iters": 50,
            "n_cooldown": 10,
        },
        calculation={
            "PO_axis": [0, 1, 0],
            "dw_annealing_enabled": True,
            "dw_annealing_schedule": "cosine",
            "dw_annealing_start_boost": 18.0,
            "dw_annealing_end_boost": 2.0,
        },
        pso={
            "inertia_type": "constant",
            "pso_representation": "sincos",
            "pso_quat_correct": False,
            "pso_haar_init": False,
            "pso_asu": False,
            "pso_perm": True,
            "pso_clamp_frac": 0.2,
        },
        backend={
            "backend": Backend.REFERENCE,
            "geometry_backend": Backend.REFERENCE,
            "intensities_backend": Backend.COMPILE,
            "triton_block_s": 64,
            "allow_compile": False,
            "compile_mode": "reduce-overhead",
        },
    )
    settings = run_settings_to_settings(run)
    assert isinstance(settings, Settings)
    assert settings.n_GALLOP_iters == 17
    assert settings.optim == "DiffGrad"
    assert settings.loss == "xlogx"
    assert settings.learning_rate_schedule == "sqrt"
    assert settings.inertia_type == "constant"
    assert settings.restraint_weight_type == "min_chisqd"
    assert settings.PO_axis == (0, 1, 0)
    assert settings.dw_annealing_enabled is True
    assert settings.dw_annealing_schedule == "cosine"
    assert settings.dw_annealing_start_boost == pytest.approx(18.0)
    assert settings.dw_annealing_end_boost == pytest.approx(2.0)
    assert settings.particle_division == ((0, 60.0), (1, 40.0))
    assert settings.backend is Backend.REFERENCE
    assert settings.geometry_backend is Backend.REFERENCE
    assert settings.intensities_backend is Backend.COMPILE
    assert settings.triton_block_s == 64
    assert settings.allow_compile is False
    assert settings.compile_mode == "reduce-overhead"
    assert settings.pso_representation == "sincos"
    assert settings.pso_quat_correct is False
    assert settings.pso_haar_init is False
    assert settings.pso_asu is False
    assert settings.pso_perm is True
    assert settings.pso_clamp_frac == pytest.approx(0.2)
    with pytest.raises(AttributeError):
        settings.triton_block_s = 128  # type: ignore[misc]


def test_restraints_cross_configuration_conversion_and_crystal_model_path(
    data_dir: Path,
) -> None:
    """Restraint models convert into Settings and are accepted directly by Crystal.add_restraint."""
    restraint = DistanceRestraint(atom1="S2", atom2="C3", value=2.0, weight=0.5)
    run = RunSettings(optimiser={"restraints": [restraint]})
    settings = run_settings_to_settings(run)
    assert settings.restraints == (
        {"type": "distance", "atom1": "S2", "atom2": "C3", "value": 2.0, "weight": 0.5},
    )
    structure = Crystal(name="Restraint_config", ignore_H_atoms=True)
    structure.add_data(str(data_dir / "Famotidine.sdi"), source="DASH")
    add_zmatrix(structure, str(data_dir / "FOGVIG03_1.zmatrix"), verbose=False)
    structure.add_restraint(restraint)
    assert len(structure.distance_restraints) == 1
    assert structure.distance_restraints[0][2] == pytest.approx(2.0)
    assert structure.distance_restraints[0][3] == pytest.approx(0.5)
    assert ApiRunSummary is RunSummary


def test_run_result_summary_and_scalar_projection() -> None:
    """RunResult exposes typed fields and produces a scalar RunSummary."""
    result = RunResult(
        external=np.ones((2, 3), dtype=np.float32),
        internal=np.zeros((2, 4), dtype=np.float32),
        chisqd=np.array([4.0, 2.0], dtype=np.float32),
        iteration=7,
        best_chisqd_with_h=1.5,
        profile_chisqd=3.5,
        calculated_profile=np.array([1.0, 2.0], dtype=np.float32),
        trajectories=[[1, 2]],
        losses=np.array([2.0, 1.0], dtype=np.float32),
        gradients=[[3, 4]],
        md_factor=np.array([[0.8], [0.9]], dtype=np.float32),
        po_axis=(0, 1, 0),
        metadata={"resolved_backend": "reference"},
    )
    assert result.chisqd.tolist() == [4.0, 2.0]
    assert result.iteration == 7
    assert result.best_chisqd_with_h == pytest.approx(1.5)
    assert result.profile_chisqd == pytest.approx(3.5)
    assert result.po_axis == (0, 1, 0)
    assert result.metadata["resolved_backend"] == "reference"
    summary = result.to_summary(elapsed_seconds=12.0, cif_path="best.cif")
    assert isinstance(summary, RunSummary)
    assert summary.iteration == 7
    assert summary.best_chisqd == pytest.approx(2.0)
    assert summary.mean_chisqd == pytest.approx(3.0)
    assert summary.md_factor == pytest.approx(0.85)
    assert summary.elapsed_seconds == pytest.approx(12.0)
    assert summary.cif_path == "best.cif"
    assert summary.resolved_backend == "reference"


def test_get_chisqd_honours_per_domain_backend_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Geometry and intensity backends are forwarded independently from get_chisqd."""
    recorded: dict[str, str | None] = {}
    ones = torch.ones((2, 3), dtype=torch.float32)

    def fake_asym(inputs: object, **kwargs: object) -> torch.Tensor:
        """Record the geometry backend request and return dummy coordinates."""
        del inputs
        recorded["geometry"] = kwargs.get("backend")  # type: ignore[assignment]
        return torch.zeros((2, 1, 3), dtype=torch.float32)

    def fake_int(
        inputs: object, coords: torch.Tensor, **kwargs: object
    ) -> torch.Tensor:
        """Record the intensity backend request and return fixed intensities."""
        del inputs, coords
        recorded["intensities"] = kwargs.get("backend")  # type: ignore[assignment]
        return ones

    monkeypatch.setattr(chisqd.geometry, "asymmetric_coords", fake_asym)
    monkeypatch.setattr(chisqd.intensities, "calculate_intensities", fake_int)
    inputs = chisqd_inputs.ChisqdInputs(
        external=torch.zeros((2, 1), dtype=torch.float32),
        internal=torch.zeros((2, 1), dtype=torch.float32),
        hkl=torch.zeros((3, 3), dtype=torch.float32),
        prefix_full=torch.ones((3, 1), dtype=torch.float32),
        affine=torch.eye(4, dtype=torch.float32).unsqueeze(0),
        lattice_inv=torch.eye(3, dtype=torch.float32),
        observed=torch.ones(3, dtype=torch.float32),
        inv_cov=torch.eye(3, dtype=torch.float32),
        chisqd_scale_sum_1_1=torch.ones(3, dtype=torch.float32),
        centrosymmetric=True,
        position=(),
        rotation=(),
        torsion=(),
        initial_D2=(),
        zmatrices_degrees_of_freedom=(),
        bond_connection=(),
        angle_connection=(),
        torsion_connection=(),
        torsion_refinable_indices=(),
        init_cart_coords=(),
    )
    result = chisqd.get_chisqd(
        inputs,
        geometry_backend="reference",
        intensities_backend="compile",
        allow_compile=False,
    )
    assert recorded == {"geometry": "reference", "intensities": "compile"}
    assert torch.isfinite(result).all()


def test_backend_selection_from_config_without_environment(data_dir: Path) -> None:
    """A reference-backend Settings value selects the CPU reference path with no environment input."""
    structure = Crystal(name="Config_backend", ignore_H_atoms=True)
    structure.add_data(str(data_dir / "Famotidine.sdi"), source="DASH")
    add_zmatrix(structure, str(data_dir / "FOGVIG03_1.zmatrix"), verbose=False)
    structure.get_total_degrees_of_freedom(verbose=False)
    inputs = chisqd_inputs.build_chisqd_inputs(
        structure,
        n_samples=2,
        device=torch.device("cpu"),
        dtype=torch.float32,
        verbose=False,
        requires_grad=False,
    )
    settings = run_settings_to_settings(
        RunSettings(backend={"backend": "reference", "allow_compile": False})
    )
    assert settings.backend is Backend.REFERENCE
    reference = chisqd.get_chisqd(
        inputs,
        backend=settings.backend,
        allow_compile=settings.allow_compile,
        compile_mode=settings.compile_mode,
        triton_block_s=settings.triton_block_s,
    )
    manual = chisqd.get_chisqd(inputs, backend="reference", allow_compile=False)
    assert torch.allclose(reference, manual, atol=1e-12)
    with pytest.raises(BackendUnavailableError):
        chisqd.get_chisqd(inputs, backend="fused")
