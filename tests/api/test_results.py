"""Run-result legacy mapping and configuration-conversion tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from gallop.api.results import (
    LEGACY_KEY_MAP,
    RunResult,
    RunSummary,
    run_settings_to_settings,
)
from gallop.api import RunSummary as ApiRunSummary
from gallop.config import DistanceRestraint, RunSettings
from gallop.core import chisqd, chisqd_inputs
from gallop.core.backends.selector import Backend, BackendUnavailableError
from gallop.core.crystal import Crystal
from gallop.optim.settings import Settings


def test_run_settings_conversion_maps_all_runtime_fields() -> None:
    """RunSettings converts once into a frozen Settings with backend, block and PSO fields."""
    run = RunSettings(
        n_GALLOP_runs=2,
        n_GALLOP_iters=17,
        seed=42,
        optim="diffgrad",
        loss="xlogx",
        learning_rate_schedule="sqrt",
        inertia_type="constant",
        restraint_weight_type="min_chi2",
        PO_axis=[0, 1, 0],
        particle_division=[(0, 60.0), (1, 40.0)],
        backend=Backend.REFERENCE,
        geometry_backend=Backend.REFERENCE,
        intensities_backend=Backend.COMPILE,
        triton_block_s=64,
        allow_compile=False,
        compile_mode="reduce-overhead",
        pso_representation="sincos",
        pso_quat_correct=False,
        pso_haar_init=False,
        pso_asu=False,
        pso_perm=True,
        pso_clamp_frac=0.2,
    )
    settings = run_settings_to_settings(run)
    assert isinstance(settings, Settings)
    assert settings.n_GALLOP_iters == 17
    assert settings.optim == "DiffGrad"
    assert settings.loss == "xlogx"
    assert settings.learning_rate_schedule == "sqrt"
    assert settings.inertia_type == "constant"
    assert settings.restraint_weight_type == "min_chi2"
    assert settings.PO_axis == (0, 1, 0)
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
    run = RunSettings(restraints=[restraint])
    settings = run_settings_to_settings(run)
    assert settings.restraints == (
        {"type": "distance", "atom1": "S2", "atom2": "C3", "value": 2.0, "weight": 0.5},
    )
    structure = Crystal(name="Restraint_config", ignore_H_atoms=True)
    structure.add_data(str(data_dir / "Famotidine.sdi"), source="DASH")
    structure.add_zmatrix(str(data_dir / "FOGVIG03_1.zmatrix"), verbose=False)
    structure.add_restraint(restraint)
    assert len(structure.distance_restraints) == 1
    assert structure.distance_restraints[0][2] == pytest.approx(2.0)
    assert structure.distance_restraints[0][3] == pytest.approx(0.5)
    assert ApiRunSummary is RunSummary


def test_run_result_legacy_key_mapping_round_trip_and_summary() -> None:
    """RunResult maps every legacy key both ways and produces a scalar RunSummary."""
    legacy = {
        "external": np.ones((2, 3), dtype=np.float32),
        "internal": np.zeros((2, 4), dtype=np.float32),
        "chi_2": np.array([4.0, 2.0], dtype=np.float32),
        "GALLOP Iter": 7,
        "best_chi_2_with_H": 1.5,
        "prof_chi_2": 3.5,
        "calc_profile": np.array([1.0, 2.0], dtype=np.float32),
        "trajectories": [[1, 2]],
        "losses": np.array([2.0, 1.0], dtype=np.float32),
        "gradients": [[3, 4]],
        "MD_factor": np.array([[0.8], [0.9]], dtype=np.float32),
        "PO_axis": (0, 1, 0),
    }
    result = RunResult.from_legacy_dict(
        legacy,
        resolved_backend="reference",
        settings=Settings(backend=Backend.REFERENCE),
    )
    assert result.chisqd.tolist() == [4.0, 2.0]
    assert result.iteration == 7
    assert result.best_chisqd_with_h == pytest.approx(1.5)
    assert result.profile_chisqd == pytest.approx(3.5)
    assert result.po_axis == (0, 1, 0)
    assert result.metadata["resolved_backend"] == "reference"
    assert LEGACY_KEY_MAP["chisqd"] == "chi_2"
    assert LEGACY_KEY_MAP["iteration"] == "GALLOP Iter"
    assert LEGACY_KEY_MAP["best_chisqd_with_h"] == "best_chi_2_with_H"
    assert LEGACY_KEY_MAP["profile_chisqd"] == "prof_chi_2"
    assert LEGACY_KEY_MAP["calculated_profile"] == "calc_profile"
    assert LEGACY_KEY_MAP["md_factor"] == "MD_factor"
    assert LEGACY_KEY_MAP["po_axis"] == "PO_axis"
    restored = result.to_legacy_dict()
    assert set(restored) == set(legacy)
    assert np.array_equal(restored["chi_2"], legacy["chi_2"])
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

    def fake_asym(**kwargs: object) -> torch.Tensor:
        """Record the geometry backend request and return dummy coordinates."""
        recorded["geometry"] = kwargs.get("backend")  # type: ignore[assignment]
        return torch.zeros((2, 1, 3), dtype=torch.float32)

    def fake_int(coords: torch.Tensor, **kwargs: object) -> torch.Tensor:
        """Record the intensity backend request and return fixed intensities."""
        del coords
        recorded["intensities"] = kwargs.get("backend")  # type: ignore[assignment]
        return ones

    monkeypatch.setattr(chisqd.geometry, "asymmetric_coords", fake_asym)
    monkeypatch.setattr(chisqd.intensities, "calculate_intensities", fake_int)
    chisqd_tensors = {
        "inverse_covariance_matrix": torch.eye(3, dtype=torch.float32),
        "observed_intensities": torch.ones(3, dtype=torch.float32),
        "chisqd_scale_sum_1_1": torch.ones(3, dtype=torch.float32),
    }
    result = chisqd.get_chisqd(
        zm={},
        int_tensors={},
        chisqd_tensors=chisqd_tensors,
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
    structure.add_zmatrix(str(data_dir / "FOGVIG03_1.zmatrix"), verbose=False)
    structure.get_total_degrees_of_freedom(verbose=False)
    tensors = chisqd_inputs.get_all_required_tensors(
        structure,
        n_samples=2,
        device=torch.device("cpu"),
        dtype=torch.float32,
        verbose=False,
        requires_grad=False,
    )
    settings = run_settings_to_settings(
        RunSettings(backend="reference", allow_compile=False)
    )
    assert settings.backend is Backend.REFERENCE
    reference = chisqd.get_chisqd(
        **tensors,
        backend=settings.backend,
        allow_compile=settings.allow_compile,
        compile_mode=settings.compile_mode,
        triton_block_s=settings.triton_block_s,
    )
    manual = chisqd.get_chisqd(**tensors, backend="reference", allow_compile=False)
    assert torch.allclose(reference, manual, atol=1e-12)
    with pytest.raises(BackendUnavailableError):
        chisqd.get_chisqd(**tensors, backend="fused")
