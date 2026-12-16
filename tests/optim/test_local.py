"""Local minimiser contract, improvement and side-effect tests on CPU."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from gallop import chi2, tensor_prep
from gallop.optim import local, seed_everything
from gallop.structure import Structure

N_SAMPLES = 256


@pytest.fixture(autouse=True)
def _cpu_reference_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep local-minimiser tests on the CPU reference path without compile overhead."""
    monkeypatch.setenv("GALLOP_COMPILE_INTENSITIES", "0")
    monkeypatch.setenv("GALLOP_TRITON", "0")
    monkeypatch.setenv("GALLOP_TRITON_INTENSITIES", "0")


@pytest.fixture
def _famotidine(data_dir: Path) -> Structure:
    """Build the packaged Famotidine structure from repository example data."""
    structure = Structure(name="Famotidine_local_test", ignore_H_atoms=True)
    structure.add_data(str(data_dir / "Famotidine.sdi"), source="DASH")
    structure.add_zmatrix(str(data_dir / "FOGVIG03_1.zmatrix"), verbose=False)
    structure.get_total_degrees_of_freedom(verbose=False)
    return structure


def _fixed_dofs(structure: Structure) -> tuple[np.ndarray, np.ndarray]:
    """Generate deterministic external and internal degrees of freedom for a small run."""
    seed_everything(1234)
    rng = np.random.default_rng(5)
    external = rng.random(
        (N_SAMPLES, structure.total_external_degrees_of_freedom)
    ).astype(np.float32)
    n_pos = structure.total_position_degrees_of_freedom
    external[:, n_pos:] = rng.uniform(
        -1.0, 1.0, (N_SAMPLES, structure.total_rotation_degrees_of_freedom)
    ).astype(np.float32)
    internal = rng.uniform(
        -np.pi, np.pi, (N_SAMPLES, structure.total_internal_degrees_of_freedom)
    ).astype(np.float32)
    return external, internal


def _initial_chi2(structure: Structure, external: np.ndarray, internal: np.ndarray) -> np.ndarray:
    """Evaluate reference chi-squared values for the supplied degrees of freedom."""
    tensors = tensor_prep.get_all_required_tensors(
        structure, external=external, internal=internal, n_samples=N_SAMPLES,
        device=torch.device("cpu"), dtype=torch.float32, n_reflections=32,
        verbose=False, requires_grad=False,
    )
    return chi2.get_chi_2(**tensors).detach().numpy()


def test_minimise_result_contract_and_profile_outputs(_famotidine: Structure) -> None:
    """A short run returns the documented arrays, H-inclusive chi-squared and profile estimates."""
    external, internal = _fixed_dofs(_famotidine)
    result = local.minimise(
        _famotidine, external=external, internal=internal, n_samples=N_SAMPLES,
        n_reflections=32, n_iterations=3, n_cooldown=1, device=torch.device("cpu"),
        dtype=torch.float32, save_CIF=False, use_progress_bar=False, verbose=False,
        learning_rate_schedule="constant", learning_rate=0.02, run=4,
    )
    assert result["external"].shape == external.shape
    assert result["internal"].shape == internal.shape
    assert result["chi_2"].shape == (N_SAMPLES,)
    assert result["GALLOP Iter"] == 4
    assert np.isfinite(result["chi_2"]).all()
    assert np.isfinite(result["best_chi_2_with_H"])
    assert result["calc_profile"].shape == (_famotidine.profile.shape[0],)
    assert np.isfinite(result["prof_chi_2"])


def test_minimise_improves_chi_squared_from_fixed_start(_famotidine: Structure) -> None:
    """Optimisation lowers the best chi-squared relative to the same fixed starting points."""
    external, internal = _fixed_dofs(_famotidine)
    initial = _initial_chi2(_famotidine, external, internal)
    result = local.minimise(
        _famotidine, external=external, internal=internal, n_samples=N_SAMPLES,
        n_reflections=32, n_iterations=15, n_cooldown=2, device=torch.device("cpu"),
        dtype=torch.float32, save_CIF=False, use_progress_bar=False, verbose=False,
        learning_rate_schedule="constant", learning_rate=0.05,
    )
    assert float(result["chi_2"].min()) < float(initial.min())
    assert np.isfinite(result["chi_2"]).all()


def test_minimise_restores_ignore_H_atoms_and_writes_no_cif_when_disabled(
    _famotidine: Structure, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ignore-H flag is restored and save_CIF=False writes no files in the working directory."""
    external, internal = _fixed_dofs(_famotidine)
    monkeypatch.chdir(tmp_path)
    _famotidine.ignore_H_atoms = True
    local.minimise(
        _famotidine, external=external, internal=internal, n_samples=N_SAMPLES,
        n_reflections=32, n_iterations=1, n_cooldown=1, device=torch.device("cpu"),
        dtype=torch.float32, save_CIF=False, use_progress_bar=False, verbose=False,
        learning_rate_schedule="constant", learning_rate=0.02,
    )
    assert _famotidine.ignore_H_atoms is True
    assert list(tmp_path.iterdir()) == []


def test_minimise_torsion_shadowing_requires_internal_coordinates(_famotidine: Structure) -> None:
    """Enabling torsion shadowing without explicit internal coordinates raises RuntimeError."""
    with pytest.raises(RuntimeError, match="internal coordinates"):
        local.minimise(
            _famotidine, n_samples=N_SAMPLES, n_reflections=32, n_iterations=1,
            n_cooldown=1, device=torch.device("cpu"), dtype=torch.float32,
            save_CIF=False, use_progress_bar=False, verbose=False,
            torsion_shadowing=True, internal=None,
        )
