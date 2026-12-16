"""CIF reading and writing contract tests using synthetic CIF fixtures."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from gallop.core import chisqd, chisqd_inputs, intensities
from gallop.report import cif as report_cif
from gallop.core.crystal import Crystal


def test_cif_coordinate_reader_populates_structure(test_data_dir: Path) -> None:
    """CIF coordinate parsing stores full and no-H coordinates, species and default DW factors."""
    s = Crystal(ignore_H_atoms=True)
    result = report_cif.get_CIF_atomic_coords_and_species(
        s, str(test_data_dir / "cif" / "synthetic_famotidine.cif")
    )
    assert result is None
    assert s.cif_species == ["C", "S"]
    assert s.cif_frac_coords.shape == (2, 3)
    assert np.allclose(s.cif_frac_coords[0], [0.1, 0.2, 0.3])
    assert s.cif_species_no_H == ["C", "S"]
    assert s.cif_frac_coords_no_H.shape == (2, 3)
    assert s.CIF_dw_factors == {"C": 3.0, "S": 3.0}


def test_cif_reader_without_dw_factors_leaves_factor_request_unset(
    test_data_dir: Path,
) -> None:
    """Disabling CIF DW-factor extraction still fills coordinates and species."""
    s = Crystal(ignore_H_atoms=False)
    report_cif.get_CIF_atomic_coords_and_species(
        s,
        str(test_data_dir / "cif" / "synthetic_verap.cif"),
        add_CIF_dw_factors=False,
    )
    assert s.cif_species == ["C", "O"]
    assert s.cif_frac_coords.shape == (2, 3)
    assert not hasattr(s, "CIF_dw_factors")


@pytest.fixture(autouse=True)
def _reference_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep CIF-generation tests on the CPU reference path without compile overhead."""
    monkeypatch.setenv("GALLOP_COMPILE_INTENSITIES", "0")
    monkeypatch.setenv("GALLOP_TRITON", "0")
    monkeypatch.setenv("GALLOP_TRITON_INTENSITIES", "0")


def test_get_chi2_from_cif_matches_manual_pipeline(
    data_dir: Path,
    test_data_dir: Path,
) -> None:
    """get_chisqd_from_cif matches the explicit CIF-coordinate intensity and chi-squared pipeline."""
    s = Crystal(name="Famotidine_cif", ignore_H_atoms=True)
    s.add_data(str(data_dir / "Famotidine.sdi"), source="DASH")
    report_cif.get_CIF_atomic_coords_and_species(
        s, str(test_data_dir / "cif" / "synthetic_famotidine.cif")
    )
    out = chisqd.get_chisqd_from_cif(
        s,
        n_reflections=16,
        include_dw_factors=True,
        dtype=torch.float64,
        device=torch.device("cpu"),
    )
    assert isinstance(out, np.ndarray)
    tensors = chisqd_inputs.get_all_required_tensors(
        s,
        device=torch.device("cpu"),
        dtype=torch.float64,
        n_reflections=16,
        verbose=False,
        include_dw_factors=True,
        from_CIF=True,
    )
    calculated = intensities.calculate_intensities(**tensors["int_tensors"])
    expected = chisqd.calc_int_chisqd(calculated, **tensors["chisqd_tensors"])
    assert np.allclose(out, expected.detach().cpu().numpy(), atol=1e-10)
    no_dw = chisqd.get_chisqd_from_cif(
        s,
        n_reflections=8,
        include_dw_factors=False,
        dtype=torch.float64,
        device=torch.device("cpu"),
    )
    assert no_dw.shape == out.shape


def _famotidine_for_save(data_dir: Path) -> Crystal:
    """Build the packaged Famotidine structure for CIF-save tests."""
    structure = Crystal(name="Famotidine_save", ignore_H_atoms=True)
    structure.add_data(str(data_dir / "Famotidine.sdi"), source="DASH")
    structure.add_zmatrix(str(data_dir / "FOGVIG03_1.zmatrix"), verbose=False)
    structure.get_total_degrees_of_freedom(verbose=False)
    return structure


def test_save_cif_of_best_result_writes_named_cif_and_restores_state(
    data_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Saving the best result writes one timestamped CIF, restores ignore_H_atoms and includes comments/PO data."""
    from gallop.optim import local

    monkeypatch.chdir(tmp_path)
    s = _famotidine_for_save(data_dir)
    external = np.zeros((256, s.total_external_degrees_of_freedom), dtype=np.float32)
    external[:, s.total_position_degrees_of_freedom :] = np.array([1.0, 0.0, 0.0, 0.0])
    internal = np.zeros((256, s.total_internal_degrees_of_freedom), dtype=np.float32)
    result = local.minimise(
        s,
        external=external,
        internal=internal,
        n_samples=256,
        n_reflections=32,
        n_iterations=1,
        n_cooldown=1,
        device=torch.device("cpu"),
        dtype=torch.float32,
        save_CIF=False,
        use_progress_bar=False,
        verbose=False,
        learning_rate_schedule="constant",
        learning_rate=0.01,
    )
    result["PO_axis"] = (0, 0, 1)
    result["MD_factor"] = np.ones((256, 1), dtype=np.float32)
    report_cif.save_CIF_of_best_result(
        s, result, start_time=None, n_reflections=32, filename_root="unit_test"
    )
    written = list(tmp_path.glob("unit_test_*.cif"))
    assert len(written) == 1
    name = written[0].name
    assert name.startswith("unit_test_0002_")
    assert "_chisqd_32_refs.cif" in name
    text = written[0].read_text()
    assert "# GALLOP External Coords" in text
    assert "# GALLOP Internal Coords" in text
    assert "# Profile chisqd" in text
    assert "_pd_proc_ls_pref_orient_corr" in text
    assert "March-Dollase:" in text
    assert "Orientation = 0   0   1" in text
    assert "Magnitude = 1.0" in text
    assert s.ignore_H_atoms is True
    available_reflections = len(s.hkl)
    report_cif.save_CIF_of_best_result(
        s,
        result,
        start_time=None,
        n_reflections=available_reflections + 50,
        filename_root="clamped",
    )
    clamped = list(tmp_path.glob("clamped_*.cif"))
    assert len(clamped) == 1
    assert f"_chisqd_{available_reflections}_refs.cif" in clamped[0].name


def test_save_cif_uses_start_time_in_filename(
    data_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Passing a run start time adds the elapsed-minutes suffix to the CIF filename."""
    monkeypatch.chdir(tmp_path)
    structure = _famotidine_for_save(data_dir)
    internal_values = np.zeros(
        (256, structure.total_internal_degrees_of_freedom), dtype=np.float32
    )
    external_values = np.zeros(
        (256, structure.total_external_degrees_of_freedom), dtype=np.float32
    )
    external_values[:, structure.total_position_degrees_of_freedom :] = np.array(
        [1.0, 0.0, 0.0, 0.0]
    )
    result: dict[str, Any] = {
        "external": external_values,
        "internal": internal_values,
        "chi_2": np.arange(1, 257, dtype=np.float32),
        "GALLOP Iter": 1,
    }
    monkeypatch.setattr("gallop.report.cif.time.time", lambda: 1000.0)
    report_cif.save_CIF_of_best_result(
        structure, result, start_time=940.0, n_reflections=16, filename_root="timed"
    )
    expected = tmp_path / "timed_0002_1.000_chisqd_16_refs_1.0_mins.cif"
    assert expected.exists()
