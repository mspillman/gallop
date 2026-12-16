"""DASH file parser tests using packaged Famotidine data and synthetic covariance input."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gallop.files import dash


def test_dash_sdi_loads_expected_arrays_and_metadata(data_dir: Path) -> None:
    """The DASH loader returns reflection arrays, profile data, lattice and space group."""
    data = dash.get_data_from_DASH_sdi(str(data_dir / "Famotidine.sdi"))
    assert data["sg_number"] == 14
    assert data["sg_setting"] == "b1"
    assert data["PawleyChiSq"] == pytest.approx(5.24)
    assert np.allclose(data["unit_cell"], [17.76619, 5.33365, 18.31337, 90.0, 123.6388, 90.0])
    assert data["space_group"].int_number == 14
    assert data["wavelength"] == pytest.approx(1.54056)
    assert data["hkl"].shape == (228, 3)
    assert data["intensities"].shape == (228,)
    assert data["inverse_covariance_matrix"].shape == (228, 228)
    assert data["twotheta"].shape == (228,)
    assert data["profile"].shape == (6015, 3)
    assert data["baseline_peaks"].shape == (228, 6015)
    assert data["n_contributing_peaks"].shape == (6015,)
    assert np.allclose(data["inverse_covariance_matrix"], data["inverse_covariance_matrix"].T)
    assert np.all(np.diag(data["inverse_covariance_matrix"]) > 0)


def test_dash_auxiliary_readers(data_dir: Path) -> None:
    """DSL, TIC and HCV readers extract wavelength, two-theta and peak covariance arrays."""
    assert dash.read_DASH_dsl(str(data_dir / "Famotidine.dsl")) == pytest.approx(1.54056)
    tic = dash.read_DASH_tic(str(data_dir / "Famotidine.tic"))
    assert tic.shape == (228,)
    hkl, intensities, sigma, inv_cov = dash.read_DASH_hcv(str(data_dir / "Famotidine.hcv"))
    assert hkl.shape == (228, 3)
    assert intensities.shape == (228,)
    assert sigma.shape == (228,)
    assert inv_cov.shape == (228, 228)


def test_dash_inverse_covariance_matrix_cutoff_and_diagonal() -> None:
    """Inverse covariance populates diagonals as sigma squared and honours the correlation cutoff."""
    off_diag = [[50.0], [10.0], []]
    sigma = np.array([2.0, 3.0, 4.0])
    full = dash.get_DASH_inverse_covariance_matrix(off_diag, sigma, percentage_cutoff_inv_cov=0)
    assert full.shape == (3, 3)
    assert np.allclose(np.diag(full), sigma**2)
    assert full[0, 1] == pytest.approx(0.01 * 2.0 * 3.0 * 50.0)
    assert full[1, 0] == pytest.approx(full[0, 1])
    cut = dash.get_DASH_inverse_covariance_matrix(off_diag, sigma, percentage_cutoff_inv_cov=20)
    assert cut[0, 1] == pytest.approx(full[0, 1])
    assert cut[1, 2] == pytest.approx(0.0)
