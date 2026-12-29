"""DASH file parser tests using packaged Famotidine data and synthetic covariance input."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gallop.core.crystal import Crystal
from gallop.io import dash


def test_dash_sdi_loads_expected_arrays_and_metadata(data_dir: Path) -> None:
    """The DASH loader returns reflection arrays, profile data, lattice and space group."""
    data = dash.DashParser().parse(str(data_dir / "Famotidine.sdi"))
    assert data.sg_number == 14
    assert data.sg_setting == "b1"
    assert data.sg_dash_number == 64
    assert data.sg_hermann_mauguin == "P 1 21/c 1"
    assert data.space_group.choice == "b1"
    assert data.space_group.is_standard is True
    assert data.pawley_chi_sq == pytest.approx(5.24)
    assert np.allclose(
        data.unit_cell, [17.76619, 5.33365, 18.31337, 90.0, 123.6388, 90.0]
    )
    assert data.space_group.int_number == 14
    assert data.wavelength == pytest.approx(1.54056)
    assert data.hkl.shape == (228, 3)
    assert data.intensities.shape == (228,)
    assert data.inverse_covariance_matrix.shape == (228, 228)
    assert data.twotheta is not None and data.twotheta.shape == (228,)
    assert data.profile is not None and data.profile.shape == (6015, 3)
    assert data.baseline_peaks is not None and data.baseline_peaks.shape == (228, 6015)
    assert (
        data.n_contributing_peaks is not None
        and data.n_contributing_peaks.shape == (6015,)
    )
    assert np.allclose(data.inverse_covariance_matrix, data.inverse_covariance_matrix.T)
    assert np.all(np.diag(data.inverse_covariance_matrix) > 0)


def test_dash_auxiliary_readers(data_dir: Path) -> None:
    """DSL, TIC and HCV readers extract wavelength, two-theta and peak covariance arrays."""
    assert dash.read_dash_dsl(str(data_dir / "Famotidine.dsl")) == pytest.approx(
        1.54056
    )
    tic = dash.read_dash_tic(str(data_dir / "Famotidine.tic"))
    assert tic.shape == (228,)
    hkl, intensities, sigma, inv_cov = dash.read_dash_hcv(
        str(data_dir / "Famotidine.hcv")
    )
    assert hkl.shape == (228, 3)
    assert intensities.shape == (228,)
    assert sigma.shape == (228,)
    assert inv_cov.shape == (228, 228)


def test_dash_hcv_allows_trailing_zero_correlations(tmp_path: Path) -> None:
    """Trailing zero correlation entries beyond the remaining reflections are accepted."""
    path = tmp_path / "synthetic.hcv"
    path.write_text(
        "1 0 0 10.0 1.0 1 50.0 0.0 0.0\n0 1 0 8.0 1.0 2 25.0 0.0\n0 0 1 5.0 1.0 3 0.0\n"
    )
    hkl, intensity, sigma, inv_cov = dash.read_dash_hcv(str(path))
    assert hkl.shape == (3, 3)
    assert intensity.tolist() == [10.0, 8.0, 5.0]
    assert sigma.tolist() == [1.0, 1.0, 1.0]
    assert inv_cov.shape == (3, 3)
    assert inv_cov[0, 1] == pytest.approx(0.5)
    assert inv_cov[1, 2] == pytest.approx(0.25)


def test_dash_inverse_covariance_matrix_keeps_negative_correlations() -> None:
    """Negative correlations above the magnitude cutoff are retained symmetrically."""
    matrix = dash.get_dash_inverse_covariance_matrix(
        [[-30.0], []],
        np.array([2.0, 4.0]),
        percentage_cutoff_inv_cov=20,
    )
    assert matrix[0, 1] == pytest.approx(0.01 * 2.0 * 4.0 * -30.0)
    assert matrix[1, 0] == pytest.approx(matrix[0, 1])


def test_dash_inverse_covariance_matrix_cutoff_and_diagonal() -> None:
    """Inverse covariance populates diagonals as sigma squared and honours the correlation cutoff."""
    off_diag = [[50.0], [10.0], []]
    sigma = np.array([2.0, 3.0, 4.0])
    full = dash.get_dash_inverse_covariance_matrix(
        off_diag, sigma, percentage_cutoff_inv_cov=0
    )
    assert full.shape == (3, 3)
    assert np.allclose(np.diag(full), sigma**2)
    assert full[0, 1] == pytest.approx(0.01 * 2.0 * 3.0 * 50.0)
    assert full[1, 0] == pytest.approx(full[0, 1])
    cut = dash.get_dash_inverse_covariance_matrix(
        off_diag, sigma, percentage_cutoff_inv_cov=20
    )
    assert cut[0, 1] == pytest.approx(full[0, 1])
    assert cut[1, 2] == pytest.approx(0.0)


def test_read_dash_pik_direct_profile_rows_and_offsets(
    data_dir: Path, tmp_path: Path
) -> None:
    """The .pik reader returns profile, contributing counts and offset peak rows directly."""
    profile, baseline_peaks, n_contributing = dash.read_dash_pik(
        str(data_dir / "Famotidine.pik")
    )
    assert profile.shape == (6015, 3)
    assert baseline_peaks.shape == (228, 6015)
    assert n_contributing.shape == (6015,)
    assert np.issubdtype(n_contributing.dtype, np.integer)
    source_rows: list[list[float]] = []
    source_counts: list[int] = []
    peakinfo = False
    npeaks = 0
    temp: list[str] = []
    for line in (data_dir / "Famotidine.pik").read_text().splitlines():
        fields = line.split()
        if peakinfo:
            temp += fields
            if len(temp) == npeaks * 2:
                peakinfo = False
                temp = []
        else:
            source_rows.append([float(token) for token in fields[:3]])
            source_counts.append(int(fields[3]))
            if fields[3] != "0":
                npeaks = int(fields[3])
                peakinfo = True
                temp = []
    assert np.allclose(profile, np.array(source_rows))
    assert n_contributing.tolist() == source_counts
    assert np.all(baseline_peaks.sum(axis=1) > 0)

    pik = tmp_path / "synthetic.pik"
    pik.write_text(
        "9.0 10.0 1.0 0\n"
        "10.0 20.0 2.0 1\n"
        "1 0.25\n"
        "11.0 30.0 3.0 2\n"
        "1 0.5 2 2.0\n"
        "12.0 40.0 4.0 0\n"
    )
    profile, baseline_peaks, n_contributing = dash.read_dash_pik(str(pik))
    assert np.allclose(
        profile,
        [[9.0, 10.0, 1.0], [10.0, 20.0, 2.0], [11.0, 30.0, 3.0], [12.0, 40.0, 4.0]],
    )
    assert n_contributing.tolist() == [0, 1, 2, 0]
    assert baseline_peaks.shape == (2, 4)
    assert np.allclose(baseline_peaks, [[0.0, 0.25, 0.5, 0.0], [0.0, 0.0, 2.0, 0.0]])
    assert np.allclose(baseline_peaks.sum(axis=1), [0.75, 2.0])


def test_dash_parser_rejects_missing_referenced_files(tmp_path: Path) -> None:
    """A DASH .sdi referencing missing files raises FileNotFoundError with context."""
    sdi = tmp_path / "broken.sdi"
    sdi.write_text(
        "HCV .\\missing.hcv\nPIK .\\missing.pik\nTIC .\\missing.tic\n"
        "DSL .\\missing.dsl\nCell 5 6 7 90 90 90\n"
        "SpaceGroup 1 1:P 1\nPawleyChiSq 1.0\n"
    )
    with pytest.raises((FileNotFoundError, ValueError), match="broken.sdi"):
        dash.DashParser().parse(str(sdi))


def test_dash_parser_rejects_malformed_hcv_tokens(
    data_dir: Path, tmp_path: Path
) -> None:
    """Malformed DASH hcv rows raise a ValueError naming the file and line."""
    sdi = tmp_path / "bad.sdi"
    sdi.write_text(
        "HCV .\\bad.hcv\nPIK .\\bad.pik\nTIC .\\bad.tic\nDSL .\\bad.dsl\n"
        "Cell 5 6 7 90 90 90\nSpaceGroup 1 1:P 1\nPawleyChiSq 1.0\n"
    )
    (tmp_path / "bad.hcv").write_text("1 0 0 not-a-number 0.1 1\n")
    (tmp_path / "bad.tic").write_text("10 1 1 5.0\n")
    (tmp_path / "bad.dsl").write_text("rad 1.54056\n")
    (tmp_path / "bad.pik").write_text("5.0 1.0 0.1 0\n")
    with pytest.raises(ValueError, match="bad.hcv:1"):
        dash.DashParser().parse(str(sdi))


def _write_synthetic_dash_dataset(
    tmp_path: Path,
    space_group_line: str,
    *,
    cell_line: str = "Cell 17.76619 5.33365 18.31337 90.0 123.6388 90.0",
) -> Path:
    """Create a minimal self-contained DASH data set with a chosen SpaceGroup line."""
    (tmp_path / "synth.hcv").write_text("1 0 0 10.0 1.0 1\n", encoding="utf-8")
    (tmp_path / "synth.tic").write_text("10.0 1 1 5.0\n", encoding="utf-8")
    (tmp_path / "synth.dsl").write_text("rad 1.54056\n", encoding="utf-8")
    (tmp_path / "synth.pik").write_text("5.0 1.0 0.1 1\n1 0.5\n", encoding="utf-8")
    sdi = tmp_path / "synth.sdi"
    sdi.write_text(
        "HCV .\\synth.hcv\n"
        "PIK .\\synth.pik\n"
        "TIC .\\synth.tic\n"
        "DSL .\\synth.dsl\n"
        f"{cell_line}\n"
        f"{space_group_line}\n"
        "PawleyChiSq 1.0\n",
        encoding="utf-8",
    )
    return sdi


def test_dash_sdi_parses_numeric_setting_token_without_using_dash_number(
    tmp_path: Path,
) -> None:
    """A 14:3 token preserves the raw setting and resolves the non-standard b3 setting."""
    sdi = _write_synthetic_dash_dataset(tmp_path, "SpaceGroup 123 14:3 P 1 21/a 1")
    data = dash.DashParser().parse(str(sdi))
    assert data.sg_number == 14
    assert data.sg_setting == "3"
    assert data.sg_dash_number == 123
    assert data.sg_hermann_mauguin == "P 1 21/a 1"
    assert data.space_group.int_number == 14
    assert data.space_group.choice == "b3"
    assert data.space_group.hall_number == 83
    assert data.space_group.hall_symbol == "-P 2yab"
    assert data.space_group.symbol == "P 1 21/a 1"
    assert data.space_group.is_standard is False
    assert data.space_group.affine_matrices.shape == (4, 4, 4)


def test_dash_sdi_without_setting_token_preserves_default_setting(
    tmp_path: Path,
) -> None:
    """A SpaceGroup line without a colon records no explicit setting and resolves P-1."""
    sdi = _write_synthetic_dash_dataset(
        tmp_path,
        "SpaceGroup 2 2 P -1",
        cell_line="Cell 10.0 11.0 12.0 80.0 85.0 95.0",
    )
    data = dash.DashParser().parse(str(sdi))
    assert data.sg_number == 2
    assert data.sg_setting is None
    assert data.sg_dash_number == 2
    assert data.sg_hermann_mauguin == "P -1"
    assert data.space_group.int_number == 2
    assert data.space_group.choice == ""
    assert data.space_group.is_standard is True
    assert data.space_group.is_centrosymmetric is True


@pytest.mark.parametrize(
    ("line", "cell", "match"),
    [
        (
            "SpaceGroup 64 14:bogus P 1 21/c 1",
            "Cell 17.76619 5.33365 18.31337 90.0 123.6388 90.0",
            "unknown setting",
        ),
        (
            "SpaceGroup 64 14:3 P 1 21/c 1",
            "Cell 17.76619 5.33365 18.31337 90.0 123.6388 90.0",
            "inconsistent",
        ),
        (
            "SpaceGroup 64 14: P 1 21/c 1",
            "Cell 17.76619 5.33365 18.31337 90.0 123.6388 90.0",
            "malformed space-group token",
        ),
        (
            "SpaceGroup 64 14:3 P 1 21/a 1",
            "Cell 17.76619 5.33365 18.31337 90.0 123.6388 105.0",
            "incompatible",
        ),
    ],
    ids=["unknown", "symbol-mismatch", "malformed-token", "cell-mismatch"],
)
def test_dash_sdi_rejects_unknown_or_inconsistent_space_group_settings(
    tmp_path: Path, line: str, cell: str, match: str
) -> None:
    """Invalid DASH space-group tokens and cell/setting mismatches fail with file context."""
    sdi = _write_synthetic_dash_dataset(tmp_path, line, cell_line=cell)
    with pytest.raises(ValueError, match=match) as exc_info:
        dash.DashParser().parse(str(sdi))
    assert str(sdi) in str(exc_info.value)


def test_dash_nonstandard_setting_loads_into_crystal_affines(tmp_path: Path) -> None:
    """A parsed non-standard DASH setting reaches Crystal affines and centrosymmetry."""
    sdi = _write_synthetic_dash_dataset(tmp_path, "SpaceGroup 123 14:3 P 1 21/a 1")
    structure = Crystal(name="dash_nonstandard", ignore_H_atoms=True)
    structure.add_data(str(sdi), source="DASH")
    assert structure.sg_number == 14
    assert structure.sg_setting == "3"
    assert structure.space_group is not None
    assert structure.space_group.choice == "b3"
    assert structure.space_group.is_standard is False
    assert structure.centrosymmetric is True
    assert np.allclose(structure.affine_matrices, structure.space_group.affine_matrices)
