"""SHELX ins/hkl/cif parser tests using synthetic single-crystal files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gallop.io import shelx


def test_shelx_hkl_reader_skips_terminators(tmp_path: Path) -> None:
    """HKLF4 reader parses h k l I sigma and drops 0 0 0 / 99 99 99 terminators."""
    hkl_file = tmp_path / "data.hkl"
    hkl_file.write_text(
        "1 0 0 100.0 2.0\n2 1 0 50.0 4.0\n0 0 0 0.0 0.0\n99 99 99 0.0 0.0\n"
    )
    hkl, intensities, sigma = shelx.get_data_from_hkl(str(hkl_file))
    assert hkl.tolist() == [[1, 0, 0], [2, 1, 0]]
    assert intensities.tolist() == [100.0, 50.0]
    assert sigma.tolist() == [2.0, 4.0]


def test_shelx_ins_and_cif_metadata_readers(tmp_path: Path) -> None:
    """The ins and cif readers extract space group, cell parameters and wavelength."""
    ins = tmp_path / "data.ins"
    ins.write_text("TITL P1\nCELL 0.71073 5.0 6.0 7.0 90.0 90.0 90.0\n")
    space_group, cell, wavelength = shelx.get_data_from_ins(str(ins))
    assert space_group == "P1"
    assert cell.shape == (6,)
    assert np.allclose(cell, [5.0, 6.0, 7.0, 90.0, 90.0, 90.0])
    assert wavelength == pytest.approx(0.71073)
    cif = tmp_path / "data.cif"
    cif.write_text(
        "data_test\n"
        "_cell_length_a 5.0\n_cell_length_b 6.0\n_cell_length_c 7.0\n"
        "_cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma 90\n"
        "_symmetry_Int_Tables_number 14\n_wavelength_wavelength 1.54056\n"
    )
    sg_number, cif_cell, cif_wavelength = shelx.get_data_from_cif(str(cif))
    assert sg_number == 14
    assert np.allclose(cif_cell, [5.0, 6.0, 7.0, 90.0, 90.0, 90.0])
    assert cif_wavelength == 1.54056


def test_shelx_data_combines_ins_and_hkl(tmp_path: Path) -> None:
    """SHELX metadata and reflection files combine into sorted hkl, intensities and diagonal covariance."""
    ins = tmp_path / "data.ins"
    ins.write_text("TITL P1\nCELL 0.71073 5.1 6.2 7.3 80.5 95.5 100.5\n")
    hkl_file = tmp_path / "data.hkl"
    hkl_file.write_text("1 0 0 100.0 2.0\n2 1 0 50.0 4.0\n")
    data = shelx.ShelxParser().parse(str(ins), hklfile=str(hkl_file))
    assert data.sg_number == 1
    assert data.wavelength == pytest.approx(0.71073)
    assert np.allclose(data.lattice.lengths, [5.1, 6.2, 7.3])
    assert np.allclose(data.lattice.angles, [80.5, 95.5, 100.5])
    assert data.hkl.shape == (2, 3)
    assert data.dspacing is not None
    assert np.all(np.diff(data.dspacing) <= 0)
    assert np.allclose(data.inverse_covariance_matrix, np.diag([1.0 / 4.0, 1.0 / 16.0]))


@pytest.mark.parametrize(
    ("cell_line", "match"),
    [
        (
            "CELL 0.71073 5.0 6.0 7.0 90.0 90.0",
            r"data\.ins:2: CELL line requires exactly seven",
        ),
        (
            "CELL 0.71073 5.0 6.0 7.0 90.0 90.0 90.0 0.0",
            r"data\.ins:2: CELL line requires exactly seven",
        ),
        (
            "CELL 0.71073 5.0 6.0 7.0 90.0 90.0 nope",
            r"data\.ins:2: invalid cell parameter value 'nope'",
        ),
        (
            "CELL nope 5.0 6.0 7.0 90.0 90.0 90.0",
            r"data\.ins:2: invalid wavelength value 'nope'",
        ),
    ],
)
def test_shelx_ins_rejects_malformed_cell_lines(
    tmp_path: Path, cell_line: str, match: str
) -> None:
    """CELL lines must have exactly a wavelength plus six numeric cell parameters."""
    ins = tmp_path / "data.ins"
    ins.write_text(f"TITL P1\n{cell_line}\n")
    with pytest.raises(ValueError, match=match):
        shelx.get_data_from_ins(str(ins))


def test_shelx_parser_rejects_unsupported_extension(tmp_path: Path) -> None:
    """Unsupported metadata file extensions raise a clear ValueError."""
    path = tmp_path / "data.txt"
    path.write_text("TITL P1\n")
    with pytest.raises(ValueError, match="unsupported SHELX"):
        shelx.ShelxParser().parse(str(path))


def test_shelx_parser_reads_cif_metadata_and_hkl(tmp_path: Path) -> None:
    """SHELX CIF metadata is read through the gemmi CIF reader and combined with HKLF4 data."""
    cif = tmp_path / "data.cif"
    cif.write_text(
        "data_test\n"
        "_cell_length_a 5.0\n_cell_length_b 6.0\n_cell_length_c 7.0\n"
        "_cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma 90\n"
        "_symmetry_Int_Tables_number 14\n"
        "_diffrn_radiation_wavelength 1.54056\n"
    )
    hkl = tmp_path / "data.hkl"
    hkl.write_text("1 0 0 100.0 2.0\n")
    data = shelx.ShelxParser().parse(str(cif), hklfile=str(hkl))
    assert data.sg_number == 14
    assert data.wavelength == pytest.approx(1.54056)
    assert data.hkl.tolist() == [[1, 0, 0]]
