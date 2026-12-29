"""CIF reading and writing contract tests using synthetic CIF fixtures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from pymatgen.core import Lattice, Structure

from gallop.core import chisqd, chisqd_inputs, intensities
from gallop.core.crystal import Crystal
from gallop.core.space_group import resolve_space_group, same_symmetry_operations
from gallop.io import cif as io_cif
from gallop.io.cif_writer import DASHCifWriter
from gallop.io.results import write_best_result_cif
from gallop.io.zmatrix import add_zmatrix
from gallop.optim.settings import Settings


def test_cif_coordinate_reader_populates_structure(test_data_dir: Path) -> None:
    """CIF coordinate parsing stores full and no-H coordinates, species and default DW factors."""
    s = Crystal(ignore_H_atoms=True)
    result = io_cif.get_cif_atomic_coords_and_species(
        s, str(test_data_dir / "cif" / "synthetic_famotidine.cif")
    )
    assert result is None
    assert s.cif_species == ["C", "S"]
    assert s.cif_frac_coords.shape == (2, 3)
    assert np.allclose(s.cif_frac_coords[0], [0.1, 0.2, 0.3])
    assert s.cif_species_no_H == ["C", "S"]
    assert s.cif_frac_coords_no_H.shape == (2, 3)
    assert s.cif_dw_factors == {"C": 3.0, "S": 3.0}


def test_cif_reader_without_dw_factors_leaves_factor_request_unset(
    test_data_dir: Path,
) -> None:
    """Disabling CIF DW-factor extraction still fills coordinates and species."""
    s = Crystal(ignore_H_atoms=False)
    io_cif.get_cif_atomic_coords_and_species(
        s,
        str(test_data_dir / "cif" / "synthetic_verap.cif"),
        add_cif_dw_factors=False,
    )
    assert s.cif_species == ["C", "O"]
    assert s.cif_frac_coords.shape == (2, 3)
    assert s.cif_dw_factors is None


def _expected_chisqd_from_cif(
    crystal: Crystal,
    *,
    n_reflections: int,
    include_dw_factors: bool,
) -> np.ndarray:
    """Evaluate the explicit CIF-coordinate intensity and chi-squared reference pipeline."""
    inputs = chisqd_inputs.build_chisqd_inputs(
        crystal,
        device=torch.device("cpu"),
        dtype=torch.float64,
        n_reflections=n_reflections,
        verbose=False,
        include_dw_factors=include_dw_factors,
        requires_grad=False,
        from_cif=True,
    )
    assert inputs.asymmetric_frac_coords is not None
    calculated = intensities.calculate_intensities(
        inputs,
        inputs.asymmetric_frac_coords,
        backend="reference",
    )
    expected = chisqd.calc_int_chisqd(
        calculated,
        inverse_covariance_matrix=inputs.inv_cov,
        observed_intensities=inputs.observed,
        chisqd_scale_sum_1_1=inputs.chisqd_scale_sum_1_1,
    )
    return expected.detach().cpu().numpy()


def test_get_chisqd_from_cif_matches_manual_pipeline(
    data_dir: Path,
    test_data_dir: Path,
) -> None:
    """get_chisqd_from_cif matches the explicit CIF pipeline with and without DW factors."""
    s = Crystal(name="Famotidine_cif", ignore_H_atoms=True)
    s.add_data(str(data_dir / "Famotidine.sdi"), source="DASH")
    io_cif.get_cif_atomic_coords_and_species(
        s, str(test_data_dir / "cif" / "synthetic_famotidine.cif")
    )
    out = chisqd.get_chisqd_from_cif(
        s,
        n_reflections=16,
        include_dw_factors=True,
        dtype=torch.float64,
        device=torch.device("cpu"),
        backend="reference",
    )
    assert isinstance(out, np.ndarray)
    expected = _expected_chisqd_from_cif(s, n_reflections=16, include_dw_factors=True)
    assert np.allclose(out, expected, atol=1e-10)
    no_dw = chisqd.get_chisqd_from_cif(
        s,
        n_reflections=16,
        include_dw_factors=False,
        dtype=torch.float64,
        device=torch.device("cpu"),
        backend="reference",
    )
    expected_no_dw = _expected_chisqd_from_cif(
        s, n_reflections=16, include_dw_factors=False
    )
    assert np.allclose(no_dw, expected_no_dw, atol=1e-10)
    assert not np.allclose(no_dw, out, atol=1e-10)


def _famotidine_for_save(data_dir: Path) -> Crystal:
    """Build the packaged Famotidine structure for CIF-save tests."""
    structure = Crystal(name="Famotidine_save", ignore_H_atoms=True)
    structure.add_data(str(data_dir / "Famotidine.sdi"), source="DASH")
    add_zmatrix(structure, str(data_dir / "FOGVIG03_1.zmatrix"), verbose=False)
    structure.get_total_degrees_of_freedom(verbose=False)
    return structure


def test_write_best_result_cif_writes_named_cif_and_restores_state(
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
        settings=Settings(backend="reference"),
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
    result.po_axis = (0, 0, 1)
    result.md_factor = np.ones((256, 1), dtype=np.float32)
    write_best_result_cif(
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
    write_best_result_cif(
        s,
        result,
        start_time=None,
        n_reflections=available_reflections + 50,
        filename_root="clamped",
    )
    clamped = list(tmp_path.glob("clamped_*.cif"))
    assert len(clamped) == 1
    assert f"_chisqd_{available_reflections}_refs.cif" in clamped[0].name


def test_write_best_result_cif_uses_start_time_in_filename(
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
    from gallop.api.results import RunResult

    result = RunResult(
        external=external_values,
        internal=internal_values,
        chisqd=np.arange(1, 257, dtype=np.float32),
        iteration=1,
    )
    monkeypatch.setattr("gallop.io.results.time.time", lambda: 1000.0)
    write_best_result_cif(
        structure, result, start_time=940.0, n_reflections=16, filename_root="timed"
    )
    expected = tmp_path / "timed_0002_1.000_chisqd_16_refs_1.0_mins.cif"
    assert expected.exists()


def test_read_cif_data_extracts_esds_occupancies_and_displacement_factors(
    tmp_path: Path,
) -> None:
    """The gemmi CIF reader preserves ESDs, occupancy, displacement values and symmetry operations."""
    path = tmp_path / "model.cif"
    path.write_text(
        "data_model\n"
        "_cell_length_a 5.0(2)\n_cell_length_b 6.0\n_cell_length_c 7.0\n"
        "_cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma 90\n"
        "_symmetry_space_group_name_H-M 'P 1'\n"
        "_symmetry_Int_Tables_number 1\n"
        "_diffrn_radiation_wavelength 1.54056\n"
        "loop_\n_symmetry_equiv_pos_as_xyz\n'x, y, z'\n"
        "loop_\n"
        "_atom_site_label\n_atom_site_type_symbol\n"
        "_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n"
        "_atom_site_occupancy\n_atom_site_B_iso_or_equiv\n"
        "C1 C 0.1000(2) 0.2000 0.3000 0.5(1) 2.5\n"
    )
    data = io_cif.read_cif_data(str(path))
    assert data.cell == pytest.approx((5.0, 6.0, 7.0, 90.0, 90.0, 90.0))
    assert data.cell_esds[0] == pytest.approx(0.2)
    assert data.space_group_name == "P 1"
    assert data.space_group_number == 1
    assert data.symmetry_operations == ("x, y, z",)
    site = data.atom_sites[0]
    assert site.label == "C1"
    assert site.type_symbol == "C"
    assert site.fract_x == pytest.approx(0.1)
    assert site.fract_x_esd == pytest.approx(0.0002)
    assert site.occupancy == pytest.approx(0.5)
    assert site.occupancy_esd == pytest.approx(0.1)
    assert site.b_iso == pytest.approx(2.5)
    output = tmp_path / "roundtrip.cif"
    io_cif.write_cif_data(data, str(output))
    restored = io_cif.read_cif_data(str(output))
    assert restored.block_name == data.block_name
    assert restored.cell == pytest.approx(data.cell)
    assert restored.cell_esds[0] == pytest.approx(data.cell_esds[0])
    assert restored.space_group_name == data.space_group_name
    assert restored.atom_sites[0].fract_x_esd == pytest.approx(0.0002)
    assert restored.atom_sites[0].occupancy_esd == pytest.approx(0.1)
    assert restored.atom_sites[0].b_iso == pytest.approx(2.5)


def test_cif_reader_rejects_malformed_cif_and_missing_cell_values(
    tmp_path: Path,
) -> None:
    """Malformed CIF syntax and missing required cell tags raise clear ValueErrors."""
    broken = tmp_path / "broken.cif"
    broken.write_text("this is not a CIF\n")
    with pytest.raises(ValueError, match="broken.cif"):
        io_cif.read_cif_data(str(broken))
    incomplete = tmp_path / "incomplete.cif"
    incomplete.write_text("data_incomplete\n_cell_length_a 5.0\n_cell_length_b 6.0\n")
    with pytest.raises(ValueError, match="incomplete.cif"):
        io_cif.read_cif_data(str(incomplete))


def test_dash_cif_writer_round_trip_is_parseable_by_gemmi(
    data_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The gemmi result CIF writer produces a parseable document with expected data fields."""
    monkeypatch.chdir(tmp_path)
    structure = _famotidine_for_save(data_dir)
    from gallop.api.results import RunResult

    external = np.zeros(
        (1, structure.total_external_degrees_of_freedom), dtype=np.float32
    )
    external[:, structure.total_position_degrees_of_freedom :] = np.array(
        [1.0, 0.0, 0.0, 0.0]
    )
    result = RunResult(
        external=external,
        internal=np.zeros(
            (1, structure.total_internal_degrees_of_freedom), dtype=np.float32
        ),
        chisqd=np.array([1.0], dtype=np.float32),
        iteration=0,
        po_axis=(0, 0, 1),
        md_factor=np.ones((1, 1), dtype=np.float32),
    )
    output = write_best_result_cif(structure, result, filename_root="gemmi_roundtrip")
    assert output.exists()
    assert output.resolve().parent == tmp_path.resolve()
    parsed = io_cif.read_cif_data(str(output))
    assert parsed.space_group_number == structure.sg_number
    assert len(parsed.atom_sites) > 0
    assert parsed.space_group_name is not None
    text = output.read_text()
    assert "March-Dollase:" in text
    assert "_atom_site_fract_x" in text


def test_cif_occupancy_esd_round_trip_when_value_is_one(tmp_path: Path) -> None:
    """An occupancy of 1.0 with an ESD remains present after CIF rendering."""
    data = io_cif.CifData(
        block_name="occupancy",
        cell=(5.0, 6.0, 7.0, 90.0, 90.0, 90.0),
        space_group_name="P 1",
        space_group_number=1,
        atom_sites=(
            io_cif.CifAtomSite(
                label="C1",
                type_symbol="C",
                fract_x=0.1,
                fract_y=0.2,
                fract_z=0.3,
                occupancy=1.0,
                occupancy_esd=0.02,
            ),
        ),
    )
    path = tmp_path / "occupancy.cif"
    io_cif.write_cif_data(data, str(path))
    restored = io_cif.read_cif_data(str(path))
    assert restored.atom_sites[0].occupancy == pytest.approx(1.0)
    assert restored.atom_sites[0].occupancy_esd == pytest.approx(0.02)


def test_cif_numeric_parser_handles_uncertainty_before_exponent(tmp_path: Path) -> None:
    """Standard CIF uncertain numbers with exponents parse value and ESD scale correctly."""
    path = tmp_path / "exponent.cif"
    path.write_text(
        "data_exponent\n"
        "_cell_length_a 1.234(5)e-2\n_cell_length_b 5.0\n_cell_length_c 7.0\n"
        "_cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma 90\n"
        "_symmetry_Int_Tables_number 1\n"
    )
    data = io_cif.read_cif_data(str(path))
    assert data.cell[0] == pytest.approx(0.01234)
    assert data.cell_esds[0] == pytest.approx(5e-5)
    with pytest.raises(ValueError, match="cell_esds"):
        io_cif.CifData(
            block_name="bad",
            cell=(5.0, 6.0, 7.0, 90.0, 90.0, 90.0),
            cell_esds=(1.0, None, None, None, None, -1.0),
        )


_NONSTANDARD_CIF_TEXT = (
    "data_nonstandard_b3\n"
    "_cell_length_a 17.76619\n_cell_length_b 5.33365\n_cell_length_c 18.31337\n"
    "_cell_angle_alpha 90.0\n_cell_angle_beta 123.6388\n_cell_angle_gamma 90.0\n"
    "_symmetry_space_group_name_H-M 'P 1 21/a 1'\n"
    "_symmetry_Int_Tables_number 14\n"
    "_space_group_name_Hall '-P 2yab'\n"
    "loop_\n_symmetry_equiv_pos_as_xyz\n"
    "'x, y, z'\n'-x, -y, -z'\n'-x+1/2, y+1/2, -z'\n'x+1/2, -y+1/2, z'\n"
    "loop_\n_atom_site_label\n_atom_site_type_symbol\n"
    "_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n"
    "C1 C 0.1 0.2 0.3\n"
)


def test_cif_setting_hall_and_symmetry_metadata_round_trip(tmp_path: Path) -> None:
    """CIF reading/writing preserves non-standard H-M name, Hall symbol, operations and setting."""
    path = tmp_path / "nonstandard.cif"
    path.write_text(_NONSTANDARD_CIF_TEXT, encoding="utf-8")
    data = io_cif.read_cif_data(str(path))
    assert data.space_group_name == "P 1 21/a 1"
    assert data.space_group_number == 14
    assert data.space_group_hall_symbol == "-P 2yab"
    assert data.space_group_setting == "b3"
    assert data.symmetry_operations == (
        "x, y, z",
        "-x, -y, -z",
        "-x+1/2, y+1/2, -z",
        "x+1/2, -y+1/2, z",
    )
    resolved = io_cif.resolve_cif_space_group(data)
    assert resolved.int_number == 14
    assert resolved.choice == "b3"
    assert resolved.hall_number == 83
    assert resolved.symbol == "P 1 21/a 1"
    assert resolved.is_standard is False
    assert resolved.is_centrosymmetric is True

    output = tmp_path / "roundtrip.cif"
    io_cif.write_cif_data(data, str(output))
    rendered = output.read_text(encoding="utf-8")
    assert "_space_group.IT_coordinate_system_code" in rendered
    assert "_space_group_setting" not in rendered
    restored = io_cif.read_cif_data(str(output))
    assert restored.space_group_name == data.space_group_name
    assert restored.space_group_number == data.space_group_number
    assert restored.space_group_hall_symbol == data.space_group_hall_symbol
    assert restored.space_group_setting == data.space_group_setting
    assert restored.symmetry_operations == data.symmetry_operations
    restored_resolved = io_cif.resolve_cif_space_group(restored)
    assert restored_resolved.choice == "b3"
    assert restored_resolved.hall_number == 83
    assert restored_resolved.is_standard is False
    assert same_symmetry_operations(
        restored_resolved.symmetry_ops, resolved.symmetry_ops
    )


def test_cif_explicit_symmetry_operations_resolve_nonstandard_setting(
    tmp_path: Path,
) -> None:
    """Short H-M names plus explicit operations resolve the non-default setting from the operations."""
    path = tmp_path / "explicit_ops.cif"
    path.write_text(
        "data_ops\n"
        "_cell_length_a 10.0\n_cell_length_b 11.0\n_cell_length_c 12.0\n"
        "_cell_angle_alpha 90.0\n_cell_angle_beta 105.0\n_cell_angle_gamma 90.0\n"
        "_symmetry_space_group_name_H-M 'P 21/c'\n"
        "_symmetry_Int_Tables_number 14\n"
        "loop_\n_symmetry_equiv_pos_as_xyz\n"
        "'x, y, z'\n'-x, -y, -z'\n'-x+1/2, y+1/2, -z'\n'x+1/2, -y+1/2, z'\n",
        encoding="utf-8",
    )
    data = io_cif.read_cif_data(str(path))
    resolved = io_cif.resolve_cif_space_group(data)
    assert resolved.choice == "b3"
    assert resolved.hall_number == 83
    assert resolved.is_standard is False


@pytest.mark.parametrize(
    ("metadata", "match"),
    [
        (
            "_symmetry_space_group_name_H-M 'P 1 21/c 1'\n"
            "_symmetry_Int_Tables_number 14\n"
            "_space_group_name_Hall '-P 2yab'\n",
            "inconsistent",
        ),
        (
            "_symmetry_space_group_name_H-M 'P 1 21/a 1'\n"
            "_symmetry_Int_Tables_number 14\n"
            "_space_group_name_Hall '-P bogus'\n",
            "unknown Hall symbol",
        ),
        (
            "_symmetry_space_group_name_H-M 'P 1 21/a 1'\n"
            "_symmetry_Int_Tables_number 14\n",
            "incompatible",
        ),
    ],
    ids=["hall-name-mismatch", "unknown-hall", "cell-setting-mismatch"],
)
def test_cif_reader_rejects_unknown_or_inconsistent_space_group_metadata(
    tmp_path: Path, metadata: str, match: str
) -> None:
    """CIF space-group metadata that is unknown or inconsistent fails during validation."""
    path = tmp_path / "bad_space_group.cif"
    path.write_text(
        "data_bad\n"
        "_cell_length_a 17.76619\n_cell_length_b 5.33365\n_cell_length_c 18.31337\n"
        "_cell_angle_alpha 90.0\n_cell_angle_beta 123.6388\n_cell_angle_gamma 105.0\n"
        f"{metadata}",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=match):
        io_cif.read_cif_data(str(path))


def test_cif_coordinate_reader_handles_hydrogen_dw_factors_and_no_h_subset(
    tmp_path: Path,
) -> None:
    """CIF coordinates keep full species, give hydrogen DW factor 6.0 and populate no-H arrays only when filtering."""
    path = tmp_path / "with_hydrogen.cif"
    data = io_cif.CifData(
        block_name="with_hydrogen",
        cell=(5.0, 6.0, 7.0, 90.0, 90.0, 90.0),
        space_group_name="P 1",
        space_group_number=1,
        atom_sites=(
            io_cif.CifAtomSite(
                label="C1", type_symbol="C", fract_x=0.1, fract_y=0.2, fract_z=0.3
            ),
            io_cif.CifAtomSite(
                label="H1", type_symbol="H", fract_x=0.4, fract_y=0.5, fract_z=0.6
            ),
        ),
    )
    io_cif.write_cif_data(data, str(path))
    filtered = Crystal(ignore_H_atoms=True)
    io_cif.get_cif_atomic_coords_and_species(filtered, str(path))
    assert filtered.cif_species == ["C", "H"]
    assert filtered.cif_dw_factors == {"C": 3.0, "H": 6.0}
    assert filtered.cif_species_no_H == ["C"]
    assert filtered.cif_frac_coords_no_H.shape == (1, 3)
    assert np.allclose(filtered.cif_frac_coords_no_H[0], [0.1, 0.2, 0.3])
    full = Crystal(ignore_H_atoms=False)
    io_cif.get_cif_atomic_coords_and_species(full, str(path))
    assert full.cif_species == ["C", "H"]
    assert full.cif_frac_coords.shape == (2, 3)
    assert full.cif_species_no_H is None
    assert full.cif_frac_coords_no_H is None


def test_cif_coordinate_reader_rejects_empty_and_hydrogen_only_sites(
    tmp_path: Path,
) -> None:
    """CIFs without atom sites or without non-hydrogen atoms fail clearly."""
    empty_path = tmp_path / "no_sites.cif"
    io_cif.write_cif_data(
        io_cif.CifData(
            block_name="no_sites",
            cell=(5.0, 6.0, 7.0, 90.0, 90.0, 90.0),
            space_group_name="P 1",
            space_group_number=1,
        ),
        str(empty_path),
    )
    with pytest.raises(ValueError, match="no_sites.cif: CIF contains no atom sites"):
        io_cif.get_cif_atomic_coords_and_species(Crystal(), str(empty_path))
    hydrogen_only_path = tmp_path / "hydrogen_only.cif"
    io_cif.write_cif_data(
        io_cif.CifData(
            block_name="hydrogen_only",
            cell=(5.0, 6.0, 7.0, 90.0, 90.0, 90.0),
            space_group_name="P 1",
            space_group_number=1,
            atom_sites=(
                io_cif.CifAtomSite(
                    label="H1", type_symbol="H", fract_x=0.1, fract_y=0.2, fract_z=0.3
                ),
            ),
        ),
        str(hydrogen_only_path),
    )
    with pytest.raises(
        ValueError, match="hydrogen_only.cif: CIF contains no non-hydrogen atoms"
    ):
        io_cif.get_cif_atomic_coords_and_species(
            Crystal(ignore_H_atoms=True), str(hydrogen_only_path)
        )


@pytest.mark.parametrize(
    ("text", "match"),
    [
        (
            "data_bad\n_cell_length_a banana\n_cell_length_b 6\n_cell_length_c 7\n"
            "_cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma 90\n",
            "malformed numeric CIF value _cell_length_a='banana'",
        ),
        (
            "data_bad\n_cell_length_a 5\n_cell_length_b 6\n_cell_length_c 7\n"
            "_cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma 90\n"
            "_symmetry_Int_Tables_number 14.5\n",
            "space-group number must be an integer",
        ),
        (
            "data_bad\n_cell_length_a 5\n_cell_length_b 6\n_cell_length_c 7\n"
            "_cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma 90\n"
            "_symmetry_Int_Tables_number 1\nloop_\n_atom_site_type_symbol\n"
            "_atom_site_fract_x\n_atom_site_fract_y\nC 0.1 0.2\n",
            "missing _atom_site_fract_z",
        ),
        (
            "data_bad\n_cell_length_a 5\n_cell_length_b 6\n_cell_length_c 7\n"
            "_cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma 90\n"
            "_symmetry_Int_Tables_number 1\nloop_\n_atom_site_type_symbol\n"
            "_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n"
            "? 0.1 0.2 0.3\n",
            "atom site 1 has no type symbol",
        ),
    ],
    ids=[
        "malformed-cell-number",
        "non-integer-space-group",
        "missing-fract-column",
        "missing-type-symbol",
    ],
)
def test_cif_reader_rejects_malformed_numbers_and_incomplete_atom_loops(
    tmp_path: Path, text: str, match: str
) -> None:
    """Malformed numeric values and incomplete atom-site loops raise clear ValueErrors."""
    path = tmp_path / "bad.cif"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        io_cif.read_cif_data(str(path))


def test_cif_reader_accepts_alternate_symmetry_and_wavelength_tags(
    tmp_path: Path,
) -> None:
    """Alternative CIF symmetry and wavelength tag spellings populate the typed record."""
    path = tmp_path / "alternate_tags.cif"
    path.write_text(
        "data_alt\n"
        "_cell_length_a 5.0\n_cell_length_b 6.0\n_cell_length_c 7.0\n"
        "_cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma 90\n"
        "_space_group_name_H-M_alt 'P 1'\n"
        "_space_group_IT_number 1\n"
        "_wavelength_wavelength 0.71073\n"
        "loop_\n_space_group_symop_operation_xyz\n'x, y, z'\n"
        "loop_\n_atom_site_type_symbol\n_atom_site_fract_x\n"
        "_atom_site_fract_y\n_atom_site_fract_z\nC 0.1 0.2 0.3\n",
        encoding="utf-8",
    )
    data = io_cif.read_cif_data(str(path))
    assert data.space_group_name == "P 1"
    assert data.space_group_number == 1
    assert data.symmetry_operations == ("x, y, z",)
    assert data.wavelength == pytest.approx(0.71073)
    assert len(data.atom_sites) == 1
    assert data.atom_sites[0].occupancy == pytest.approx(1.0)
    assert data.atom_sites[0].label is None
    assert data.atom_sites[0].b_iso is None


def test_dash_cif_writer_emits_optional_metadata_precision_and_labels(
    tmp_path: Path,
) -> None:
    """The CIF writer records optional radiation, temperature, Z and label metadata at requested precision."""
    structure = Structure(
        lattice=Lattice.cubic(10.0),
        species=[{"C": 1.0}],
        coords=[[0.123456789, 0.2, 0.3]],
    )
    writer = DASHCifWriter(
        structure,
        space_group=resolve_space_group(it_number=2),
        decimal_places=4,
        comment="# custom comment",
        site_labels=["C1"],
        wavelength=1.54056,
        Z_prime=2,
        temperature=293.0,
        data_name="metadata_case",
    )
    assert writer.document[0].name == "metadata_case"
    text = str(writer)
    assert text.startswith("# Generated using gemmi and GALLOP\n# custom comment\n")
    assert "data_metadata_case" in text
    assert "_cell_length_a 10.0000" in text
    assert "_cell_formula_units_Z 4" in text
    assert "_diffrn_radiation_wavelength 1.54056" in text
    assert "'Cu K\\a'" in text
    assert "_diffrn_ambient_temperature 293.0" in text
    assert "C C1 1 0.1235 0.2000 0.3000 1.0" in text
    output = tmp_path / "metadata.cif"
    writer.write_file(str(output))
    assert output.read_text(encoding="utf-8") == text
    path_output = tmp_path / "metadata_path.cif"
    writer.write_file(path_output)
    assert path_output.read_text(encoding="utf-8") == text
    parsed = io_cif.read_cif_data(str(output))
    assert parsed.block_name == "metadata_case"
    assert parsed.wavelength == pytest.approx(1.54056)
    assert parsed.temperature == pytest.approx(293.0)
    assert parsed.atom_sites[0].label == "C1"
    assert parsed.atom_sites[0].fract_x == pytest.approx(0.1235)
    synchrotron = str(DASHCifWriter(structure, wavelength=0.71073))
    assert "_diffrn_radiation_type synchrotron" in synchrotron


def test_dash_cif_writer_writes_atom_type_loop_for_oxidised_species() -> None:
    """Oxidised pymatgen species emit an atom-type oxidation-number loop."""
    from pymatgen.core import Species

    structure = Structure(
        lattice=Lattice.cubic(5.0),
        species=[Species("Na", 1), Species("Cl", -1)],
        coords=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    text = str(DASHCifWriter(structure, data_name="oxidised"))
    assert "_atom_type_symbol" in text
    assert "_atom_type_oxidation_number" in text
    assert "Na+ 1.0" in text
    assert "Cl- -1.0" in text
    plain = Structure(
        lattice=Lattice.cubic(5.0),
        species=["C"],
        coords=[[0.0, 0.0, 0.0]],
    )
    assert "_atom_type_symbol" not in str(DASHCifWriter(plain))


def test_dash_cif_writer_dedupes_mixed_fe_oxidation_state_rows() -> None:
    """Mixed Fe oxidation states emit one ordered atom-type row per species symbol."""
    from pymatgen.core import Species

    structure = Structure(
        lattice=Lattice.cubic(8.0),
        species=[
            Species("Fe", 2),
            Species("Fe", 2),
            Species("Fe", 3),
            Species("O", -2),
        ],
        coords=[
            [0.0, 0.0, 0.0],
            [0.25, 0.25, 0.25],
            [0.5, 0.5, 0.5],
            [0.75, 0.75, 0.75],
        ],
    )
    writer = DASHCifWriter(structure, data_name="mixed_oxidation")
    table = writer.document[0].find(
        ["_atom_type_symbol", "_atom_type_oxidation_number"]
    )
    assert [list(row) for row in table] == [
        ["Fe2+", "2.0"],
        ["Fe3+", "3.0"],
        ["O2-", "-2.0"],
    ]


def test_dash_cif_writer_emits_setting_specific_symbol_hall_and_operations(
    tmp_path: Path,
) -> None:
    """The result CIF writer emits the resolved setting metadata without standardising the cell."""
    resolved = resolve_space_group(it_number=14, setting="3")
    lattice = Lattice.from_parameters(10.0, 11.0, 12.0, 90.0, 105.0, 90.0)
    structure = Structure(lattice=lattice, species=["C"], coords=[[0.1, 0.2, 0.3]])
    writer = DASHCifWriter(
        structure, space_group=resolved, data_name="nonstandard_result"
    )
    path = tmp_path / "nonstandard_result.cif"
    writer.write_file(str(path))
    rendered = path.read_text(encoding="utf-8")
    assert "_space_group.IT_coordinate_system_code" in rendered
    assert "_space_group_setting" not in rendered
    parsed = io_cif.read_cif_data(str(path))
    assert parsed.space_group_name == "P 1 21/a 1"
    assert parsed.space_group_hall_symbol == "-P 2yab"
    assert parsed.space_group_setting == "b3"
    assert parsed.space_group_number == 14
    assert parsed.cell == pytest.approx((10.0, 11.0, 12.0, 90.0, 105.0, 90.0))
    resolved_parsed = io_cif.resolve_cif_space_group(parsed)
    assert resolved_parsed.choice == "b3"
    assert resolved_parsed.is_standard is False
    assert same_symmetry_operations(resolved_parsed.symmetry_ops, resolved.symmetry_ops)


def test_cif_reader_preserves_partial_occupancies_for_scattering(
    tmp_path: Path,
) -> None:
    """CIF occupancies survive into the full/no-H scattering inputs."""
    from gallop.core import scattering

    path = tmp_path / "partial_occupancy.cif"
    io_cif.write_cif_data(
        io_cif.CifData(
            block_name="partial",
            cell=(5.0, 6.0, 7.0, 90.0, 90.0, 90.0),
            space_group_name="P 1",
            space_group_number=1,
            atom_sites=(
                io_cif.CifAtomSite(
                    label="C1",
                    type_symbol="C",
                    fract_x=0.1,
                    fract_y=0.2,
                    fract_z=0.3,
                    occupancy=0.25,
                ),
                io_cif.CifAtomSite(
                    label="H1",
                    type_symbol="H",
                    fract_x=0.4,
                    fract_y=0.5,
                    fract_z=0.6,
                    occupancy=0.75,
                ),
            ),
        ),
        str(path),
    )
    crystal = Crystal(ignore_H_atoms=True, radiation="X-ray")
    io_cif.get_cif_atomic_coords_and_species(crystal, str(path))
    assert np.allclose(crystal.cif_occus, [0.25, 0.75])
    assert np.allclose(crystal.cif_occus_no_H, [0.25])
    crystal.lattice = Lattice.cubic(5.0)
    crystal.space_group = resolve_space_group(it_number=1)
    crystal.hkl = np.array([[1.0, 0.0, 0.0]], dtype=float)
    crystal.intensities = np.array([1.0])
    crystal.inverse_covariance_matrix = np.eye(1)
    coords, _, _, occus, _, _ = scattering.get_coords_occus_elements(
        crystal, from_cif=True, just_asymmetric=True
    )
    assert coords.shape == (1, 3)
    assert np.allclose(occus, [0.25])
