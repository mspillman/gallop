"""PxrdData contract validation and parser-registry tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pydantic import BaseModel, ValidationError
from pymatgen.core import Lattice

from gallop.core.crystal import Crystal
from gallop.core.space_group import resolve_space_group
from gallop.errors import UnknownSourceError
from gallop.io import DataSource, PxrdData, get_parser, gsas, parse_pxrd_data, shelx
from gallop.io.dash import DashParser
from gallop.io.gsas import GsasParser
from gallop.io.shelx import ShelxParser
from gallop.io.topas import TopasParser


def _valid_data() -> PxrdData:
    """Build a minimal valid PxrdData record for validation tests."""
    return PxrdData(
        hkl=np.array([[1, 0, 0], [0, 1, 0]], dtype=np.int64),
        intensities=np.array([10.0, 20.0], dtype=np.float64),
        inverse_covariance_matrix=np.eye(2, dtype=np.float64),
        lattice=Lattice.cubic(5.0),
        space_group=resolve_space_group(it_number=1),
        sg_number=1,
        source=DataSource.DASH,
        twotheta=np.array([10.0, 20.0], dtype=np.float64),
    )


def test_pxrd_data_is_a_pydantic_model_with_strict_extra_fields() -> None:
    """PxrdData is a frozen pydantic model that rejects unknown fields and serialises arrays."""
    data = _valid_data()
    assert isinstance(data, BaseModel)
    with pytest.raises(ValidationError):
        data.sg_number = 2  # type: ignore[misc]
    with pytest.raises(ValidationError):
        PxrdData(
            **data.model_dump(),
            unexpected_field=1,  # type: ignore[call-arg]
        )
    payload = data.model_dump_json()
    assert '"hkl":[[1,0,0],[0,1,0]]' in payload.replace(" ", "")


def test_pxrd_data_rejects_non_positive_profile_esd() -> None:
    """Profile standard deviations must be positive to define finite weights."""
    data = _valid_data()
    profile = np.array(
        [[10.0, 5.0, 1.0], [20.0, 4.0, 0.0], [30.0, 3.0, 1.0]], dtype=np.float64
    )
    with pytest.raises(ValueError, match="profile esd column must be positive"):
        PxrdData(
            hkl=data.hkl,
            intensities=data.intensities,
            inverse_covariance_matrix=data.inverse_covariance_matrix,
            lattice=data.lattice,
            space_group=data.space_group,
            sg_number=1,
            source=DataSource.DASH,
            twotheta=data.twotheta,
            profile=profile,
        )


def test_pxrd_data_validates_shapes_dtypes_and_profile_basis() -> None:
    """PxrdData rejects inconsistent shapes, non-floating arrays and ambiguous profile bases."""
    data = _valid_data()
    assert data.hkl.dtype == np.int64
    with pytest.raises(ValueError, match="twotheta or dspacing"):
        PxrdData(
            hkl=data.hkl,
            intensities=data.intensities,
            inverse_covariance_matrix=data.inverse_covariance_matrix,
            lattice=data.lattice,
            space_group=data.space_group,
            sg_number=1,
            source=DataSource.DASH,
        )
    with pytest.raises(ValueError, match="twotheta or dspacing"):
        PxrdData(
            **{
                **data.model_dump(
                    include=set(PxrdData.model_fields) - {"space_group", "lattice"}
                ),
                "lattice": data.lattice,
                "space_group": data.space_group,
                "dspacing": np.array([1.0, 2.0], dtype=np.float64),
            }
        )
    with pytest.raises(ValueError, match="symmetric"):
        PxrdData(
            hkl=data.hkl,
            intensities=data.intensities,
            inverse_covariance_matrix=np.array([[1.0, 2.0], [0.0, 1.0]]),
            lattice=data.lattice,
            space_group=data.space_group,
            sg_number=1,
            source=DataSource.DASH,
            twotheta=data.twotheta,
        )
    with pytest.raises(ValueError, match="integer dtype"):
        PxrdData(
            hkl=data.hkl.astype(float),
            intensities=data.intensities,
            inverse_covariance_matrix=data.inverse_covariance_matrix,
            lattice=data.lattice,
            space_group=data.space_group,
            sg_number=1,
            source=DataSource.DASH,
            twotheta=data.twotheta,
        )
    with pytest.raises(ValueError, match="intensities length"):
        PxrdData(
            hkl=data.hkl,
            intensities=np.array([10.0]),
            inverse_covariance_matrix=data.inverse_covariance_matrix,
            lattice=data.lattice,
            space_group=data.space_group,
            sg_number=1,
            source=DataSource.DASH,
            twotheta=data.twotheta,
        )
    with pytest.raises(ValueError, match=r"shape \(n_refl, 3\)"):
        PxrdData(
            hkl=np.array([1, 0, 0], dtype=np.int64),
            intensities=data.intensities,
            inverse_covariance_matrix=data.inverse_covariance_matrix,
            lattice=data.lattice,
            space_group=data.space_group,
            sg_number=1,
            source=DataSource.DASH,
            twotheta=data.twotheta,
        )
    with pytest.raises(ValueError, match="source"):
        PxrdData(
            hkl=data.hkl,
            intensities=data.intensities,
            inverse_covariance_matrix=data.inverse_covariance_matrix,
            lattice=data.lattice,
            space_group=data.space_group,
            sg_number=1,
            source="dash",  # type: ignore[arg-type]
            twotheta=data.twotheta,
        )
    with pytest.raises(ValueError, match="sg_number"):
        PxrdData(
            hkl=data.hkl,
            intensities=data.intensities,
            inverse_covariance_matrix=data.inverse_covariance_matrix,
            lattice=data.lattice,
            space_group=data.space_group,
            sg_number=0,
            source=DataSource.DASH,
            twotheta=data.twotheta,
        )
    with pytest.raises(ValueError, match="sg_number"):
        PxrdData(
            hkl=data.hkl,
            intensities=data.intensities,
            inverse_covariance_matrix=data.inverse_covariance_matrix,
            lattice=data.lattice,
            space_group=data.space_group,
            sg_number=2,
            source=DataSource.DASH,
            twotheta=data.twotheta,
        )
    with pytest.raises(ValueError, match="diagonal"):
        PxrdData(
            hkl=data.hkl,
            intensities=data.intensities,
            inverse_covariance_matrix=np.array([[1.0, 0.0], [0.0, 0.0]]),
            lattice=data.lattice,
            space_group=data.space_group,
            sg_number=1,
            source=DataSource.DASH,
            twotheta=data.twotheta,
        )
    with pytest.raises(ValueError, match="baseline_peaks"):
        PxrdData(
            hkl=data.hkl,
            intensities=data.intensities,
            inverse_covariance_matrix=data.inverse_covariance_matrix,
            lattice=data.lattice,
            space_group=data.space_group,
            sg_number=1,
            source=DataSource.DASH,
            twotheta=data.twotheta,
            profile=np.array(
                [[10.0, 1.0, 1.0], [20.0, 1.0, 1.0], [30.0, 1.0, 1.0]],
                dtype=np.float64,
            ),
            baseline_peaks=np.zeros((2, 4), dtype=np.float64),
        )
    with pytest.raises(ValueError, match="unit_cell"):
        PxrdData(
            hkl=data.hkl,
            intensities=data.intensities,
            inverse_covariance_matrix=data.inverse_covariance_matrix,
            lattice=data.lattice,
            space_group=data.space_group,
            sg_number=1,
            source=DataSource.DASH,
            twotheta=data.twotheta,
            unit_cell=np.zeros(5, dtype=np.float64),
        )
    with pytest.raises(ValueError, match="unit_cell"):
        PxrdData(
            hkl=data.hkl,
            intensities=data.intensities,
            inverse_covariance_matrix=data.inverse_covariance_matrix,
            lattice=data.lattice,
            space_group=data.space_group,
            sg_number=1,
            source=DataSource.DASH,
            twotheta=data.twotheta,
            unit_cell=np.array([5.0, 5.0, 0.0, 90.0, 90.0, 90.0]),
        )


def test_dash_parser_registry_and_unknown_source_error(data_dir: Path) -> None:
    """The DASH registry parser returns PxrdData and unknown labels raise UnknownSourceError."""
    parsed = parse_pxrd_data(str(data_dir / "Famotidine.sdi"), "DASH")
    assert isinstance(parsed, PxrdData)
    assert isinstance(get_parser("DASH"), DashParser)
    assert parsed.source is DataSource.DASH
    assert parsed.hkl.shape == (228, 3)
    assert parsed.twotheta is not None and parsed.dspacing is None
    assert parsed.profile is not None and parsed.profile.shape == (6015, 3)
    assert parsed.baseline_peaks is not None and parsed.baseline_peaks.shape == (
        228,
        6015,
    )
    assert parsed.sg_number == 14
    assert get_parser("GSAS-II").source is DataSource.GSAS
    assert isinstance(get_parser("GSAS"), GsasParser)
    assert isinstance(get_parser("TOPAS"), TopasParser)
    assert isinstance(get_parser("SHELX"), ShelxParser)
    with pytest.raises(UnknownSourceError):
        get_parser("mystery-format")


def test_registry_rejects_source_without_parser(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Crystal.add_data propagates UnknownSourceError instead of warning and continuing."""
    structure = Crystal(ignore_H_atoms=True)
    with pytest.raises(UnknownSourceError):
        structure.add_data(str(data_dir / "Famotidine.sdi"), source="mystery")


def test_gsas_registry_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    """Synthetic GSAS data flows through the registry into a validated PxrdData record."""
    instrument = [{"Lam": ("Lam", 1.54056)}]
    phase = {
        "General": {
            "SGData": {"SpGrp": "P 1 21/c 1"},
            "Cell": ["Cell", 5.0, 6.0, 7.0, 90.0, 90.0, 90.0, 0],
        },
        "Pawley ref": [
            [1, 0, 0, 1, 4.0, 22.0, 0.0, 100.0, 2.0],
            [0, 1, 0, 1, 3.0, 30.0, 0.0, 80.0, 4.0],
        ],
    }
    raw = {
        "Instrument": {"data": instrument},
        "Phases": {"Famotidine": phase},
        "Covariance": {
            "data": {
                "varyList": ["PWLref1", "PWLref2"],
                "varyListStart": ["PWLref1", "PWLref2"],
                "covMatrix": np.diag([4.0, 16.0]),
            }
        },
    }
    names = [
        ["Covariance"],
        ["Instrument", "a", "b", "c", "data"],
        ["Phases", "Famotidine"],
    ]
    monkeypatch.setattr(gsas, "index_gpx", lambda _filename: (raw, names))
    parsed = parse_pxrd_data("synthetic.gpx", "GSAS-II")
    assert parsed.source is DataSource.GSAS
    assert parsed.hkl.tolist() == [[1, 0, 0], [0, 1, 0]]
    assert parsed.dspacing is not None and parsed.twotheta is None
    assert parsed.wavelength == pytest.approx(1.54056)
    assert parsed.sg_number == 14


def test_topas_registry_contract(tmp_path: Path) -> None:
    """Synthetic TOPAS output parses through the registry with numeric two-theta arrays."""
    text = (
        "la 1 lo 1.54056\na 5.0_\nb 6.0_\nc 7.0_\nal 90.0_\nbe 90.0_\nga 90.0_\n"
        'space_group "P 1 21/c 1"\ngof 1.5\n'
        "1 0 0 1 10.0 8.0 @ 100.0`_2.0\n0 1 0 2 12.0 7.0 @ 200.0`_3.0\n"
        "C_matrix\ndummy\nn 2\niprm 1 0.25 0.0\niprm 2 0.0 0.16\n"
    )
    path = tmp_path / "synthetic.out"
    path.write_text(text, encoding="utf-8")
    parsed = parse_pxrd_data(str(path), "TOPAS")
    assert parsed.source is DataSource.TOPAS
    assert parsed.hkl.tolist() == [[1, 0, 0], [0, 1, 0]]
    assert parsed.twotheta is not None and parsed.twotheta.dtype == np.float64
    assert parsed.wavelength == pytest.approx(1.54056)


def test_shelx_registry_contract(tmp_path: Path) -> None:
    """Synthetic SHELX ins/hkl files parse through the registry into PxrdData."""
    ins = tmp_path / "data.ins"
    ins.write_text(
        "TITL P1\nCELL 0.71073 5.0 6.0 7.0 90.0 90.0 90.0\n", encoding="utf-8"
    )
    hkl = tmp_path / "data.hkl"
    hkl.write_text("1 0 0 100.0 2.0\n2 1 0 50.0 4.0\n", encoding="utf-8")
    parsed = parse_pxrd_data(str(ins), "SHELX", hklfile=str(hkl))
    assert parsed.source is DataSource.SHELX
    assert parsed.wavelength == pytest.approx(0.71073)
    assert np.allclose(parsed.lattice.lengths, [5.0, 6.0, 7.0])
    assert parsed.hkl.shape == (2, 3)
    assert parsed.dspacing is not None and parsed.twotheta is None
    assert parsed.inverse_covariance_matrix.shape == (2, 2)


def test_synthetic_sources_load_end_to_end_through_crystal_add_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Crystal.add_data consumes registry output for TOPAS and SHELX; GSAS uses the same path."""
    topas_text = (
        "la 1 lo 1.54056\na 5.0_\nb 6.0_\nc 7.0_\nal 90.0_\nbe 90.0_\nga 90.0_\n"
        'space_group "P 1 21/c 1"\ngof 1.5\n'
        "1 0 0 1 10.0 8.0 @ 100.0`_2.0\n0 1 0 2 12.0 7.0 @ 200.0`_3.0\n"
        "C_matrix\ndummy\nn 2\niprm 1 0.25 0.0\niprm 2 0.0 0.16\n"
    )
    topas_file = tmp_path / "synthetic.out"
    topas_file.write_text(topas_text, encoding="utf-8")
    topas_crystal = Crystal(ignore_H_atoms=True)
    topas_crystal.add_data(str(topas_file), source="TOPAS")
    assert topas_crystal.source == "topas"
    assert topas_crystal.sg_number == 14
    assert topas_crystal.centrosymmetric is True
    assert topas_crystal.affine_matrices.shape == (4, 4, 4)

    ins = tmp_path / "synthetic.ins"
    ins.write_text(
        "TITL P1\nCELL 0.71073 5.0 6.0 7.0 90.0 90.0 90.0\n", encoding="utf-8"
    )
    hkl = tmp_path / "synthetic.hkl"
    hkl.write_text("1 0 0 100.0 2.0\n2 1 0 50.0 4.0\n", encoding="utf-8")
    shelx_crystal = Crystal(ignore_H_atoms=True)
    shelx_crystal.add_data(str(ins), hklfile=str(hkl), source="SHELX")
    assert shelx_crystal.source == "shelx"
    assert shelx_crystal.hkl.shape == (2, 3)
    assert shelx_crystal.data_resolution == pytest.approx(shelx_crystal.dspacing[-1])

    raw = {
        "Instrument": {"data": [{"Lam": ("Lam", 1.54056)}]},
        "Phases": {
            "Famotidine": {
                "General": {
                    "SGData": {"SpGrp": "P 1 21/c 1"},
                    "Cell": ["Cell", 5.0, 6.0, 7.0, 90.0, 90.0, 90.0, 0],
                },
                "Pawley ref": [
                    [1, 0, 0, 1, 4.0, 22.0, 0.0, 100.0, 2.0],
                    [0, 1, 0, 1, 3.0, 30.0, 0.0, 80.0, 4.0],
                ],
            }
        },
        "Covariance": {
            "data": {
                "varyList": ["PWLref1", "PWLref2"],
                "varyListStart": ["PWLref1", "PWLref2"],
                "covMatrix": np.diag([4.0, 16.0]),
            }
        },
    }
    names = [
        ["Covariance"],
        ["Instrument", "a", "b", "c", "data"],
        ["Phases", "Famotidine"],
    ]
    monkeypatch.setattr(gsas, "index_gpx", lambda _filename: (raw, names))
    gsas_crystal = Crystal(ignore_H_atoms=True)
    gsas_crystal.add_data("synthetic.gpx", source="GSAS-II")
    assert gsas_crystal.source == "gsas"
    assert gsas_crystal.hkl.tolist() == [[1, 0, 0], [0, 1, 0]]


def test_parser_classes_return_typed_data_and_keep_typed_helpers(
    data_dir: Path, tmp_path: Path
) -> None:
    """Parser classes return typed PXRD data while small helpers retain their typed contracts."""
    parsed = DashParser().parse(str(data_dir / "Famotidine.sdi"))
    assert isinstance(parsed, PxrdData)
    hkl_file = tmp_path / "legacy.hkl"
    hkl_file.write_text("1 0 0 100.0 2.0\n", encoding="utf-8")
    assert shelx.get_data_from_hkl(str(hkl_file))[0].shape[1] == 3


def test_pxrd_data_validates_space_group_setting_metadata() -> None:
    """PxrdData carries resolved setting metadata and rejects an inconsistent setting token."""
    base = _valid_data()
    resolved = resolve_space_group(it_number=14)
    shared = base.model_dump(
        include=set(PxrdData.model_fields)
        - {
            "space_group",
            "sg_number",
            "sg_setting",
            "sg_dash_number",
            "sg_hermann_mauguin",
        }
    )
    valid = PxrdData(
        **shared,
        space_group=resolved,
        sg_number=14,
        sg_setting="b1",
        sg_dash_number=64,
        sg_hermann_mauguin="P 1 21/c 1",
    )
    assert valid.space_group.choice == "b1"
    assert valid.sg_dash_number == 64
    assert valid.sg_hermann_mauguin == "P 1 21/c 1"
    with pytest.raises(ValidationError, match="sg_setting"):
        PxrdData(
            **shared,
            space_group=resolved,
            sg_number=14,
            sg_setting="b3",
        )
