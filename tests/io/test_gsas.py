"""GSAS covariance reconstruction and GPX loader contract tests."""

from __future__ import annotations

import numpy as np
import pytest

from gallop.io import gsas


def test_gsas_inverse_covariance_rebuilds_missing_peak_entries() -> None:
    """The GSAS covariance helper inverts the peak block and fills peaks absent from refinement."""
    cov = np.diag([4.0, 9.0])
    names_all = ["PWLref1", "PWLref3", "PWLref2"]
    names_subset = ["PWLref1", "PWLref2"]
    intensities = np.array([100.0, 300.0, 200.0])
    rebuilt_intensities, inverse = gsas.get_gsas_inv_cov_matrix(
        cov, names_all, names_subset, intensities, percentage_cutoff_inv_cov=20
    )
    assert inverse.shape == (3, 3)
    assert rebuilt_intensities.shape == (3,)
    assert np.allclose(rebuilt_intensities, [50.0, 150.0, 200.0])
    assert np.allclose(np.diag(inverse), [1.0, 1.0, 1.0 / 9.0])
    assert inverse[0, 1] == pytest.approx(1.0)
    assert inverse[1, 0] == pytest.approx(1.0)
    assert inverse[0, 2] == pytest.approx(0.0)


def test_gsas_gpx_loader_reads_phase_reflections_and_covariance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The GPX loader combines indexed phase, instrument and covariance sections into standard fields."""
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
    data = {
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
    monkeypatch.setattr(gsas, "index_gpx", lambda _filename: (data, names))
    parsed = gsas.GsasParser().parse("synthetic.gpx")
    assert parsed.wavelength == 1.54056
    assert parsed.hkl.tolist() == [[1, 0, 0], [0, 1, 0]]
    assert parsed.intensities.shape == (2,)
    assert parsed.inverse_covariance_matrix.shape == (2, 2)
    assert parsed.lattice.a == 5.0
    assert parsed.sg_number == 14
    assert parsed.dspacing is not None and parsed.twotheta is None


def test_gsas_parser_rejects_malformed_project(monkeypatch: pytest.MonkeyPatch) -> None:
    """Malformed GSAS project structures raise a clear ValueError with the filename."""
    monkeypatch.setattr(gsas, "index_gpx", lambda _filename: ({}, []))
    with pytest.raises(ValueError, match="synthetic.gpx"):
        gsas.GsasParser().parse("synthetic.gpx")


def test_gsas_gpx_loader_preserves_non_standard_space_group_setting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A non-standard monoclinic setting is resolved and retained from the GPX phase."""
    instrument = [{"Lam": ("Lam", 1.54056)}]
    phase = {
        "General": {
            "SGData": {"SpGrp": "P 1 21/n 1"},
            "Cell": ["Cell", 5.0, 6.0, 7.0, 90.0, 90.0, 90.0, 0],
        },
        "Pawley ref": [
            [1, 0, 0, 1, 4.0, 22.0, 0.0, 100.0, 2.0],
            [0, 1, 0, 1, 3.0, 30.0, 0.0, 80.0, 4.0],
        ],
    }
    data = {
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
    monkeypatch.setattr(gsas, "index_gpx", lambda _filename: (data, names))
    parsed = gsas.GsasParser().parse("synthetic.gpx")
    assert parsed.sg_number == 14
    assert parsed.sg_setting == "b2"
    assert parsed.sg_hermann_mauguin == "P 1 21/n 1"
    assert parsed.space_group.choice == "b2"
    assert parsed.space_group.is_standard is False
