"""Tensor-preparation tests for Z-matrix, reflection, restraint and PO tensors."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from gallop.core import chisqd_inputs
from gallop.core.crystal import Crystal
from gallop.io.zmatrix import add_zmatrix


def _famotidine(data_dir: Path) -> Crystal:
    """Create a structure carrying packaged Famotidine data and one flexible fragment."""
    structure = Crystal(name="Famotidine_inputs_test", ignore_H_atoms=True)
    structure.add_data(str(data_dir / "Famotidine.sdi"), source="DASH")
    add_zmatrix(structure, str(data_dir / "FOGVIG03_1.zmatrix"), verbose=False)
    structure.get_total_degrees_of_freedom(verbose=False)
    return structure


def test_zm_related_tensors_shapes_indices_and_dtypes(data_dir: Path) -> None:
    """Z-matrix tensor preparation builds consistent index blocks and stacked reference tensors."""
    s = _famotidine(data_dir)
    tensors = chisqd_inputs.get_zm_related_tensors(
        s, n_samples=6, dtype=torch.float64, device=torch.device("cpu")
    )
    assert {
        "position",
        "rotation",
        "torsion",
        "initial_D2",
        "zmatrices_degrees_of_freedom",
        "bond_connection",
        "angle_connection",
        "torsion_connection",
        "torsion_refinable_indices",
        "nsamples_ones",
        "init_cart_coords",
    } <= set(tensors)
    assert tensors["nsamples_ones"].shape == (6, 20, 1)
    assert tensors["position"][0].tolist() == [0, 1, 2]
    assert tensors["rotation"][0].tolist() == [3, 4, 5, 6]
    assert tensors["torsion"][0].tolist() == list(range(7))
    assert tensors["initial_D2"][0].shape == (6, 20, 3)
    assert len(tensors["zmatrices_degrees_of_freedom"]) == 1
    assert tensors["zmatrices_degrees_of_freedom"] == [14]
    assert tensors["bond_connection"][0].dtype == torch.int64
    assert tensors["torsion_refinable_indices"][0].dtype == torch.int64
    assert s.position_indices[0].tolist() == [0, 1, 2]
    assert s.rotation_indices[0].tolist() == [3, 4, 5, 6]
    assert s.torsion_indices[0].tolist() == list(range(7))


def test_data_related_tensors_shapes_and_reflection_slicing(data_dir: Path) -> None:
    """Reflection tensors transpose hkl, slice requested reflections and build chi-squared terms."""
    s = _famotidine(data_dir)
    intensity_tensors, chisqd_tensors = chisqd_inputs.get_data_related_tensors(
        s,
        n_reflections=16,
        dtype=torch.float64,
        device=torch.device("cpu"),
        verbose=False,
    )
    assert intensity_tensors["hkl"].shape == (3, 16)
    assert intensity_tensors["lattice_inv_matrix"].shape == (3, 3)
    assert chisqd_tensors["observed_intensities"].shape == (16,)
    assert chisqd_tensors["inverse_covariance_matrix"].shape == (16, 16)
    assert chisqd_tensors["chisqd_scale_sum_1_1"].shape == (16,)
    assert torch.allclose(
        chisqd_tensors["chisqd_scale_sum_1_1"],
        chisqd_tensors["inverse_covariance_matrix"]
        @ chisqd_tensors["observed_intensities"],
    )
    assert chisqd_tensors["chisqd_scale_sum_1_1"].dtype == torch.float64
    assert chisqd_tensors["inverse_covariance_matrix"].shape[0] == 16
    all_tensors, _ = chisqd_inputs.get_data_related_tensors(
        s,
        n_reflections=None,
        dtype=torch.float32,
        device=torch.device("cpu"),
        verbose=False,
    )
    assert all_tensors["hkl"].shape == (3, len(s.hkl))
    clamped, _ = chisqd_inputs.get_data_related_tensors(
        s,
        n_reflections=len(s.hkl) + 10,
        dtype=torch.float32,
        device=torch.device("cpu"),
        verbose=False,
    )
    assert clamped["hkl"].shape == (3, len(s.hkl))
    with pytest.raises(ValueError):
        chisqd_inputs.get_data_related_tensors(
            s,
            n_reflections=0,
            dtype=torch.float32,
            device=torch.device("cpu"),
            verbose=False,
        )


def test_all_required_tensors_shapes_and_generated_degrees_of_freedom(
    data_dir: Path,
) -> None:
    """Full tensor preparation returns the three top-level groups with consistent sample shapes."""
    s = _famotidine(data_dir)
    tensors = chisqd_inputs.get_all_required_tensors(
        s,
        n_samples=5,
        device=torch.device("cpu"),
        dtype=torch.float64,
        n_reflections=12,
        verbose=False,
        requires_grad=False,
    )
    assert set(tensors) == {"zm", "int_tensors", "chisqd_tensors"}
    assert tensors["zm"]["external"].shape == (5, 7)
    assert tensors["zm"]["internal"].shape == (5, 7)
    assert tensors["int_tensors"]["hkl"].shape == (3, 12)
    assert tensors["int_tensors"]["intensity_calc_prefix_fs"].shape[0] == 12
    assert tensors["chisqd_tensors"]["observed_intensities"].shape == (12,)
    assert tensors["zm"]["external"].requires_grad is False
    with pytest.raises(ValueError):
        empty = Crystal()
        chisqd_inputs.get_all_required_tensors(empty, from_CIF=False)


def test_restraint_tensors_empty_and_populated(data_dir: Path) -> None:
    """Restraint tensors encode flags, atom indices, field conversions and empty defaults."""
    s = _famotidine(data_dir)
    empty = chisqd_inputs.get_restraint_tensors(s, torch.float32, torch.device("cpu"))
    assert empty["restrain_d"] is False
    assert empty["restrain_a"] is False
    assert empty["restrain_t"] is False
    assert empty["d_atoms"].shape[0] == 0
    s.add_restraint(
        {"type": "distance", "atom1": "S2", "atom2": "C3", "value": 2.0, "weight": 0.5}
    )
    s.add_restraint(
        {
            "type": "angle",
            "atom1": "S2",
            "atom2": "C3",
            "atom3": "C4",
            "atom4": "C2",
            "value": 109.5,
            "weight": 0.25,
        }
    )
    s.add_restraint(
        {
            "type": "torsion",
            "atom1": "S2",
            "atom2": "C3",
            "atom3": "C4",
            "atom4": "C2",
            "value": 180.0,
            "weight": 0.1,
        }
    )
    populated = chisqd_inputs.get_restraint_tensors(
        s, torch.float64, torch.device("cpu")
    )
    assert (
        populated["restrain_d"] and populated["restrain_a"] and populated["restrain_t"]
    )
    assert populated["d_atoms"].shape == (1, 2)
    assert populated["distances"][0] == pytest.approx(2.0)
    assert populated["d_weights"][0] == pytest.approx(0.5)
    assert populated["a_atoms"].shape == (1, 4)
    assert populated["cos_angles"][0] == pytest.approx(np.cos(np.deg2rad(109.5)))
    assert populated["sintorsions"][0] == pytest.approx(0.0, abs=1e-6)
    assert populated["costorsions"][0] == pytest.approx(-1.0, abs=1e-6)
    assert populated["lattice_matrix"].dtype == torch.float64


def test_po_tensors_shapes_and_cos_sin_relation(data_dir: Path) -> None:
    """Preferred-orientation tensors have reflection shape and unit cos/sin relation."""
    s = _famotidine(data_dir)
    cos_p, sin_p, factor = chisqd_inputs.get_PO_tensors(
        s,
        PO_axis=(0, 0, 1),
        n_reflections=14,
        n_samples=4,
        device=torch.device("cpu"),
        dtype=torch.float64,
    )
    assert cos_p.shape == (14,)
    assert sin_p.shape == (14,)
    assert factor.shape == (4, 1)
    assert torch.allclose(
        cos_p * cos_p + sin_p * sin_p, torch.ones(14, dtype=torch.float64), atol=1e-10
    )
