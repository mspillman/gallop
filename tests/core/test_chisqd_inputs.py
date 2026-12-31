"""Tensor-preparation tests for Z-matrix, reflection, restraint and PO tensors."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from gallop.core import chisqd_inputs, restraints, scattering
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
    assert isinstance(tensors, chisqd_inputs.ZmTensors)
    assert tensors.position[0].tolist() == [0, 1, 2]
    assert tensors.rotation[0].tolist() == [3, 4, 5, 6]
    assert tensors.torsion[0].tolist() == list(range(7))
    assert tensors.initial_D2[0].shape == (6, 20, 3)
    assert len(tensors.zmatrices_degrees_of_freedom) == 1
    assert tensors.zmatrices_degrees_of_freedom == (14,)
    assert tensors.bond_connection[0].dtype == torch.int64
    assert tensors.torsion_refinable_indices[0].dtype == torch.int64
    assert tensors.init_cart_coords == (None,)


def test_data_related_tensors_shapes_and_reflection_slicing(data_dir: Path) -> None:
    """Reflection tensors transpose hkl, slice requested reflections and build chi-squared terms."""
    s = _famotidine(data_dir)
    tensors = chisqd_inputs.get_data_related_tensors(
        s,
        n_reflections=16,
        dtype=torch.float64,
        device=torch.device("cpu"),
        verbose=False,
    )
    assert isinstance(tensors, chisqd_inputs.ReflectionTensors)
    assert tensors.hkl.shape == (3, 16)
    assert tensors.hkl.is_contiguous()
    assert tensors.lattice_inv.shape == (3, 3)
    assert tensors.observed.shape == (16,)
    assert tensors.inv_cov.shape == (16, 16)
    assert tensors.chisqd_scale_sum_1_1.shape == (16,)
    assert torch.allclose(
        tensors.chisqd_scale_sum_1_1, tensors.inv_cov @ tensors.observed
    )
    assert tensors.chisqd_scale_sum_1_1.dtype == torch.float64
    all_tensors = chisqd_inputs.get_data_related_tensors(
        s,
        n_reflections=None,
        dtype=torch.float32,
        device=torch.device("cpu"),
        verbose=False,
    )
    assert all_tensors.hkl.shape == (3, len(s.hkl))
    clamped = chisqd_inputs.get_data_related_tensors(
        s,
        n_reflections=len(s.hkl) + 10,
        dtype=torch.float32,
        device=torch.device("cpu"),
        verbose=False,
    )
    assert clamped.hkl.shape == (3, len(s.hkl))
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
    inputs = chisqd_inputs.build_chisqd_inputs(
        s,
        n_samples=5,
        device=torch.device("cpu"),
        dtype=torch.float64,
        n_reflections=12,
        verbose=False,
        requires_grad=False,
    )
    assert isinstance(inputs, chisqd_inputs.ChisqdInputs)
    assert inputs.external is not None and inputs.internal is not None
    assert inputs.external.shape == (5, 7)
    assert inputs.internal.shape == (5, 7)
    assert inputs.hkl.shape == (3, 12)
    assert inputs.prefix_full.shape[0] == 12
    assert inputs.observed.shape == (12,)
    assert inputs.external.requires_grad is False
    assert inputs.n_samples == 5
    assert inputs.layout is chisqd_inputs.Layout.SAMPLE_MAJOR
    with pytest.raises(ValueError):
        empty = Crystal()
        chisqd_inputs.build_chisqd_inputs(empty, from_cif=False)


def test_normalise_chisqd_inputs_makes_hkl_contiguous_and_validates_fields(
    data_dir: Path,
) -> None:
    """Normalisation makes transposed hkl contiguous and reports field-level shape errors."""
    s = _famotidine(data_dir)
    inputs = chisqd_inputs.build_chisqd_inputs(
        s,
        n_samples=2,
        device=torch.device("cpu"),
        dtype=torch.float32,
        n_reflections=8,
        verbose=False,
        requires_grad=False,
    )
    non_contiguous = inputs.hkl.t().contiguous().t()
    assert not non_contiguous.is_contiguous()
    normalised = chisqd_inputs.normalise_chisqd_inputs(
        replace(inputs, hkl=non_contiguous)
    )
    assert normalised.hkl.is_contiguous()
    assert torch.equal(normalised.hkl, inputs.hkl)
    with pytest.raises(ValueError, match="hkl: must have shape"):
        chisqd_inputs.normalise_chisqd_inputs(replace(inputs, hkl=torch.zeros((2, 8))))
    with pytest.raises(ValueError, match="hkl: expected a torch.Tensor"):
        chisqd_inputs.normalise_chisqd_inputs(replace(inputs, hkl=np.zeros((3, 8))))


def test_restraint_tensors_empty_and_populated(data_dir: Path) -> None:
    """Restraint input container encodes frozen tensors, active-type flags, field conversions and empty defaults."""
    s = _famotidine(data_dir)
    empty = chisqd_inputs.get_restraint_tensors(s, torch.float32, torch.device("cpu"))
    assert isinstance(empty, restraints.RestraintInputs)
    assert empty.active_types == frozenset()
    assert empty.has_restraints is False
    assert empty.distance_atoms.shape == (0, 2)
    assert empty.distances.shape == (0,)
    assert empty.distance_weights.shape == (0,)
    assert empty.angle_atoms.shape == (0, 4)
    assert empty.cos_angles.shape == (0,)
    assert empty.angle_weights.shape == (0,)
    assert empty.torsion_atoms.shape == (0, 4)
    assert empty.sin_torsions.shape == (0,)
    assert empty.cos_torsions.shape == (0,)
    assert empty.torsion_weights.shape == (0,)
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
    assert isinstance(populated, restraints.RestraintInputs)
    assert populated.has_restraints is True
    assert populated.active_types == frozenset(
        {
            restraints.RestraintType.DISTANCE,
            restraints.RestraintType.ANGLE,
            restraints.RestraintType.TORSION,
        }
    )
    assert populated.distance_atoms.shape == (1, 2)
    assert populated.distances[0] == pytest.approx(2.0)
    assert populated.distance_weights[0] == pytest.approx(0.5)
    assert populated.angle_atoms.shape == (1, 4)
    assert populated.cos_angles[0] == pytest.approx(np.cos(np.deg2rad(109.5)))
    assert populated.sin_torsions[0] == pytest.approx(0.0, abs=1e-6)
    assert populated.cos_torsions[0] == pytest.approx(-1.0, abs=1e-6)
    assert populated.lattice_matrix.dtype == torch.float64
    with pytest.raises(FrozenInstanceError):
        populated.lattice_matrix = torch.eye(3, dtype=torch.float64)


def test_restraint_inputs_build_rejects_negative_and_out_of_range_indices(
    data_dir: Path,
) -> None:
    """Input container construction validates index signs and the upper atom bound."""
    structure = _famotidine(data_dir)
    n_atoms = len(structure.zmatrices[0].atom_names_no_H)
    structure.distance_restraints_no_H = [[-1, 0, 2.0, 0.5]]
    with pytest.raises(
        ValueError, match="distance_atoms contains negative atom index -1"
    ):
        chisqd_inputs.get_restraint_tensors(
            structure, torch.float32, torch.device("cpu")
        )
    structure.distance_restraints_no_H = [[0, n_atoms, 2.0, 0.5]]
    with pytest.raises(
        ValueError,
        match=rf"distance_atoms contains atom index {n_atoms} .* "
        rf"out of range for {n_atoms} atoms",
    ):
        chisqd_inputs.get_restraint_tensors(
            structure, torch.float32, torch.device("cpu")
        )
    structure.distance_restraints_no_H = []
    structure.angle_restraints_no_H = [[0, 1, 2, n_atoms, 109.5, 0.25]]
    with pytest.raises(
        ValueError,
        match=rf"angle_atoms contains atom index {n_atoms} .* "
        rf"out of range for {n_atoms} atoms",
    ):
        chisqd_inputs.get_restraint_tensors(
            structure, torch.float32, torch.device("cpu")
        )
    structure.angle_restraints_no_H = []
    structure.torsion_restraints_no_H = [[0, 1, 2, n_atoms, 180.0, 0.1]]
    with pytest.raises(
        ValueError,
        match=rf"torsion_atoms contains atom index {n_atoms} .* "
        rf"out of range for {n_atoms} atoms",
    ):
        chisqd_inputs.get_restraint_tensors(
            structure, torch.float32, torch.device("cpu")
        )


def test_restraint_inputs_selects_hydrogen_filtered_or_full_indices(
    data_dir: Path,
) -> None:
    """The ignore-H flag switches index selection between hydrogen-filtered and full tables."""
    filtered = _famotidine(data_dir)
    full = _famotidine(data_dir)
    full.ignore_H_atoms = False
    restraint_spec = {
        "type": "distance",
        "atom1": "N4",
        "atom2": "N2",
        "value": 3.0,
        "weight": 0.5,
    }
    filtered.add_restraint(restraint_spec)
    full.add_restraint(restraint_spec)
    filtered_inputs = chisqd_inputs.get_restraint_tensors(
        filtered, torch.float32, torch.device("cpu")
    )
    full_inputs = chisqd_inputs.get_restraint_tensors(
        full, torch.float32, torch.device("cpu")
    )
    names_no_h = filtered.zmatrices[0].atom_names_no_H
    names_full = full.zmatrices[0].atom_names
    assert filtered_inputs.distance_atoms.tolist() == [
        [names_no_h.index("N4"), names_no_h.index("N2")]
    ]
    assert full_inputs.distance_atoms.tolist() == [
        [names_full.index("N4"), names_full.index("N2")]
    ]
    assert (
        filtered_inputs.distance_atoms.tolist() != full_inputs.distance_atoms.tolist()
    )


def test_po_tensors_shapes_and_cos_sin_relation(data_dir: Path) -> None:
    """Preferred-orientation tensors have reflection shape and unit cos/sin relation."""
    s = _famotidine(data_dir)
    cos_p, sin_p, factor = chisqd_inputs.get_po_tensors(
        s,
        po_axis=(0, 0, 1),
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


def test_po_tensors_normalise_axis_reciprocal_length() -> None:
    """Preferred-orientation cosine is properly normalised for non-unit reciprocal lengths."""
    from types import SimpleNamespace

    from pymatgen.core.lattice import Lattice

    structure = SimpleNamespace(
        hkl=np.array([[0, 0, 1], [1, 0, 0], [1, 0, 1]], dtype=np.int64),
        lattice=Lattice.cubic(10.0),
    )
    cos_p, sin_p, _factor = chisqd_inputs.get_po_tensors(
        structure,
        po_axis=(0, 0, 1),
        n_reflections=None,
        n_samples=2,
        device=torch.device("cpu"),
        dtype=torch.float64,
    )
    assert cos_p.tolist() == pytest.approx([1.0, 0.0, 1.0 / np.sqrt(2.0)], abs=1e-12)
    assert sin_p.tolist() == pytest.approx([0.0, 1.0, 1.0 / np.sqrt(2.0)], abs=1e-12)


def test_normalise_rejects_non_finite_float_inputs(data_dir: Path) -> None:
    """Non-finite tensors are rejected before they can poison downstream calculations."""
    structure = _famotidine(data_dir)
    inputs = chisqd_inputs.build_chisqd_inputs(
        structure,
        n_samples=2,
        n_reflections=4,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    bad_hkl = inputs.hkl.clone()
    bad_hkl[0, 0] = float("nan")
    with pytest.raises(ValueError, match="hkl: values must be finite"):
        chisqd_inputs.normalise_chisqd_inputs(replace(inputs, hkl=bad_hkl))


def test_build_chisqd_inputs_reuses_static_tensors_in_run_scope(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Repeated builds in one run reuse cached reflection, Z-matrix and prefix tensors."""
    from gallop.core.backends import run_cache_scope

    structure = _famotidine(data_dir)
    calls = {"prefix": 0, "s2": 0}
    original_prefix = scattering.generate_intensity_calculation_prefix
    original_s2 = scattering.reflection_s2

    def counting_prefix(*args: object, **kwargs: object) -> Any:
        """Count prefix generation calls while delegating to the real builder."""
        calls["prefix"] += 1
        return original_prefix(*args, **kwargs)

    def counting_s2(*args: object, **kwargs: object) -> Any:
        """Count reflection s² construction calls while delegating to the helper."""
        calls["s2"] += 1
        return original_s2(*args, **kwargs)

    monkeypatch.setattr(
        scattering, "generate_intensity_calculation_prefix", counting_prefix
    )
    monkeypatch.setattr(scattering, "reflection_s2", counting_s2)
    with run_cache_scope():
        first = chisqd_inputs.build_chisqd_inputs(
            structure,
            n_samples=4,
            n_reflections=6,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        second = chisqd_inputs.build_chisqd_inputs(
            structure,
            n_samples=4,
            n_reflections=6,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        boosted = chisqd_inputs.build_chisqd_inputs(
            structure,
            n_samples=4,
            n_reflections=6,
            device=torch.device("cpu"),
            dtype=torch.float32,
            dw_annealing_boost=20.0,
        )
        boosted_second = chisqd_inputs.build_chisqd_inputs(
            structure,
            n_samples=4,
            n_reflections=6,
            device=torch.device("cpu"),
            dtype=torch.float32,
            dw_annealing_boost=35.0,
        )
    assert calls["prefix"] == 1
    assert calls["s2"] == 2
    assert first.prefix_full.data_ptr() == second.prefix_full.data_ptr()
    assert boosted.prefix_full.data_ptr() != first.prefix_full.data_ptr()
    assert not torch.allclose(boosted.prefix_full, boosted_second.prefix_full)
    assert first.hkl.data_ptr() == second.hkl.data_ptr()
    assert first.initial_D2[0].data_ptr() == second.initial_D2[0].data_ptr()


def test_dw_annealing_boost_scales_prefix_and_is_ignored_without_dw(
    data_dir: Path,
) -> None:
    """Additive boost scales the prefix by exp(-ΔB s²) and is a no-op without DW."""
    structure = _famotidine(data_dir)
    base = chisqd_inputs.build_chisqd_inputs(
        structure,
        n_samples=4,
        n_reflections=12,
        device=torch.device("cpu"),
        dtype=torch.float32,
        verbose=False,
        requires_grad=False,
    )
    external = base.external.detach().numpy()
    internal = base.internal.detach().numpy()
    boosted = chisqd_inputs.build_chisqd_inputs(
        structure,
        external=external,
        internal=internal,
        n_reflections=12,
        device=torch.device("cpu"),
        dtype=torch.float32,
        verbose=False,
        requires_grad=False,
        dw_annealing_boost=20.0,
    )
    s2 = torch.from_numpy(
        scattering.reflection_s2(structure.hkl[:12], structure.lattice)
    ).to(dtype=torch.float32)
    expected = base.prefix_full * torch.exp(-20.0 * s2).reshape(-1, 1)
    assert torch.allclose(boosted.prefix_full, expected, rtol=1e-6, atol=1e-7)
    assert not torch.allclose(boosted.prefix_full, base.prefix_full)

    no_dw_base = chisqd_inputs.build_chisqd_inputs(
        structure,
        external=external,
        internal=internal,
        n_reflections=12,
        device=torch.device("cpu"),
        dtype=torch.float32,
        verbose=False,
        requires_grad=False,
        include_dw_factors=False,
    )
    no_dw_boosted = chisqd_inputs.build_chisqd_inputs(
        structure,
        external=external,
        internal=internal,
        n_reflections=12,
        device=torch.device("cpu"),
        dtype=torch.float32,
        verbose=False,
        requires_grad=False,
        include_dw_factors=False,
        dw_annealing_boost=20.0,
    )
    assert torch.equal(no_dw_base.prefix_full, no_dw_boosted.prefix_full)


@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf"), True, 501.0, 1e6])
def test_build_chisqd_inputs_rejects_invalid_dw_annealing_boost(
    data_dir: Path, value: float
) -> None:
    """Invalid additive DW boost values fail before tensor preparation proceeds."""
    structure = _famotidine(data_dir)
    with pytest.raises(ValueError, match="dw_annealing_boost"):
        chisqd_inputs.build_chisqd_inputs(
            structure,
            n_samples=2,
            n_reflections=4,
            device=torch.device("cpu"),
            dtype=torch.float32,
            verbose=False,
            requires_grad=False,
            dw_annealing_boost=value,
        )
