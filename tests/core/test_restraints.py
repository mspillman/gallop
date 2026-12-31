"""Restraint-penalty tests for distance, angle and torsion terms."""

from __future__ import annotations

import sys
from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gallop.core import backends, restraints
from gallop.core.backends import selector
from gallop.core.backends import state as backend_state
from gallop.core.backends.cache import backend_cache
from gallop.core.backends.state import BackendDomain


def _torsion_sin_cos(coords: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the signed torsion sine and cosine defined by four Cartesian points."""
    u1 = coords[:, 1] - coords[:, 0]
    u2 = coords[:, 2] - coords[:, 1]
    u3 = coords[:, 3] - coords[:, 2]
    n1 = torch.linalg.cross(u1, u2, dim=-1)
    n2 = torch.linalg.cross(u2, u3, dim=-1)
    n1_norm = torch.linalg.norm(n1, dim=-1)
    n2_norm = torch.linalg.norm(n2, dim=-1)
    u2_norm = torch.linalg.norm(u2, dim=-1)
    sin_phi = u2_norm * torch.sum(u1 * n2, dim=-1) / (n1_norm * n2_norm)
    cos_phi = torch.sum(n1 * n2, dim=-1) / (n1_norm * n2_norm)
    return sin_phi, cos_phi


def _make_inputs(
    *,
    lattice_matrix: torch.Tensor | None = None,
    distance_atoms: torch.Tensor | None = None,
    distances: torch.Tensor | None = None,
    distance_weights: torch.Tensor | None = None,
    angle_atoms: torch.Tensor | None = None,
    cos_angles: torch.Tensor | None = None,
    angle_weights: torch.Tensor | None = None,
    torsion_atoms: torch.Tensor | None = None,
    sin_torsions: torch.Tensor | None = None,
    cos_torsions: torch.Tensor | None = None,
    torsion_weights: torch.Tensor | None = None,
    device: torch.device | str | None = None,
) -> restraints.RestraintInputs:
    """Build a synthetic restraint input container with well-shaped empty defaults."""
    if lattice_matrix is not None:
        resolved_device = lattice_matrix.device
        dtype = lattice_matrix.dtype
    else:
        resolved_device = (
            torch.device("cpu") if device is None else torch.device(device)
        )
        dtype = torch.float32
    lattice = (
        torch.eye(3, device=resolved_device, dtype=dtype)
        if lattice_matrix is None
        else lattice_matrix
    )
    d_atoms = (
        torch.empty((0, 2), dtype=torch.long, device=resolved_device)
        if distance_atoms is None
        else distance_atoms
    )
    d_values = (
        torch.empty((0,), dtype=dtype, device=resolved_device)
        if distances is None
        else distances
    )
    d_weights = (
        torch.empty((0,), dtype=dtype, device=resolved_device)
        if distance_weights is None
        else distance_weights
    )
    a_atoms = (
        torch.empty((0, 4), dtype=torch.long, device=resolved_device)
        if angle_atoms is None
        else angle_atoms
    )
    a_values = (
        torch.empty((0,), dtype=dtype, device=resolved_device)
        if cos_angles is None
        else cos_angles
    )
    a_weights = (
        torch.empty((0,), dtype=dtype, device=resolved_device)
        if angle_weights is None
        else angle_weights
    )
    t_atoms = (
        torch.empty((0, 4), dtype=torch.long, device=resolved_device)
        if torsion_atoms is None
        else torsion_atoms
    )
    t_sins = (
        torch.empty((0,), dtype=dtype, device=resolved_device)
        if sin_torsions is None
        else sin_torsions
    )
    t_coss = (
        torch.empty((0,), dtype=dtype, device=resolved_device)
        if cos_torsions is None
        else cos_torsions
    )
    t_weights = (
        torch.empty((0,), dtype=dtype, device=resolved_device)
        if torsion_weights is None
        else torsion_weights
    )
    active_types = frozenset(
        kind
        for kind, count in (
            (restraints.RestraintType.DISTANCE, int(d_atoms.shape[0])),
            (restraints.RestraintType.ANGLE, int(a_atoms.shape[0])),
            (restraints.RestraintType.TORSION, int(t_atoms.shape[0])),
        )
        if count > 0
    )
    return restraints.RestraintInputs(
        lattice_matrix=lattice,
        active_types=active_types,
        distance_atoms=d_atoms,
        distances=d_values,
        distance_weights=d_weights,
        angle_atoms=a_atoms,
        cos_angles=a_values,
        angle_weights=a_weights,
        torsion_atoms=t_atoms,
        sin_torsions=t_sins,
        cos_torsions=t_coss,
        torsion_weights=t_weights,
    )


def _empty_inputs() -> restraints.RestraintInputs:
    """Return an empty restraint input container on the CPU with an identity lattice."""
    return _make_inputs()


def _mixed_inputs(
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> restraints.RestraintInputs:
    """Return a synthetic mixed distance, angle and torsion input container on one device."""
    lattice = torch.tensor(
        [[4.0, 0.4, 0.1], [0.2, 5.0, 0.3], [0.0, 0.1, 6.0]],
        device=device,
        dtype=dtype,
    )
    distance_atoms = torch.tensor(
        [[0, 1], [2, 3], [0, 4], [1, 5]], device=device, dtype=torch.long
    )
    angle_atoms = torch.tensor(
        [[0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5], [0, 2, 4, 1]],
        device=device,
        dtype=torch.long,
    )
    torsion_atoms = torch.tensor(
        [[0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5], [0, 3, 2, 5]],
        device=device,
        dtype=torch.long,
    )
    return _make_inputs(
        lattice_matrix=lattice,
        distance_atoms=distance_atoms,
        distances=torch.tensor([2.4, 3.1, 2.0, 2.8], device=device, dtype=dtype),
        distance_weights=torch.tensor(
            [0.5, 1.25, 0.75, 0.2], device=device, dtype=dtype
        ),
        angle_atoms=angle_atoms,
        cos_angles=torch.tensor([0.2, -0.3, 0.6, 0.1], device=device, dtype=dtype),
        angle_weights=torch.tensor([0.3, 0.8, 0.4, 1.2], device=device, dtype=dtype),
        torsion_atoms=torsion_atoms,
        sin_torsions=torch.tensor([0.6, -0.8, 0.5, 0.0], device=device, dtype=dtype),
        cos_torsions=torch.tensor([0.8, 0.6, -0.5, -1.0], device=device, dtype=dtype),
        torsion_weights=torch.tensor([0.2, 0.7, 0.4, 0.9], device=device, dtype=dtype),
    )


def _mixed_coordinates(
    device: torch.device, n_samples: int = 16, seed: int = 11
) -> torch.Tensor:
    """Return deterministic sample-major fractional coordinates for restraint tests."""
    base = torch.tensor(
        [
            [0.10, 0.12, 0.15],
            [0.45, 0.20, 0.18],
            [0.32, 0.62, 0.25],
            [0.70, 0.55, 0.48],
            [0.18, 0.35, 0.72],
            [0.62, 0.25, 0.85],
        ],
        dtype=torch.float32,
    )
    rng = torch.Generator().manual_seed(seed)
    noise = 0.04 * torch.randn((n_samples, 6, 3), generator=rng)
    return (base.unsqueeze(0) + noise).to(device=device)


def _strided_view(tensor: torch.Tensor) -> torch.Tensor:
    """Return a non-contiguous zero-padded view holding the same logical values."""
    if tensor.ndim == 1:
        padded = torch.stack((tensor, torch.zeros_like(tensor)), dim=1)
        return padded[:, 0]
    padded = torch.cat((tensor, torch.zeros_like(tensor)), dim=1)
    return padded[:, : int(tensor.shape[1])]


def _noncontiguous_mixed_inputs(
    device: torch.device,
) -> restraints.RestraintInputs:
    """Return a mixed input container whose static tensors are non-contiguous views."""
    base = _mixed_inputs(device)
    return replace(
        base,
        lattice_matrix=_strided_view(base.lattice_matrix),
        distance_atoms=_strided_view(base.distance_atoms),
        distances=_strided_view(base.distances),
        distance_weights=_strided_view(base.distance_weights),
        angle_atoms=_strided_view(base.angle_atoms),
        cos_angles=_strided_view(base.cos_angles),
        angle_weights=_strided_view(base.angle_weights),
        torsion_atoms=_strided_view(base.torsion_atoms),
        sin_torsions=_strided_view(base.sin_torsions),
        cos_torsions=_strided_view(base.cos_torsions),
        torsion_weights=_strided_view(base.torsion_weights),
    )


def _static_input_tensors(
    inputs: restraints.RestraintInputs,
) -> tuple[torch.Tensor, ...]:
    """Return every static input container tensor in the fused wrapper argument order."""
    return (
        inputs.lattice_matrix,
        inputs.distance_atoms,
        inputs.distances,
        inputs.distance_weights,
        inputs.angle_atoms,
        inputs.cos_angles,
        inputs.angle_weights,
        inputs.torsion_atoms,
        inputs.sin_torsions,
        inputs.cos_torsions,
        inputs.torsion_weights,
    )


def _weighted_errors(
    new: torch.Tensor, reference: torch.Tensor
) -> tuple[float, float, float]:
    """Return max absolute and max/mean-denominated relative errors."""
    new64 = new.detach().to(torch.float64)
    ref64 = reference.detach().to(torch.float64)
    diff = (new64 - ref64).abs()
    max_abs = float(diff.max().item())
    ref_max = max(float(ref64.abs().max().item()), 1e-30)
    ref_mean = max(float(ref64.abs().mean().item()), 1e-30)
    return max_abs, max_abs / ref_max, max_abs / ref_mean


def test_distance_penalty_matches_analytic_geometry() -> None:
    """Distance penalties equal weight times squared separation error, summed over restraints."""
    coords = torch.tensor(
        [[[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 4.0, 0.0]]], dtype=torch.float32
    )
    inputs = _make_inputs(
        distance_atoms=torch.tensor([[0, 1], [0, 2]], dtype=torch.long),
        distances=torch.tensor([5.0, 4.0], dtype=torch.float32),
        distance_weights=torch.tensor([0.5, 2.0], dtype=torch.float32),
    )
    penalty = restraints.get_restraint_penalties(coords, inputs, backend="reference")
    expected = 0.5 * (5.0 - 3.0) ** 2 + 2.0 * (4.0 - 4.0) ** 2
    assert penalty.shape == (1,)
    assert torch.allclose(penalty, torch.tensor([expected]), atol=1e-6)


def test_distance_penalty_uses_lattice_matrix() -> None:
    """Distance terms convert fractional coordinates to Cartesian using the lattice matrix."""
    coords = torch.tensor([[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]]], dtype=torch.float32)
    inputs = _make_inputs(
        lattice_matrix=torch.diag(torch.tensor([2.0, 2.0, 2.0])),
        distance_atoms=torch.tensor([[0, 1]], dtype=torch.long),
        distances=torch.tensor([3.0], dtype=torch.float32),
        distance_weights=torch.tensor([1.0], dtype=torch.float32),
    )
    penalty = restraints.get_restraint_penalties(coords, inputs, backend="reference")
    assert torch.allclose(penalty, torch.zeros(1), atol=1e-6)


def test_angle_penalty_matches_cosine_error() -> None:
    """Angle penalties equal weight times squared difference between expected and actual cosines."""
    coords = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 2.0, 0.0]]],
        dtype=torch.float32,
    )
    inputs = _make_inputs(
        angle_atoms=torch.tensor([[0, 1, 2, 3]], dtype=torch.long),
        cos_angles=torch.tensor([0.0], dtype=torch.float32),
        angle_weights=torch.tensor([3.0], dtype=torch.float32),
    )
    exact = restraints.get_restraint_penalties(coords, inputs, backend="reference")
    assert torch.allclose(exact, torch.zeros(1), atol=1e-6)
    mismatch_inputs = replace(
        inputs, cos_angles=torch.tensor([1.0], dtype=torch.float32)
    )
    mismatch = restraints.get_restraint_penalties(
        coords, mismatch_inputs, backend="reference"
    )
    assert torch.allclose(mismatch, torch.tensor([3.0]), atol=1e-6)


def test_torsion_penalty_matches_sine_cosine_error() -> None:
    """Torsion penalties equal weight times the squared sine/cosine embedding error."""
    coords = torch.tensor(
        [[[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 1.0]]],
        dtype=torch.float32,
    )
    sin_phi, cos_phi = _torsion_sin_cos(coords)
    expected = 2.5 * ((sin_phi - 0.0) ** 2 + (cos_phi - 0.0) ** 2)
    inputs = _make_inputs(
        torsion_atoms=torch.tensor([[0, 1, 2, 3]], dtype=torch.long),
        sin_torsions=torch.tensor([0.0], dtype=torch.float32),
        cos_torsions=torch.tensor([0.0], dtype=torch.float32),
        torsion_weights=torch.tensor([2.5], dtype=torch.float32),
    )
    penalty = restraints.get_restraint_penalties(coords, inputs, backend="reference")
    assert torch.allclose(penalty, expected, atol=1e-5)


def test_empty_restraint_inputs_returns_zero_per_sample() -> None:
    """An empty input container returns a zero vector with one entry per sample."""
    coords = torch.zeros((4, 3, 3), dtype=torch.float32)
    penalty = restraints.get_restraint_penalties(coords, _empty_inputs())
    assert penalty.shape == (4,)
    assert torch.equal(penalty, torch.zeros(4))


def test_empty_restraint_fast_path_skips_reference_and_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty input containers and empty sample batches return zeros without penalty or backend work."""

    def fail_reference(*args: object, **kwargs: object) -> torch.Tensor:
        """Fail if the reference penalty is entered on an empty fast path."""
        del args, kwargs
        raise AssertionError(
            "reference penalty should not run for an empty input container"
        )

    monkeypatch.setattr(restraints, "_reference_restraint_penalties", fail_reference)
    coords = torch.randn((5, 4, 3))
    empty_penalty = restraints.get_restraint_penalties(
        coords, _empty_inputs(), backend="reference"
    )
    assert torch.equal(empty_penalty, torch.zeros(5))
    no_samples = restraints.get_restraint_penalties(
        torch.empty((0, 6, 3)), _mixed_inputs(torch.device("cpu"))
    )
    assert no_samples.shape == (0,)


def test_restraint_penalties_reject_invalid_coordinate_layouts() -> None:
    """Invalid coordinate rank or component axes raise layout-specific ValueErrors."""
    inputs = _mixed_inputs(torch.device("cpu"))
    with pytest.raises(ValueError, match="three-dimensional"):
        restraints.get_restraint_penalties(
            torch.zeros((4, 6), dtype=torch.float32), inputs, backend="reference"
        )
    with pytest.raises(ValueError, match="sample-major"):
        restraints.get_restraint_penalties(
            torch.zeros((4, 6, 4), dtype=torch.float32), inputs, backend="reference"
        )
    with pytest.raises(ValueError, match="atom-major"):
        restraints.get_restraint_penalties(
            torch.zeros((6, 4, 4), dtype=torch.float32),
            inputs,
            coords_sample_major=False,
            backend="reference",
        )


@pytest.mark.parametrize("block_s", [0, -8])
def test_restraint_penalties_reject_non_positive_block_size(block_s: int) -> None:
    """Non-positive sample block sizes raise ValueError before any penalty work."""
    coords = _mixed_coordinates(torch.device("cpu"), n_samples=2)
    inputs = _mixed_inputs(torch.device("cpu"))
    with pytest.raises(ValueError, match="triton_block_s must be positive"):
        restraints.get_restraint_penalties(
            coords, inputs, backend="reference", triton_block_s=block_s
        )


def test_restraint_inputs_reports_type_flags_and_is_frozen() -> None:
    """A mixed input container exposes canonical type flags and rejects attribute mutation."""
    inputs = _mixed_inputs(torch.device("cpu"))
    assert inputs.has_restraints is True
    assert inputs.active_types == frozenset(
        {
            restraints.RestraintType.DISTANCE,
            restraints.RestraintType.ANGLE,
            restraints.RestraintType.TORSION,
        }
    )
    with pytest.raises(FrozenInstanceError):
        inputs.distance_atoms = torch.empty((0, 2), dtype=torch.long)


def test_restraint_inputs_validation_rejects_bad_shapes_and_flags() -> None:
    """Malformed index blocks and active-type mismatches raise field-level errors."""
    with pytest.raises(ValueError, match="distance_atoms"):
        _make_inputs(distance_atoms=torch.zeros((1, 3), dtype=torch.long))
    valid = _mixed_inputs(torch.device("cpu"))
    with pytest.raises(ValueError, match="distance_atoms"):
        replace(valid, distance_atoms=torch.zeros((4, 3), dtype=torch.long))
    with pytest.raises(ValueError, match="active_types"):
        replace(valid, active_types=frozenset())
    with pytest.raises(ValueError, match="lattice_matrix"):
        replace(valid, lattice_matrix=torch.eye(2))


@pytest.mark.parametrize("field", ["distance_atoms", "angle_atoms", "torsion_atoms"])
def test_restraint_inputs_rejects_negative_atom_indices(field: str) -> None:
    """Negative atom indices are rejected at input container construction with field context."""
    valid = _mixed_inputs(torch.device("cpu"))
    atoms = getattr(valid, field).clone()
    atoms[1, 0] = -1
    with pytest.raises(
        ValueError,
        match=rf"{field} contains negative atom index -1 at row 1, column 0",
    ):
        replace(valid, **{field: atoms})


def test_restraint_inputs_reports_actual_value_field_names_and_tensor_types() -> None:
    """Value-block validation names real fields and checks tensor types before ranks."""
    valid = _mixed_inputs(torch.device("cpu"))
    with pytest.raises(ValueError, match=r"sin_torsions must have shape \(4,\)"):
        replace(valid, sin_torsions=torch.zeros((3,), dtype=torch.float32))
    with pytest.raises(ValueError, match=r"cos_torsions must have shape \(4,\)"):
        replace(valid, cos_torsions=torch.zeros((3,), dtype=torch.float32))
    with pytest.raises(ValueError, match=r"angle_weights must have shape \(4,\)"):
        replace(valid, angle_weights=torch.zeros((3,), dtype=torch.float32))
    with pytest.raises(ValueError, match="lattice_matrix must be a torch.Tensor"):
        replace(valid, lattice_matrix=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] * 2)
    with pytest.raises(ValueError, match="distances must be a torch.Tensor"):
        replace(valid, distances=[2.4, 3.1, 2.0, 2.8])
    with pytest.raises(ValueError, match="angle_atoms must be a torch.Tensor"):
        replace(valid, angle_atoms=[[0, 1, 2, 3]] * 4)


@pytest.mark.parametrize(
    ("field", "shape"),
    [
        ("distance_atoms", (4, 2)),
        ("angle_atoms", (4, 4)),
        ("torsion_atoms", (4, 4)),
    ],
)
def test_restraint_inputs_rejects_index_device_mismatch(
    field: str, shape: tuple[int, int]
) -> None:
    """Index blocks must live on the same device as the lattice matrix."""
    valid = _mixed_inputs(torch.device("cpu"))
    mismatched = torch.zeros(shape, dtype=torch.long, device="meta")
    with pytest.raises(
        ValueError,
        match=f"{field} must be on the same device as lattice_matrix",
    ):
        replace(valid, **{field: mismatched})


@pytest.mark.parametrize(
    ("field", "bad_index"),
    [
        ("distance_atoms", 6),
        ("angle_atoms", 6),
        ("torsion_atoms", 6),
    ],
)
def test_restraint_penalties_reject_out_of_range_indices_for_all_backends(
    field: str, bad_index: int
) -> None:
    """Out-of-range indices raise field-level ValueErrors before any backend runs."""
    device = torch.device("cpu")
    coords = _mixed_coordinates(device, n_samples=4)
    inputs = _mixed_inputs(device)
    atoms = getattr(inputs, field).clone()
    atoms[0, 1] = bad_index
    mutated = replace(inputs, **{field: atoms})
    expected = (
        rf"{field} contains atom index {bad_index} at row 0, column 1, "
        rf"out of range for 6 atoms"
    )
    for requested in ("reference", None):
        with pytest.raises(ValueError, match=expected):
            restraints.get_restraint_penalties(coords, mutated, backend=requested)
    with pytest.raises(backends.BackendUnavailableError, match="CUDA"):
        restraints.get_restraint_penalties(coords, mutated, backend="fused")


def test_restraint_index_validation_cache_avoids_repeat_checks_and_invalidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cached index validations reuse clean input containers and revalidate on any identity or state change."""
    cache = backend_cache("restraint_validation")
    cache.clear()
    calls: list[tuple[int, int]] = []
    original = restraints._validate_atom_index_blocks

    def counted(inputs: restraints.RestraintInputs, n_atoms: int) -> None:
        """Record uncached validation calls and delegate to the real validator."""
        calls.append((id(inputs), n_atoms))
        original(inputs, n_atoms)

    monkeypatch.setattr(restraints, "_validate_atom_index_blocks", counted)
    inputs = _mixed_inputs(torch.device("cpu"))
    restraints.validate_atom_indices(inputs, 6)
    restraints.validate_atom_indices(inputs, 6)
    assert calls == [(id(inputs), 6)]
    restraints.validate_atom_indices(inputs, 7)
    restraints.validate_atom_indices(inputs, 7)
    assert calls == [(id(inputs), 6), (id(inputs), 7)]
    inputs.angle_atoms[0, 0] = 1
    restraints.validate_atom_indices(inputs, 7)
    assert calls == [(id(inputs), 6), (id(inputs), 7), (id(inputs), 7)]
    inputs.torsion_atoms[0, 0] = 9
    with pytest.raises(
        ValueError,
        match="torsion_atoms contains atom index 9 at row 0, column 0, "
        "out of range for 7 atoms",
    ):
        restraints.validate_atom_indices(inputs, 7)
    other = _mixed_inputs(torch.device("cpu"))
    restraints.validate_atom_indices(other, 6)
    assert calls[-1] == (id(other), 6)
    for _ in range(12):
        fresh = _mixed_inputs(torch.device("cpu"))
        restraints.validate_atom_indices(fresh, 6)
    assert len(cache) <= 8


def test_repeated_reference_penalties_validate_indices_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated reference penalties on one frozen input container validate atom indices once."""
    calls: list[int] = []
    original = restraints._validate_atom_index_blocks

    def counted(inputs: restraints.RestraintInputs, n_atoms: int) -> None:
        """Record uncached validation calls and delegate to the real validator."""
        calls.append(n_atoms)
        original(inputs, n_atoms)

    monkeypatch.setattr(restraints, "_validate_atom_index_blocks", counted)
    coords = _mixed_coordinates(torch.device("cpu"), n_samples=4)
    inputs = _mixed_inputs(torch.device("cpu"))
    first = restraints.get_restraint_penalties(coords, inputs, backend="reference")
    second = restraints.get_restraint_penalties(coords, inputs, backend="reference")
    assert torch.equal(first, second)
    assert calls == [6]


def test_fused_static_tensors_are_normalised_to_contiguous_views() -> None:
    """Fused wrapper normalisation keeps contiguous tensors and copies strided views."""
    triton_impl = pytest.importorskip("gallop.core.backends.restraints_triton")
    contiguous = _mixed_inputs(torch.device("cpu"))
    normalized = triton_impl._contiguous_static_tensors(contiguous)
    expected = _static_input_tensors(contiguous)
    assert all(actual is source for actual, source in zip(normalized, expected))
    strided = _noncontiguous_mixed_inputs(torch.device("cpu"))
    strided_tensors = _static_input_tensors(strided)
    assert all(not tensor.is_contiguous() for tensor in strided_tensors)
    copied = triton_impl._contiguous_static_tensors(strided)
    assert all(tensor.is_contiguous() for tensor in copied)
    for copied_tensor, source_tensor in zip(copied, strided_tensors):
        assert torch.equal(copied_tensor, source_tensor)


def test_fused_restraint_wrapper_rejects_bad_indices_before_device_checks() -> None:
    """The fused wrapper validates index ranges before its CUDA device checks."""
    triton_impl = pytest.importorskip("gallop.core.backends.restraints_triton")
    device = torch.device("cpu")
    coords = _mixed_coordinates(device, n_samples=4)
    positive = _mixed_inputs(device)
    positive.distance_atoms[0, 0] = 6
    with pytest.raises(
        ValueError,
        match="distance_atoms contains atom index 6 at row 0, column 0, "
        "out of range for 6 atoms",
    ):
        triton_impl.calculate_restraint_penalties(coords, positive)
    negative = _mixed_inputs(device)
    negative.distance_atoms[0, 0] = -1
    with pytest.raises(
        ValueError,
        match="distance_atoms contains negative atom index -1 at row 0, column 0",
    ):
        triton_impl.calculate_restraint_penalties(coords, negative)
    with pytest.raises(triton_impl.Unsupported, match="CUDA"):
        triton_impl.calculate_restraint_penalties(coords, _mixed_inputs(device))


@pytest.mark.triton
def test_fused_restraint_path_rejects_out_of_range_and_negative_indices_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The CUDA fused path and reference reject invalid direct mutations without disabling fused."""
    device = torch.device("cuda")
    coords = _mixed_coordinates(device, n_samples=8)
    positive = _mixed_inputs(device)
    positive.angle_atoms[0, 2] = 6
    expected_positive = (
        "angle_atoms contains atom index 6 at row 0, column 2, out of range for 6 atoms"
    )
    backend_state.reset_fused_state(BackendDomain.RESTRAINTS)
    with pytest.raises(ValueError, match=expected_positive):
        restraints.get_restraint_penalties(coords, positive)
    assert restraints.fused_disabled() is False
    with pytest.raises(ValueError, match=expected_positive):
        restraints.get_restraint_penalties(coords, positive, backend="fused")
    with pytest.raises(ValueError, match=expected_positive):
        restraints.get_restraint_penalties(coords, positive, backend="reference")
    from gallop.core.backends import restraints_triton

    with pytest.raises(ValueError, match=expected_positive):
        restraints_triton.calculate_restraint_penalties(coords, positive)
    negative = _mixed_inputs(device)
    negative.angle_atoms[0, 2] = -1
    expected_negative = "angle_atoms contains negative atom index -1 at row 0, column 2"
    with pytest.raises(ValueError, match=expected_negative):
        restraints.get_restraint_penalties(coords, negative, backend="fused")
    with pytest.raises(ValueError, match=expected_negative):
        restraints_triton.calculate_restraint_penalties(coords, negative)


def test_each_flag_enables_only_its_own_restraint() -> None:
    """Enabling one restraint family does not apply penalties from the inactive families."""
    coords = torch.tensor(
        [
            [
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                [3.0, 0.0, 0.0],
            ]
        ],
        dtype=torch.float32,
    )
    distance_inputs = _make_inputs(
        distance_atoms=torch.tensor([[0, 4]], dtype=torch.long),
        distances=torch.tensor([10.0], dtype=torch.float32),
        distance_weights=torch.tensor([1.0], dtype=torch.float32),
    )
    distance_only = restraints.get_restraint_penalties(
        coords, distance_inputs, backend="reference"
    )
    expected_distance = (10.0 - np.sqrt(10.0)) ** 2
    assert torch.allclose(
        distance_only, torch.tensor([expected_distance], dtype=torch.float32), atol=1e-5
    )
    angle_inputs = _make_inputs(
        angle_atoms=torch.tensor([[0, 1, 2, 3]], dtype=torch.long),
        cos_angles=torch.tensor([1.0], dtype=torch.float32),
        angle_weights=torch.tensor([1.0], dtype=torch.float32),
    )
    angle_only = restraints.get_restraint_penalties(
        coords, angle_inputs, backend="reference"
    )
    expected_angle = (1.0 + np.sqrt(0.5)) ** 2
    assert torch.allclose(
        angle_only, torch.tensor([expected_angle], dtype=torch.float32), atol=1e-5
    )


def test_uniform_lattice_scaling_scales_distance_penalty_only() -> None:
    """Angles and torsions are scale-invariant; distance penalties scale with the squared factor."""
    coords = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]],
        dtype=torch.float32,
    )
    base_distance = _make_inputs(
        distance_atoms=torch.tensor([[0, 1]], dtype=torch.long),
        distances=torch.tensor([0.0], dtype=torch.float32),
        distance_weights=torch.tensor([1.0], dtype=torch.float32),
    )
    doubled_distance = replace(base_distance, lattice_matrix=torch.eye(3) * 2.0)
    p_base = restraints.get_restraint_penalties(
        coords, base_distance, backend="reference"
    )
    p_double = restraints.get_restraint_penalties(
        coords, doubled_distance, backend="reference"
    )
    assert torch.allclose(p_double, 4.0 * p_base, atol=1e-5)
    angle_inputs = _make_inputs(
        angle_atoms=torch.tensor([[0, 1, 2, 3]], dtype=torch.long),
        cos_angles=torch.tensor([0.5], dtype=torch.float32),
        angle_weights=torch.tensor([2.0], dtype=torch.float32),
    )
    angle_inputs_2 = replace(angle_inputs, lattice_matrix=torch.eye(3) * 2.0)
    assert torch.allclose(
        restraints.get_restraint_penalties(coords, angle_inputs, backend="reference"),
        restraints.get_restraint_penalties(coords, angle_inputs_2, backend="reference"),
        atol=1e-6,
    )


def test_reference_penalty_matches_atom_major_layout_and_weighted_gradients() -> None:
    """The reference path accepts atom-major coordinates and returns layout-mapped weighted gradients."""
    device = torch.device("cpu")
    inputs = _mixed_inputs(device)
    coords_sample_major = _mixed_coordinates(device, n_samples=8)
    coords_atom_major = coords_sample_major.permute(1, 2, 0).contiguous()
    gradient_output = torch.linspace(-1.2, 0.9, steps=8).reshape(8)
    sample_leaf = coords_sample_major.clone().requires_grad_(True)
    atom_leaf = coords_atom_major.clone().requires_grad_(True)
    sample_penalty = restraints.get_restraint_penalties(
        sample_leaf, inputs, backend="reference"
    )
    atom_penalty = restraints.get_restraint_penalties(
        atom_leaf, inputs, coords_sample_major=False, backend="reference"
    )
    sample_grad = torch.autograd.grad(
        (sample_penalty * gradient_output).sum(), sample_leaf
    )[0]
    atom_grad = torch.autograd.grad((atom_penalty * gradient_output).sum(), atom_leaf)[
        0
    ]
    forward_errors = _weighted_errors(atom_penalty, sample_penalty)
    gradient_errors = _weighted_errors(
        atom_grad, sample_grad.permute(1, 2, 0).contiguous()
    )
    assert forward_errors[1] <= 1e-6, forward_errors
    assert gradient_errors[1] <= 1e-5, gradient_errors


@pytest.mark.parametrize("kind", ["distance", "angle", "torsion", "mixed"])
def test_reference_weighted_gradients_match_finite_differences(kind: str) -> None:
    """Reference weighted gradients match central finite differences for each restraint family."""
    device = torch.device("cpu")
    mixed = _mixed_inputs(device, dtype=torch.float64)
    if kind == "distance":
        inputs = replace(
            mixed,
            active_types=frozenset({restraints.RestraintType.DISTANCE}),
            angle_atoms=torch.empty((0, 4), dtype=torch.long),
            cos_angles=torch.empty((0,), dtype=torch.float64),
            angle_weights=torch.empty((0,), dtype=torch.float64),
            torsion_atoms=torch.empty((0, 4), dtype=torch.long),
            sin_torsions=torch.empty((0,), dtype=torch.float64),
            cos_torsions=torch.empty((0,), dtype=torch.float64),
            torsion_weights=torch.empty((0,), dtype=torch.float64),
        )
    elif kind == "angle":
        inputs = replace(
            mixed,
            active_types=frozenset({restraints.RestraintType.ANGLE}),
            distance_atoms=torch.empty((0, 2), dtype=torch.long),
            distances=torch.empty((0,), dtype=torch.float64),
            distance_weights=torch.empty((0,), dtype=torch.float64),
            torsion_atoms=torch.empty((0, 4), dtype=torch.long),
            sin_torsions=torch.empty((0,), dtype=torch.float64),
            cos_torsions=torch.empty((0,), dtype=torch.float64),
            torsion_weights=torch.empty((0,), dtype=torch.float64),
        )
    elif kind == "torsion":
        inputs = replace(
            mixed,
            active_types=frozenset({restraints.RestraintType.TORSION}),
            distance_atoms=torch.empty((0, 2), dtype=torch.long),
            distances=torch.empty((0,), dtype=torch.float64),
            distance_weights=torch.empty((0,), dtype=torch.float64),
            angle_atoms=torch.empty((0, 4), dtype=torch.long),
            cos_angles=torch.empty((0,), dtype=torch.float64),
            angle_weights=torch.empty((0,), dtype=torch.float64),
        )
    else:
        inputs = mixed
    coords = _mixed_coordinates(device, n_samples=3).to(torch.float64)
    gradient_output = torch.tensor([1.3, -0.7, 0.25], dtype=torch.float64)
    leaf = coords.clone().requires_grad_(True)
    penalty = restraints.get_restraint_penalties(leaf, inputs, backend="reference")
    analytic = torch.autograd.grad((penalty * gradient_output).sum(), leaf)[0]
    finite_difference = torch.zeros_like(coords)
    epsilon = 1e-6
    with torch.no_grad():
        for index in np.ndindex(tuple(coords.shape)):
            plus = coords.clone()
            plus[index] += epsilon
            minus = coords.clone()
            minus[index] -= epsilon
            p_plus = restraints.get_restraint_penalties(
                plus, inputs, backend="reference"
            )
            p_minus = restraints.get_restraint_penalties(
                minus, inputs, backend="reference"
            )
            finite_difference[index] = (
                (p_plus * gradient_output).sum() - (p_minus * gradient_output).sum()
            ) / (2.0 * epsilon)
    errors = _weighted_errors(analytic, finite_difference)
    assert errors[0] <= 1e-6, errors


@pytest.mark.triton
def test_fused_restraints_accept_noncontiguous_static_views() -> None:
    """Fused kernels normalise non-contiguous static views and match the reference penalty."""
    device = torch.device("cuda")
    inputs = _mixed_inputs(device)
    strided = _noncontiguous_mixed_inputs(device)
    assert all(not tensor.is_contiguous() for tensor in _static_input_tensors(strided))
    coords = _mixed_coordinates(device, n_samples=32)
    gradient_output = torch.linspace(-1.1, 0.8, steps=32, device=device)
    reference_leaf = coords.clone().requires_grad_(True)
    fused_leaf = coords.clone().requires_grad_(True)
    reference_penalty = restraints.get_restraint_penalties(
        reference_leaf, inputs, backend="reference"
    )
    fused_penalty = restraints.get_restraint_penalties(
        fused_leaf, strided, backend="fused"
    )
    reference_grad = torch.autograd.grad(
        (reference_penalty * gradient_output).sum(), reference_leaf
    )[0]
    fused_grad = torch.autograd.grad(
        (fused_penalty * gradient_output).sum(), fused_leaf
    )[0]
    forward_errors = _weighted_errors(fused_penalty, reference_penalty)
    gradient_errors = _weighted_errors(fused_grad, reference_grad)
    assert forward_errors[1] <= 5e-5, forward_errors
    assert forward_errors[2] <= 5e-5, forward_errors
    assert gradient_errors[1] <= 5e-5, gradient_errors
    assert gradient_errors[2] <= 5e-5, gradient_errors


@pytest.mark.triton
@pytest.mark.parametrize("kind", ["distance", "angle", "torsion", "mixed"])
def test_fused_matches_reference_forward_and_weighted_gradients(kind: str) -> None:
    """Fused restraint kernels match the eager reference for forward and non-uniform weighted gradients."""
    device = torch.device("cuda")
    mixed = _mixed_inputs(device)
    if kind == "distance":
        inputs = replace(
            mixed,
            active_types=frozenset({restraints.RestraintType.DISTANCE}),
            angle_atoms=torch.empty((0, 4), dtype=torch.long, device=device),
            cos_angles=torch.empty((0,), device=device),
            angle_weights=torch.empty((0,), device=device),
            torsion_atoms=torch.empty((0, 4), dtype=torch.long, device=device),
            sin_torsions=torch.empty((0,), device=device),
            cos_torsions=torch.empty((0,), device=device),
            torsion_weights=torch.empty((0,), device=device),
        )
    elif kind == "angle":
        inputs = replace(
            mixed,
            active_types=frozenset({restraints.RestraintType.ANGLE}),
            distance_atoms=torch.empty((0, 2), dtype=torch.long, device=device),
            distances=torch.empty((0,), device=device),
            distance_weights=torch.empty((0,), device=device),
            torsion_atoms=torch.empty((0, 4), dtype=torch.long, device=device),
            sin_torsions=torch.empty((0,), device=device),
            cos_torsions=torch.empty((0,), device=device),
            torsion_weights=torch.empty((0,), device=device),
        )
    elif kind == "torsion":
        inputs = replace(
            mixed,
            active_types=frozenset({restraints.RestraintType.TORSION}),
            distance_atoms=torch.empty((0, 2), dtype=torch.long, device=device),
            distances=torch.empty((0,), device=device),
            distance_weights=torch.empty((0,), device=device),
            angle_atoms=torch.empty((0, 4), dtype=torch.long, device=device),
            cos_angles=torch.empty((0,), device=device),
            angle_weights=torch.empty((0,), device=device),
        )
    else:
        inputs = mixed
    coords = _mixed_coordinates(device, n_samples=64)
    gradient_output = torch.linspace(-1.5, 1.1, steps=64, device=device)
    gradient_output[0] = 0.0
    reference_leaf = coords.clone().requires_grad_(True)
    fused_leaf = coords.clone().requires_grad_(True)
    reference_penalty = restraints.get_restraint_penalties(
        reference_leaf, inputs, backend="reference"
    )
    fused_penalty = restraints.get_restraint_penalties(
        fused_leaf, inputs, backend="fused"
    )
    reference_grad = torch.autograd.grad(
        (reference_penalty * gradient_output).sum(), reference_leaf
    )[0]
    fused_grad = torch.autograd.grad(
        (fused_penalty * gradient_output).sum(), fused_leaf
    )[0]
    forward_errors = _weighted_errors(fused_penalty, reference_penalty)
    gradient_errors = _weighted_errors(fused_grad, reference_grad)
    assert forward_errors[1] <= 5e-5, forward_errors
    assert forward_errors[2] <= 5e-5, forward_errors
    assert gradient_errors[1] <= 5e-5, gradient_errors
    assert gradient_errors[2] <= 5e-5, gradient_errors


@pytest.mark.triton
@pytest.mark.parametrize("sample_major", [True, False])
def test_fused_matches_reference_for_both_coordinate_layouts(
    sample_major: bool,
) -> None:
    """Fused kernels accept both declared coordinate layouts and map weighted gradients back."""
    device = torch.device("cuda")
    inputs = _mixed_inputs(device)
    coords_sample_major = _mixed_coordinates(device, n_samples=65)
    gradient_output = torch.linspace(-0.9, 1.4, steps=65, device=device)
    reference_leaf = coords_sample_major.clone().requires_grad_(True)
    reference_penalty = restraints.get_restraint_penalties(
        reference_leaf, inputs, backend="reference"
    )
    reference_grad = torch.autograd.grad(
        (reference_penalty * gradient_output).sum(), reference_leaf
    )[0]
    if sample_major:
        fused_input = coords_sample_major.clone().requires_grad_(True)
        fused_penalty = restraints.get_restraint_penalties(
            fused_input, inputs, coords_sample_major=True, backend="fused"
        )
        fused_grad = torch.autograd.grad(
            (fused_penalty * gradient_output).sum(), fused_input
        )[0]
        expected_grad = reference_grad
    else:
        coords_atom_major = coords_sample_major.permute(1, 2, 0).contiguous()
        fused_input = coords_atom_major.clone().requires_grad_(True)
        fused_penalty = restraints.get_restraint_penalties(
            fused_input,
            inputs,
            coords_sample_major=False,
            backend="fused",
            triton_block_s=32,
        )
        fused_grad = torch.autograd.grad(
            (fused_penalty * gradient_output).sum(), fused_input
        )[0]
        expected_grad = reference_grad.permute(1, 2, 0).contiguous()
    forward_errors = _weighted_errors(fused_penalty, reference_penalty)
    gradient_errors = _weighted_errors(fused_grad, expected_grad)
    assert forward_errors[1] <= 5e-5, forward_errors
    assert forward_errors[2] <= 5e-5, forward_errors
    assert gradient_errors[1] <= 5e-5, gradient_errors
    assert gradient_errors[2] <= 5e-5, gradient_errors


@pytest.mark.triton
def test_fused_handles_single_sample() -> None:
    """The fused path handles a single sample with a masked partial block."""
    device = torch.device("cuda")
    inputs = _mixed_inputs(device)
    coords = _mixed_coordinates(device, n_samples=1)
    gradient_output = torch.tensor([-1.3], device=device)
    reference_leaf = coords.clone().requires_grad_(True)
    fused_leaf = coords.clone().requires_grad_(True)
    reference_penalty = restraints.get_restraint_penalties(
        reference_leaf, inputs, backend="reference"
    )
    fused_penalty = restraints.get_restraint_penalties(
        fused_leaf, inputs, backend="fused", triton_block_s=32
    )
    reference_grad = torch.autograd.grad(
        (reference_penalty * gradient_output).sum(), reference_leaf
    )[0]
    fused_grad = torch.autograd.grad(
        (fused_penalty * gradient_output).sum(), fused_leaf
    )[0]
    forward_errors = _weighted_errors(fused_penalty, reference_penalty)
    gradient_errors = _weighted_errors(fused_grad, reference_grad)
    assert forward_errors[1] <= 5e-5, forward_errors
    assert forward_errors[2] <= 5e-5, forward_errors
    assert gradient_errors[1] <= 5e-5, gradient_errors
    assert gradient_errors[2] <= 5e-5, gradient_errors


def test_explicit_fused_restraint_backend_rejects_cpu_input() -> None:
    """An explicit fused request on CPU coordinates fails with a capability error."""
    inputs = _mixed_inputs(torch.device("cpu"))
    coords = _mixed_coordinates(torch.device("cpu"), n_samples=2)
    with pytest.raises(backends.BackendUnavailableError, match="CUDA"):
        restraints.get_restraint_penalties(coords, inputs, backend="fused")


def test_restraint_selector_capability_and_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Restraint capability predicates and backend resolution cover explicit and automatic modes."""
    cpu_coords = torch.zeros((2, 3, 3), dtype=torch.float32)
    assert not backends.restraint_capable(cpu_coords)
    assert "CUDA" in str(backends.restraint_unavailable_reason(cpu_coords))
    assert (
        backends.resolve_restraint_backend(None, "not CUDA")
        is backends.Backend.REFERENCE
    )
    assert (
        backends.resolve_restraint_backend("reference", None)
        is backends.Backend.REFERENCE
    )
    assert backends.resolve_restraint_backend(None, None) is backends.Backend.FUSED
    with pytest.raises(backends.BackendUnavailableError, match="not CUDA"):
        backends.resolve_restraint_backend("fused", "not CUDA")
    with pytest.raises(backends.BackendUnavailableError, match="compile"):
        backends.resolve_restraint_backend("compile", None)
    monkeypatch.setattr(selector, "_is_cuda", lambda tensor: True)
    assert backends.restraint_capable(cpu_coords)
    assert backends.restraint_unavailable_reason(cpu_coords) is None
    atom_major = torch.zeros((3, 3, 2), dtype=torch.float32)
    assert backends.restraint_capable(atom_major, coords_sample_major=False)
    assert "atom_major" not in str(
        backends.restraint_unavailable_reason(atom_major, coords_sample_major=False)
    )
    assert "coords must be" in str(
        backends.restraint_unavailable_reason(
            torch.zeros((2, 3, 4), dtype=torch.float32)
        )
    )
    assert "float32" in str(
        backends.restraint_unavailable_reason(
            torch.zeros((2, 3, 3), dtype=torch.float64)
        )
    )


def test_auto_restraint_dispatch_skips_fused_without_triton(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Automatic restraint dispatch goes directly to reference when Triton is absent."""
    monkeypatch.setattr(selector, "_is_cuda", lambda tensor: True)
    monkeypatch.setattr(backends, "triton_available", lambda: False)
    monkeypatch.delattr(backends, "restraints_triton", raising=False)
    calls: list[str] = []
    sentinel = torch.full((4,), 5.0)

    def fake_reference(*args: object, **kwargs: object) -> torch.Tensor:
        """Record reference calls and return a sentinel."""
        del args, kwargs
        calls.append("reference")
        return sentinel

    monkeypatch.setattr(restraints, "_reference_restraint_penalties", fake_reference)
    coords = _mixed_coordinates(torch.device("cpu"), n_samples=4)
    inputs = _mixed_inputs(torch.device("cpu"))
    assert restraints.get_restraint_penalties(coords, inputs) is sentinel
    assert calls == ["reference"]
    assert not restraints.fused_disabled()
    with pytest.raises(
        backends.BackendUnavailableError, match="Triton kernels are not available"
    ):
        restraints.get_restraint_penalties(coords, inputs, backend="fused")


def test_auto_restraint_dispatch_falls_back_when_fused_module_unavailable(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A missing fused restraint module logs once, disables fused and uses reference."""
    monkeypatch.setattr(selector, "_is_cuda", lambda tensor: True)
    backend_state.reset_fused_state(BackendDomain.RESTRAINTS)
    monkeypatch.delattr(backends, "restraints_triton", raising=False)
    monkeypatch.setitem(sys.modules, "gallop.core.backends.restraints_triton", None)
    calls: list[str] = []
    sentinel = torch.full((4,), 3.0)

    def fake_reference(*args: object, **kwargs: object) -> torch.Tensor:
        """Record reference fallback calls and return a sentinel."""
        del args, kwargs
        calls.append("reference")
        return sentinel

    monkeypatch.setattr(restraints, "_reference_restraint_penalties", fake_reference)
    coords = _mixed_coordinates(torch.device("cpu"), n_samples=4)
    inputs = _mixed_inputs(torch.device("cpu"))
    caplog.set_level("WARNING", logger="gallop.core.restraints")
    assert restraints.get_restraint_penalties(coords, inputs) is sentinel
    assert restraints.fused_disabled() is True
    assert calls == ["reference"]
    messages = [record.getMessage() for record in caplog.records]
    assert sum("unavailable" in message for message in messages) == 1
    caplog.clear()
    assert restraints.get_restraint_penalties(coords, inputs) is sentinel
    assert calls == ["reference", "reference"]
    assert not [
        record for record in caplog.records if "unavailable" in record.getMessage()
    ]
    with pytest.raises(
        backends.BackendUnavailableError, match="fused restraint backend unavailable"
    ):
        restraints.get_restraint_penalties(coords, inputs, backend="fused")
    assert restraints.fused_disabled() is True


def test_auto_restraint_dispatch_falls_back_after_mid_run_fused_failure(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A runtime fused failure logs once, disables fused for auto and re-raises when explicit."""
    calls: list[str] = []
    sentinel = torch.full((4,), 4.0)

    class FakeUnsupported(Exception):
        """Stand-in unsupported exception for the fake fused module."""

    def failing_fused(*args: object, **kwargs: object) -> torch.Tensor:
        """Record a fused call and raise a runtime launch failure."""
        del args, kwargs
        calls.append("fused")
        raise RuntimeError("launch failure")

    def fake_reference(*args: object, **kwargs: object) -> torch.Tensor:
        """Record reference fallback calls and return a sentinel."""
        del args, kwargs
        calls.append("reference")
        return sentinel

    fake_module = SimpleNamespace(
        calculate_restraint_penalties=failing_fused, Unsupported=FakeUnsupported
    )
    monkeypatch.setattr(selector, "_is_cuda", lambda tensor: True)
    backend_state.reset_fused_state(BackendDomain.RESTRAINTS)
    monkeypatch.setitem(
        sys.modules, "gallop.core.backends.restraints_triton", fake_module
    )
    monkeypatch.setattr(backends, "restraints_triton", fake_module, raising=False)
    monkeypatch.setattr(restraints, "_reference_restraint_penalties", fake_reference)
    coords = _mixed_coordinates(torch.device("cpu"), n_samples=4)
    inputs = _mixed_inputs(torch.device("cpu"))
    caplog.set_level("WARNING", logger="gallop.core.restraints")
    assert restraints.get_restraint_penalties(coords, inputs) is sentinel
    assert restraints.fused_disabled() is True
    assert calls.count("fused") == 1
    assert calls.count("reference") == 1
    assert any("failed" in record.getMessage() for record in caplog.records)
    assert restraints.get_restraint_penalties(coords, inputs) is sentinel
    assert calls.count("fused") == 1
    assert calls.count("reference") == 2
    backend_state.reset_fused_state(BackendDomain.RESTRAINTS)
    with pytest.raises(RuntimeError, match="launch failure"):
        restraints.get_restraint_penalties(coords, inputs, backend="fused")
    assert calls.count("fused") == 2


def test_auto_restraint_dispatch_invalid_inputs_keeps_fused_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An input container validation ValueError on the auto fused path does not disable fused dispatch."""
    calls: list[str] = []
    fused_sentinel = torch.full((4,), 6.0)

    class FakeUnsupported(Exception):
        """Stand-in unsupported exception for the fake fused module."""

    def validating_fused(
        coords: torch.Tensor,
        inputs: restraints.RestraintInputs,
        *,
        coords_sample_major: bool = True,
        block_s: int = 128,
    ) -> torch.Tensor:
        """Validate atom indices like the fused wrapper and return a sentinel."""
        del block_s
        calls.append("fused")
        n_atoms = int(coords.shape[1]) if coords_sample_major else int(coords.shape[0])
        restraints.validate_atom_indices(inputs, n_atoms)
        return fused_sentinel

    def fail_reference(*args: object, **kwargs: object) -> torch.Tensor:
        """Fail if the reference fallback runs instead of propagating or using fused."""
        del args, kwargs
        calls.append("reference")
        raise AssertionError(
            "reference fallback should not run for this input container"
        )

    fake_module = SimpleNamespace(
        calculate_restraint_penalties=validating_fused,
        Unsupported=FakeUnsupported,
    )
    monkeypatch.setattr(selector, "_is_cuda", lambda tensor: True)
    backend_state.reset_fused_state(BackendDomain.RESTRAINTS)
    monkeypatch.setitem(
        sys.modules, "gallop.core.backends.restraints_triton", fake_module
    )
    monkeypatch.setattr(backends, "restraints_triton", fake_module, raising=False)
    monkeypatch.setattr(restraints, "_reference_restraint_penalties", fail_reference)
    coords = _mixed_coordinates(torch.device("cpu"), n_samples=4)
    valid = _mixed_inputs(torch.device("cpu"))
    bad_atoms = valid.distance_atoms.clone()
    bad_atoms[0, 0] = 6
    invalid = replace(valid, distance_atoms=bad_atoms)
    expected = (
        "distance_atoms contains atom index 6 at row 0, column 0, "
        "out of range for 6 atoms"
    )
    with pytest.raises(ValueError, match=expected):
        restraints.get_restraint_penalties(coords, invalid)
    assert restraints.fused_disabled() is False
    assert calls == ["fused"]
    with pytest.raises(ValueError, match=expected):
        restraints.get_restraint_penalties(coords, invalid, backend="fused")
    assert restraints.fused_disabled() is False
    assert calls == ["fused", "fused"]
    assert restraints.get_restraint_penalties(coords, valid) is fused_sentinel
    assert restraints.fused_disabled() is False
    assert calls == ["fused", "fused", "fused"]


def test_restraint_dispatch_handles_fused_unsupported_without_disabling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An Unsupported verdict falls back for auto selection and fails explicitly."""
    calls: list[str] = []
    sentinel = torch.full((4,), 5.0)

    class FakeUnsupported(Exception):
        """Stand-in unsupported exception for the fake fused module."""

    def unsupported_fused(*args: object, **kwargs: object) -> torch.Tensor:
        """Raise the fake module's Unsupported verdict."""
        del args, kwargs
        calls.append("fused")
        raise FakeUnsupported("bad fused layout")

    def fake_reference(*args: object, **kwargs: object) -> torch.Tensor:
        """Record reference fallback calls and return a sentinel."""
        del args, kwargs
        calls.append("reference")
        return sentinel

    fake_module = SimpleNamespace(
        calculate_restraint_penalties=unsupported_fused, Unsupported=FakeUnsupported
    )
    monkeypatch.setattr(selector, "_is_cuda", lambda tensor: True)
    backend_state.reset_fused_state(BackendDomain.RESTRAINTS)
    monkeypatch.setitem(
        sys.modules, "gallop.core.backends.restraints_triton", fake_module
    )
    monkeypatch.setattr(backends, "restraints_triton", fake_module, raising=False)
    monkeypatch.setattr(restraints, "_reference_restraint_penalties", fake_reference)
    coords = _mixed_coordinates(torch.device("cpu"), n_samples=4)
    inputs = _mixed_inputs(torch.device("cpu"))
    assert restraints.get_restraint_penalties(coords, inputs) is sentinel
    assert restraints.fused_disabled() is False
    assert calls == ["fused", "reference"]
    assert restraints.get_restraint_penalties(coords, inputs) is sentinel
    assert calls == ["fused", "reference", "fused", "reference"]
    with pytest.raises(
        backends.BackendUnavailableError,
        match="fused restraint backend unavailable: bad fused layout",
    ):
        restraints.get_restraint_penalties(coords, inputs, backend="fused")


def test_restraint_atom_counts_match_config_models() -> None:
    """Core restraint atom counts agree with the configuration model field counts."""
    from gallop.config.restraints import (
        AngleRestraint,
        DistanceRestraint,
        TorsionRestraint,
    )
    from gallop.core.restraints import RESTRAINT_ATOM_COUNTS

    counts = {
        "distance": sum(
            name.startswith("atom") for name in DistanceRestraint.model_fields
        ),
        "angle": sum(name.startswith("atom") for name in AngleRestraint.model_fields),
        "torsion": sum(
            name.startswith("atom") for name in TorsionRestraint.model_fields
        ),
    }
    assert dict(RESTRAINT_ATOM_COUNTS) == counts


def test_restraint_penalty_is_finite_for_collinear_atoms() -> None:
    """Degenerate angle and torsion geometries clamp denominators and stay finite."""
    coords = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]],
        dtype=torch.float32,
    )
    inputs = _make_inputs(
        angle_atoms=torch.tensor([[0, 1, 2, 3]], dtype=torch.long),
        cos_angles=torch.tensor([1.0], dtype=torch.float32),
        angle_weights=torch.tensor([1.0], dtype=torch.float32),
        torsion_atoms=torch.tensor([[0, 1, 2, 3]], dtype=torch.long),
        sin_torsions=torch.tensor([0.0], dtype=torch.float32),
        cos_torsions=torch.tensor([1.0], dtype=torch.float32),
        torsion_weights=torch.tensor([1.0], dtype=torch.float32),
    )
    penalty = restraints.get_restraint_penalties(coords, inputs, backend="reference")
    assert torch.isfinite(penalty).all()


def test_add_restraint_rejects_repeated_atoms_and_allows_h_when_kept() -> None:
    """Repeated atom selectors fail clearly; H restraints work when H atoms are kept."""
    from gallop.core.crystal import Crystal

    zmat = SimpleNamespace(atom_names=["C1", "H1"], atom_names_no_H=["C1"])
    structure = Crystal(ignore_H_atoms=False)
    structure.zmatrices = [zmat]
    structure.add_restraint(
        {
            "type": "distance",
            "atom1": "C1",
            "atom2": "H1",
            "value": 1.0,
            "weight": 1.0,
        }
    )
    assert structure.distance_restraints == [[0, 1, 1.0, 1.0]]
    with pytest.raises(ValueError, match="distinct"):
        structure.add_restraint(
            {
                "type": "distance",
                "atom1": "C1",
                "atom2": "C1",
                "value": 1.0,
                "weight": 1.0,
            }
        )


@pytest.mark.triton
def test_fused_angle_backward_is_finite_for_coincident_atoms() -> None:
    """Fused angle backward clamps zero-norm denominators like the reference path."""
    device = torch.device("cuda")
    coords = torch.zeros((1, 4, 3), dtype=torch.float32, device=device)
    inputs = _make_inputs(
        angle_atoms=torch.tensor([[0, 1, 2, 3]], dtype=torch.long, device=device),
        cos_angles=torch.tensor([1.0], dtype=torch.float32, device=device),
        angle_weights=torch.tensor([1.0], dtype=torch.float32, device=device),
        device=device,
    )
    reference_leaf = coords.clone().requires_grad_(True)
    fused_leaf = coords.clone().requires_grad_(True)
    reference_penalty = restraints.get_restraint_penalties(
        reference_leaf, inputs, backend="reference"
    )
    fused_penalty = restraints.get_restraint_penalties(
        fused_leaf, inputs, backend="fused"
    )
    reference_grad = torch.autograd.grad(reference_penalty.sum(), reference_leaf)[0]
    fused_grad = torch.autograd.grad(fused_penalty.sum(), fused_leaf)[0]
    assert torch.isfinite(fused_penalty).all()
    assert torch.isfinite(fused_grad).all()
    assert torch.isfinite(reference_grad).all()
