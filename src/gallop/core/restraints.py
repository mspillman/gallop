"""Typed restraint inputs and weighted penalty calculation.

Restraint topology and target values are static for a run, so they are built
once into the frozen :class:`RestraintInputs` container.  The penalty calculation
itself has an eager PyTorch reference path and, on capable CUDA inputs, a fused
Triton forward/backward backend selected through the shared backend predicate.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Any, cast

import torch
from torch import Tensor

from gallop.core import backends
from gallop.core.backends import state as backend_state
from gallop.core.backends.cache import backend_cache
from gallop.core.backends.state import BackendDomain

logger = logging.getLogger(__name__)


RESTRAINT_ATOM_COUNTS = MappingProxyType({"distance": 2, "angle": 4, "torsion": 4})


class RestraintType(StrEnum):
    """Kind of geometric restraint encoded in a :class:`RestraintInputs` container."""

    DISTANCE = "distance"
    ANGLE = "angle"
    TORSION = "torsion"


@dataclass(frozen=True, slots=True)
class RestraintInputs:
    """Frozen static tensors and active-type flags for one restraint run.

    Args:
        lattice_matrix: Row-major lattice matrix of shape ``(3, 3)`` used to
            convert fractional coordinates to Cartesian coordinates.
        active_types: Canonical set of restraint kinds with at least one row.
        distance_atoms: Distance-restraint atom indices of shape ``(n_d, 2)``.
        distances: Expected distances in Angstroms of shape ``(n_d,)``.
        distance_weights: Distance-restraint weights of shape ``(n_d,)``.
        angle_atoms: Angle-restraint atom indices of shape ``(n_a, 4)``.
        cos_angles: Cosine of the expected angles of shape ``(n_a,)``.
        angle_weights: Angle-restraint weights of shape ``(n_a,)``.
        torsion_atoms: Torsion-restraint atom indices of shape ``(n_t, 4)``.
        sin_torsions: Sine of the expected torsion angles of shape ``(n_t,)``.
        cos_torsions: Cosine of the expected torsion angles of shape ``(n_t,)``.
        torsion_weights: Torsion-restraint weights of shape ``(n_t,)``.
    """

    lattice_matrix: Tensor
    active_types: frozenset[RestraintType]
    distance_atoms: Tensor
    distances: Tensor
    distance_weights: Tensor
    angle_atoms: Tensor
    cos_angles: Tensor
    angle_weights: Tensor
    torsion_atoms: Tensor
    sin_torsions: Tensor
    cos_torsions: Tensor
    torsion_weights: Tensor

    def __post_init__(self) -> None:
        """Validate shapes, dtypes, devices and active-type flags of the static input container."""
        _validate_lattice_matrix(self.lattice_matrix)
        device = self.lattice_matrix.device
        _validate_index_block(
            self.distance_atoms, "distance_atoms", columns=2, device=device
        )
        _validate_value_block(
            (("distances", self.distances),),
            ("distance_weights", self.distance_weights),
            expected_rows=int(self.distance_atoms.shape[0]),
            lattice_matrix=self.lattice_matrix,
        )
        _validate_index_block(self.angle_atoms, "angle_atoms", columns=4, device=device)
        _validate_value_block(
            (("cos_angles", self.cos_angles),),
            ("angle_weights", self.angle_weights),
            expected_rows=int(self.angle_atoms.shape[0]),
            lattice_matrix=self.lattice_matrix,
        )
        _validate_index_block(
            self.torsion_atoms, "torsion_atoms", columns=4, device=device
        )
        _validate_value_block(
            (
                ("sin_torsions", self.sin_torsions),
                ("cos_torsions", self.cos_torsions),
            ),
            ("torsion_weights", self.torsion_weights),
            expected_rows=int(self.torsion_atoms.shape[0]),
            lattice_matrix=self.lattice_matrix,
        )
        actual_types = frozenset(
            kind
            for kind, count in (
                (RestraintType.DISTANCE, int(self.distance_atoms.shape[0])),
                (RestraintType.ANGLE, int(self.angle_atoms.shape[0])),
                (RestraintType.TORSION, int(self.torsion_atoms.shape[0])),
            )
            if count > 0
        )
        if self.active_types != actual_types:
            raise ValueError(
                "active_types must match the non-empty restraint tensor blocks"
            )

    @property
    def has_restraints(self) -> bool:
        """Return whether the input container contains at least one active restraint."""
        return bool(self.active_types)


def _validate_lattice_matrix(lattice_matrix: Tensor) -> None:
    """Validate the lattice matrix type, rank, shape and dtype."""
    if not isinstance(lattice_matrix, Tensor):
        raise ValueError("lattice_matrix must be a torch.Tensor")
    if lattice_matrix.ndim != 2 or tuple(lattice_matrix.shape) != (3, 3):
        raise ValueError("lattice_matrix must have shape (3, 3)")
    if not lattice_matrix.is_floating_point():
        raise ValueError("lattice_matrix must be a floating-point tensor")


def _raise_invalid_atom_index(
    field: str,
    tensor: Tensor,
    position: int,
    value: int,
    *,
    n_atoms: int | None,
) -> None:
    """Raise a field- and position-specific error for one invalid atom index."""
    row, column = divmod(position, int(tensor.shape[1]))
    if value < 0:
        raise ValueError(
            f"{field} contains negative atom index {value} at row {row}, column {column}"
        )
    raise ValueError(
        f"{field} contains atom index {value} at row {row}, column {column}, "
        f"out of range for {n_atoms} atoms"
    )


def _validate_index_block(
    tensor: Tensor, field: str, *, columns: int, device: torch.device
) -> None:
    """Validate an atom-index block shape, dtype, device and non-negative entries."""
    if not isinstance(tensor, Tensor):
        raise ValueError(f"{field} must be a torch.Tensor")
    if tensor.ndim != 2 or int(tensor.shape[1]) != columns:
        raise ValueError(f"{field} must have shape (n, {columns})")
    if tensor.dtype not in {torch.int32, torch.int64}:
        raise ValueError(f"{field} must have an integer dtype")
    if tensor.device != device:
        raise ValueError(f"{field} must be on the same device as lattice_matrix")
    flat = tensor.reshape(-1)
    if flat.numel() > 0:
        negative = flat < 0
        if bool(negative.any().item()):
            position = int(torch.nonzero(negative, as_tuple=False)[0].item())
            _raise_invalid_atom_index(
                field,
                tensor,
                position,
                int(flat[position].item()),
                n_atoms=None,
            )


def _index_tensor_versions(
    tensors: tuple[Tensor, Tensor, Tensor],
) -> tuple[int, int, int] | None:
    """Return tensor mutation counters, or None when a tensor does not track them."""
    versions: list[int] = []
    for tensor in tensors:
        try:
            versions.append(int(getattr(tensor, "_version")))
        except RuntimeError:
            return None
    return (versions[0], versions[1], versions[2])


def _validate_atom_index_blocks(inputs: RestraintInputs, n_atoms: int) -> None:
    """Validate every atom index in all three index blocks against ``n_atoms``."""
    for field, tensor in (
        ("distance_atoms", inputs.distance_atoms),
        ("angle_atoms", inputs.angle_atoms),
        ("torsion_atoms", inputs.torsion_atoms),
    ):
        flat = tensor.reshape(-1)
        if flat.numel() == 0:
            continue
        valid = (flat >= 0) & (flat < n_atoms)
        if bool(valid.all().item()):
            continue
        position = int(torch.nonzero(~valid, as_tuple=False)[0].item())
        _raise_invalid_atom_index(
            field,
            tensor,
            position,
            int(flat[position].item()),
            n_atoms=n_atoms,
        )


def validate_atom_indices(inputs: RestraintInputs, n_atoms: int) -> None:
    """Validate that every restraint atom index lies in ``[0, n_atoms)``.

    Successful validations are cached per input container identity, atom count and
    index-tensor mutation version, so repeated calls on a frozen CUDA input container
    avoid per-call host synchronisation. The cache is bounded and retains
    strong references to its entries, so object-id reuse cannot produce stale
    hits and replaced or in-place-mutated tensors are revalidated.

    Args:
        inputs: Frozen restraint input container to validate.
        n_atoms: Number of atoms addressed by the coordinate tensor.

    Raises:
        ValueError: If ``n_atoms`` is negative or an index is negative or at
            least ``n_atoms``; the message names the field, row, column and
            offending index.
    """
    if n_atoms < 0:
        raise ValueError(f"n_atoms must be non-negative, got {n_atoms}")
    tensors = (inputs.distance_atoms, inputs.angle_atoms, inputs.torsion_atoms)
    versions = _index_tensor_versions(tensors)
    cache = backend_cache("restraint_validation")
    key = (id(inputs), n_atoms)
    if versions is not None:
        with cache.locked():
            cached = cache.get(key)
            if cached is not None:
                cached_inputs, cached_tensors, cached_versions = cached
                if (
                    cached_inputs is inputs
                    and cached_versions == versions
                    and cached_tensors[0] is tensors[0]
                    and cached_tensors[1] is tensors[1]
                    and cached_tensors[2] is tensors[2]
                ):
                    return
                del cache[key]
    _validate_atom_index_blocks(inputs, n_atoms)
    if versions is not None:
        with cache.locked():
            cache[key] = (inputs, tensors, versions)


def _validate_value_block(
    values: tuple[tuple[str, Tensor], ...],
    weights: tuple[str, Tensor],
    *,
    expected_rows: int,
    lattice_matrix: Tensor,
) -> None:
    """Validate expected-value and weight tensors using their actual field names."""
    entries = (*values, weights)
    for name, tensor in entries:
        if not isinstance(tensor, Tensor):
            raise ValueError(f"{name} must be a torch.Tensor")
        if tensor.ndim != 1 or int(tensor.shape[0]) != expected_rows:
            raise ValueError(f"{name} must have shape ({expected_rows},)")
        if not tensor.is_floating_point():
            raise ValueError(f"{name} must be a floating-point tensor")
        if tensor.device != lattice_matrix.device:
            raise ValueError(f"{name} must be on the same device as lattice_matrix")


def _reference_restraint_penalties(
    asymmetric_frac_coords: Tensor,
    inputs: RestraintInputs,
    *,
    coords_sample_major: bool = True,
) -> Tensor:
    """Evaluate the weighted restraint penalty with eager PyTorch operations.

    Args:
        asymmetric_frac_coords: Atomic fractional coordinates in sample-major
            ``(n_samples, n_atoms, 3)`` layout when ``coords_sample_major`` is
            true, or atom-major ``(n_atoms, 3, n_samples)`` otherwise.
        inputs: Frozen restraint inputs carrying active-type flags, atom
            indices, expected values, weights and the lattice matrix.
        coords_sample_major: Declares the layout of the supplied coordinates.

    Returns:
        Tensor of weighted penalties with one entry per sample.
    """
    if coords_sample_major:
        coords = asymmetric_frac_coords
    else:
        coords = asymmetric_frac_coords.permute(2, 0, 1).contiguous()
    penalty = torch.zeros(
        (int(coords.shape[0]),), dtype=coords.dtype, device=coords.device
    )
    cart = torch.matmul(coords, inputs.lattice_matrix)
    if RestraintType.DISTANCE in inputs.active_types:
        atom0 = torch.index_select(cart, 1, inputs.distance_atoms[:, 0])
        atom1 = torch.index_select(cart, 1, inputs.distance_atoms[:, 1])
        atomic_distances = torch.sqrt(((atom1 - atom0) ** 2).sum(dim=-1))
        distance_penalty = (
            inputs.distance_weights.unsqueeze(0)
            * (inputs.distances - atomic_distances) ** 2
        )
        penalty = penalty + distance_penalty.sum(dim=-1)
    if RestraintType.ANGLE in inputs.active_types:
        atom0 = torch.index_select(cart, 1, inputs.angle_atoms[:, 0])
        atom1 = torch.index_select(cart, 1, inputs.angle_atoms[:, 1])
        atom2 = torch.index_select(cart, 1, inputs.angle_atoms[:, 2])
        atom3 = torch.index_select(cart, 1, inputs.angle_atoms[:, 3])
        u = atom1 - atom0
        v = atom3 - atom2
        denominator = (u.norm(p=2, dim=-1) * v.norm(p=2, dim=-1)).clamp_min(1e-12)
        atomic_cos_angles = (u * v).sum(dim=-1).div(denominator)
        angle_penalty = (
            inputs.angle_weights.unsqueeze(0)
            * (inputs.cos_angles - atomic_cos_angles) ** 2
        )
        penalty = penalty + angle_penalty.sum(dim=-1)
    if RestraintType.TORSION in inputs.active_types:
        atom0 = torch.index_select(cart, 1, inputs.torsion_atoms[:, 0])
        atom1 = torch.index_select(cart, 1, inputs.torsion_atoms[:, 1])
        atom2 = torch.index_select(cart, 1, inputs.torsion_atoms[:, 2])
        atom3 = torch.index_select(cart, 1, inputs.torsion_atoms[:, 3])
        u1 = atom1 - atom0
        u2 = atom2 - atom1
        u3 = atom3 - atom2
        u1u2 = torch.linalg.cross(u1, u2, dim=-1)
        u2u3 = torch.linalg.cross(u2, u3, dim=-1)
        u1u2n_u2u3n = (u1u2.norm(p=2, dim=-1) * u2u3.norm(p=2, dim=-1)).clamp_min(1e-12)
        sinphi = u2.norm(p=2, dim=-1) * (u1 * u2u3).sum(dim=-1).div(u1u2n_u2u3n)
        cosphi = (u1u2 * u2u3).sum(dim=-1).div(u1u2n_u2u3n)
        torsion_penalty = inputs.torsion_weights.unsqueeze(0) * (
            (inputs.sin_torsions - sinphi) ** 2 + (inputs.cos_torsions - cosphi) ** 2
        )
        penalty = penalty + torsion_penalty.sum(dim=-1)
    return penalty


def get_restraint_penalties(
    asymmetric_frac_coords: Tensor,
    inputs: RestraintInputs,
    *,
    coords_sample_major: bool = True,
    backend: backends.Backend | str | None = None,
    triton_block_s: int = 128,
) -> Tensor:
    """Calculate weighted restraint penalties for the supplied coordinates.

    Empty restraint input containers return a zero vector without converting coordinates
    or resolving a backend. Non-empty inputs dispatch to the fused Triton
    kernel when the capability predicate holds and to the eager reference path
    otherwise; an explicitly requested incapable backend raises
    :class:`~gallop.core.backends.selector.BackendUnavailableError`.

    Args:
        asymmetric_frac_coords: Atomic fractional coordinates in sample-major
            ``(n_samples, n_atoms, 3)`` layout when ``coords_sample_major`` is
            true, or atom-major ``(n_atoms, 3, n_samples)`` otherwise.
        inputs: Frozen restraint input container built once per run.
        coords_sample_major: Declares the layout of the supplied coordinates.
        backend: Explicit backend name or ``None``/``"auto"`` for automatic
            selection.
        triton_block_s: Positive sample-block size for the fused kernel.

    Returns:
        Tensor of weighted penalties with shape ``(n_samples,)``.

    Raises:
        ValueError: If the coordinate layout shape or block size is invalid.
        backends.BackendUnavailableError: If an explicitly requested backend
            cannot handle the input.
    """
    if asymmetric_frac_coords.ndim != 3:
        raise ValueError("restraint coordinates must be a three-dimensional tensor")
    if coords_sample_major:
        if asymmetric_frac_coords.shape[2] != 3:
            raise ValueError(
                "coordinates must have shape (n_samples, n_atoms, 3) for the "
                "sample-major layout"
            )
        n_samples = int(asymmetric_frac_coords.shape[0])
    else:
        if asymmetric_frac_coords.shape[1] != 3:
            raise ValueError(
                "coordinates must have shape (n_atoms, 3, n_samples) for the "
                "atom-major layout"
            )
        n_samples = int(asymmetric_frac_coords.shape[2])
    if not inputs.has_restraints or n_samples == 0:
        return torch.zeros(
            (n_samples,),
            dtype=asymmetric_frac_coords.dtype,
            device=asymmetric_frac_coords.device,
        )
    if triton_block_s <= 0:
        raise ValueError("triton_block_s must be positive")
    reason = backends.restraint_unavailable_reason(
        asymmetric_frac_coords, coords_sample_major=coords_sample_major
    )
    explicit_backend = backends.parse_backend(backend)
    if explicit_backend is None and backend_state.fused_disabled(
        BackendDomain.RESTRAINTS
    ):
        reason = reason or "fused kernels disabled after an earlier failure"
    resolved = backends.resolve_restraint_backend(backend, reason)
    if resolved is backends.Backend.FUSED:
        _triton_impl: Any = None
        try:
            from gallop.core.backends import restraints_triton as _triton_impl
        except Exception as exc:  # triton unavailable, or module broken
            if explicit_backend is backends.Backend.FUSED:
                raise backends.BackendUnavailableError(
                    f"fused restraint backend unavailable: {exc}"
                ) from exc
            if backend_state.mark_fused_disabled(BackendDomain.RESTRAINTS):
                logger.warning(
                    "fused restraint kernels unavailable (%s); using the eager "
                    "reference implementation",
                    exc,
                )
            _triton_impl = None
        if _triton_impl is not None:
            try:
                return cast(
                    Tensor,
                    _triton_impl.calculate_restraint_penalties(
                        asymmetric_frac_coords,
                        inputs,
                        coords_sample_major=coords_sample_major,
                        block_s=triton_block_s,
                    ),
                )
            except _triton_impl.Unsupported as exc:
                if explicit_backend is backends.Backend.FUSED:
                    raise backends.BackendUnavailableError(
                        f"fused restraint backend unavailable: {exc}"
                    ) from exc
            except ValueError:
                # Input container validation failures describe this input, not a broken
                # kernel, so surface them without disabling fused for later calls.
                raise
            except Exception as exc:
                if explicit_backend is backends.Backend.FUSED:
                    raise
                if backend_state.mark_fused_disabled(BackendDomain.RESTRAINTS):
                    logger.warning(
                        "fused restraint kernels failed (%s: %s); using the eager "
                        "reference implementation for the rest of this process",
                        type(exc).__name__,
                        exc,
                    )
    n_atoms = (
        int(asymmetric_frac_coords.shape[1])
        if coords_sample_major
        else int(asymmetric_frac_coords.shape[0])
    )
    validate_atom_indices(inputs, n_atoms)
    return _reference_restraint_penalties(
        asymmetric_frac_coords, inputs, coords_sample_major=coords_sample_major
    )


def fused_disabled() -> bool:
    """Return whether the fused restraint tier has been disabled for this process."""
    return backend_state.fused_disabled(BackendDomain.RESTRAINTS)
