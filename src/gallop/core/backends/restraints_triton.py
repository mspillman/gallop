"""Fused Triton kernels for distance, angle and torsion restraint penalties.

The forward kernel evaluates all active restraint terms for a block of samples
in one launch and writes the per-sample weighted penalty. The backward kernel
evaluates the analytic coordinate gradients for arbitrary per-sample upstream
gradients and accumulates them into an atom-major gradient buffer. Atom-major
coordinates ``(n_atoms, 3, n_samples)`` are the kernel-native layout; sample-
major inputs are made contiguous once on entry by the wrapper.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

import torch
import triton

from gallop.core.backends.restraints_triton_kernels import (
    _restraint_backward_kernel,
    _restraint_forward_kernel,
)
from gallop.core.restraints import validate_atom_indices

if TYPE_CHECKING:
    from gallop.core.restraints import RestraintInputs


class Unsupported(Exception):
    """Raised when the fused restraint path cannot handle the given inputs."""


class _RestraintPenaltyTriton(torch.autograd.Function):
    """Autograd wrapper around the fused forward and backward kernels."""

    @staticmethod
    def forward(
        ctx: Any,
        coords: torch.Tensor,
        lattice: torch.Tensor,
        distance_atoms: torch.Tensor,
        distances: torch.Tensor,
        distance_weights: torch.Tensor,
        angle_atoms: torch.Tensor,
        cos_angles: torch.Tensor,
        angle_weights: torch.Tensor,
        torsion_atoms: torch.Tensor,
        sin_torsions: torch.Tensor,
        cos_torsions: torch.Tensor,
        torsion_weights: torch.Tensor,
        block_s: int,
    ) -> torch.Tensor:
        """Run the fused forward kernel and save static and coordinate tensors."""
        n_samples = int(coords.shape[2])
        out = torch.empty((n_samples,), dtype=torch.float32, device=coords.device)
        block = int(block_s)
        ctx.block_s = block
        grid = (triton.cdiv(n_samples, block),)
        _restraint_forward_kernel[grid](
            coords,
            lattice,
            distance_atoms,
            distances,
            distance_weights,
            angle_atoms,
            cos_angles,
            angle_weights,
            torsion_atoms,
            sin_torsions,
            cos_torsions,
            torsion_weights,
            out,
            n_samples,
            int(distance_atoms.shape[0]),
            int(angle_atoms.shape[0]),
            int(torsion_atoms.shape[0]),
            BLOCK_S=block,
        )
        ctx.save_for_backward(
            coords,
            lattice,
            distance_atoms,
            distances,
            distance_weights,
            angle_atoms,
            cos_angles,
            angle_weights,
            torsion_atoms,
            sin_torsions,
            cos_torsions,
            torsion_weights,
        )
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:
        """Run the fused backward kernel and return coordinate gradients."""
        (
            coords,
            lattice,
            distance_atoms,
            distances,
            distance_weights,
            angle_atoms,
            cos_angles,
            angle_weights,
            torsion_atoms,
            sin_torsions,
            cos_torsions,
            torsion_weights,
        ) = ctx.saved_tensors
        n_samples = int(coords.shape[2])
        grad_coords = torch.zeros_like(coords)
        block = int(ctx.block_s)
        grid = (triton.cdiv(n_samples, block),)
        _restraint_backward_kernel[grid](
            coords,
            lattice,
            distance_atoms,
            distances,
            distance_weights,
            angle_atoms,
            cos_angles,
            angle_weights,
            torsion_atoms,
            sin_torsions,
            cos_torsions,
            torsion_weights,
            grad_out.contiguous(),
            grad_coords,
            n_samples,
            int(distance_atoms.shape[0]),
            int(angle_atoms.shape[0]),
            int(torsion_atoms.shape[0]),
            BLOCK_S=block,
        )
        return (grad_coords,) + (None,) * 12


def _validate_static_inputs(coords: torch.Tensor, inputs: RestraintInputs) -> None:
    """Validate static input container tensors and atom indices before a kernel launch.

    Static tensors are normalised to contiguous row-major storage by the
    caller before launch because the kernels index them with flat offsets.

    Args:
        coords: Atom-major coordinate tensor of shape
            ``(n_atoms, 3, n_samples)``.
        inputs: Frozen restraint input container.

    Raises:
        Unsupported: If static tensors do not match the coordinate device or
            float32 contract.
        ValueError: If any restraint atom index lies outside ``[0, n_atoms)``.
    """
    static_tensors = (
        inputs.lattice_matrix,
        inputs.distances,
        inputs.distance_weights,
        inputs.cos_angles,
        inputs.angle_weights,
        inputs.sin_torsions,
        inputs.cos_torsions,
        inputs.torsion_weights,
    )
    for tensor in static_tensors:
        if tensor.device != coords.device:
            raise Unsupported("restraint tensors are not on the coordinate device")
        if tensor.dtype != torch.float32:
            raise Unsupported(f"restraint tensor dtype {tensor.dtype} is not float32")
    for tensor in (
        inputs.distance_atoms,
        inputs.angle_atoms,
        inputs.torsion_atoms,
    ):
        if tensor.device != coords.device:
            raise Unsupported("restraint atom indices are not on the coordinate device")
    validate_atom_indices(inputs, int(coords.shape[0]))


def _contiguous_static_tensors(inputs: RestraintInputs) -> tuple[torch.Tensor, ...]:
    """Return the static input container tensors in kernel argument order as contiguous views.

    The kernels read static tensors through flat offsets, so non-contiguous
    views must be copied first. ``Tensor.contiguous`` returns the original
    tensor without copying when it is already contiguous.
    """
    return (
        inputs.lattice_matrix.contiguous(),
        inputs.distance_atoms.contiguous(),
        inputs.distances.contiguous(),
        inputs.distance_weights.contiguous(),
        inputs.angle_atoms.contiguous(),
        inputs.cos_angles.contiguous(),
        inputs.angle_weights.contiguous(),
        inputs.torsion_atoms.contiguous(),
        inputs.sin_torsions.contiguous(),
        inputs.cos_torsions.contiguous(),
        inputs.torsion_weights.contiguous(),
    )


def calculate_restraint_penalties(
    asymmetric_frac_coords: torch.Tensor,
    inputs: RestraintInputs,
    *,
    coords_sample_major: bool = True,
    block_s: int = 128,
) -> torch.Tensor:
    """Calculate weighted restraint penalties with the fused Triton kernel pair.

    Args:
        asymmetric_frac_coords: Atomic fractional coordinates in either the
            canonical sample-major ``(n_samples, n_atoms, 3)`` layout or the
            atom-major ``(n_atoms, 3, n_samples)`` layout declared by
            ``coords_sample_major``.
        inputs: Frozen restraint input container.
        coords_sample_major: Declares the layout of the supplied coordinates.
        block_s: Positive sample-block size for both kernels.

    Returns:
        Tensor of weighted penalties with one entry per sample.

    Raises:
        Unsupported: If the coordinates or static tensors violate the fused
            CUDA float32 contract.
    """
    if not torch.is_tensor(asymmetric_frac_coords):
        raise Unsupported("not a tensor")
    if asymmetric_frac_coords.ndim != 3:
        raise Unsupported("coordinates must be a three-dimensional tensor")
    block = int(block_s)
    if block <= 0:
        raise Unsupported("block size must be positive")
    if block & (block - 1):
        raise Unsupported("block size must be a power of two")
    if coords_sample_major:
        if asymmetric_frac_coords.shape[2] != 3:
            raise Unsupported("coords must be (n_samples, n_atoms, 3)")
        coords_am = asymmetric_frac_coords.permute(1, 2, 0).contiguous()
    else:
        if asymmetric_frac_coords.shape[1] != 3:
            raise Unsupported("coords must be (n_atoms, 3, n_samples)")
        coords_am = asymmetric_frac_coords.contiguous()
    _validate_static_inputs(coords_am, inputs)
    if not asymmetric_frac_coords.is_cuda:
        raise Unsupported("not a CUDA tensor")
    if asymmetric_frac_coords.dtype != torch.float32:
        raise Unsupported(f"dtype {asymmetric_frac_coords.dtype} is not supported")
    if coords_am.shape[2] == 0:
        return torch.zeros(
            (0,), dtype=torch.float32, device=asymmetric_frac_coords.device
        )
    (
        lattice_matrix,
        distance_atoms,
        distances,
        distance_weights,
        angle_atoms,
        cos_angles,
        angle_weights,
        torsion_atoms,
        sin_torsions,
        cos_torsions,
        torsion_weights,
    ) = _contiguous_static_tensors(inputs)
    return cast(Callable[..., torch.Tensor], _RestraintPenaltyTriton.apply)(
        coords_am,
        lattice_matrix,
        distance_atoms,
        distances,
        distance_weights,
        angle_atoms,
        cos_angles,
        angle_weights,
        torsion_atoms,
        sin_torsions,
        cos_torsions,
        torsion_weights,
        block,
    )
