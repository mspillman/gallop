"""
Fast conversion from internal to Cartesian coordinates.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
from torch import Tensor

import gallop.core.backends.selector as backends
import gallop.core.chisqd_inputs as chisqd_inputs
from gallop.core.backends import state as backend_state
from gallop.core.backends.state import BackendDomain

if TYPE_CHECKING:
    from gallop.core.crystal import Crystal

logger = logging.getLogger(__name__)


def modify_D2(tors: Tensor, D2: Tensor, refinable_torsion_indices: Tensor) -> Tensor:
    """
    Modify a base "D2" matrix for use in the NERF approach for
    internal -> Cartesian. See function zm_to_cart for more details.

    Args:
        tors (Tensor): The values of the refinable torsion angles
        D2 (Tensor): The base D2 matrix
        refinable_torsion_indices (Tensor): The indices of the refinable
            torsion angles

    Returns:
        Tensor: A modified D2 matrix including the updated torsion angles
    """
    cos_phi = torch.cos(tors)
    sin_phi = torch.sin(tors)
    new_D2 = D2.clone()
    new_D2[:, :, 1][:, refinable_torsion_indices] = torch.mul(
        D2[:, :, 1][:, refinable_torsion_indices], cos_phi
    )
    new_D2[:, :, 2][:, refinable_torsion_indices] = torch.mul(
        D2[:, :, 2][:, refinable_torsion_indices], sin_phi
    )
    return new_D2


def zm_to_cart(
    torsions: Tensor,
    init_D2: Tensor,
    bond_connect: Tensor,
    angle_connect: Tensor,
    torsion_connect: Tensor,
    refinable_torsion_indices: Tensor,
) -> Tensor:
    """
    This function uses the Natural Extension Reference Frame method to convert
    from internal (Z-matrix) to Cartesian coordinates.
    See https://onlinelibrary.wiley.com/doi/abs/10.1002/jcc.20237 for details.
    The names of the variables used are roughly in line with paper.

    It currently accepts only torsion angles as refinable parameters.

    Args:
        torsions (Tensor): Tensor of refinable torsion angle values
            (generally, this is what is being optimised)
        init_D2 (Tensor): Generated from the original z-matrix. This is
            modified by the refinable torsion angles. D2 is a term used in the
            NeRF ZM->Cart paper.
        bond_connect (Tensor): Tensor containing the indices of directly bonded
            atoms
        angle_connect (Tensor): Tensor containing the indices of atoms involved
            in angles
        torsion_connect (Tensor): Tensor containing the indices of atoms
            involved in torsions
        refinable_torsion_indices (Tensor): Tensor containing the indices of
            refinable torsion angles.

    Returns:
        cart (Tensor): Cartesian coordinates of the atoms given by a Z-matrix
                        description. Shape (n_samples, n_atoms, 3)
    """
    D2 = modify_D2(torsions, init_D2, refinable_torsion_indices)
    cart_list = torch.empty_like(D2)
    cart_list[:, :3, :] = D2[:, :3, :]
    for i in range(3, D2.shape[1]):
        C = cart_list[:, bond_connect[i]]
        B = cart_list[:, angle_connect[i]]
        A = cart_list[:, torsion_connect[i]]
        c_minus_b = C - B
        bc_norm = c_minus_b.norm(p=2, dim=-1, keepdim=True)
        ab = B - A
        if bool((bc_norm < 1e-12).any()):
            logger.warning(
                "Degenerate NeRF geometry at atom %s: zero-length bond vector; "
                "clamping normalisation",
                i + 1,
            )
        bc = c_minus_b.div(bc_norm.clamp_min(1e-12))
        n_1 = torch.cross(ab, bc)
        n_1_norm = n_1.norm(p=2, dim=-1, keepdim=True)
        if bool((n_1_norm < 1e-12).any()):
            logger.warning(
                "Degenerate NeRF geometry at atom %s: collinear bond/angle "
                "vectors; clamping normalisation",
                i + 1,
            )
        n = n_1.div(n_1_norm.clamp_min(1e-12))
        n_bc = torch.cross(n, bc)
        M = torch.stack((bc, n_bc, n), dim=-1)
        cart_list[:, i] = torch.einsum("bij,bj->bi", M, D2[:, i]) + C
    return cart_list


def get_rotation_matrices(rot: Tensor) -> Tensor:
    """
    Get rotation matrices from quaternions using the transposed convention.

    Obtained formulae from here:
    https://uk.mathworks.com/help/robotics/ref/quaternion.rotmat.html

    The returned matrices are deliberately the transpose of the conventional
    quaternion rotation matrix (SciPy's
    ``Rotation.from_quat([x, y, z, w]).as_matrix()`` for quaternion
    ``(w, x, y, z)``). Callers and fused backends rely on this self-consistent
    transpose convention; do not "correct" it without updating all consumers.

    Args:
        rot (Tensor): Unit quaternions of shape ``(n_samples, 4)`` ordered
            ``(w, x, y, z)`` representing the rotation of one z-matrix.

    Returns:
        Tensor: Transposed-convention rotation matrices with shape
            ``(n_samples, 3, 3)``.
    """
    a = rot[:, 0].unsqueeze(1)
    b = rot[:, 1].unsqueeze(1)
    c = rot[:, 2].unsqueeze(1)
    d = rot[:, 3].unsqueeze(1)

    row_1_1 = 1 - 2 * (c**2 + d**2)
    row_1_2 = 2 * (b * c - d * a)
    row_1_3 = 2 * (b * d + c * a)

    row_2_1 = 2 * (b * c + d * a)
    row_2_2 = 1 - 2 * (b**2 + d**2)
    row_2_3 = 2 * (c * d - b * a)

    row_3_1 = 2 * (b * d - c * a)
    row_3_2 = 2 * (c * d + b * a)
    row_3_3 = 1 - 2 * (b**2 + c**2)

    row_1 = torch.cat((row_1_1, row_1_2, row_1_3), dim=1).unsqueeze(2)
    row_2 = torch.cat((row_2_1, row_2_2, row_2_3), dim=1).unsqueeze(2)
    row_3 = torch.cat((row_3_1, row_3_2, row_3_3), dim=1).unsqueeze(2)
    R = torch.cat((row_1, row_2, row_3), dim=2)
    return R


def rotate_and_translate(
    cart_coords: Tensor, R: Tensor, translation: Tensor, lattice_inv_matrix: Tensor
) -> Tensor:
    """
    Given a set of Cartesian coordinates, rotate them, convert them to
    fractional coordinates then translate them.

    Args:
        cart_coords (Tensor): Cartesian coordinates of the atoms, usually
            obtained by a ZM->Cart conversion.
        R (Tensor): Rotation matrices (generally obtained from quaternions
            which are the refinable parameters)
        translation (Tensor): Describes the translation of molecues/fragments
        lattice_inv_matrix (Tensor): Inverse lattice matrix to convert from
            Cartesian to fractional coords

    Returns:
        Tensor: Tensor of shape (nsamples, natoms, 3) containing the
                fractional coordinates of the atoms after rotation and
                translation.
    """
    # Rotate the Cartesian coordinates using rotation matrices, R
    rot_cart = torch.einsum("bjk,bij->bik", R, cart_coords)
    # Convert to fractional coords
    rot_cart = torch.einsum("jk,bij->bik", lattice_inv_matrix, rot_cart)
    # Translate the sites.
    fractional_coords = rot_cart + translation.view(translation.shape[0], 1, 3)
    return fractional_coords


def _get_asymmetric_coords_reference(
    inputs: chisqd_inputs.ChisqdInputs,
) -> Tensor:
    """
    Generate fractional coordinates of all atoms in the asymmetric unit from
    a frozen chisqd input container using the eager reference path. Uses the NERF
    method for converting from internal -> Cartesian coordinates.

    Args:
        inputs: Frozen chisqd input container containing external/internal degrees
            of freedom, per-fragment Z-matrix index blocks, NeRF reference
            tensors, initial rigid coordinates and the inverse lattice matrix.

    Returns:
        Tensor: Fractional coordinates of all atoms in the asymmetric unit with
            shape ``(n_samples, n_atoms, 3)``.

    Raises:
        ValueError: If the input container lacks external or internal coordinates.
    """
    external = inputs.external
    internal = inputs.internal
    if external is None or internal is None:
        raise ValueError("geometry requires external and internal coordinates")
    asymmetric_unit = []
    for i, zm_dof in enumerate(inputs.zmatrices_degrees_of_freedom):
        position = inputs.position[i]
        translation = external[:, position].view(
            external.shape[0], 1, len(position)
        )  # Translations
        if zm_dof >= 7:
            rot_in = external[:, inputs.rotation[i]]  # Quaternions for rotation
            # Ensure quaternions are unit quaterions then convert to matrices
            rot = rot_in.div(rot_in.norm(p=2, dim=-1, keepdim=True))
            R = get_rotation_matrices(rot)

            if zm_dof > 7:
                # Convert flexible ZM to Cartesian coords
                cart_coords = zm_to_cart(
                    internal[:, inputs.torsion[i]],
                    inputs.initial_D2[i],
                    inputs.bond_connection[i],
                    inputs.angle_connection[i],
                    inputs.torsion_connection[i],
                    inputs.torsion_refinable_indices[i],
                )
            else:
                # Rigid body
                cart_coords = cast(Tensor, inputs.init_cart_coords[i])

            fractional_coords = rotate_and_translate(
                cart_coords, R, translation, inputs.lattice_inv
            )
            asymmetric_unit.append(fractional_coords)
        else:
            # Single atoms/ions
            fractional_coords = translation
            asymmetric_unit.append(fractional_coords)

    # Collect all atoms in asymmetric unit
    asymmetric_frac_coords = torch.cat(asymmetric_unit, dim=1)
    return asymmetric_frac_coords


def get_asymmetric_coords_from_numpy(
    crystal: Crystal,
    external: np.ndarray | torch.Tensor,
    internal: np.ndarray | torch.Tensor,
    n_samples: int | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
    verbose: bool = True,
    backend: str | backends.Backend | None = None,
    triton_block_s: int = 128,
) -> np.ndarray:
    """
    Convenience function used mostly for saving a CIF at the end of a run.

    Args:
        crystal: crystal object carrying Z-matrices and refinement topology.
        external: External degrees of freedom.
        internal: Internal degrees of freedom.
        n_samples: Number of samples; ``None`` uses a single set of coordinates.
        device: Target device, or ``None`` to auto-select available hardware.
        dtype: Working floating-point dtype. Defaults to ``torch.float32``.
        verbose: Whether to emit informational reflection-selection log messages.
        backend: Geometry backend name or ``None`` for automatic selection.
        triton_block_s: Positive block size for the fused Triton kernel.

    Returns:
        Fractional coordinates of the asymmetric unit as a NumPy array.
    """
    if n_samples is None:
        n_samples = 1

    inputs = chisqd_inputs.build_chisqd_inputs(
        crystal,
        external=external,
        internal=internal,
        n_samples=n_samples,
        device=device,
        dtype=dtype,
        verbose=verbose,
        requires_grad=False,
    )
    if inputs.external is None or inputs.internal is None:
        raise ValueError("geometry requires external and internal coordinates")
    asymmetric_frac_coords = asymmetric_coords(
        inputs,
        backend=backend,
        triton_block_s=triton_block_s,
    )
    return asymmetric_frac_coords.detach().cpu().numpy()


# ---------------------------------------------------------------------------
# Fused Triton implementation of the ZM -> Cartesian chain. The kernels live in
# gallop.core.backends.zmchain_triton.py; this dispatcher selects them when the
# capability predicate holds and falls back to the reference implementation
# otherwise. Configuration arrives explicitly through backend and
# triton_block_s; an explicit incapable backend raises BackendUnavailableError.
# Process-global failure/fallback state is held in core/backends/state.py.
# ---------------------------------------------------------------------------


def asymmetric_coords(
    inputs: chisqd_inputs.ChisqdInputs,
    *,
    atom_major: bool = False,
    backend: str | backends.Backend | None = None,
    triton_block_s: int = 128,
) -> Tensor:
    """Generate fractional coordinates of the asymmetric unit.

    Dispatches to fused Triton kernels when the capability predicate holds and
    to the eager PyTorch implementation otherwise (non-CUDA device, non-float32
    dtype, torsion shadowing, or refinable torsions on the first three atoms of a
    fragment). An explicit backend requests one tier: an incapable explicit
    fused request raises BackendUnavailableError naming the unmet condition,
    while automatic selection falls back to the reference.

    Args:
        inputs: Frozen chisqd input container containing coordinates and fragment
            topology tensors.
        atom_major: When ``True`` returns coordinates in the internal
            ``(n_atoms, 3, n_samples)`` layout; the reference fallback performs
            the permutation so the layout contract is uniform across tiers.
            Defaults to the canonical sample-major
            ``(n_samples, n_atoms, 3)`` layout.
        backend: Explicit backend name or ``None``/``"auto"`` for automatic
            selection.
        triton_block_s: Positive block size for the fused Triton kernel.

    Returns:
        Tensor of fractional coordinates in the requested layout.

    Raises:
        ValueError: If the input container lacks coordinates or the block size is not
            positive.
        backends.BackendUnavailableError: If an explicitly requested backend
            cannot handle the input.
    """
    external = inputs.external
    internal = inputs.internal
    if external is None or internal is None:
        raise ValueError("geometry requires external and internal coordinates")
    if triton_block_s <= 0:
        raise ValueError("triton_block_s must be positive")
    reason = backends.chain_unavailable_reason(inputs)
    explicit_backend = backends.parse_backend(backend)
    resolved = backends.resolve_chain_capability(
        backend,
        reason,
        fused_disabled=backend_state.fused_disabled(BackendDomain.GEOMETRY),
    )
    use_triton = resolved is backends.Backend.FUSED
    if use_triton:
        _triton_impl: Any = None
        try:
            from gallop.core.backends import zmchain_triton as _triton_impl
        except Exception as _exc:  # triton unavailable, or module broken
            if explicit_backend is backends.Backend.FUSED:
                raise backends.BackendUnavailableError(
                    f"fused ZM->Cart backend unavailable: {_exc}"
                ) from _exc
            if backend_state.mark_fused_disabled(BackendDomain.GEOMETRY):
                logger.warning(
                    "fused Triton kernels unavailable (%s); using the reference implementation",
                    _exc,
                )
            _triton_impl = None
        if _triton_impl is not None:
            try:
                return cast(
                    Tensor,
                    _triton_impl.get_asymmetric_coords(
                        external,
                        internal,
                        list(inputs.position),
                        list(inputs.rotation),
                        list(inputs.torsion),
                        list(inputs.initial_D2),
                        list(inputs.zmatrices_degrees_of_freedom),
                        list(inputs.bond_connection),
                        list(inputs.angle_connection),
                        list(inputs.torsion_connection),
                        list(inputs.torsion_refinable_indices),
                        inputs.lattice_inv,
                        list(inputs.init_cart_coords),
                        atom_major=atom_major,
                        block_s=triton_block_s,
                    ),
                )
            except _triton_impl.Unsupported as _exc:
                if explicit_backend is backends.Backend.FUSED:
                    raise backends.BackendUnavailableError(
                        f"fused ZM->Cart backend unavailable: {_exc}"
                    ) from _exc
                # Automatic selection falls through to the reference path.
            except Exception as _exc:
                if explicit_backend is backends.Backend.FUSED:
                    raise
                if backend_state.mark_fused_disabled(BackendDomain.GEOMETRY):
                    logger.warning(
                        "fused Triton ZM->Cart kernels failed (%s: %s); "
                        "using the reference implementation for the rest of this process",
                        type(_exc).__name__,
                        _exc,
                    )

    result = _get_asymmetric_coords_reference(inputs)
    if atom_major:
        return result.permute(1, 2, 0).contiguous()
    return result


def fused_disabled() -> bool:
    """Return whether the fused geometry tier has been disabled in this process."""
    return backend_state.fused_disabled(BackendDomain.GEOMETRY)
