"""Backend capability predicates and explicit-backend errors for GALLOP.

The fused Triton paths are capability-gated rather than exception-driven at the
public dispatcher boundary. These predicates are pure checks of tensor
properties and topology; they do not import Triton and are testable without a
GPU by replacing `_is_cuda`.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

import torch


class Backend(StrEnum):
    """Computation backend selected for a numerical domain."""

    FUSED = "fused"
    COMPILE = "compile"
    REFERENCE = "reference"


class BackendUnavailableError(ValueError):
    """Raised when an explicitly requested backend cannot handle the input."""


def _is_cuda(tensor: torch.Tensor) -> bool:
    """Return whether a tensor is on a CUDA device (indirection for CPU tests)."""
    return bool(tensor.is_cuda)


def is_cuda_tensor(tensor: torch.Tensor) -> bool:
    """Return whether a tensor is on a CUDA device via the capability test seam."""
    return _is_cuda(tensor)


def parse_backend(value: str | Backend | None) -> Backend | None:
    """Parse an explicit backend name; None or 'auto' requests automatic selection."""
    if value is None or value == "auto":
        return None
    if isinstance(value, Backend):
        return value
    try:
        return Backend(value)
    except ValueError as exc:
        names = ", ".join(item.value for item in Backend)
        raise ValueError(f"unknown backend {value!r}; choose {names} or auto") from exc


def resolve_chain_backend(
    requested: str | Backend | None,
    unavailable_reason: str | None,
    *,
    fused_available: bool = True,
) -> Backend:
    """Resolve a ZM-to-Cart backend from an explicit request or automatic selection."""
    explicit = parse_backend(requested)
    if explicit is Backend.COMPILE:
        raise BackendUnavailableError(
            "compile backend is not available for ZM->Cart geometry"
        )
    if explicit is Backend.FUSED:
        if unavailable_reason is not None:
            raise BackendUnavailableError(
                f"fused ZM->Cart backend unavailable: {unavailable_reason}"
            )
        if not fused_available:
            raise BackendUnavailableError(
                "fused ZM->Cart backend unavailable: Triton kernels are not available"
            )
        return Backend.FUSED
    if explicit is Backend.REFERENCE:
        return Backend.REFERENCE
    if unavailable_reason is None and fused_available:
        return Backend.FUSED
    return Backend.REFERENCE


def resolve_intensity_backend(
    requested: str | Backend | None,
    fused_unavailable_reason: str | None,
    compile_unavailable_reason: str | None,
    *,
    fused_available: bool = True,
    compile_available: bool = True,
    is_cuda: bool = False,
) -> Backend:
    """Resolve an intensity backend over the fused, compile and reference tiers.

    Explicit requests are validated against the capability reasons for that
    tier. Automatic selection tries fused, then compile, then reference. The
    compile tier is only selected automatically for CUDA inputs. On the
    packaged Famotidine example (tests/baselines/compile_vs_reference.json) CPU
    warm compile is roughly an order of magnitude faster than the eager
    reference (~8-13x depending on the run), but the first compiled call costs
    several seconds (~6 s), a break-even of a few hundred calls (~200-260)
    against ~50,000 intensity calls in a default run; automatic CPU
    compilation would impose that multi-second first call and a C++/Inductor
    toolchain dependency on every CPU install and single-call use, so explicit
    ``compile`` requests remain the route for long CPU runs. On non-Triton CUDA
    the measured warm compile/reference ratio is ~0.35 and automatic selection
    uses the compiled tier when the fused tier is unavailable.
    """
    explicit = parse_backend(requested)
    if explicit is Backend.FUSED:
        if fused_unavailable_reason is not None:
            raise BackendUnavailableError(
                f"fused intensity backend unavailable: {fused_unavailable_reason}"
            )
        if not fused_available:
            raise BackendUnavailableError(
                "fused intensity backend unavailable: Triton kernels are not available"
            )
        return Backend.FUSED
    if explicit is Backend.COMPILE:
        if compile_unavailable_reason is not None:
            raise BackendUnavailableError(
                f"compile intensity backend unavailable: {compile_unavailable_reason}"
            )
        if not compile_available:
            raise BackendUnavailableError(
                "compile intensity backend unavailable: compilation is disabled"
            )
        return Backend.COMPILE
    if explicit is Backend.REFERENCE:
        return Backend.REFERENCE
    if fused_unavailable_reason is None and fused_available:
        return Backend.FUSED
    if is_cuda and compile_unavailable_reason is None and compile_available:
        return Backend.COMPILE
    return Backend.REFERENCE


BackendChoice = Backend | Literal["auto"]


def resolve_restraint_backend(
    requested: str | Backend | None,
    unavailable_reason: str | None,
    *,
    fused_available: bool = True,
) -> Backend:
    """Resolve a restraint-penalty backend from an explicit request or automatic selection."""
    explicit = parse_backend(requested)
    if explicit is Backend.COMPILE:
        raise BackendUnavailableError(
            "compile backend is not available for restraint penalties"
        )
    if explicit is Backend.FUSED:
        if unavailable_reason is not None:
            raise BackendUnavailableError(
                f"fused restraint backend unavailable: {unavailable_reason}"
            )
        if not fused_available:
            raise BackendUnavailableError(
                "fused restraint backend unavailable: Triton kernels are not available"
            )
        return Backend.FUSED
    if explicit is Backend.REFERENCE:
        return Backend.REFERENCE
    if unavailable_reason is None and fused_available:
        return Backend.FUSED
    return Backend.REFERENCE


def restraint_unavailable_reason(
    asymmetric_frac_coords: torch.Tensor,
    coords_sample_major: bool = True,
) -> str | None:
    """Return why the fused restraint path cannot handle this input, or None if capable."""
    if not torch.is_tensor(asymmetric_frac_coords) or not _is_cuda(
        asymmetric_frac_coords
    ):
        return "coordinates are not on CUDA"
    if asymmetric_frac_coords.dtype != torch.float32:
        return f"dtype {asymmetric_frac_coords.dtype} is not float32"
    if asymmetric_frac_coords.ndim != 3:
        return "coordinates must be a three-dimensional tensor"
    if coords_sample_major:
        if asymmetric_frac_coords.shape[2] != 3:
            return "coords must be (n_samples, n_atoms, 3)"
    else:
        if asymmetric_frac_coords.shape[1] != 3:
            return "coords must be (n_atoms, 3, n_samples)"
    return None


def restraint_capable(
    asymmetric_frac_coords: torch.Tensor,
    coords_sample_major: bool = True,
) -> bool:
    """Return whether the fused restraint path can handle the supplied input."""
    return (
        restraint_unavailable_reason(
            asymmetric_frac_coords, coords_sample_major=coords_sample_major
        )
        is None
    )


def chain_unavailable_reason(
    external: torch.Tensor,
    internal: torch.Tensor,
    position: list[torch.Tensor],
    rotation: list[torch.Tensor],
    torsion: list[torch.Tensor],
    initial_D2: list[torch.Tensor],
    zmatrices_degrees_of_freedom: list[int],
    bond_connection: list[torch.Tensor],
    angle_connection: list[torch.Tensor],
    torsion_connection: list[torch.Tensor],
    torsion_refinable_indices: list[torch.Tensor],
    lattice_inv_matrix: torch.Tensor,
    init_cart_coords: list[torch.Tensor | None],
    atom_major: bool = False,
) -> str | None:
    """Return why the fused ZM->Cart path cannot handle this input, or None if capable."""
    del bond_connection, angle_connection
    del torsion_connection, lattice_inv_matrix, init_cart_coords, atom_major
    if not torch.is_tensor(external) or not _is_cuda(external):
        return "external tensor is not on CUDA"
    if external.dtype != torch.float32:
        return f"dtype {external.dtype} is not float32"
    if not torch.is_tensor(internal):
        return "internal DoF tensor is missing"
    if not _is_cuda(internal):
        return "internal tensor is not on CUDA"
    if internal.dtype != torch.float32:
        return f"internal dtype {internal.dtype} is not float32"
    if internal.ndim != 2 or internal.shape[0] != external.shape[0]:
        return "external/internal sample count mismatch"
    if (
        len(position) != len(zmatrices_degrees_of_freedom)
        or len(rotation) != len(zmatrices_degrees_of_freedom)
        or len(torsion) != len(zmatrices_degrees_of_freedom)
    ):
        return "fragment index block count mismatch"
    flexible = [i for i, dof in enumerate(zmatrices_degrees_of_freedom) if dof > 7]
    total_tors = sum(int(torsion_refinable_indices[i].numel()) for i in flexible)
    if int(internal.shape[1]) != total_tors:
        return (
            f"internal width {int(internal.shape[1])} != {total_tors} "
            "(torsion shadowing?)"
        )
    for i in flexible:
        d2 = initial_D2[i]
        if not torch.is_tensor(d2) or d2.ndim != 3 or d2.shape[2] != 3:
            return "unexpected initial_D2 shape"
        if d2.shape[0] != external.shape[0]:
            return "initial_D2 sample count mismatch"
        if d2.shape[0] > 1:
            for row in {d2.shape[0] // 2, d2.shape[0] - 1}:
                if not torch.equal(d2[row], d2[0]):
                    return "initial_D2 is not sample-invariant"
        refs = torsion_refinable_indices[i].reshape(-1)
        if refs.numel() and bool((refs < 3).any().item()):
            return "refinable torsion defined on one of the first 3 atoms"
        if d2.shape[1] < 4:
            return "fragment too small for the fused path"
    return None


def chain_capable(
    external: torch.Tensor,
    internal: torch.Tensor,
    position: list[torch.Tensor],
    rotation: list[torch.Tensor],
    torsion: list[torch.Tensor],
    initial_D2: list[torch.Tensor],
    zmatrices_degrees_of_freedom: list[int],
    bond_connection: list[torch.Tensor],
    angle_connection: list[torch.Tensor],
    torsion_connection: list[torch.Tensor],
    torsion_refinable_indices: list[torch.Tensor],
    lattice_inv_matrix: torch.Tensor,
    init_cart_coords: list[torch.Tensor | None],
    atom_major: bool = False,
) -> bool:
    """Return whether the fused ZM->Cart path can handle the supplied input."""
    return (
        chain_unavailable_reason(
            external,
            internal,
            position,
            rotation,
            torsion,
            initial_D2,
            zmatrices_degrees_of_freedom,
            bond_connection,
            angle_connection,
            torsion_connection,
            torsion_refinable_indices,
            lattice_inv_matrix,
            init_cart_coords,
            atom_major=atom_major,
        )
        is None
    )


def intensities_unavailable_reason(
    asymmetric_frac_coords: torch.Tensor,
    hkl: torch.Tensor,
    intensity_calc_prefix_fs: torch.Tensor | None,
    affine_matrices: torch.Tensor | None,
    coords_sample_major: bool = True,
) -> str | None:
    """Return why the fused intensity path cannot handle this input, or None if capable."""
    if intensity_calc_prefix_fs is None or affine_matrices is None:
        return (
            "the kernel needs the full-cell scattering prefix and the affine matrices"
        )
    if not torch.is_tensor(asymmetric_frac_coords) or not _is_cuda(
        asymmetric_frac_coords
    ):
        return "coordinates are not on CUDA"
    if asymmetric_frac_coords.dtype != torch.float32:
        return f"dtype {asymmetric_frac_coords.dtype} is not float32"
    if asymmetric_frac_coords.ndim != 3:
        return "coordinates must be a three-dimensional tensor"
    if coords_sample_major:
        if asymmetric_frac_coords.shape[2] != 3:
            return "coords must be (n_samples, n_atoms, 3)"
        n_atoms = asymmetric_frac_coords.shape[1]
    else:
        if asymmetric_frac_coords.shape[1] != 3:
            return "coords must be (n_atoms, 3, n_samples)"
        n_atoms = asymmetric_frac_coords.shape[0]
    if not torch.is_tensor(hkl) or hkl.ndim != 2 or hkl.shape[0] != 3:
        return "hkl must be (3, n_refl)"
    if hkl.dtype != torch.float32:
        return f"hkl dtype {hkl.dtype} is not float32"
    if not _is_cuda(hkl):
        return "hkl is not on CUDA"
    if not torch.is_tensor(intensity_calc_prefix_fs) or not _is_cuda(
        intensity_calc_prefix_fs
    ):
        return "full-cell prefix is not on CUDA"
    if intensity_calc_prefix_fs.dtype != torch.float32:
        return f"full-cell prefix dtype {intensity_calc_prefix_fs.dtype} is not float32"
    if intensity_calc_prefix_fs.ndim != 2:
        return "full-cell prefix must be (n_refl, n_cell)"
    if not torch.is_tensor(affine_matrices) or not _is_cuda(affine_matrices):
        return "affine matrices are not on CUDA"
    if affine_matrices.dtype != torch.float32:
        return f"affine matrix dtype {affine_matrices.dtype} is not float32"
    if affine_matrices.ndim != 3 or affine_matrices.shape[1:] != (4, 4):
        return "affine matrices must be (n_symops, 4, 4)"
    n_cell = affine_matrices.shape[0] * n_atoms
    if intensity_calc_prefix_fs.shape[1] != n_cell:
        return "full-cell prefix does not match n_symops * n_atoms"
    return None


def intensities_capable(
    asymmetric_frac_coords: torch.Tensor,
    hkl: torch.Tensor,
    intensity_calc_prefix_fs: torch.Tensor | None,
    affine_matrices: torch.Tensor | None,
    coords_sample_major: bool = True,
) -> bool:
    """Return whether the fused intensity path can handle the supplied input."""
    return (
        intensities_unavailable_reason(
            asymmetric_frac_coords,
            hkl,
            intensity_calc_prefix_fs,
            affine_matrices,
            coords_sample_major=coords_sample_major,
        )
        is None
    )


def compile_unavailable_reason(allow_compile: bool = True) -> str | None:
    """Return why the compile intensity tier cannot handle this request, or None if capable.

    Capability is device-agnostic because explicit ``compile`` requests work on
    CPU and CUDA; automatic selection additionally requires CUDA input in
    :func:`resolve_intensity_backend` because CPU compilation costs seconds on
    the first call and depends on the C++/Inductor toolchain.
    """
    if not allow_compile:
        return "compilation is disabled"
    return None


def compile_capable(allow_compile: bool = True) -> bool:
    """Return whether the compile intensity tier can handle the supplied request."""
    return compile_unavailable_reason(allow_compile=allow_compile) is None
