"""Backend capability predicates and explicit-backend errors for GALLOP.

The fused Triton paths are capability-gated rather than exception-driven at the
public dispatcher boundary. These predicates are pure checks of tensor
properties and topology; they do not import Triton and are testable without a
GPU by replacing `_is_cuda`.
"""

from __future__ import annotations

import importlib.util
from enum import StrEnum
from typing import TYPE_CHECKING, Literal

import torch

from gallop.core.backends.cache import backend_cache

if TYPE_CHECKING:
    from gallop.core.chisqd_inputs import ChisqdInputs


class Backend(StrEnum):
    """Computation backend selected for a numerical domain."""

    FUSED = "fused"
    COMPILE = "compile"
    REFERENCE = "reference"


class BackendUnavailableError(ValueError):
    """Raised when an explicitly requested backend cannot handle the input."""


TRITON_UNAVAILABLE_REASON = "Triton kernels are not available"
FUSED_DISABLED_REASON = "fused kernels disabled after an earlier failure"


def _is_cuda(tensor: torch.Tensor) -> bool:
    """Return whether a tensor is on a CUDA device (indirection for CPU tests)."""
    return bool(tensor.is_cuda)


def is_cuda_tensor(tensor: torch.Tensor) -> bool:
    """Return whether a tensor is on a CUDA device via the capability test seam."""
    return _is_cuda(tensor)


def triton_available() -> bool:
    """Return whether a Triton package can be imported in this environment."""
    return importlib.util.find_spec("triton") is not None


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


def _resolve_explicit_tier(
    explicit: Backend,
    *,
    fused_label: str,
    unavailable_reason: str | None,
    fused_available: bool,
    compile_label: str | None = None,
    compile_unavailable_reason: str | None = None,
    compile_available: bool = True,
    compile_forbidden_reason: str | None = None,
) -> Backend | None:
    """Validate one explicit backend tier and return it, or None for a non-explicit tier.

    Each resolver passes its domain labels so existing error wording remains
    stable while the capability and availability checks are shared.
    """
    if explicit is Backend.REFERENCE:
        return Backend.REFERENCE
    if explicit is Backend.FUSED:
        if unavailable_reason is not None:
            raise BackendUnavailableError(
                f"{fused_label} unavailable: {unavailable_reason}"
            )
        if not fused_available:
            raise BackendUnavailableError(
                f"{fused_label} unavailable: Triton kernels are not available"
            )
        return Backend.FUSED
    if explicit is Backend.COMPILE:
        if compile_forbidden_reason is not None:
            raise BackendUnavailableError(compile_forbidden_reason)
        assert compile_label is not None
        if compile_unavailable_reason is not None:
            raise BackendUnavailableError(
                f"{compile_label} unavailable: {compile_unavailable_reason}"
            )
        if not compile_available:
            raise BackendUnavailableError(
                f"{compile_label} unavailable: compilation is disabled"
            )
        return Backend.COMPILE
    return None


def resolve_chain_backend(
    requested: str | Backend | None,
    unavailable_reason: str | None,
    *,
    fused_available: bool = True,
) -> Backend:
    """Resolve a ZM-to-Cart backend from an explicit request or automatic selection."""
    explicit = parse_backend(requested)
    if explicit is not None:
        resolved = _resolve_explicit_tier(
            explicit,
            fused_label="fused ZM->Cart backend",
            unavailable_reason=unavailable_reason,
            fused_available=fused_available,
            compile_forbidden_reason=(
                "compile backend is not available for ZM->Cart geometry"
            ),
        )
        assert resolved is not None
        return resolved
    if unavailable_reason is None and fused_available:
        return Backend.FUSED
    return Backend.REFERENCE


def resolve_chain_capability(
    requested: str | Backend | None,
    unavailable_reason: str | None,
    *,
    fused_disabled: bool = False,
) -> Backend:
    """Resolve a ZM-to-Cart backend from input, Triton and runtime-disable capabilities.

    Automatic selection requires an input capable of the fused path, an importable
    Triton package and no earlier runtime disable. Explicit requests use the same
    Triton availability fact; ``fused_disabled`` only suppresses automatic
    selection so an explicit fused request still reports its unavailable
    condition or attempts the kernel.
    """
    installed = triton_available()
    explicit = parse_backend(requested)
    reason = unavailable_reason
    if explicit is None and reason is None:
        if not installed:
            reason = TRITON_UNAVAILABLE_REASON
        elif fused_disabled:
            reason = FUSED_DISABLED_REASON
    return resolve_chain_backend(requested, reason, fused_available=installed)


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
    compile tier is only selected automatically for CUDA inputs; on CPU the
    first compiled call cost and toolchain requirement make eager execution
    the default, while explicit ``compile`` requests remain available for long
    CPU runs. Measured first-call, break-even and warm speedups are recorded
    in ``tests/baselines/compile_vs_reference.json``.
    """
    explicit = parse_backend(requested)
    if explicit is not None:
        resolved = _resolve_explicit_tier(
            explicit,
            fused_label="fused intensity backend",
            unavailable_reason=fused_unavailable_reason,
            fused_available=fused_available,
            compile_label="compile intensity backend",
            compile_unavailable_reason=compile_unavailable_reason,
            compile_available=compile_available,
        )
        assert resolved is not None
        return resolved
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
    if explicit is not None:
        resolved = _resolve_explicit_tier(
            explicit,
            fused_label="fused restraint backend",
            unavailable_reason=unavailable_reason,
            fused_available=fused_available,
            compile_forbidden_reason=(
                "compile backend is not available for restraint penalties"
            ),
        )
        assert resolved is not None
        return resolved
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


def _sample_invariant(tensor: torch.Tensor) -> bool:
    """Return whether every sample row of ``tensor`` equals its first row."""
    if tensor.shape[0] <= 1:
        return True
    return bool(torch.equal(tensor, tensor[:1].expand_as(tensor)))


def chain_unavailable_reason(inputs: ChisqdInputs) -> str | None:
    """Return why the fused ZM->Cart path cannot handle this input, or None if capable.

    Static topology and sample-invariance checks are cached per input container
    within the active run scope so the hot forward loop does not repeat device
    comparisons and host synchronisations on unchanged inputs.
    """
    cache = backend_cache("capability")
    external = inputs.external
    internal = inputs.internal
    key = (
        "chain",
        id(_is_cuda),
        id(external),
        tuple(external.shape) if isinstance(external, torch.Tensor) else None,
        str(external.dtype) if isinstance(external, torch.Tensor) else None,
        str(external.device) if isinstance(external, torch.Tensor) else None,
        tuple(internal.shape) if isinstance(internal, torch.Tensor) else None,
        str(internal.dtype) if isinstance(internal, torch.Tensor) else None,
        str(internal.device) if isinstance(internal, torch.Tensor) else None,
        bool(internal.requires_grad) if isinstance(internal, torch.Tensor) else None,
        tuple(id(tensor) for tensor in inputs.position),
        tuple(id(tensor) for tensor in inputs.rotation),
        tuple(id(tensor) for tensor in inputs.torsion),
        tuple(id(tensor) for tensor in inputs.initial_D2),
        tuple(id(tensor) for tensor in inputs.init_cart_coords),
        tuple(id(tensor) for tensor in inputs.torsion_refinable_indices),
        inputs.zmatrices_degrees_of_freedom,
    )
    hit: tuple[str | None, ChisqdInputs] | None = cache.get(key)
    if hit is not None:
        return hit[0]
    reason = _chain_unavailable_reason_uncached(inputs)
    cache[key] = (reason, inputs)
    return reason


def _chain_unavailable_reason_uncached(inputs: ChisqdInputs) -> str | None:
    """Return why the fused ZM->Cart path cannot handle this input, or None if capable."""
    external = inputs.external
    internal = inputs.internal
    if not isinstance(external, torch.Tensor) or not _is_cuda(external):
        return "external tensor is not on CUDA"
    if external.dtype != torch.float32:
        return f"dtype {external.dtype} is not float32"
    if not isinstance(internal, torch.Tensor):
        return "internal DoF tensor is missing"
    if not _is_cuda(internal):
        return "internal tensor is not on CUDA"
    if internal.dtype != torch.float32:
        return f"internal dtype {internal.dtype} is not float32"
    if internal.ndim != 2 or internal.shape[0] != external.shape[0]:
        return "external/internal sample count mismatch"
    dof = inputs.zmatrices_degrees_of_freedom
    if (
        len(inputs.position) != len(dof)
        or len(inputs.rotation) != len(dof)
        or len(inputs.torsion) != len(dof)
    ):
        return "fragment index block count mismatch"
    flexible = [i for i, fragment_dof in enumerate(dof) if fragment_dof > 7]
    refinable_indices = inputs.torsion_refinable_indices
    total_tors = sum(int(refinable_indices[i].numel()) for i in flexible)
    if int(internal.shape[1]) != total_tors:
        return (
            f"internal width {int(internal.shape[1])} != {total_tors} "
            "(torsion shadowing?)"
        )
    for i in flexible:
        d2 = inputs.initial_D2[i]
        if not isinstance(d2, torch.Tensor) or d2.ndim != 3 or d2.shape[2] != 3:
            return "unexpected initial_D2 shape"
        if d2.shape[0] != external.shape[0]:
            return "initial_D2 sample count mismatch"
        if not _sample_invariant(d2):
            return "initial_D2 is not sample-invariant"
        refs = refinable_indices[i].reshape(-1)
        if refs.numel() and bool((refs < 3).any().item()):
            return "refinable torsion defined on one of the first 3 atoms"
        if d2.shape[1] < 4:
            return "fragment too small for the fused path"
    for i, fragment_dof in enumerate(dof):
        if fragment_dof != 7:
            continue
        cart = inputs.init_cart_coords[i]
        if not isinstance(cart, torch.Tensor):
            return "rigid fragment is missing Cartesian coordinates"
        if cart.ndim != 3 or cart.shape[2] != 3:
            return "unexpected init_cart_coords shape"
        if cart.shape[0] != external.shape[0]:
            return "init_cart_coords sample count mismatch"
        if not _sample_invariant(cart):
            return "init_cart_coords are not sample-invariant"
        if not _is_cuda(cart):
            return "rigid Cartesian coordinates are not on CUDA"
        if cart.dtype != torch.float32:
            return f"rigid Cartesian dtype {cart.dtype} is not float32"
        if cart.requires_grad:
            return "rigid Cartesian coordinates require gradients"
    return None


def chain_capable(inputs: ChisqdInputs) -> bool:
    """Return whether the fused ZM->Cart path can handle the supplied input."""
    return chain_unavailable_reason(inputs) is None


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
