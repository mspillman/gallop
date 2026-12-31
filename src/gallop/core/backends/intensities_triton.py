"""
Fused Triton kernels for the intensity calculation.

A single kernel pair covers every space group, via the general P1/P-1
structure-factor equation evaluated over the full cell contents:

    A = sum_cell f cos(2*pi*h.r)      B = sum_cell f sin(2*pi*h.r)
    I = A**2               (origin-centered inversion - B vanishes identically)
    I = A**2 + B**2        (otherwise, including fractional-inversion origin choices)

Why not per-space-group International Tables equations: they are faster in
principle, but each needs a bespoke kernel or table entry to maintain, and the
gain over this general kernel is negative in practice. Two things recover
the cost of generalising:

  * the symmetry expansion happens INSIDE the kernel, so the
    (n_samples, n_refl, n_cell_atoms) intermediates are never materialised
  * for centrosymmetric groups inversion pairs every cell atom with its image,
    which is the SAME asymmetric atom and so carries the same scattering
    prefix, so the pair collapses to one cosine plus a reflection-only factor.
    That halves the atom loop - and those are the space groups where the
    general kernel was avoiding loss of.

The space group number is not needed: the symmetry comes from the affine
matrices, and the fall-back equation is valid for any group.

Additional bandwidth/launch savings:
  * the reflection-only factor 2*cos(psi/2) and the phase shift psi/2 are
    precomputed per reflection ONCE (host-side, cached with the coset analysis)
    and the factor is folded into the cached transposed prefix, so neither
    kernel computes them in the hot loops
  * the forward kernel writes I = A^2 (+B^2) directly from its accumulators,
    so the separate transpose/square/add passes are gone
  * for centrosymmetric groups the B buffer is not allocated, saved, or read
  * the forward loop nest is atoms-outer / operators-inner, so the coordinate
    loads are hoisted out of the operator loop

Kernel dispatch is selected through the backend configuration.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import torch
import triton

from gallop.core.backends import state as backend_state
from gallop.core.backends.cache import backend_cache
from gallop.core.backends.intensities_triton_kernels import (
    _fallback_backward_kernel,
    _fallback_forward_kernel,
)
from gallop.core.backends.state import BackendAnnouncement

logger = logging.getLogger(__name__)


class Unsupported(Exception):
    """Raised when the fused path cannot handle the given inputs."""


# Triton resolves annotations during kernel code generation. Annotate JIT
# parameters with tl.tensor (a Triton-owned type) so the annotation is valid in
# kernel scope while retaining the repository's type-annotation contract.


def calculate_intensities(
    asymmetric_frac_coords: torch.Tensor,
    hkl: torch.Tensor,
    intensity_calc_prefix_fs: torch.Tensor,
    affine_matrices: torch.Tensor,
    centrosymmetric: bool,
    coords_sample_major: bool = True,
    *,
    kernel_options: IntensityKernelOptions | None = None,
) -> torch.Tensor:
    """Reference-compatible entry point, for any space group.

    Only the asymmetric coordinates, hkl, the full-cell scattering prefix and
    the affine matrices are used. The kernel expands the symmetry itself from
    the setting-aware affine operations.

    coords_sample_major=False means the coordinates arrive already in the
    (n_atoms, 3, n_samples) layout the kernels use internally, skipping the
    permute+contiguous copy - this is the layout the fused ZM->Cart chain can
    emit directly.

    kernel_options overrides the process-default fast-trig mode and block
    sizes for this call.

    Raises Unsupported if the input cannot be handled, in which case the caller
    in gallop.core.intensities falls back to the compiled or eager reference
    implementation.
    """
    if intensity_calc_prefix_fs is None or affine_matrices is None:
        raise Unsupported(
            "the kernel needs the full-cell scattering prefix and the affine matrices"
        )
    return calculate_fallback_intensities(
        asymmetric_frac_coords,
        hkl,
        intensity_calc_prefix_fs,
        affine_matrices,
        centrosymmetric,
        coords_sample_major=coords_sample_major,
        kernel_options=kernel_options,
    )


# ===========================================================================
# Fall-back path: P1 / P-1 over the full cell contents.
#
# Covers EVERY space group. Less efficient than a dedicated per-space-group
# equation in principle (it loops over n_symops x n_atoms cell atoms), but it
# needs no per-space-group maths at all, and it removes the
# (n_samples, n_refl, n_cell_atoms) intermediates entirely.
#
#   A = sum_{cell} f*cos(2*pi*h.r)      B = sum_{cell} f*sin(2*pi*h.r)
#   I = A**2                (centrosymmetric: B vanishes identically)
#   I = A**2 + B**2         (acentric)
#
# Centrosymmetric halving
# -----------------------
# When the group contains inversion, every cell atom is paired with its image
# under  r -> -r + t_inv, and the partner is the *same* asymmetric atom, so it
# carries the same scattering prefix. Using cos A + cos B = 2 cos((A+B)/2)
# cos((A-B)/2) with A = phi = 2*pi*h.r and B = phi - psi, psi = 2*pi*h.t_inv:
#
#     cos(phi) + cos(phi - psi) = 2 cos(psi/2) cos(phi - psi/2)
#
# so the pair costs ONE cosine plus a reflection-only factor 2 cos(psi/2), and
# only the coset representatives (half the operators) need summing. Acentric
# groups use the same code with t_inv = 0 and every operator as a
# representative, so there is no second code path.
#
# The reflection-only pieces of that (psi/2 and 2 cos(psi/2)) are computed once
# per dataset on the host, cached, and the factor is folded into the transposed
# prefix - the kernels never re-derive them.
# ===========================================================================

# Block sizes are tied to the trig path: the tile optimum depends on the
# instruction mix. The accurate path uses its own smaller forward sample block
# rather than inheriting the fast-trig tile, so disabling fast trig does not
# make the accurate path slower than the baseline. See
# tests/tools/fast_trig_matrix.py for the measurements.
BLOCK_S_FB = 128  # forward: samples per program (FAST_TRIG=1 set)
BLOCK_R_FB = 16  # forward: reflections per program
BLOCK_S_FBB = 128  # backward: samples per program
BLOCK_A_FB = 8  # backward: atoms per program
BLOCK_S_FB_ACC = 32  # forward sample block for the accurate-trig path
BLOCK_R_FB_ACC = 16
BLOCK_S_FBB_ACC = 128
BLOCK_A_FB_ACC = 4

IntensityBlockSizes = tuple[int, int, int, int]
_BLOCK_LABELS = (
    "forward sample",
    "forward reflection",
    "backward sample",
    "backward atom",
)


def _validate_intensity_blocks(blocks: tuple[int, ...]) -> IntensityBlockSizes:
    """Validate the four intensity block sizes and return them as a typed tuple."""
    try:
        values = tuple(blocks)
    except TypeError as exc:
        raise TypeError("blocks must be a sequence of four positive integers") from exc
    if len(values) != 4:
        raise ValueError("blocks must contain four positive integers")
    for position, (label, value) in enumerate(zip(_BLOCK_LABELS, values)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(
                f"block size {label} at index {position} must be an integer, "
                f"got {type(value).__name__}"
            )
        if value <= 0:
            raise ValueError(
                f"block size {label} at index {position} must be positive, got {value}"
            )
        if value & (value - 1):
            raise ValueError(
                f"block size {label} at index {position} must be a power of two, "
                f"got {value}"
            )
    return (values[0], values[1], values[2], values[3])


@dataclass(frozen=True, slots=True)
class IntensityKernelOptions:
    """Resolved fast-trig mode and forward/backward block sizes for the intensity kernels.

    ``blocks`` is ordered as ``(forward samples, forward reflections, backward
    samples, backward atoms)``. Every block extent must be a positive power of
    two because Triton tiles are built with ``tl.arange``.
    """

    fast_trig: bool
    blocks: IntensityBlockSizes

    def __post_init__(self) -> None:
        """Normalise the trig flag and validate the block tuple."""
        object.__setattr__(self, "fast_trig", bool(self.fast_trig))
        object.__setattr__(self, "blocks", _validate_intensity_blocks(self.blocks))


# Process defaults for benchmarks and tests; callers that need per-call control
# should resolve an IntensityKernelOptions and pass it explicitly.
_FAST_TRIG = True
_BLOCKS_OVERRIDE: IntensityBlockSizes | None = None


def configure_kernel_options(
    *,
    fast_trig: bool = True,
    blocks: tuple[int, int, int, int] | None = None,
) -> None:
    """Configure fast-trig selection and optional block-size overrides for this process."""
    global _FAST_TRIG, _BLOCKS_OVERRIDE
    _FAST_TRIG = bool(fast_trig)
    _BLOCKS_OVERRIDE = None if blocks is None else _validate_intensity_blocks(blocks)


def _default_blocks(fast_trig: bool) -> IntensityBlockSizes:
    """Return the shipped forward/backward block sizes for the active trig path."""
    if fast_trig:
        return (BLOCK_S_FB, BLOCK_R_FB, BLOCK_S_FBB, BLOCK_A_FB)
    return (BLOCK_S_FB_ACC, BLOCK_R_FB_ACC, BLOCK_S_FBB_ACC, BLOCK_A_FB_ACC)


def resolve_intensity_kernel_options(
    *,
    fast_trig: bool | None = None,
    blocks: tuple[int, int, int, int] | None = None,
) -> IntensityKernelOptions:
    """Resolve and validate intensity kernel options without mutating process defaults.

    Explicit ``fast_trig`` and ``blocks`` values take precedence; omitted values
    come from the active trig path, the process override set by
    :func:`configure_kernel_options`, and the module block constants. A tuning
    caller can resolve one configuration here and pass the resulting
    :class:`IntensityKernelOptions` to the fused intensity entry points.
    """
    resolved_fast = _FAST_TRIG if fast_trig is None else bool(fast_trig)
    if blocks is not None:
        resolved_blocks = _validate_intensity_blocks(blocks)
    elif _BLOCKS_OVERRIDE is not None:
        resolved_blocks = _validate_intensity_blocks(_BLOCKS_OVERRIDE)
    else:
        resolved_blocks = _validate_intensity_blocks(_default_blocks(resolved_fast))
    return IntensityKernelOptions(fast_trig=resolved_fast, blocks=resolved_blocks)


def _select_blocks(fast_trig: bool) -> IntensityBlockSizes:
    """Return forward/backward block sizes for the active trig path."""
    return resolve_intensity_kernel_options(fast_trig=fast_trig).blocks


def _coset_halving(affine: torch.Tensor) -> tuple[Any, ...]:
    """(t_inv, representative operator indices) if the group has inversion.

    Returns (zeros, all indices) when it does not, which makes the acentric path
    identical apart from a factor of 1 and a zero phase shift.
    """
    n = affine.shape[0]
    A = affine.detach().cpu().numpy()
    inv = None
    for i in range(n):
        if np.allclose(A[i][:3, :3], -np.eye(3), atol=1e-6):
            inv = i
            break
    if inv is None:
        return np.zeros(3, dtype=np.float64), np.arange(n, dtype=np.int64)
    Ainv = A[inv]

    def operation_key(matrix: np.ndarray) -> tuple[tuple[int, ...], tuple[float, ...]]:
        """Return the reduced integer-rotation/modulo-1-translation key."""
        rotation = tuple(int(round(v)) for v in matrix[:3, :3].ravel())
        translation = np.mod(matrix[:3, 3], 1.0)
        translation = np.where(
            np.isclose(translation, 1.0, atol=1e-6)
            | np.isclose(translation, 0.0, atol=1e-6),
            0.0,
            translation,
        )
        return rotation, tuple(round(float(v), 6) for v in translation)

    operation_keys = [operation_key(matrix) for matrix in A]
    reps, used = [], np.zeros(n, dtype=bool)
    for s in range(n):
        if used[s]:
            continue
        partner = None
        comp_key = operation_key(Ainv @ A[s])
        for k in range(n):
            if comp_key == operation_keys[k]:
                partner = k
                break
        if partner is None or partner == s:
            # not closed under inversion in this setting - fall back to no halving
            return np.zeros(3, dtype=np.float64), np.arange(n, dtype=np.int64)
        reps.append(s)
        used[s] = True
        used[partner] = True
    return Ainv[:3, 3].astype(np.float64), np.asarray(reps, dtype=np.int64)


def _static_cache_key(
    affine: torch.Tensor,
    hkl: torch.Tensor,
    full_prefix: torch.Tensor,
    centrosymmetric: bool,
) -> tuple[Any, ...]:
    """Return the cache key for static intensity tensors, including shapes, strides, dtypes and devices."""
    return (
        affine.data_ptr(),
        hkl.data_ptr(),
        full_prefix.data_ptr(),
        tuple(affine.shape),
        tuple(hkl.shape),
        tuple(full_prefix.shape),
        tuple(affine.stride()),
        tuple(hkl.stride()),
        tuple(full_prefix.stride()),
        str(affine.device),
        str(hkl.device),
        str(full_prefix.device),
        str(affine.dtype),
        str(hkl.dtype),
        str(full_prefix.dtype),
        bool(centrosymmetric),
    )


def _static_tensors(
    affine: torch.Tensor,
    hkl: torch.Tensor,
    full_prefix: torch.Tensor,
    centrosymmetric: bool,
) -> tuple[Any, ...]:
    """Cached static tensors for a given operator/reflection set.

    Returns (rep, psi, fac, prefix_f, hkl_c, full_prefix_c, affine_c, keepalive):

    rep      - (n_used,) coset representative operator indices
    psi      - (n_refl,) half the inversion phase shift, pi * h.t_inv
               (zeros when there is no halving)
    fac      - (n_refl,) 2*cos(psi/2) reflection-only pair factor
               (ones when there is no halving)
    prefix_f - (n_cell, n_refl) transposed full-cell prefix with fac folded in
    hkl_c    - contiguous hkl, (3, n_refl)
    full_prefix_c - contiguous full-cell prefix, (n_refl, n_cell)

    All of these depend only on the space group, hkl and the scattering prefix,
    so they are computed once and reused across the hundreds of calls per
    optimiser iteration. The raw input tensors are held in the cache value so
    their data_ptrs (part of the key) cannot be recycled while the entry lives.
    """
    key = _static_cache_key(affine, hkl, full_prefix, centrosymmetric)
    cache = backend_cache("static")
    hit: tuple[Any, ...] | None = cache.get(key)
    if hit is not None:
        return hit

    affine_c = affine.contiguous()
    hkl_c = hkl.contiguous()
    fp_c = full_prefix.contiguous()

    tinv_np, reps_np = _coset_halving(affine_c)
    if centrosymmetric and reps_np.size < affine_c.shape[0]:
        halve = True
    else:
        # the acentric formula needs every operator, and a group that is not
        # centrosymmetric has no inversion pairs to exploit
        halve = False
        tinv_np = np.zeros(3, dtype=np.float64)
        reps_np = np.arange(affine_c.shape[0], dtype=np.int64)

    dev = affine_c.device
    rep = torch.as_tensor(reps_np, dtype=torch.int64, device=dev)
    tinv = torch.as_tensor(tinv_np, dtype=torch.float32, device=dev)
    h0 = hkl_c[0].float()
    h1 = hkl_c[1].float()
    h2 = hkl_c[2].float()
    half_psi = math.pi * (h0 * tinv[0] + h1 * tinv[1] + h2 * tinv[2])
    if halve:
        fac = (2.0 * torch.cos(half_psi)).contiguous()
        psi = half_psi.contiguous()
    else:
        fac = torch.ones_like(half_psi)
        psi = torch.zeros_like(half_psi)
    # transposed prefix with the reflection-only factor folded in: the forward
    # kernel blocks over reflections and loops over cell atoms, so it reads
    # prefix[cell_atom, refl] - contiguous only in this layout
    prefixf = (fp_c.t() * fac[None, :]).contiguous()

    hit = (rep, psi, fac, prefixf, hkl_c, fp_c, affine_c, (affine, hkl, full_prefix))
    cache[key] = hit
    return hit


class _FusedFallback(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        coords: torch.Tensor,
        hkl: torch.Tensor,
        full_prefix: torch.Tensor,
        affine: torch.Tensor,
        rep: torch.Tensor,
        psi: torch.Tensor,
        fac: torch.Tensor,
        prefixf: torch.Tensor,
        centric: bool,
        sample_major: bool,
        kernel_options: IntensityKernelOptions,
    ) -> torch.Tensor:
        """Run the fused fallback forward kernel and save tensors for backward."""
        # coords: (n_samples, n_atoms, 3) when sample_major,
        #         (n_atoms, 3, n_samples) otherwise (already the internal layout)
        n_refl = hkl.shape[1]
        if sample_major:
            coords_t = coords.permute(1, 2, 0).contiguous()
        else:
            coords_t = coords
        n_atoms_asym, _, n_samples = coords_t.shape
        n_used = rep.numel()
        centric = bool(centric)
        ctx.fast_trig = kernel_options.fast_trig
        A = torch.empty(
            (n_refl, n_samples), dtype=torch.float32, device=coords_t.device
        )
        B = (
            A
            if centric
            else torch.empty(
                (n_refl, n_samples), dtype=torch.float32, device=coords_t.device
            )
        )
        I = torch.empty(
            (n_samples, n_refl), dtype=torch.float32, device=coords_t.device
        )
        bs, br, sbb, ba = kernel_options.blocks
        ctx.blocks = (sbb, ba)
        grid = (triton.cdiv(n_samples, bs), triton.cdiv(n_refl, br))
        _fallback_forward_kernel[grid](
            coords_t,
            affine,
            hkl,
            prefixf,
            rep,
            psi,
            A,
            B,
            I,
            n_atoms_asym,
            n_refl,
            n_samples,
            n_used,
            CENTROSYMMETRIC=centric,
            FAST_TRIG=ctx.fast_trig,
            BLOCK_S=bs,
            BLOCK_R=br,
        )
        ctx.save_for_backward(coords_t, affine, hkl, full_prefix, rep, psi, fac, A, B)
        ctx.centric = centric
        ctx.sample_major = sample_major
        return I

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:
        """Run the fused fallback backward kernel and return the coordinate gradient."""
        coords_t, affine, hkl, fp, rep, psi, fac, A, B = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        n_atoms_asym, _, n_samples = coords_t.shape
        n_refl = hkl.shape[1]
        n_symops = affine.shape[0]
        gt = grad_out.transpose(0, 1).contiguous()
        grad_p = torch.empty(
            (n_atoms_asym, 3, n_samples), dtype=torch.float32, device=coords_t.device
        )
        sbb, ba = ctx.blocks
        grid = (triton.cdiv(n_samples, sbb), triton.cdiv(n_atoms_asym, ba))
        _fallback_backward_kernel[grid](
            coords_t,
            affine,
            hkl,
            fp,
            rep,
            psi,
            fac,
            A,
            B,
            gt,
            grad_p,
            n_atoms_asym,
            n_refl,
            n_samples,
            n_symops,
            rep.numel(),
            CENTROSYMMETRIC=ctx.centric,
            FAST_TRIG=ctx.fast_trig,
            BLOCK_S=sbb,
            BLOCK_A=ba,
        )
        if ctx.sample_major:
            return (grad_p.permute(2, 0, 1),) + (None,) * 10
        return (grad_p,) + (None,) * 10


def calculate_fallback_intensities(
    asymmetric_frac_coords: torch.Tensor,
    hkl: torch.Tensor,
    intensity_calc_prefix_fs: torch.Tensor,
    affine_matrices: torch.Tensor,
    centrosymmetric: bool,
    coords_sample_major: bool = True,
    *,
    kernel_options: IntensityKernelOptions | None = None,
) -> torch.Tensor:
    """P1/P-1 over the full cell contents, for any space group.

    coords_sample_major=False means the coordinates arrive as
    (n_atoms, 3, n_samples) already - the layout the fused ZM->Cart chain can
    emit directly - skipping the permute+contiguous copy.

    kernel_options overrides the process-default fast-trig mode and block
    sizes for this call.
    """
    options = (
        resolve_intensity_kernel_options() if kernel_options is None else kernel_options
    )
    if (
        not torch.is_tensor(asymmetric_frac_coords)
        or not asymmetric_frac_coords.is_cuda
    ):
        raise Unsupported("not a CUDA tensor")
    if asymmetric_frac_coords.dtype != torch.float32:
        raise Unsupported(f"dtype {asymmetric_frac_coords.dtype}")
    coords = asymmetric_frac_coords.contiguous()
    if coords_sample_major:
        if coords.shape[2] != 3:
            raise Unsupported("coords must be (n_samples, n_atoms, 3)")
        n_atoms = coords.shape[1]
    else:
        if coords.shape[1] != 3:
            raise Unsupported("coords must be (n_atoms, 3, n_samples)")
        n_atoms = coords.shape[0]
    n_cell = affine_matrices.shape[0] * n_atoms

    rep, psi, fac, prefixf, hkl_c, fp_c, affine_c, _keep = _static_tensors(
        affine_matrices, hkl, intensity_calc_prefix_fs, bool(centrosymmetric)
    )
    if fp_c.shape[1] != n_cell:
        raise Unsupported("full-cell prefix does not match n_symops * n_atoms")

    if backend_state.announce_once(BackendAnnouncement.INTENSITY_FALLBACK_KERNEL):
        halving = rep.numel() < affine_c.shape[0]
        logger.info(
            "fused intensity fallback kernel: n_symops=%s%s",
            affine_c.shape[0],
            f", centrosymmetric halving -> {rep.numel()} representatives"
            if halving
            else ", no halving",
        )
    if options.fast_trig and backend_state.announce_once(
        BackendAnnouncement.INTENSITY_FAST_TRIG
    ):
        logger.info("fast-trig intensity kernels active")
    return cast(Callable[..., torch.Tensor], _FusedFallback.apply)(
        coords,
        hkl_c,
        fp_c,
        affine_c,
        rep,
        psi,
        fac,
        prefixf,
        bool(centrosymmetric),
        coords_sample_major,
        options,
    )
