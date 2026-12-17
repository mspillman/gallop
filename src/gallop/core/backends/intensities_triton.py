# coding: utf-8
# Copyright (c) Mark Spillman.
# Distributed under the terms of the GPL v3 License.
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
    general kernel was previously losing.

The space group number is not needed: the symmetry comes from the affine
matrices, and the fall-back equation is valid for any group.

Additional bandwidth/launch savings (follow-up session):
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

from typing import Any
import logging

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from gallop.core.backends.cache import active_run_cache

logger = logging.getLogger(__name__)


class Unsupported(Exception):
    """Raised when the fused path cannot handle the given inputs."""


TWO_PI = tl.constexpr(6.283185307179586)
PI = tl.constexpr(3.141592653589793)


# Triton resolves annotations during kernel code generation. Annotate JIT
# parameters with tl.tensor (a Triton-owned type) so the annotation is valid in
# kernel scope while retaining the repository's type-annotation contract.
@triton.jit
def _reduce_phase(x: tl.tensor) -> tl.tensor:
    """Reduce a phase to [-pi, pi) before the fast (SFU) trig intrinsics.

    __nv_fast_cosf/__nv_fast_sinf are only accurate over a reduced range; the
    phase here is 2*pi*h.r and can be tens of radians. The reduction is a
    couple of FMAs and keeps the approximation inside the existing tolerance
    band (unlike leaving the range reduction to the SFU).
    """
    return x - TWO_PI * tl.floor(x / TWO_PI + 0.5)


@triton.jit
def _fast_cos(x: tl.tensor) -> tl.tensor:
    """Fast approximate cosine after reducing the phase to [-pi, pi)."""
    return libdevice.fast_cosf(_reduce_phase(x))


@triton.jit
def _fast_sin(x: tl.tensor) -> tl.tensor:
    """Fast approximate sine after reducing the phase to [-pi, pi)."""
    return libdevice.fast_sinf(_reduce_phase(x))


def calculate_intensities(
    asymmetric_frac_coords: torch.Tensor,
    hkl: torch.Tensor,
    intensity_calc_prefix_fs: torch.Tensor,
    intensity_calc_prefix_fs_asymmetric: torch.Tensor | None,
    nsamples_ones: torch.Tensor | None,
    affine_matrices: torch.Tensor,
    centrosymmetric: bool,
    space_group_number: int,
    coords_sample_major: bool = True,
) -> torch.Tensor:
    """Reference-compatible entry point, for any space group.

    Only the asymmetric coordinates, hkl, the full-cell scattering prefix and
    the affine matrices are used. The asymmetric prefix and the reciprocal-space
    helpers (nsamples_ones) are unused - the kernel expands the symmetry itself -
    but stay in the signature so call sites are unchanged.

    coords_sample_major=False means the coordinates arrive already in the
    (n_atoms, 3, n_samples) layout the kernels use internally, skipping the
    permute+contiguous copy - this is the layout the fused ZM->Cart chain can
    emit directly.

    Raises Unsupported if the input cannot be handled, in which case the caller
    in gallop.core.intensities falls back to the compiled or TorchScript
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

# Kernel tuning knobs for benchmarks and tests. Production uses the defaults
# from RunSettings; tools may call configure_kernel_options before launching
# kernels in a fresh process.
_FAST_TRIG = True
_BLOCKS_OVERRIDE: tuple[int, int, int, int] | None = None


def configure_kernel_options(
    *,
    fast_trig: bool = True,
    blocks: tuple[int, int, int, int] | None = None,
) -> None:
    """Configure fast-trig selection and optional block-size overrides for this process."""
    global _FAST_TRIG, _BLOCKS_OVERRIDE
    if blocks is not None and (len(blocks) != 4 or any(int(v) <= 0 for v in blocks)):
        raise ValueError("blocks must contain four positive integers")
    _FAST_TRIG = bool(fast_trig)
    _BLOCKS_OVERRIDE = None if blocks is None else tuple(int(v) for v in blocks)


def _select_blocks(fast_trig: bool) -> tuple[int, int, int, int]:
    """Return forward/backward block sizes for the active trig path."""
    if _BLOCKS_OVERRIDE is not None:
        return _BLOCKS_OVERRIDE
    if fast_trig:
        return BLOCK_S_FB, BLOCK_R_FB, BLOCK_S_FBB, BLOCK_A_FB
    return BLOCK_S_FB_ACC, BLOCK_R_FB_ACC, BLOCK_S_FBB_ACC, BLOCK_A_FB_ACC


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
    reps, used = [], np.zeros(n, dtype=bool)
    for s in range(n):
        if used[s]:
            continue
        comp = Ainv @ A[s]
        partner = None
        for k in range(n):
            if np.allclose(comp, A[k], atol=1e-6):
                partner = k
                break
        if partner is None or partner == s:
            # not closed under inversion in this setting - fall back to no halving
            return np.zeros(3, dtype=np.float64), np.arange(n, dtype=np.int64)
        reps.append(s)
        used[s] = True
        used[partner] = True
    return Ainv[:3, 3].astype(np.float64), np.asarray(reps, dtype=np.int64)


_STATIC_CACHE = {}
_STATIC_ORDER = []
_MAX_STATIC = 4


def _static_cache_key(
    affine: torch.Tensor,
    hkl: torch.Tensor,
    full_prefix: torch.Tensor,
    centrosymmetric: bool,
) -> tuple[Any, ...]:
    """Return the cache key for static intensity tensors, including dtypes and devices."""
    return (
        affine.data_ptr(),
        hkl.data_ptr(),
        full_prefix.data_ptr(),
        tuple(affine.shape),
        tuple(hkl.shape),
        tuple(full_prefix.shape),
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
    run_cache = active_run_cache("static")
    if run_cache is not None:
        hit = run_cache.get(key)
    else:
        hit = _STATIC_CACHE.get(key)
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
    half_psi = 3.141592653589793 * (h0 * tinv[0] + h1 * tinv[1] + h2 * tinv[2])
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
    if run_cache is not None:
        run_cache[key] = hit
    else:
        _STATIC_CACHE[key] = hit
        _STATIC_ORDER.append(key)
        while len(_STATIC_ORDER) > _MAX_STATIC:
            _STATIC_CACHE.pop(_STATIC_ORDER.pop(0), None)
    return hit


@triton.jit
def _fallback_forward_kernel(
    coords_ptr: tl.tensor,  # (n_atoms_asym, 3, n_samples)
    affine_ptr: tl.tensor,  # (n_symops, 4, 4)
    hkl_ptr: tl.tensor,  # (3, n_refl)
    prefix_ptr: tl.tensor,  # (n_cell, n_refl) full-cell prefix, fac already folded in
    rep_ptr: tl.tensor,  # (n_used,) operator indices to sum over
    psi_ptr: tl.tensor,  # (n_refl,) half the inversion phase (zeros when none)
    A_ptr: tl.tensor,
    B_ptr: tl.tensor,  # (n_refl, n_samples) each; B only used when acentric
    I_ptr: tl.tensor,  # (n_samples, n_refl) intensities, written in the epilogue
    n_atoms_asym: tl.tensor,
    n_refl: tl.tensor,
    n_samples: tl.tensor,
    n_used: tl.tensor,
    CENTROSYMMETRIC: tl.constexpr,
    FAST_TRIG: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_R: tl.constexpr,
) -> None:
    """Triton kernel evaluating P1/P-1 intensities over symmetry-expanded cell atoms."""
    pid_s = tl.program_id(0)
    pid_r = tl.program_id(1)
    si = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    ri = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    sm = si < n_samples
    rm = ri < n_refl
    m = sm[:, None] & rm[None, :]

    h0 = tl.load(hkl_ptr + 0 * n_refl + ri, mask=rm, other=0.0)
    h1 = tl.load(hkl_ptr + 1 * n_refl + ri, mask=rm, other=0.0)
    h2 = tl.load(hkl_ptr + 2 * n_refl + ri, mask=rm, other=0.0)
    psi = tl.load(psi_ptr + ri, mask=rm, other=0.0)

    accA = tl.zeros((BLOCK_S, BLOCK_R), dtype=tl.float32)
    accB = tl.zeros((BLOCK_S, BLOCK_R), dtype=tl.float32)

    # atoms outer / operators inner: the coordinate tile is loaded once per
    # atom instead of once per (operator, atom). Matters for acentric groups,
    # where n_used is the full number of operators.
    for a in range(0, n_atoms_asym):
        cb = a * 3 * n_samples
        x = tl.load(coords_ptr + cb + 0 * n_samples + si, mask=sm, other=0.0)
        y = tl.load(coords_ptr + cb + 1 * n_samples + si, mask=sm, other=0.0)
        z = tl.load(coords_ptr + cb + 2 * n_samples + si, mask=sm, other=0.0)
        for j in range(0, n_used):
            s = tl.load(rep_ptr + j)
            ab = affine_ptr + s * 16
            m00 = tl.load(ab + 0)
            m01 = tl.load(ab + 1)
            m02 = tl.load(ab + 2)
            m03 = tl.load(ab + 3)
            m10 = tl.load(ab + 4)
            m11 = tl.load(ab + 5)
            m12 = tl.load(ab + 6)
            m13 = tl.load(ab + 7)
            m20 = tl.load(ab + 8)
            m21 = tl.load(ab + 9)
            m22 = tl.load(ab + 10)
            m23 = tl.load(ab + 11)
            r0 = m00 * x + m01 * y + m02 * z + m03
            r1 = m10 * x + m11 * y + m12 * z + m13
            r2 = m20 * x + m21 * y + m22 * z + m23
            th = (
                TWO_PI
                * (
                    h0[None, :] * r0[:, None]
                    + h1[None, :] * r1[:, None]
                    + h2[None, :] * r2[:, None]
                )
                - psi[None, :]
            )
            # transposed layout: prefix[(s*n_atoms_asym + a), ri], contiguous in ri
            f = tl.load(
                prefix_ptr + (s * n_atoms_asym + a) * n_refl + ri, mask=rm, other=0.0
            )
            if FAST_TRIG:
                c = _fast_cos(th)
            else:
                c = tl.cos(th)
            accA += f[None, :] * c
            if not CENTROSYMMETRIC:
                if FAST_TRIG:
                    s_val = _fast_sin(th)
                else:
                    s_val = tl.sin(th)
                accB += f[None, :] * s_val

    base = ri[None, :] * n_samples + si[:, None]
    tl.store(A_ptr + base, accA, mask=m)
    I_val = accA * accA
    if not CENTROSYMMETRIC:
        tl.store(B_ptr + base, accB, mask=m)
        I_val += accB * accB
    tl.store(I_ptr + si[:, None] * n_refl + ri[None, :], I_val, mask=m)


@triton.jit
def _fallback_backward_kernel(
    coords_ptr: tl.tensor,
    affine_ptr: tl.tensor,
    hkl_ptr: tl.tensor,
    prefix_ptr: tl.tensor,
    rep_ptr: tl.tensor,
    psi_ptr: tl.tensor,
    fac_ptr: tl.tensor,
    A_ptr: tl.tensor,
    B_ptr: tl.tensor,
    gt_ptr: tl.tensor,
    grad_ptr: tl.tensor,  # (n_atoms_asym, 3, n_samples)
    n_atoms_asym: tl.tensor,
    n_refl: tl.tensor,
    n_samples: tl.tensor,
    n_symops: tl.tensor,
    n_used: tl.tensor,
    CENTROSYMMETRIC: tl.constexpr,
    FAST_TRIG: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_A: tl.constexpr,
) -> None:
    """Triton kernel computing coordinate gradients of the P1/P-1 intensity calculation."""
    pid_s = tl.program_id(0)
    pid_a = tl.program_id(1)
    si = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    ai = pid_a * BLOCK_A + tl.arange(0, BLOCK_A)
    sm = si < n_samples
    am = ai < n_atoms_asym
    m2 = sm[:, None] & am[None, :]

    cbase = ai[None, :] * 3 * n_samples + si[:, None]
    rx = tl.load(coords_ptr + cbase + 0 * n_samples, mask=m2, other=0.0)
    ry = tl.load(coords_ptr + cbase + 1 * n_samples, mask=m2, other=0.0)
    rz = tl.load(coords_ptr + cbase + 2 * n_samples, mask=m2, other=0.0)

    acc0 = tl.zeros((BLOCK_S, BLOCK_A), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_S, BLOCK_A), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_S, BLOCK_A), dtype=tl.float32)

    n_cell = n_symops * n_atoms_asym
    # The operator loop is OUTSIDE the reflection loop on purpose: the affine
    # transform of an atom block is constant across reflections, so computing it
    # once per operator instead of once per (operator, reflection) removes
    # n_refl x (12 scalar loads + 12 tile FMAs) from every program.
    for j in range(0, n_used):
        s = tl.load(rep_ptr + j)
        ab = affine_ptr + s * 16
        m00 = tl.load(ab + 0)
        m01 = tl.load(ab + 1)
        m02 = tl.load(ab + 2)
        m03 = tl.load(ab + 3)
        m10 = tl.load(ab + 4)
        m11 = tl.load(ab + 5)
        m12 = tl.load(ab + 6)
        m13 = tl.load(ab + 7)
        m20 = tl.load(ab + 8)
        m21 = tl.load(ab + 9)
        m22 = tl.load(ab + 10)
        m23 = tl.load(ab + 11)
        rr0 = m00 * rx + m01 * ry + m02 * rz + m03
        rr1 = m10 * rx + m11 * ry + m12 * rz + m13
        rr2 = m20 * rx + m21 * ry + m22 * rz + m23
        for h in range(0, n_refl):
            h0 = tl.load(hkl_ptr + 0 * n_refl + h)
            h1 = tl.load(hkl_ptr + 1 * n_refl + h)
            h2 = tl.load(hkl_ptr + 2 * n_refl + h)
            A_h = tl.load(A_ptr + h * n_samples + si, mask=sm, other=0.0)
            if not CENTROSYMMETRIC:
                B_h = tl.load(B_ptr + h * n_samples + si, mask=sm, other=0.0)
            g_h = tl.load(gt_ptr + h * n_samples + si, mask=sm, other=0.0)
            psi_shift = tl.load(psi_ptr + h)
            fac_h = tl.load(fac_ptr + h)
            # dI/dA = 2A, dA/dtheta = -sin ; dI/dB = 2B, dB/dtheta = cos.
            # fac only scales the A branch: it is the pair factor 2cos(psi/2),
            # precomputed per reflection on the host.
            A_h = (-2.0 * A_h) * g_h * fac_h
            th = TWO_PI * (h0 * rr0 + h1 * rr1 + h2 * rr2) - psi_shift
            f = tl.load(
                prefix_ptr + h * n_cell + s * n_atoms_asym + ai, mask=am, other=0.0
            )
            if FAST_TRIG:
                sin_th = _fast_sin(th)
            else:
                sin_th = tl.sin(th)
            term = A_h[:, None] * sin_th
            if not CENTROSYMMETRIC:
                B_h = (2.0 * B_h) * g_h
                if FAST_TRIG:
                    cos_th = _fast_cos(th)
                else:
                    cos_th = tl.cos(th)
                term += B_h[:, None] * cos_th
            term = f[None, :] * term
            # (Affine^T h)_d : rotation part only, the translation has no gradient
            gd0 = m00 * h0 + m10 * h1 + m20 * h2
            gd1 = m01 * h0 + m11 * h1 + m21 * h2
            gd2 = m02 * h0 + m12 * h1 + m22 * h2
            acc0 += term * gd0
            acc1 += term * gd1
            acc2 += term * gd2

    base = ai[None, :] * 3 * n_samples + si[:, None]
    tl.store(grad_ptr + base + 0 * n_samples, acc0 * TWO_PI, mask=m2)
    tl.store(grad_ptr + base + 1 * n_samples, acc1 * TWO_PI, mask=m2)
    tl.store(grad_ptr + base + 2 * n_samples, acc2 * TWO_PI, mask=m2)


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
        fast_trig: bool,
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
        ctx.fast_trig = bool(fast_trig)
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
        bs, br, sbb, ba = _select_blocks(ctx.fast_trig)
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
        sbb, ba = getattr(ctx, "blocks", _select_blocks(ctx.fast_trig)[2:])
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
) -> torch.Tensor:
    """P1/P-1 over the full cell contents, for any space group.

    coords_sample_major=False means the coordinates arrive as
    (n_atoms, 3, n_samples) already - the layout the fused ZM->Cart chain can
    emit directly - skipping the permute+contiguous copy.
    """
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

    if "fallback" not in _ANNOUNCED_FB:
        _ANNOUNCED_FB.add("fallback")
        halving = rep.numel() < affine_c.shape[0]
        logger.info(
            "fused intensity fallback kernel: n_symops=%s%s",
            affine_c.shape[0],
            f", centrosymmetric halving -> {rep.numel()} representatives"
            if halving
            else ", no halving",
        )
    fast_trig = _FAST_TRIG
    if fast_trig and "fast_trig" not in _ANNOUNCED_FB:
        _ANNOUNCED_FB.add("fast_trig")
        logger.info("fast-trig intensity kernels active")
    return _FusedFallback.apply(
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
        fast_trig,
    )


_ANNOUNCED_FB = set()
