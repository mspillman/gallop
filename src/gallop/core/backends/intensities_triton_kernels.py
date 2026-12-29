"""Triton kernels for the fused intensity calculation and fallback paths.

Kernel definitions are split from the host cache/dispatch code in
:mod:`gallop.core.backends.intensities_triton`.
"""

import triton
import triton.language as tl
from triton.language.extra import libdevice

TWO_PI = tl.constexpr(6.283185307179586)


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
