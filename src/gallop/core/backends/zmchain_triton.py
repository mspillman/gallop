# coding: utf-8
# Copyright (c) Mark Spillman.
# Distributed under the terms of the GPL v3 License.
"""
Fused Triton kernels for the Z-matrix -> Cartesian (NeRF) chain.

This is a drop-in replacement for gallop.core.geometry.asymmetric_coords that
replaces the per-atom sequence of tiny PyTorch kernels (hundreds of launches per
call, thousands for forward+backward) with a single fused forward kernel and a
single fused backward kernel.

How it works
------------
* Parallelism is over samples. The atom chain is serial, and is hidden by running
  many sample-blocks concurrently.
* Positions live in an atom-major scratch buffer (n_atoms, n_samples, 3) so that
  every per-atom access made by a sample-block is fully coalesced.
* Parent atoms are reached by pointer arithmetic on indices loaded from global
  memory. Register indexing is illegal in Triton; pointer indexing is not. This
  avoids any per-topology code generation and makes fragment size irrelevant.
* D2 is built per atom in registers instead of being materialised per sample.
  The refinable torsion is applied by scaling the stored D2 columns 1 and 2 by
  cos(phi)/sin(phi), exactly as modify_D2 does, so the fused path matches the
  reference rather than introducing a second numerical convention.
* The backward is a fused reverse sweep. Because every Z-matrix connection points
  to an earlier atom, iterating atoms last-to-first is a valid reverse-topological
  order, so gradients accumulate in a scratch buffer with no atomics.

Only the chain and the rigid transform are fused. The quaternion -> rotation
matrix -> L computation, and the corresponding backward, remain in PyTorch (they
are per-sample, not per-atom).

Falls back to the reference implementation for anything it cannot handle:
non-CUDA devices, non-float32, torsion shadowing, or refinable torsions defined
on the first three atoms.
"""

from typing import Any
import logging

import torch
import triton
import triton.language as tl
from gallop.core.backends.cache import active_run_cache

logger = logging.getLogger(__name__)


class Unsupported(Exception):
    """Raised when the fused path cannot handle the given inputs."""


DEFAULT_BLOCK_S = 128


# ---------------------------------------------------------------------------
# forward kernel
# ---------------------------------------------------------------------------
# Triton resolves annotations during kernel code generation. Annotate JIT
# parameters with tl.tensor (a Triton-owned type) so the annotation is valid in
# kernel scope while retaining the repository's type-annotation contract.
@triton.jit
def _quat_to_A(
    qa: tl.tensor, qb: tl.tensor, qc: tl.tensor, qd: tl.tensor, Linv_ptr: tl.tensor
) -> "tuple[tl.tensor, ...]":
    """Per-sample quaternion -> rotation matrix -> A = R @ Linv.

    Replaces the PyTorch rot prep (normalise, quaternion->R formula, batched
    matmul, transpose/reshape) with in-register math. Returns the nine entries
    of A = R @ Linv, which acts on row vectors: out_k = sum_i p_i * A[i, k].
    """
    inv_n = 1.0 / tl.sqrt(qa * qa + qb * qb + qc * qc + qd * qd)
    an = qa * inv_n
    bn = qb * inv_n
    cn = qc * inv_n
    dn = qd * inv_n
    # rotation matrix from the unit quaternion (matches geometry.get_rotation_matrices,
    # which assembles the transpose of the conventional formula: its cat(dim=2) makes
    # each "row" a column, so R_function[j][k] = conventional[k][j])
    r11 = 1.0 - 2.0 * (cn * cn + dn * dn)
    r12 = 2.0 * (bn * cn - dn * an)
    r13 = 2.0 * (bn * dn + cn * an)
    r21 = 2.0 * (bn * cn + dn * an)
    r22 = 1.0 - 2.0 * (bn * bn + dn * dn)
    r23 = 2.0 * (cn * dn - bn * an)
    r31 = 2.0 * (bn * dn - cn * an)
    r32 = 2.0 * (cn * dn + bn * an)
    r33 = 1.0 - 2.0 * (bn * bn + cn * cn)
    # shared lattice inverse (uniform across samples)
    li00 = tl.load(Linv_ptr + 0)
    li01 = tl.load(Linv_ptr + 1)
    li02 = tl.load(Linv_ptr + 2)
    li10 = tl.load(Linv_ptr + 3)
    li11 = tl.load(Linv_ptr + 4)
    li12 = tl.load(Linv_ptr + 5)
    li20 = tl.load(Linv_ptr + 6)
    li21 = tl.load(Linv_ptr + 7)
    li22 = tl.load(Linv_ptr + 8)
    # A = R_function @ Linv, with R_function[j][k] = conv[k][j]:
    #   A[j][m] = sum_k conv[k][j] * Linv[k][m]
    A00 = r11 * li00 + r21 * li10 + r31 * li20
    A01 = r11 * li01 + r21 * li11 + r31 * li21
    A02 = r11 * li02 + r21 * li12 + r31 * li22
    A10 = r12 * li00 + r22 * li10 + r32 * li20
    A11 = r12 * li01 + r22 * li11 + r32 * li21
    A12 = r12 * li02 + r22 * li12 + r32 * li22
    A20 = r13 * li00 + r23 * li10 + r33 * li20
    A21 = r13 * li01 + r23 * li11 + r33 * li21
    A22 = r13 * li02 + r23 * li12 + r33 * li22
    return A00, A01, A02, A10, A11, A12, A20, A21, A22


@triton.jit
def zm_forward_kernel(
    D2_ptr: tl.tensor,
    slot_ptr: tl.tensor,
    bond_ptr: tl.tensor,
    angle_ptr: tl.tensor,
    tors_ptr: tl.tensor,
    torsions_ptr: tl.tensor,
    quat_ptr: tl.tensor,
    Linv_ptr: tl.tensor,
    t_ptr: tl.tensor,
    pos_ptr: tl.tensor,
    out_ptr: tl.tensor,
    n_atoms: tl.tensor,
    n_samples: tl.tensor,
    n_tors: tl.tensor,
    ASTRIDE: tl.tensor,
    WRITE_OUT: tl.constexpr,
    ATOM_MAJOR: tl.constexpr,
    BLOCK_S: tl.constexpr,
) -> None:
    """Fused Triton forward kernel for the per-sample NeRF chain and rigid transform."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_S + tl.arange(0, BLOCK_S)
    mask = offs < n_samples

    qa = tl.load(quat_ptr + offs * 4 + 0, mask=mask, other=0.0)
    qb = tl.load(quat_ptr + offs * 4 + 1, mask=mask, other=0.0)
    qc = tl.load(quat_ptr + offs * 4 + 2, mask=mask, other=0.0)
    qd = tl.load(quat_ptr + offs * 4 + 3, mask=mask, other=0.0)
    A00, A01, A02, A10, A11, A12, A20, A21, A22 = _quat_to_A(qa, qb, qc, qd, Linv_ptr)
    tx = tl.load(t_ptr + offs * 3 + 0, mask=mask, other=0.0)
    ty = tl.load(t_ptr + offs * 3 + 1, mask=mask, other=0.0)
    tz = tl.load(t_ptr + offs * 3 + 2, mask=mask, other=0.0)

    # atoms 0..2 are taken straight from D2
    for j in tl.static_range(3):
        d0 = tl.load(D2_ptr + j * 3 + 0)
        slot = tl.load(slot_ptr + j)
        sl = tl.maximum(slot, 0)
        phi = tl.load(torsions_ptr + offs * n_tors + sl, mask=mask, other=0.0)
        d1 = tl.load(D2_ptr + j * 3 + 1) * tl.where(slot >= 0, tl.cos(phi), 1.0)
        d2 = tl.load(D2_ptr + j * 3 + 2) * tl.where(slot >= 0, tl.sin(phi), 1.0)
        base = j * ASTRIDE + offs * 3
        tl.store(pos_ptr + base + 0, d0, mask=mask)
        tl.store(pos_ptr + base + 1, d1, mask=mask)
        tl.store(pos_ptr + base + 2, d2, mask=mask)
        if WRITE_OUT:
            ox = A00 * d0 + A10 * d1 + A20 * d2 + tx
            oy = A01 * d0 + A11 * d1 + A21 * d2 + ty
            oz = A02 * d0 + A12 * d1 + A22 * d2 + tz
            _store_out(
                out_ptr, j, n_atoms, n_samples, offs, ox, oy, oz, mask, ATOM_MAJOR
            )

    # NeRF chain
    for i in range(3, n_atoms):
        iC = tl.load(bond_ptr + i)  # C: the bonded parent
        iB = tl.load(angle_ptr + i)  # B: the angle parent
        iA = tl.load(tors_ptr + i)  # A: the torsion parent
        Cx = tl.load(pos_ptr + iC * ASTRIDE + offs * 3 + 0, mask=mask, other=0.0)
        Cy = tl.load(pos_ptr + iC * ASTRIDE + offs * 3 + 1, mask=mask, other=0.0)
        Cz = tl.load(pos_ptr + iC * ASTRIDE + offs * 3 + 2, mask=mask, other=0.0)
        Bx = tl.load(pos_ptr + iB * ASTRIDE + offs * 3 + 0, mask=mask, other=0.0)
        By = tl.load(pos_ptr + iB * ASTRIDE + offs * 3 + 1, mask=mask, other=0.0)
        Bz = tl.load(pos_ptr + iB * ASTRIDE + offs * 3 + 2, mask=mask, other=0.0)
        Ax = tl.load(pos_ptr + iA * ASTRIDE + offs * 3 + 0, mask=mask, other=0.0)
        Ay = tl.load(pos_ptr + iA * ASTRIDE + offs * 3 + 1, mask=mask, other=0.0)
        Az = tl.load(pos_ptr + iA * ASTRIDE + offs * 3 + 2, mask=mask, other=0.0)

        ux = Cx - Bx
        uy = Cy - By
        uz = Cz - Bz
        rsu = 1.0 / tl.sqrt(ux * ux + uy * uy + uz * uz)
        bcx = ux * rsu
        bcy = uy * rsu
        bcz = uz * rsu

        vx = Bx - Ax
        vy = By - Ay
        vz = Bz - Az
        wx = vy * bcz - vz * bcy
        wy = vz * bcx - vx * bcz
        wz = vx * bcy - vy * bcx
        rsw = 1.0 / tl.sqrt(wx * wx + wy * wy + wz * wz)
        nx = wx * rsw
        ny = wy * rsw
        nz = wz * rsw

        nbx = ny * bcz - nz * bcy
        nby = nz * bcx - nx * bcz
        nbz = nx * bcy - ny * bcx

        d0 = tl.load(D2_ptr + i * 3 + 0)
        slot = tl.load(slot_ptr + i)
        sl = tl.maximum(slot, 0)
        phi = tl.load(torsions_ptr + offs * n_tors + sl, mask=mask, other=0.0)
        d1 = tl.load(D2_ptr + i * 3 + 1) * tl.where(slot >= 0, tl.cos(phi), 1.0)
        d2 = tl.load(D2_ptr + i * 3 + 2) * tl.where(slot >= 0, tl.sin(phi), 1.0)

        px = Cx + bcx * d0 + nbx * d1 + nx * d2
        py = Cy + bcy * d0 + nby * d1 + ny * d2
        pz = Cz + bcz * d0 + nbz * d1 + nz * d2

        tl.store(pos_ptr + i * ASTRIDE + offs * 3 + 0, px, mask=mask)
        tl.store(pos_ptr + i * ASTRIDE + offs * 3 + 1, py, mask=mask)
        tl.store(pos_ptr + i * ASTRIDE + offs * 3 + 2, pz, mask=mask)

        if WRITE_OUT:
            ox = A00 * px + A10 * py + A20 * pz + tx
            oy = A01 * px + A11 * py + A21 * pz + ty
            oz = A02 * px + A12 * py + A22 * pz + tz
            _store_out(
                out_ptr, i, n_atoms, n_samples, offs, ox, oy, oz, mask, ATOM_MAJOR
            )


@triton.jit
def _store_out(
    out_ptr: tl.tensor,
    i: tl.tensor,
    n_atoms: tl.tensor,
    n_samples: tl.tensor,
    offs: tl.tensor,
    ox: tl.tensor,
    oy: tl.tensor,
    oz: tl.tensor,
    mask: tl.tensor,
    ATOM_MAJOR: tl.constexpr,
) -> None:
    """Write one atom's transformed coordinates.

    ATOM_MAJOR=True writes (n_atoms, 3, n_samples): consecutive samples are
    contiguous, so these stores are fully coalesced (the sample-major layout
    lands lanes n_atoms*3 floats apart, an ~8x write amplification) - and the
    layout is exactly what the fused intensity kernels consume, saving the
    permute+contiguous copy that the sample-major layout forced on every
    intensity call.
    """
    if ATOM_MAJOR:
        ob = i * 3 * n_samples + offs
        tl.store(out_ptr + ob, ox, mask=mask)
        tl.store(out_ptr + ob + n_samples, oy, mask=mask)
        tl.store(out_ptr + ob + 2 * n_samples, oz, mask=mask)
    else:
        ob = offs * n_atoms * 3 + i * 3
        tl.store(out_ptr + ob + 0, ox, mask=mask)
        tl.store(out_ptr + ob + 1, oy, mask=mask)
        tl.store(out_ptr + ob + 2, oz, mask=mask)


# ---------------------------------------------------------------------------
# backward kernel
# ---------------------------------------------------------------------------
@triton.jit
def zm_backward_kernel(
    D2_ptr: tl.tensor,
    slot_ptr: tl.tensor,
    bond_ptr: tl.tensor,
    angle_ptr: tl.tensor,
    tors_ptr: tl.tensor,
    torsions_ptr: tl.tensor,
    quat_ptr: tl.tensor,
    Linv_ptr: tl.tensor,
    pos_ptr: tl.tensor,
    gpos_ptr: tl.tensor,
    gout_ptr: tl.tensor,
    gquat_ptr: tl.tensor,
    gt_ptr: tl.tensor,
    gphi_ptr: tl.tensor,
    n_atoms: tl.tensor,
    n_samples: tl.tensor,
    n_tors: tl.tensor,
    ASTRIDE: tl.tensor,
    GOUT_ATOM_MAJOR: tl.constexpr,
    BLOCK_S: tl.constexpr,
) -> None:
    """Fused Triton reverse sweep computing coordinate, torsion, quaternion and translation gradients."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_S + tl.arange(0, BLOCK_S)
    mask = offs < n_samples

    qa = tl.load(quat_ptr + offs * 4 + 0, mask=mask, other=0.0)
    qb = tl.load(quat_ptr + offs * 4 + 1, mask=mask, other=0.0)
    qc = tl.load(quat_ptr + offs * 4 + 2, mask=mask, other=0.0)
    qd = tl.load(quat_ptr + offs * 4 + 3, mask=mask, other=0.0)
    A00, A01, A02, A10, A11, A12, A20, A21, A22 = _quat_to_A(qa, qb, qc, qd, Linv_ptr)

    a00 = tl.zeros((BLOCK_S,), dtype=tl.float32)
    a01 = tl.zeros((BLOCK_S,), dtype=tl.float32)
    a02 = tl.zeros((BLOCK_S,), dtype=tl.float32)
    a10 = tl.zeros((BLOCK_S,), dtype=tl.float32)
    a11 = tl.zeros((BLOCK_S,), dtype=tl.float32)
    a12 = tl.zeros((BLOCK_S,), dtype=tl.float32)
    a20 = tl.zeros((BLOCK_S,), dtype=tl.float32)
    a21 = tl.zeros((BLOCK_S,), dtype=tl.float32)
    a22 = tl.zeros((BLOCK_S,), dtype=tl.float32)
    s0 = tl.zeros((BLOCK_S,), dtype=tl.float32)
    s1 = tl.zeros((BLOCK_S,), dtype=tl.float32)
    s2 = tl.zeros((BLOCK_S,), dtype=tl.float32)

    for ii in range(0, n_atoms - 3):
        i = n_atoms - 1 - ii

        # GOUT_ATOM_MAJOR=True reads the gradient in the (n_atoms, 3, n_samples)
        # layout the fused intensity backward produces directly, avoiding the
        # permute+contiguous copy of the sample-major case.
        if GOUT_ATOM_MAJOR:
            gob = i * 3 * n_samples + offs
            gox = tl.load(gout_ptr + gob, mask=mask, other=0.0)
            goy = tl.load(gout_ptr + gob + n_samples, mask=mask, other=0.0)
            goz = tl.load(gout_ptr + gob + 2 * n_samples, mask=mask, other=0.0)
        else:
            gox = tl.load(gout_ptr + i * ASTRIDE + offs * 3 + 0, mask=mask, other=0.0)
            goy = tl.load(gout_ptr + i * ASTRIDE + offs * 3 + 1, mask=mask, other=0.0)
            goz = tl.load(gout_ptr + i * ASTRIDE + offs * 3 + 2, mask=mask, other=0.0)
        px = tl.load(pos_ptr + i * ASTRIDE + offs * 3 + 0, mask=mask, other=0.0)
        py = tl.load(pos_ptr + i * ASTRIDE + offs * 3 + 1, mask=mask, other=0.0)
        pz = tl.load(pos_ptr + i * ASTRIDE + offs * 3 + 2, mask=mask, other=0.0)

        a00 += gox * px
        a01 += gox * py
        a02 += gox * pz
        a10 += goy * px
        a11 += goy * py
        a12 += goy * pz
        a20 += goz * px
        a21 += goz * py
        a22 += goz * pz
        s0 += gox
        s1 += goy
        s2 += goz

        gpx = A00 * gox + A01 * goy + A02 * goz
        gpy = A10 * gox + A11 * goy + A12 * goz
        gpz = A20 * gox + A21 * goy + A22 * goz

        gpx += tl.load(gpos_ptr + i * ASTRIDE + offs * 3 + 0, mask=mask, other=0.0)
        gpy += tl.load(gpos_ptr + i * ASTRIDE + offs * 3 + 1, mask=mask, other=0.0)
        gpz += tl.load(gpos_ptr + i * ASTRIDE + offs * 3 + 2, mask=mask, other=0.0)

        iC = tl.load(bond_ptr + i)
        iB = tl.load(angle_ptr + i)
        iA = tl.load(tors_ptr + i)
        Cx = tl.load(pos_ptr + iC * ASTRIDE + offs * 3 + 0, mask=mask, other=0.0)
        Cy = tl.load(pos_ptr + iC * ASTRIDE + offs * 3 + 1, mask=mask, other=0.0)
        Cz = tl.load(pos_ptr + iC * ASTRIDE + offs * 3 + 2, mask=mask, other=0.0)
        Bx = tl.load(pos_ptr + iB * ASTRIDE + offs * 3 + 0, mask=mask, other=0.0)
        By = tl.load(pos_ptr + iB * ASTRIDE + offs * 3 + 1, mask=mask, other=0.0)
        Bz = tl.load(pos_ptr + iB * ASTRIDE + offs * 3 + 2, mask=mask, other=0.0)
        Ax = tl.load(pos_ptr + iA * ASTRIDE + offs * 3 + 0, mask=mask, other=0.0)
        Ay = tl.load(pos_ptr + iA * ASTRIDE + offs * 3 + 1, mask=mask, other=0.0)
        Az = tl.load(pos_ptr + iA * ASTRIDE + offs * 3 + 2, mask=mask, other=0.0)

        ux = Cx - Bx
        uy = Cy - By
        uz = Cz - Bz
        rsu = 1.0 / tl.sqrt(ux * ux + uy * uy + uz * uz)
        bcx = ux * rsu
        bcy = uy * rsu
        bcz = uz * rsu

        vx = Bx - Ax
        vy = By - Ay
        vz = Bz - Az
        wx = vy * bcz - vz * bcy
        wy = vz * bcx - vx * bcz
        wz = vx * bcy - vy * bcx
        rsw = 1.0 / tl.sqrt(wx * wx + wy * wy + wz * wz)
        nx = wx * rsw
        ny = wy * rsw
        nz = wz * rsw

        nbx = ny * bcz - nz * bcy
        nby = nz * bcx - nx * bcz
        nbz = nx * bcy - ny * bcx

        d0 = tl.load(D2_ptr + i * 3 + 0)
        d1_raw = tl.load(D2_ptr + i * 3 + 1)
        d2_raw = tl.load(D2_ptr + i * 3 + 2)
        slot = tl.load(slot_ptr + i)
        sl = tl.maximum(slot, 0)
        phi = tl.load(torsions_ptr + offs * n_tors + sl, mask=mask, other=0.0)
        d1 = d1_raw * tl.where(slot >= 0, tl.cos(phi), 1.0)
        d2 = d2_raw * tl.where(slot >= 0, tl.sin(phi), 1.0)

        # d1 = D2_1*cos(phi) and d2 = D2_2*sin(phi), so
        #    d/dphi = gd1 * (-D2_1 sin(phi)) + gd2 * (D2_2 cos(phi))
        gd1 = gpx * nbx + gpy * nby + gpz * nbz
        gd2 = gpx * nx + gpy * ny + gpz * nz
        gphi = gd1 * (-d1_raw * tl.sin(phi)) + gd2 * (d2_raw * tl.cos(phi))
        # each refinable torsion slot belongs to exactly one atom, so this is
        # the ONLY write to (sample, slot) - store directly, no read-modify-write
        tl.store(gphi_ptr + offs * n_tors + sl, gphi, mask=mask & (slot >= 0))

        gbcx = gpx * d0
        gbcy = gpy * d0
        gbcz = gpz * d0
        gnbx = gpx * d1
        gnby = gpy * d1
        gnbz = gpz * d1
        gnx = gpx * d2
        gny = gpy * d2
        gnz = gpz * d2
        gcx = gpx
        gcy = gpy
        gcz = gpz

        # nb = n x bc
        gnx += bcy * gnbz - bcz * gnby
        gny += bcz * gnbx - bcx * gnbz
        gnz += bcx * gnby - bcy * gnbx
        gbcx += gnby * nz - gnbz * ny
        gbcy += gnbz * nx - gnbx * nz
        gbcz += gnbx * ny - gnby * nx

        # n = w/|w|
        gnd = gnx * nx + gny * ny + gnz * nz
        gwx = (gnx - nx * gnd) * rsw
        gwy = (gny - ny * gnd) * rsw
        gwz = (gnz - nz * gnd) * rsw

        # w = v x bc
        gvx = bcy * gwz - bcz * gwy
        gvy = bcz * gwx - bcx * gwz
        gvz = bcx * gwy - bcy * gwx
        gbcx += gwy * vz - gwz * vy
        gbcy += gwz * vx - gwx * vz
        gbcz += gwx * vy - gwy * vx

        # bc = u/|u|
        gbd = gbcx * bcx + gbcy * bcy + gbcz * bcz
        gux = (gbcx - bcx * gbd) * rsu
        guy = (gbcy - bcy * gbd) * rsu
        guz = (gbcz - bcz * gbd) * rsu

        gcx += gux
        gcy += guy
        gcz += guz
        gbx = -gux + gvx
        gby = -guy + gvy
        gbz = -guz + gvz
        gax = -gvx
        gay = -gvy
        gaz = -gvz

        ob = iC * ASTRIDE + offs * 3
        tl.store(
            gpos_ptr + ob + 0,
            tl.load(gpos_ptr + ob + 0, mask=mask, other=0.0) + gcx,
            mask=mask,
        )
        tl.store(
            gpos_ptr + ob + 1,
            tl.load(gpos_ptr + ob + 1, mask=mask, other=0.0) + gcy,
            mask=mask,
        )
        tl.store(
            gpos_ptr + ob + 2,
            tl.load(gpos_ptr + ob + 2, mask=mask, other=0.0) + gcz,
            mask=mask,
        )
        oa = iB * ASTRIDE + offs * 3
        tl.store(
            gpos_ptr + oa + 0,
            tl.load(gpos_ptr + oa + 0, mask=mask, other=0.0) + gbx,
            mask=mask,
        )
        tl.store(
            gpos_ptr + oa + 1,
            tl.load(gpos_ptr + oa + 1, mask=mask, other=0.0) + gby,
            mask=mask,
        )
        tl.store(
            gpos_ptr + oa + 2,
            tl.load(gpos_ptr + oa + 2, mask=mask, other=0.0) + gbz,
            mask=mask,
        )
        ot = iA * ASTRIDE + offs * 3
        tl.store(
            gpos_ptr + ot + 0,
            tl.load(gpos_ptr + ot + 0, mask=mask, other=0.0) + gax,
            mask=mask,
        )
        tl.store(
            gpos_ptr + ot + 1,
            tl.load(gpos_ptr + ot + 1, mask=mask, other=0.0) + gay,
            mask=mask,
        )
        tl.store(
            gpos_ptr + ot + 2,
            tl.load(gpos_ptr + ot + 2, mask=mask, other=0.0) + gaz,
            mask=mask,
        )

    # atoms 0..2: rigid transform only, no chain and (guarded) no refinable torsion
    for j in tl.static_range(3):
        if GOUT_ATOM_MAJOR:
            gob = j * 3 * n_samples + offs
            gox = tl.load(gout_ptr + gob, mask=mask, other=0.0)
            goy = tl.load(gout_ptr + gob + n_samples, mask=mask, other=0.0)
            goz = tl.load(gout_ptr + gob + 2 * n_samples, mask=mask, other=0.0)
        else:
            gox = tl.load(gout_ptr + j * ASTRIDE + offs * 3 + 0, mask=mask, other=0.0)
            goy = tl.load(gout_ptr + j * ASTRIDE + offs * 3 + 1, mask=mask, other=0.0)
            goz = tl.load(gout_ptr + j * ASTRIDE + offs * 3 + 2, mask=mask, other=0.0)
        px = tl.load(pos_ptr + j * ASTRIDE + offs * 3 + 0, mask=mask, other=0.0)
        py = tl.load(pos_ptr + j * ASTRIDE + offs * 3 + 1, mask=mask, other=0.0)
        pz = tl.load(pos_ptr + j * ASTRIDE + offs * 3 + 2, mask=mask, other=0.0)
        a00 += gox * px
        a01 += gox * py
        a02 += gox * pz
        a10 += goy * px
        a11 += goy * py
        a12 += goy * pz
        a20 += goz * px
        a21 += goz * py
        a22 += goz * pz
        s0 += gox
        s1 += goy
        s2 += goz

    _rigid_grad_epilogue(
        a00,
        a01,
        a02,
        a10,
        a11,
        a12,
        a20,
        a21,
        a22,
        s0,
        s1,
        s2,
        qa,
        qb,
        qc,
        qd,
        Linv_ptr,
        gquat_ptr,
        gt_ptr,
        offs,
        mask,
    )


@triton.jit
def _rigid_grad_epilogue(
    a00: tl.tensor,
    a01: tl.tensor,
    a02: tl.tensor,
    a10: tl.tensor,
    a11: tl.tensor,
    a12: tl.tensor,
    a20: tl.tensor,
    a21: tl.tensor,
    a22: tl.tensor,
    s0: tl.tensor,
    s1: tl.tensor,
    s2: tl.tensor,
    qa: tl.tensor,
    qb: tl.tensor,
    qc: tl.tensor,
    qd: tl.tensor,
    Linv_ptr: tl.tensor,
    gquat_ptr: tl.tensor,
    gt_ptr: tl.tensor,
    offs: tl.tensor,
    mask: tl.tensor,
) -> None:
    """Accumulated dL9/translation sums -> quaternion and translation gradients.

    Shared by the chain backward and the rigid-transform backward: the rigid
    transform out = p @ A + t has exactly the same A-accumulators, so the
    quaternion Jacobian (including get_rotation_matrices' transpose convention)
    is identical. Stores gquat (n_samples, 4) and gt (n_samples, 3).
    """
    # The accumulators hold dL9 = d(A^T) (L9 = A^T flattened row-major), so
    # dA[i][k] = acc[k*3 + i]:
    dA00 = a00
    dA01 = a10
    dA02 = a20
    dA10 = a01
    dA11 = a11
    dA12 = a21
    dA20 = a02
    dA21 = a12
    dA22 = a22
    # dR = dA @ Linv^T  (A = R @ Linv)
    li00 = tl.load(Linv_ptr + 0)
    li01 = tl.load(Linv_ptr + 1)
    li02 = tl.load(Linv_ptr + 2)
    li10 = tl.load(Linv_ptr + 3)
    li11 = tl.load(Linv_ptr + 4)
    li12 = tl.load(Linv_ptr + 5)
    li20 = tl.load(Linv_ptr + 6)
    li21 = tl.load(Linv_ptr + 7)
    li22 = tl.load(Linv_ptr + 8)
    dR00 = dA00 * li00 + dA01 * li01 + dA02 * li02
    dR01 = dA00 * li10 + dA01 * li11 + dA02 * li12
    dR02 = dA00 * li20 + dA01 * li21 + dA02 * li22
    dR10 = dA10 * li00 + dA11 * li01 + dA12 * li02
    dR11 = dA10 * li10 + dA11 * li11 + dA12 * li12
    dR12 = dA10 * li20 + dA11 * li21 + dA12 * li22
    dR20 = dA20 * li00 + dA21 * li01 + dA22 * li02
    dR21 = dA20 * li10 + dA21 * li11 + dA22 * li12
    dR22 = dA20 * li20 + dA21 * li21 + dA22 * li22
    # gradient wrt the unit quaternion. dR_function = dA @ Linv^T (computed
    # below as dR*), and since get_rotation_matrices returns the transpose of
    # the conventional formula, the conventional-formula gradient is its
    # transpose: dconv[k][j] = dRF[j][k]. Substituting into the conventional
    # Jacobian gives the coefficient pattern below.
    n_q = tl.sqrt(qa * qa + qb * qb + qc * qc + qd * qd)
    an = qa / n_q
    bn = qb / n_q
    cn = qc / n_q
    dn = qd / n_q
    ga = (
        -2.0 * dn * dR10
        + 2.0 * cn * dR20
        + 2.0 * dn * dR01
        - 2.0 * bn * dR21
        - 2.0 * cn * dR02
        + 2.0 * bn * dR12
    )
    gb = (
        2.0 * cn * dR10
        + 2.0 * dn * dR20
        + 2.0 * cn * dR01
        - 4.0 * bn * dR11
        - 2.0 * an * dR21
        + 2.0 * dn * dR02
        + 2.0 * an * dR12
        - 4.0 * bn * dR22
    )
    gc = (
        -4.0 * cn * dR00
        + 2.0 * bn * dR10
        + 2.0 * an * dR20
        + 2.0 * bn * dR01
        + 2.0 * dn * dR21
        - 2.0 * an * dR02
        + 2.0 * dn * dR12
        - 4.0 * cn * dR22
    )
    gd = (
        -4.0 * dn * dR00
        - 2.0 * an * dR10
        + 2.0 * bn * dR20
        + 2.0 * an * dR01
        - 4.0 * dn * dR11
        + 2.0 * cn * dR21
        + 2.0 * bn * dR02
        + 2.0 * cn * dR12
    )
    # backward through rot = q / |q|: dq = (g - rot*(g.rot)) / |q|
    dot = ga * an + gb * bn + gc * cn + gd * dn
    tl.store(gquat_ptr + offs * 4 + 0, (ga - an * dot) / n_q, mask=mask)
    tl.store(gquat_ptr + offs * 4 + 1, (gb - bn * dot) / n_q, mask=mask)
    tl.store(gquat_ptr + offs * 4 + 2, (gc - cn * dot) / n_q, mask=mask)
    tl.store(gquat_ptr + offs * 4 + 3, (gd - dn * dot) / n_q, mask=mask)
    tl.store(gt_ptr + offs * 3 + 0, s0, mask=mask)
    tl.store(gt_ptr + offs * 3 + 1, s1, mask=mask)
    tl.store(gt_ptr + offs * 3 + 2, s2, mask=mask)


# ---------------------------------------------------------------------------
# topology holder, cached because it is rebuilt from the same tensors on every
# optimiser iteration but only changes between GALLOP runs
# ---------------------------------------------------------------------------
class _Fragment:
    __slots__ = (
        "D2",
        "slot",
        "bond",
        "angle",
        "tors",
        "n_atoms",
        "n_tors",
        "_keepalive",
    )

    def __init__(
        self,
        D2: torch.Tensor,
        slot: torch.Tensor,
        bond: torch.Tensor,
        angle: torch.Tensor,
        tors: torch.Tensor,
        n_tors: int,
        keepalive: tuple[Any, ...],
    ) -> None:
        """Store cached fragment topology tensors."""
        self.D2 = D2
        self.slot = slot
        self.bond = bond
        self.angle = angle
        self.tors = tors
        self.n_atoms = int(D2.shape[0])
        self.n_tors = int(n_tors)
        self._keepalive = keepalive


_FRAGMENT_CACHE = {}
_FRAGMENT_CACHE_ORDER = []
_MAX_CACHED = 8


def _build_fragment(
    initial_D2: torch.Tensor,
    ref_indices: torch.Tensor,
    bond: torch.Tensor,
    angle: torch.Tensor,
    tors: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Validate inputs and build the cached topology holder for one flexible fragment."""
    D2_all = initial_D2
    if D2_all.ndim != 3 or D2_all.shape[2] != 3:
        raise Unsupported("unexpected initial_D2 shape")
    n_samples = D2_all.shape[0]
    # initial_D2 is built with .repeat() from a single template, so every sample
    # is identical. Verify cheaply rather than assume.
    if n_samples > 1:
        for r in {n_samples // 2, n_samples - 1}:
            if not torch.equal(D2_all[r], D2_all[0]):
                raise Unsupported("initial_D2 is not sample-invariant")

    D2 = D2_all[0].contiguous()
    n_atoms = D2.shape[0]
    refs = ref_indices.reshape(-1)
    n_tors = int(refs.numel())
    if (refs < 3).any().item():
        raise Unsupported("refinable torsion defined on one of the first 3 atoms")

    # int32 indices: these are loaded as scalars inside the per-atom loops, so
    # half the load width for free. Products (index * ASTRIDE) stay far below
    # 2^31 for any realistic fragment/sample count.
    slot = torch.full((n_atoms,), -1, dtype=torch.int32, device=D2.device)
    if n_tors:
        slot[refs] = torch.arange(n_tors, device=D2.device, dtype=torch.int32)
    slot = slot.contiguous()
    idx32 = (
        bond.contiguous().to(torch.int32),
        angle.contiguous().to(torch.int32),
        tors.contiguous().to(torch.int32),
    )
    # No amplitude table: the kernel scales the *stored* D2 columns 1 and 2 by
    # cos/sin of the torsion, exactly as modify_D2 does. For refinable atoms those
    # stored columns already equal R*sin(theta) (they were pre-divided by cos/sin
    # of the reference torsion in fragments.py), so hypot(D2[:,1], D2[:,2]) would
    # be sqrt(2) too large - which is a bug this comment exists to prevent.
    frag = _Fragment(
        D2,
        slot,
        idx32[0],
        idx32[1],
        idx32[2],
        n_tors,
        (initial_D2, ref_indices, bond, angle, tors),
    )
    return frag


def _tensor_cache_key(tensor: torch.Tensor) -> tuple[int, tuple[int, ...], str, str]:
    """Return identity, shape, dtype and device key fields for a cached tensor."""
    return (id(tensor), tuple(tensor.shape), str(tensor.dtype), str(tensor.device))


def _fragment_cache_key(
    tensors: tuple[torch.Tensor, ...],
) -> tuple[tuple[int, tuple[int, ...], str, str], ...]:
    """Return the complete cache key for one fragment's topology tensors."""
    return tuple(_tensor_cache_key(tensor) for tensor in tensors)


def _get_fragment(
    key: tuple[Any, ...],
    initial_D2: torch.Tensor,
    ref_indices: torch.Tensor,
    bond: torch.Tensor,
    angle: torch.Tensor,
    tors: torch.Tensor,
) -> _Fragment:
    """Return a cached fragment topology, building it on first use."""
    run_cache = active_run_cache("fragment")
    if run_cache is not None:
        frag = run_cache.get(key)
    else:
        frag = _FRAGMENT_CACHE.get(key)
    if frag is not None:
        return frag
    frag = _build_fragment(initial_D2, ref_indices, bond, angle, tors)
    if run_cache is not None:
        run_cache[key] = frag
    else:
        _FRAGMENT_CACHE[key] = frag
        _FRAGMENT_CACHE_ORDER.append(key)
        while len(_FRAGMENT_CACHE_ORDER) > _MAX_CACHED:
            _FRAGMENT_CACHE.pop(_FRAGMENT_CACHE_ORDER.pop(0), None)
    return frag


# ---------------------------------------------------------------------------
# autograd bridge for the fused chain
# ---------------------------------------------------------------------------
class _FusedChain(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        torsions: torch.Tensor,
        quat: torch.Tensor,
        t: torch.Tensor,
        Linv: torch.Tensor,
        D2: torch.Tensor,
        slot: torch.Tensor,
        bond: torch.Tensor,
        angle: torch.Tensor,
        tors: torch.Tensor,
        n_atoms: int,
        n_tors: int,
        block_s: int,
        atom_major: bool = False,
    ) -> torch.Tensor:
        """Launch the fused forward chain kernel and cache state for backward."""
        n_samples = torsions.shape[0]
        device = torsions.device
        scratch = torch.empty(
            (n_atoms, n_samples, 3), dtype=torch.float32, device=device
        )
        if atom_major:
            out = torch.empty(
                (n_atoms, 3, n_samples), dtype=torch.float32, device=device
            )
        else:
            out = torch.empty(
                (n_samples, n_atoms, 3), dtype=torch.float32, device=device
            )
        grid = (triton.cdiv(n_samples, block_s),)
        zm_forward_kernel[grid](
            D2,
            slot,
            bond,
            angle,
            tors,
            torsions,
            quat,
            Linv,
            t,
            scratch,
            out,
            n_atoms,
            n_samples,
            n_tors,
            n_samples * 3,
            WRITE_OUT=True,
            ATOM_MAJOR=atom_major,
            BLOCK_S=block_s,
        )
        ctx.save_for_backward(torsions, quat, Linv, scratch)
        ctx.topology = (D2, slot, bond, angle, tors)
        ctx.n_atoms = n_atoms
        ctx.n_tors = n_tors
        ctx.block_s = block_s
        ctx.atom_major = atom_major
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor | None) -> tuple[Any, ...]:
        """Launch the fused backward chain kernel and return gradients for all inputs."""
        torsions, quat, Linv, scratch = ctx.saved_tensors
        D2, slot, bond, angle, tors = ctx.topology
        n_atoms, n_tors, block_s = ctx.n_atoms, ctx.n_tors, ctx.block_s
        n_samples = torsions.shape[0]
        device = torsions.device

        if grad_out is None:
            return (None,) * 13

        if ctx.atom_major:
            # grad arrives as (n_atoms, 3, n_samples) - the fused intensity
            # backward emits exactly this layout, so no copy is needed
            gout = grad_out.contiguous()
        else:
            gout = grad_out.permute(1, 0, 2).contiguous()  # -> atom-major
        gpos = torch.zeros((n_atoms, n_samples, 3), dtype=torch.float32, device=device)
        gquat = torch.zeros((n_samples, 4), dtype=torch.float32, device=device)
        gt = torch.zeros((n_samples, 3), dtype=torch.float32, device=device)
        gphi = torch.zeros((n_samples, n_tors), dtype=torch.float32, device=device)

        grid = (triton.cdiv(n_samples, block_s),)
        zm_backward_kernel[grid](
            D2,
            slot,
            bond,
            angle,
            tors,
            torsions,
            quat,
            Linv,
            scratch,
            gpos,
            gout,
            gquat,
            gt,
            gphi,
            n_atoms,
            n_samples,
            n_tors,
            n_samples * 3,
            GOUT_ATOM_MAJOR=ctx.atom_major,
            BLOCK_S=block_s,
        )
        return (
            gphi,
            gquat,
            gt,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


# ---------------------------------------------------------------------------
# rigid-body transform: cart coords are shared across samples (tensor_prep
# builds them by repeating the Z-matrix's initial_cartesian), so only the
# quaternion -> R -> A -> transform runs per sample. Reuses the same
# _quat_to_A / _store_out / _rigid_grad_epilogue helpers as the chain kernels.
# ---------------------------------------------------------------------------
@triton.jit
def rigid_forward_kernel(
    cart_ptr: tl.tensor,  # (n_atoms, 3) shared Cartesian coordinates
    quat_ptr: tl.tensor,
    Linv_ptr: tl.tensor,
    t_ptr: tl.tensor,
    out_ptr: tl.tensor,
    n_atoms: tl.tensor,
    n_samples: tl.tensor,
    ATOM_MAJOR: tl.constexpr,
    BLOCK_S: tl.constexpr,
) -> None:
    """Triton kernel applying quaternion rotation and translation to rigid-body coordinates."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_S + tl.arange(0, BLOCK_S)
    mask = offs < n_samples
    qa = tl.load(quat_ptr + offs * 4 + 0, mask=mask, other=0.0)
    qb = tl.load(quat_ptr + offs * 4 + 1, mask=mask, other=0.0)
    qc = tl.load(quat_ptr + offs * 4 + 2, mask=mask, other=0.0)
    qd = tl.load(quat_ptr + offs * 4 + 3, mask=mask, other=0.0)
    A00, A01, A02, A10, A11, A12, A20, A21, A22 = _quat_to_A(qa, qb, qc, qd, Linv_ptr)
    tx = tl.load(t_ptr + offs * 3 + 0, mask=mask, other=0.0)
    ty = tl.load(t_ptr + offs * 3 + 1, mask=mask, other=0.0)
    tz = tl.load(t_ptr + offs * 3 + 2, mask=mask, other=0.0)
    for i in range(0, n_atoms):
        px = tl.load(cart_ptr + i * 3 + 0)
        py = tl.load(cart_ptr + i * 3 + 1)
        pz = tl.load(cart_ptr + i * 3 + 2)
        ox = A00 * px + A10 * py + A20 * pz + tx
        oy = A01 * px + A11 * py + A21 * pz + ty
        oz = A02 * px + A12 * py + A22 * pz + tz
        _store_out(out_ptr, i, n_atoms, n_samples, offs, ox, oy, oz, mask, ATOM_MAJOR)


@triton.jit
def rigid_backward_kernel(
    cart_ptr: tl.tensor,
    quat_ptr: tl.tensor,
    Linv_ptr: tl.tensor,
    gout_ptr: tl.tensor,
    gquat_ptr: tl.tensor,
    gt_ptr: tl.tensor,
    n_atoms: tl.tensor,
    n_samples: tl.tensor,
    ASTRIDE: tl.tensor,
    GOUT_ATOM_MAJOR: tl.constexpr,
    BLOCK_S: tl.constexpr,
) -> None:
    """Triton kernel computing quaternion and translation gradients for a rigid body."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_S + tl.arange(0, BLOCK_S)
    mask = offs < n_samples
    qa = tl.load(quat_ptr + offs * 4 + 0, mask=mask, other=0.0)
    qb = tl.load(quat_ptr + offs * 4 + 1, mask=mask, other=0.0)
    qc = tl.load(quat_ptr + offs * 4 + 2, mask=mask, other=0.0)
    qd = tl.load(quat_ptr + offs * 4 + 3, mask=mask, other=0.0)

    a00 = tl.zeros((BLOCK_S,), dtype=tl.float32)
    a01 = tl.zeros((BLOCK_S,), dtype=tl.float32)
    a02 = tl.zeros((BLOCK_S,), dtype=tl.float32)
    a10 = tl.zeros((BLOCK_S,), dtype=tl.float32)
    a11 = tl.zeros((BLOCK_S,), dtype=tl.float32)
    a12 = tl.zeros((BLOCK_S,), dtype=tl.float32)
    a20 = tl.zeros((BLOCK_S,), dtype=tl.float32)
    a21 = tl.zeros((BLOCK_S,), dtype=tl.float32)
    a22 = tl.zeros((BLOCK_S,), dtype=tl.float32)
    s0 = tl.zeros((BLOCK_S,), dtype=tl.float32)
    s1 = tl.zeros((BLOCK_S,), dtype=tl.float32)
    s2 = tl.zeros((BLOCK_S,), dtype=tl.float32)

    for i in range(0, n_atoms):
        if GOUT_ATOM_MAJOR:
            gob = i * 3 * n_samples + offs
            gox = tl.load(gout_ptr + gob, mask=mask, other=0.0)
            goy = tl.load(gout_ptr + gob + n_samples, mask=mask, other=0.0)
            goz = tl.load(gout_ptr + gob + 2 * n_samples, mask=mask, other=0.0)
        else:
            # gout was permuted to (n_atoms, n_samples, 3), same as the chain
            # backward's sample-major convention
            gox = tl.load(gout_ptr + i * ASTRIDE + offs * 3 + 0, mask=mask, other=0.0)
            goy = tl.load(gout_ptr + i * ASTRIDE + offs * 3 + 1, mask=mask, other=0.0)
            goz = tl.load(gout_ptr + i * ASTRIDE + offs * 3 + 2, mask=mask, other=0.0)
        px = tl.load(cart_ptr + i * 3 + 0)
        py = tl.load(cart_ptr + i * 3 + 1)
        pz = tl.load(cart_ptr + i * 3 + 2)
        a00 += gox * px
        a01 += gox * py
        a02 += gox * pz
        a10 += goy * px
        a11 += goy * py
        a12 += goy * pz
        a20 += goz * px
        a21 += goz * py
        a22 += goz * pz
        s0 += gox
        s1 += goy
        s2 += goz

    _rigid_grad_epilogue(
        a00,
        a01,
        a02,
        a10,
        a11,
        a12,
        a20,
        a21,
        a22,
        s0,
        s1,
        s2,
        qa,
        qb,
        qc,
        qd,
        Linv_ptr,
        gquat_ptr,
        gt_ptr,
        offs,
        mask,
    )


_CART_SHARED_CACHE = {}
_CART_ORDER = []
_MAX_CART = 8


def _shared_cart(cart: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """Collapse a sample-repeated (n_samples, n_atoms, 3) rigid-coordinate
    tensor to the shared (n_atoms, 3), verifying sample-invariance once per
    tensor (cached, so the torch.equal sync runs once, not per iteration)."""
    key = (cart.data_ptr(), tuple(cart.shape), str(cart.device))
    run_cache = active_run_cache("cart")
    if run_cache is not None:
        hit = run_cache.get(key)
    else:
        hit = _CART_SHARED_CACHE.get(key)
    if hit is not None:
        return hit
    if cart.dim() != 3 or cart.shape[2] != 3:
        raise Unsupported("unexpected init_cart_coords shape")
    if cart.shape[0] > 1 and not torch.equal(cart[0], cart[-1]):
        raise Unsupported("rigid cart coords are not sample-invariant")
    shared = cart[0].contiguous()
    hit = (shared, (cart,))  # keepalive: data_ptr is part of the key
    if run_cache is not None:
        run_cache[key] = hit
    else:
        _CART_SHARED_CACHE[key] = hit
        _CART_ORDER.append(key)
        while len(_CART_ORDER) > _MAX_CART:
            _CART_SHARED_CACHE.pop(_CART_ORDER.pop(0), None)
    return hit


class _RigidTransform(torch.autograd.Function):
    """Fused rigid-body transform: fractional = cart @ A(quat) + translation."""

    @staticmethod
    def forward(
        ctx: Any,
        cart: torch.Tensor,
        quat: torch.Tensor,
        t: torch.Tensor,
        Linv: torch.Tensor,
        block_s: int,
        atom_major: bool = False,
    ) -> torch.Tensor:
        """Run the fused rigid-body transform and save tensors for backward."""
        n_samples = quat.shape[0]
        n_atoms = cart.shape[0]
        device = cart.device
        if atom_major:
            out = torch.empty(
                (n_atoms, 3, n_samples), dtype=torch.float32, device=device
            )
        else:
            out = torch.empty(
                (n_samples, n_atoms, 3), dtype=torch.float32, device=device
            )
        grid = (triton.cdiv(n_samples, block_s),)
        rigid_forward_kernel[grid](
            cart,
            quat,
            Linv,
            t,
            out,
            n_atoms,
            n_samples,
            ATOM_MAJOR=atom_major,
            BLOCK_S=block_s,
        )
        ctx.save_for_backward(cart, quat, Linv)
        ctx.block_s = block_s
        ctx.atom_major = atom_major
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor | None) -> tuple[Any, ...]:
        """Run the fused rigid-body backward kernel and return quaternion and translation gradients."""
        cart, quat, Linv = ctx.saved_tensors
        n_samples = quat.shape[0]
        n_atoms = cart.shape[0]
        if grad_out is None:
            return (None,) * 6
        if ctx.atom_major:
            gout = grad_out.contiguous()
        else:
            gout = grad_out.permute(1, 0, 2).contiguous()
        gquat = torch.zeros((n_samples, 4), dtype=torch.float32, device=cart.device)
        gt = torch.zeros((n_samples, 3), dtype=torch.float32, device=cart.device)
        grid = (triton.cdiv(n_samples, ctx.block_s),)
        rigid_backward_kernel[grid](
            cart,
            quat,
            Linv,
            gout,
            gquat,
            gt,
            n_atoms,
            n_samples,
            n_samples * 3,
            GOUT_ATOM_MAJOR=ctx.atom_major,
            BLOCK_S=ctx.block_s,
        )
        return None, gquat, gt, None, None, None


# ---------------------------------------------------------------------------
# drop-in replacement for gallop.core.geometry.asymmetric_coords
# ---------------------------------------------------------------------------
_ANNOUNCED = False


def _announce(block_s: int) -> None:
    """Log the one-time notice that the fused Triton ZM-to-Cart path is active."""
    global _ANNOUNCED
    if not _ANNOUNCED:
        _ANNOUNCED = True
        logger.info(
            "using fused Triton ZM->Cart kernels (block size %s)",
            block_s,
        )


def get_asymmetric_coords(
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
    block_s: int = DEFAULT_BLOCK_S,
) -> torch.Tensor:
    """Reference-compatible entry point, with the chain evaluated in Triton.

    Everything the reference does that is not the chain - quaternion handling,
    the rigid transform, single-atom fragments and the concatenation of
    fragments - is performed identically here in PyTorch.

    atom_major=True returns the coordinates as (n_atoms, 3, n_samples) instead
    of (n_samples, n_atoms, 3). This is the layout the fused intensity kernels
    consume directly, and the chain kernel emits it with fully coalesced
    stores; the fused pipeline in chisqd.get_chisqd uses it to avoid two
    permute+contiguous copies per iteration. The default remains the
    reference-compatible sample-major layout (restraints etc. consume that).
    """
    if not torch.is_tensor(external) or not external.is_cuda:
        raise Unsupported("not a CUDA tensor")
    if external.dtype != torch.float32:
        raise Unsupported(f"dtype {external.dtype} is not supported")

    n_samples = external.shape[0]
    if internal.shape[0] != n_samples:
        raise Unsupported("external/internal sample count mismatch")
    if block_s <= 0:
        raise Unsupported("block size must be positive")

    flexible = [i for i, dof in enumerate(zmatrices_degrees_of_freedom) if dof > 7]
    total_tors = sum(int(torsion_refinable_indices[i].numel()) for i in flexible)
    if int(internal.shape[1]) != total_tors:
        # e.g. torsion shadowing, which widens the internal tensor
        raise Unsupported(
            f"internal width {int(internal.shape[1])} != {total_tors} "
            "(torsion shadowing?)"
        )

    _announce(block_s)

    asymmetric_unit = []
    for i, zm_dof in enumerate(zmatrices_degrees_of_freedom):
        translation = external[:, position[i]].view(n_samples, 1, len(position[i]))

        if zm_dof >= 7:
            if zm_dof > 7:
                key = _fragment_cache_key(
                    (
                        initial_D2[i],
                        torsion_refinable_indices[i],
                        bond_connection[i],
                        angle_connection[i],
                        torsion_connection[i],
                    )
                )
                frag = _get_fragment(
                    key,
                    initial_D2[i],
                    torsion_refinable_indices[i],
                    bond_connection[i],
                    angle_connection[i],
                    torsion_connection[i],
                )
                if frag.n_atoms < 4:
                    raise Unsupported("fragment too small for the fused path")

                torsions = internal[:, torsion[i]].contiguous()
                rot_in = external[:, rotation[i]]  # (n_samples, 4)
                t_c = translation.reshape(n_samples, 3).contiguous()

                # The fused kernel normalises the quaternion, builds R and
                # A = R @ Linv, and applies the rigid transform itself - the
                # whole PyTorch rot prep (and its backward) is gone.
                fractional_coords = _FusedChain.apply(
                    torsions,
                    rot_in,
                    t_c,
                    lattice_inv_matrix,
                    frag.D2,
                    frag.slot,
                    frag.bond,
                    frag.angle,
                    frag.tors,
                    frag.n_atoms,
                    frag.n_tors,
                    block_s,
                    atom_major,
                )
            else:
                # rigid body: the Cartesian coordinates already exist (shared
                # across samples), so only the rotation+translation is needed
                cart = init_cart_coords[i]
                if (
                    cart.is_cuda
                    and cart.dtype == torch.float32
                    and not cart.requires_grad
                ):
                    try:
                        cart_c, _ = _shared_cart(cart)
                        rot_in = external[:, rotation[i]]
                        t_c = translation.reshape(n_samples, 3).contiguous()
                        fractional_coords = _RigidTransform.apply(
                            cart_c,
                            rot_in,
                            t_c,
                            lattice_inv_matrix,
                            block_s,
                            atom_major,
                        )
                    except Unsupported:
                        fused_ok = False
                    else:
                        fused_ok = True
                else:
                    fused_ok = False
                if not fused_ok:
                    rot_in = external[:, rotation[i]]
                    rot = rot_in.div(rot_in.norm(p=2, dim=-1, keepdim=True))
                    R = _get_rotation_matrices(rot)
                    cart_coords = init_cart_coords[i]
                    fractional_coords = _rotate_and_translate(
                        cart_coords, R, translation, lattice_inv_matrix
                    )
                    if atom_major:
                        fractional_coords = fractional_coords.permute(
                            1, 2, 0
                        ).contiguous()

            asymmetric_unit.append(fractional_coords)
        else:
            if atom_major:
                # translation is (n_samples, 1, 3) -> (1, 3, n_samples)
                asymmetric_unit.append(translation.permute(1, 2, 0).contiguous())
            else:
                asymmetric_unit.append(translation)

    return torch.cat(asymmetric_unit, dim=0 if atom_major else 1)


# imported lazily from the parent module to avoid a circular import at load time
def _get_rotation_matrices(rot: torch.Tensor) -> torch.Tensor:
    """Forward to gallop.core.geometry.get_rotation_matrices to avoid a circular import."""
    from gallop.core import geometry

    return geometry.get_rotation_matrices(rot)


def _rotate_and_translate(
    cart_coords: torch.Tensor,
    R: torch.Tensor,
    translation: torch.Tensor,
    lattice_inv_matrix: torch.Tensor,
) -> torch.Tensor:
    """Forward to gallop.core.geometry.rotate_and_translate to avoid a circular import."""
    from gallop.core import geometry

    return geometry.rotate_and_translate(
        cart_coords, R, translation, lattice_inv_matrix
    )
