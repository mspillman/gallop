"""Triton kernels for the fused Z-matrix -> Cartesian chain.

Kernel definitions are split from the host driver in
:mod:`gallop.core.backends.zmchain_triton`.
"""

import triton
import triton.language as tl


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
        rsu = 1.0 / tl.maximum(tl.sqrt(ux * ux + uy * uy + uz * uz), 1e-12)
        bcx = ux * rsu
        bcy = uy * rsu
        bcz = uz * rsu

        vx = Bx - Ax
        vy = By - Ay
        vz = Bz - Az
        wx = vy * bcz - vz * bcy
        wy = vz * bcx - vx * bcz
        wz = vx * bcy - vy * bcx
        rsw = 1.0 / tl.maximum(tl.sqrt(wx * wx + wy * wy + wz * wz), 1e-12)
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
        rsu = 1.0 / tl.maximum(tl.sqrt(ux * ux + uy * uy + uz * uz), 1e-12)
        bcx = ux * rsu
        bcy = uy * rsu
        bcz = uz * rsu

        vx = Bx - Ax
        vy = By - Ay
        vz = Bz - Az
        wx = vy * bcz - vz * bcy
        wy = vz * bcx - vx * bcz
        wz = vx * bcy - vy * bcx
        rsw = 1.0 / tl.maximum(tl.sqrt(wx * wx + wy * wy + wz * wz), 1e-12)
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
