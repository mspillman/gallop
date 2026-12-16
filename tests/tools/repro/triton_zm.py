"""Prototype Triton kernels for the Z-matrix -> Cartesian (NeRF) chain.

Design
------
* Parallelism is over samples; the atom chain is serial and hidden by running
  many sample-blocks concurrently.
* Positions live in an atom-major scratch buffer (n_atoms, n_samples, 3) so every
  per-atom access made by a sample-block is fully coalesced.
* Parents are reached through *pointer* arithmetic from dynamically loaded
  indices. Register indexing is illegal in Triton; pointer indexing is not. This
  means no per-topology codegen and no dependence on fragment size.
* D2 is produced per atom in-register instead of being materialised per sample.
* The backward is a fused reverse sweep. Because every Z-matrix connection points
  to an earlier atom, iterating atoms last-to-first is a valid reverse-topological
  order, so gradients accumulate in a scratch buffer with no atomics.
"""
import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# forward: internal DoF -> Cartesian scratch (+ optional sample-major output)
# ---------------------------------------------------------------------------
@triton.jit
def zm_forward_kernel(
    D2_ptr, amp_ptr, slot_ptr,               # (n_atoms,3), (n_atoms,), (n_atoms,)
    bond_ptr, angle_ptr, tors_ptr,           # (n_atoms,)
    torsions_ptr,                            # (n_samples, n_tors)
    L_ptr, t_ptr,                            # (n_samples,9), (n_samples,3)
    pos_ptr,                                 # (n_atoms,n_samples,3) atom-major
    out_ptr,                                 # (n_samples,n_atoms,3) or dummy
    n_atoms, n_samples, n_tors, ASTRIDE,
    WRITE_OUT: tl.constexpr, BLOCK_S: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_S + tl.arange(0, BLOCK_S)
    mask = offs < n_samples

    l00 = tl.load(L_ptr + offs * 9 + 0, mask=mask, other=1.0)
    l01 = tl.load(L_ptr + offs * 9 + 1, mask=mask, other=0.0)
    l02 = tl.load(L_ptr + offs * 9 + 2, mask=mask, other=0.0)
    l10 = tl.load(L_ptr + offs * 9 + 3, mask=mask, other=0.0)
    l11 = tl.load(L_ptr + offs * 9 + 4, mask=mask, other=1.0)
    l12 = tl.load(L_ptr + offs * 9 + 5, mask=mask, other=0.0)
    l20 = tl.load(L_ptr + offs * 9 + 6, mask=mask, other=0.0)
    l21 = tl.load(L_ptr + offs * 9 + 7, mask=mask, other=0.0)
    l22 = tl.load(L_ptr + offs * 9 + 8, mask=mask, other=1.0)
    tx = tl.load(t_ptr + offs * 3 + 0, mask=mask, other=0.0)
    ty = tl.load(t_ptr + offs * 3 + 1, mask=mask, other=0.0)
    tz = tl.load(t_ptr + offs * 3 + 2, mask=mask, other=0.0)

    # atoms 0..2 come straight from D2
    for j in tl.static_range(3):
        d0 = tl.load(D2_ptr + j * 3 + 0)
        slot = tl.load(slot_ptr + j)
        sl = tl.maximum(slot, 0)
        phi = tl.load(torsions_ptr + offs * n_tors + sl, mask=mask, other=0.0)
        amp = tl.load(amp_ptr + j)
        d1 = tl.where(slot >= 0, amp * tl.cos(phi), tl.load(D2_ptr + j * 3 + 1))
        d2 = tl.where(slot >= 0, amp * tl.sin(phi), tl.load(D2_ptr + j * 3 + 2))
        base = j * ASTRIDE + offs * 3
        tl.store(pos_ptr + base + 0, d0, mask=mask)
        tl.store(pos_ptr + base + 1, d1, mask=mask)
        tl.store(pos_ptr + base + 2, d2, mask=mask)
        if WRITE_OUT:
            ob = offs * n_atoms * 3 + j * 3
            tl.store(out_ptr + ob + 0, l00 * d0 + l01 * d1 + l02 * d2 + tx, mask=mask)
            tl.store(out_ptr + ob + 1, l10 * d0 + l11 * d1 + l12 * d2 + ty, mask=mask)
            tl.store(out_ptr + ob + 2, l20 * d0 + l21 * d1 + l22 * d2 + tz, mask=mask)

    # NeRF chain
    for i in range(3, n_atoms):
        iC = tl.load(bond_ptr + i)   # C: the bonded parent
        iB = tl.load(angle_ptr + i)  # B: the angle parent
        iA = tl.load(tors_ptr + i)   # A: the torsion parent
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
        amp = tl.load(amp_ptr + i)
        d1 = tl.where(slot >= 0, amp * tl.cos(phi), tl.load(D2_ptr + i * 3 + 1))
        d2 = tl.where(slot >= 0, amp * tl.sin(phi), tl.load(D2_ptr + i * 3 + 2))

        px = Cx + bcx * d0 + nbx * d1 + nx * d2
        py = Cy + bcy * d0 + nby * d1 + ny * d2
        pz = Cz + bcz * d0 + nbz * d1 + nz * d2

        tl.store(pos_ptr + i * ASTRIDE + offs * 3 + 0, px, mask=mask)
        tl.store(pos_ptr + i * ASTRIDE + offs * 3 + 1, py, mask=mask)
        tl.store(pos_ptr + i * ASTRIDE + offs * 3 + 2, pz, mask=mask)

        if WRITE_OUT:
            ob = offs * n_atoms * 3 + i * 3
            tl.store(out_ptr + ob + 0, l00 * px + l01 * py + l02 * pz + tx, mask=mask)
            tl.store(out_ptr + ob + 1, l10 * px + l11 * py + l12 * pz + ty, mask=mask)
            tl.store(out_ptr + ob + 2, l20 * px + l21 * py + l22 * pz + tz, mask=mask)


# ---------------------------------------------------------------------------
# backward: fused reverse sweep
#   in : gout (atom-major dL/d(fractional)), forward positions, L
#   out: gL, gt, gphi     (all per-sample, tiny)
# ---------------------------------------------------------------------------
@triton.jit
def zm_backward_kernel(
    D2_ptr, amp_ptr, slot_ptr, bond_ptr, angle_ptr, tors_ptr,
    torsions_ptr, L_ptr,
    pos_ptr, gpos_ptr, gout_ptr,
    gL_ptr, gt_ptr, gphi_ptr,
    n_atoms, n_samples, n_tors, ASTRIDE,
    BLOCK_S: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_S + tl.arange(0, BLOCK_S)
    mask = offs < n_samples

    l00 = tl.load(L_ptr + offs * 9 + 0, mask=mask, other=1.0)
    l01 = tl.load(L_ptr + offs * 9 + 1, mask=mask, other=0.0)
    l02 = tl.load(L_ptr + offs * 9 + 2, mask=mask, other=0.0)
    l10 = tl.load(L_ptr + offs * 9 + 3, mask=mask, other=0.0)
    l11 = tl.load(L_ptr + offs * 9 + 4, mask=mask, other=1.0)
    l12 = tl.load(L_ptr + offs * 9 + 5, mask=mask, other=0.0)
    l20 = tl.load(L_ptr + offs * 9 + 6, mask=mask, other=0.0)
    l21 = tl.load(L_ptr + offs * 9 + 7, mask=mask, other=0.0)
    l22 = tl.load(L_ptr + offs * 9 + 8, mask=mask, other=1.0)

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

        gox = tl.load(gout_ptr + i * ASTRIDE + offs * 3 + 0, mask=mask, other=0.0)
        goy = tl.load(gout_ptr + i * ASTRIDE + offs * 3 + 1, mask=mask, other=0.0)
        goz = tl.load(gout_ptr + i * ASTRIDE + offs * 3 + 2, mask=mask, other=0.0)

        px = tl.load(pos_ptr + i * ASTRIDE + offs * 3 + 0, mask=mask, other=0.0)
        py = tl.load(pos_ptr + i * ASTRIDE + offs * 3 + 1, mask=mask, other=0.0)
        pz = tl.load(pos_ptr + i * ASTRIDE + offs * 3 + 2, mask=mask, other=0.0)

        # dL/dL and dL/dt (per-sample reductions over atoms)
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

        # g_out -> gP   (gP = L^T gOut)
        gpx = l00 * gox + l10 * goy + l20 * goz
        gpy = l01 * gox + l11 * goy + l21 * goz
        gpz = l02 * gox + l12 * goy + l22 * goz

        # plus what children have already pushed into this atom
        gpx += tl.load(gpos_ptr + i * ASTRIDE + offs * 3 + 0, mask=mask, other=0.0)
        gpy += tl.load(gpos_ptr + i * ASTRIDE + offs * 3 + 1, mask=mask, other=0.0)
        gpz += tl.load(gpos_ptr + i * ASTRIDE + offs * 3 + 2, mask=mask, other=0.0)

        # rematerialise the frame from the forward positions
        iC = tl.load(bond_ptr + i)   # C: the bonded parent
        iB = tl.load(angle_ptr + i)  # B: the angle parent
        iA = tl.load(tors_ptr + i)   # A: the torsion parent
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
        amp = tl.load(amp_ptr + i)
        d1 = tl.where(slot >= 0, amp * tl.cos(phi), tl.load(D2_ptr + i * 3 + 1))
        d2 = tl.where(slot >= 0, amp * tl.sin(phi), tl.load(D2_ptr + i * 3 + 2))

        # torsion gradient
        gd1 = gpx * nbx + gpy * nby + gpz * nbz
        gd2 = gpx * nx + gpy * ny + gpz * nz
        gphi = gd1 * (-amp * tl.sin(phi)) + gd2 * (amp * tl.cos(phi))
        gp_cur = tl.load(gphi_ptr + offs * n_tors + sl, mask=mask, other=0.0)
        tl.store(gphi_ptr + offs * n_tors + sl,
                 gp_cur + tl.where(slot >= 0, gphi, 0.0), mask=mask)

        # P = C + bc*d0 + nb*d1 + n*d2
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

        # nb = n x bc   ->  grad_a = b x g ; grad_b = g x a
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

        # u = C - B ; v = B - A
        gcx += gux
        gcy += guy
        gcz += guz
        gbx = -gux + gvx
        gby = -guy + gvy
        gbz = -guz + gvz
        gax = -gvx
        gay = -gvy
        gaz = -gvz

        # scatter-add into the accumulator
        ob = iC * ASTRIDE + offs * 3
        tl.store(gpos_ptr + ob + 0,
                 tl.load(gpos_ptr + ob + 0, mask=mask, other=0.0) + gcx, mask=mask)
        tl.store(gpos_ptr + ob + 1,
                 tl.load(gpos_ptr + ob + 1, mask=mask, other=0.0) + gcy, mask=mask)
        tl.store(gpos_ptr + ob + 2,
                 tl.load(gpos_ptr + ob + 2, mask=mask, other=0.0) + gcz, mask=mask)
        oa = iB * ASTRIDE + offs * 3
        tl.store(gpos_ptr + oa + 0,
                 tl.load(gpos_ptr + oa + 0, mask=mask, other=0.0) + gbx, mask=mask)
        tl.store(gpos_ptr + oa + 1,
                 tl.load(gpos_ptr + oa + 1, mask=mask, other=0.0) + gby, mask=mask)
        tl.store(gpos_ptr + oa + 2,
                 tl.load(gpos_ptr + oa + 2, mask=mask, other=0.0) + gbz, mask=mask)
        oc = iA * ASTRIDE + offs * 3
        tl.store(gpos_ptr + oc + 0,
                 tl.load(gpos_ptr + oc + 0, mask=mask, other=0.0) + gax, mask=mask)
        tl.store(gpos_ptr + oc + 1,
                 tl.load(gpos_ptr + oc + 1, mask=mask, other=0.0) + gay, mask=mask)
        tl.store(gpos_ptr + oc + 2,
                 tl.load(gpos_ptr + oc + 2, mask=mask, other=0.0) + gaz, mask=mask)

    # atoms 0..2: rigid transform only (no chain, no refinable torsions)
    for j in tl.static_range(3):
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

    tl.store(gL_ptr + offs * 9 + 0, a00, mask=mask)
    tl.store(gL_ptr + offs * 9 + 1, a01, mask=mask)
    tl.store(gL_ptr + offs * 9 + 2, a02, mask=mask)
    tl.store(gL_ptr + offs * 9 + 3, a10, mask=mask)
    tl.store(gL_ptr + offs * 9 + 4, a11, mask=mask)
    tl.store(gL_ptr + offs * 9 + 5, a12, mask=mask)
    tl.store(gL_ptr + offs * 9 + 6, a20, mask=mask)
    tl.store(gL_ptr + offs * 9 + 7, a21, mask=mask)
    tl.store(gL_ptr + offs * 9 + 8, a22, mask=mask)
    tl.store(gt_ptr + offs * 3 + 0, s0, mask=mask)
    tl.store(gt_ptr + offs * 3 + 1, s1, mask=mask)
    tl.store(gt_ptr + offs * 3 + 2, s2, mask=mask)


# ---------------------------------------------------------------------------
# transpose helper (measured separately, needed to hand results downstream)
# ---------------------------------------------------------------------------
@triton.jit
def transpose_kernel(src_ptr, dst_ptr, n_atoms, n_samples, ASTRIDE,
                     BLOCK_A: tl.constexpr, BLOCK_S: tl.constexpr):
    pa = tl.program_id(0)
    ps = tl.program_id(1)
    ai = pa * BLOCK_A + tl.arange(0, BLOCK_A)
    si = ps * BLOCK_S + tl.arange(0, BLOCK_S)
    m = (ai < n_atoms)[:, None] & (si < n_samples)[None, :]
    for k in tl.static_range(3):
        v = tl.load(src_ptr + ai[:, None] * ASTRIDE + si[None, :] * 3 + k,
                    mask=m, other=0.0)
        tl.store(dst_ptr + si[None, :] * (n_atoms * 3) + ai[:, None] * 3 + k,
                 v, mask=m)


# ---------------------------------------------------------------------------
# host-side wrappers
# ---------------------------------------------------------------------------
class Fragment:
    """Constant topology for one Z-matrix, in device tensors."""

    def __init__(self, D2, amp, slot, bond, angle, tors, n_tors, device):
        self.n_atoms = D2.shape[0]
        self.n_tors = n_tors
        self.D2 = D2.to(device).contiguous()
        self.amp = amp.to(device).contiguous()
        self.slot = slot.to(device).contiguous()
        self.bond = bond.to(device).contiguous()
        self.angle = angle.to(device).contiguous()
        self.tors = tors.to(device).contiguous()

    @classmethod
    def from_zmatrix(cls, zm, device, ignore_H=True):
        import numpy as np
        D2 = zm.initial_D2_no_H if ignore_H else zm.initial_D2
        coords = zm.coords_radians_no_H if ignore_H else zm.coords_radians
        bond = zm.bond_connection_no_H if ignore_H else zm.bond_connection
        angle = zm.angle_connection_no_H if ignore_H else zm.angle_connection
        tors = zm.torsion_connection_no_H if ignore_H else zm.torsion_connection
        refs = (zm.torsion_refinable_indices_no_H if ignore_H
                else zm.torsion_refinable_indices)

        n_atoms = D2.shape[0]
        slot = np.full(n_atoms, -1, dtype=np.int64)
        for k, atom in enumerate(refs):
            slot[atom] = k
        # amp = R * sin(theta), taken from the Z-matrix rather than from the
        # pre-divided stored D2, to avoid inheriting a bad division
        amp = coords[:, 0] * np.sin(coords[:, 1])
        amp = np.where(slot >= 0, amp, 1.0)
        return cls(torch.as_tensor(D2, dtype=torch.float32),
                   torch.as_tensor(amp, dtype=torch.float32),
                   torch.as_tensor(slot, dtype=torch.int64),
                   torch.as_tensor(bond, dtype=torch.int64),
                   torch.as_tensor(angle, dtype=torch.int64),
                   torch.as_tensor(tors, dtype=torch.int64),
                   len(refs), device)


def forward(frag, torsions, L, t, scratch=None, out=None, block_s=128,
            write_out=True):
    n_samples = torsions.shape[0]
    dev = torsions.device
    if scratch is None:
        scratch = torch.empty((frag.n_atoms, n_samples, 3), dtype=torch.float32,
                              device=dev)
    if write_out:
        if out is None:
            out = torch.empty((n_samples, frag.n_atoms, 3), dtype=torch.float32,
                              device=dev)
    else:
        out = scratch
    grid = (triton.cdiv(n_samples, block_s),)
    zm_forward_kernel[grid](
        frag.D2, frag.amp, frag.slot, frag.bond, frag.angle, frag.tors,
        torsions, L, t, scratch, out,
        frag.n_atoms, n_samples, frag.n_tors, n_samples * 3,
        WRITE_OUT=write_out, BLOCK_S=block_s,
    )
    return scratch, out


def backward(frag, torsions, L, scratch, gout, block_s=128):
    n_samples = torsions.shape[0]
    dev = torsions.device
    gpos = torch.zeros((frag.n_atoms, n_samples, 3), dtype=torch.float32, device=dev)
    gL = torch.zeros((n_samples, 9), dtype=torch.float32, device=dev)
    gt = torch.zeros((n_samples, 3), dtype=torch.float32, device=dev)
    gphi = torch.zeros((n_samples, frag.n_tors), dtype=torch.float32, device=dev)
    grid = (triton.cdiv(n_samples, block_s),)
    zm_backward_kernel[grid](
        frag.D2, frag.amp, frag.slot, frag.bond, frag.angle, frag.tors,
        torsions, L, scratch, gpos, gout, gL, gt, gphi,
        frag.n_atoms, n_samples, frag.n_tors, n_samples * 3,
        BLOCK_S=block_s,
    )
    return gL, gt, gphi
