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
import triton.language as tl

from gallop.core.restraints import validate_atom_indices

if TYPE_CHECKING:
    from gallop.core.restraints import RestraintInputs


class Unsupported(Exception):
    """Raised when the fused restraint path cannot handle the given inputs."""


@triton.jit
def _load_cart(
    coords_ptr: tl.tensor,
    atom: tl.tensor,
    stride_atom: tl.tensor,
    stride_comp: tl.tensor,
    offs: tl.tensor,
    mask: tl.tensor,
    l00: tl.tensor,
    l01: tl.tensor,
    l02: tl.tensor,
    l10: tl.tensor,
    l11: tl.tensor,
    l12: tl.tensor,
    l20: tl.tensor,
    l21: tl.tensor,
    l22: tl.tensor,
) -> "tuple[tl.tensor, tl.tensor, tl.tensor]":
    """Load one atom's fractional coordinates and convert them to Cartesian."""
    base = atom * stride_atom + offs
    fx = tl.load(coords_ptr + base, mask=mask, other=0.0)
    fy = tl.load(coords_ptr + base + stride_comp, mask=mask, other=0.0)
    fz = tl.load(coords_ptr + base + 2 * stride_comp, mask=mask, other=0.0)
    return (
        fx * l00 + fy * l10 + fz * l20,
        fx * l01 + fy * l11 + fz * l21,
        fx * l02 + fy * l12 + fz * l22,
    )


@triton.jit
def _add_atom_grad(
    grad_ptr: tl.tensor,
    atom: tl.tensor,
    stride_atom: tl.tensor,
    stride_comp: tl.tensor,
    offs: tl.tensor,
    mask: tl.tensor,
    gx: tl.tensor,
    gy: tl.tensor,
    gz: tl.tensor,
    l00: tl.tensor,
    l01: tl.tensor,
    l02: tl.tensor,
    l10: tl.tensor,
    l11: tl.tensor,
    l12: tl.tensor,
    l20: tl.tensor,
    l21: tl.tensor,
    l22: tl.tensor,
) -> None:
    """Accumulate a Cartesian gradient into the atom-major fractional buffer.

    The incoming vector is differentiated with respect to Cartesian
    coordinates, so the chain rule through ``cart = frac @ lattice`` first
    multiplies it by the lattice matrix. Programs partition the sample axis
    into disjoint blocks, so sequential read-modify-write accumulation within
    one program updates one sample lane at a time without cross-program races.
    """
    fx = gx * l00 + gy * l01 + gz * l02
    fy = gx * l10 + gy * l11 + gz * l12
    fz = gx * l20 + gy * l21 + gz * l22
    base = atom * stride_atom + offs
    old_x = tl.load(grad_ptr + base, mask=mask, other=0.0)
    tl.store(grad_ptr + base, old_x + fx, mask=mask)
    old_y = tl.load(grad_ptr + base + stride_comp, mask=mask, other=0.0)
    tl.store(grad_ptr + base + stride_comp, old_y + fy, mask=mask)
    old_z = tl.load(grad_ptr + base + 2 * stride_comp, mask=mask, other=0.0)
    tl.store(grad_ptr + base + 2 * stride_comp, old_z + fz, mask=mask)


@triton.jit
def _dot3(
    ax: tl.tensor,
    ay: tl.tensor,
    az: tl.tensor,
    bx: tl.tensor,
    by: tl.tensor,
    bz: tl.tensor,
) -> tl.tensor:
    """Return the per-sample dot product of two 3-vectors."""
    return ax * bx + ay * by + az * bz


@triton.jit
def _cross3(
    ax: tl.tensor,
    ay: tl.tensor,
    az: tl.tensor,
    bx: tl.tensor,
    by: tl.tensor,
    bz: tl.tensor,
) -> "tuple[tl.tensor, tl.tensor, tl.tensor]":
    """Return the per-sample cross product of two 3-vectors."""
    return (ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx)


@triton.jit
def _restraint_forward_kernel(
    coords_ptr: tl.tensor,
    lattice_ptr: tl.tensor,
    d_atom_ptr: tl.tensor,
    d_val_ptr: tl.tensor,
    d_w_ptr: tl.tensor,
    a_atom_ptr: tl.tensor,
    a_cos_ptr: tl.tensor,
    a_w_ptr: tl.tensor,
    t_atom_ptr: tl.tensor,
    t_sin_ptr: tl.tensor,
    t_cos_ptr: tl.tensor,
    t_w_ptr: tl.tensor,
    out_ptr: tl.tensor,
    n_samples: tl.tensor,
    n_d: tl.tensor,
    n_a: tl.tensor,
    n_t: tl.tensor,
    BLOCK_S: tl.constexpr,
) -> None:
    """Compute weighted restraint penalties for a block of samples."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_S + tl.arange(0, BLOCK_S)
    mask = offs < n_samples
    l00 = tl.load(lattice_ptr + 0)
    l01 = tl.load(lattice_ptr + 1)
    l02 = tl.load(lattice_ptr + 2)
    l10 = tl.load(lattice_ptr + 3)
    l11 = tl.load(lattice_ptr + 4)
    l12 = tl.load(lattice_ptr + 5)
    l20 = tl.load(lattice_ptr + 6)
    l21 = tl.load(lattice_ptr + 7)
    l22 = tl.load(lattice_ptr + 8)
    stride_comp = n_samples
    stride_atom = 3 * n_samples
    acc = tl.zeros((BLOCK_S,), dtype=tl.float32)
    for r in range(0, n_d):
        i0 = tl.load(d_atom_ptr + 2 * r)
        i1 = tl.load(d_atom_ptr + 2 * r + 1)
        x0, y0, z0 = _load_cart(
            coords_ptr,
            i0,
            stride_atom,
            stride_comp,
            offs,
            mask,
            l00,
            l01,
            l02,
            l10,
            l11,
            l12,
            l20,
            l21,
            l22,
        )
        x1, y1, z1 = _load_cart(
            coords_ptr,
            i1,
            stride_atom,
            stride_comp,
            offs,
            mask,
            l00,
            l01,
            l02,
            l10,
            l11,
            l12,
            l20,
            l21,
            l22,
        )
        dx = x1 - x0
        dy = y1 - y0
        dz = z1 - z0
        dist = tl.sqrt(dx * dx + dy * dy + dz * dz)
        err = dist - tl.load(d_val_ptr + r)
        w = tl.load(d_w_ptr + r)
        acc += w * err * err
    for r in range(0, n_a):
        i0 = tl.load(a_atom_ptr + 4 * r)
        i1 = tl.load(a_atom_ptr + 4 * r + 1)
        i2 = tl.load(a_atom_ptr + 4 * r + 2)
        i3 = tl.load(a_atom_ptr + 4 * r + 3)
        x0, y0, z0 = _load_cart(
            coords_ptr,
            i0,
            stride_atom,
            stride_comp,
            offs,
            mask,
            l00,
            l01,
            l02,
            l10,
            l11,
            l12,
            l20,
            l21,
            l22,
        )
        x1, y1, z1 = _load_cart(
            coords_ptr,
            i1,
            stride_atom,
            stride_comp,
            offs,
            mask,
            l00,
            l01,
            l02,
            l10,
            l11,
            l12,
            l20,
            l21,
            l22,
        )
        x2, y2, z2 = _load_cart(
            coords_ptr,
            i2,
            stride_atom,
            stride_comp,
            offs,
            mask,
            l00,
            l01,
            l02,
            l10,
            l11,
            l12,
            l20,
            l21,
            l22,
        )
        x3, y3, z3 = _load_cart(
            coords_ptr,
            i3,
            stride_atom,
            stride_comp,
            offs,
            mask,
            l00,
            l01,
            l02,
            l10,
            l11,
            l12,
            l20,
            l21,
            l22,
        )
        ux = x1 - x0
        uy = y1 - y0
        uz = z1 - z0
        vx = x3 - x2
        vy = y3 - y2
        vz = z3 - z2
        un = tl.sqrt(ux * ux + uy * uy + uz * uz)
        vn = tl.sqrt(vx * vx + vy * vy + vz * vz)
        cosv = (ux * vx + uy * vy + uz * vz) / (un * vn)
        err = cosv - tl.load(a_cos_ptr + r)
        w = tl.load(a_w_ptr + r)
        acc += w * err * err
    for r in range(0, n_t):
        i0 = tl.load(t_atom_ptr + 4 * r)
        i1 = tl.load(t_atom_ptr + 4 * r + 1)
        i2 = tl.load(t_atom_ptr + 4 * r + 2)
        i3 = tl.load(t_atom_ptr + 4 * r + 3)
        x0, y0, z0 = _load_cart(
            coords_ptr,
            i0,
            stride_atom,
            stride_comp,
            offs,
            mask,
            l00,
            l01,
            l02,
            l10,
            l11,
            l12,
            l20,
            l21,
            l22,
        )
        x1, y1, z1 = _load_cart(
            coords_ptr,
            i1,
            stride_atom,
            stride_comp,
            offs,
            mask,
            l00,
            l01,
            l02,
            l10,
            l11,
            l12,
            l20,
            l21,
            l22,
        )
        x2, y2, z2 = _load_cart(
            coords_ptr,
            i2,
            stride_atom,
            stride_comp,
            offs,
            mask,
            l00,
            l01,
            l02,
            l10,
            l11,
            l12,
            l20,
            l21,
            l22,
        )
        x3, y3, z3 = _load_cart(
            coords_ptr,
            i3,
            stride_atom,
            stride_comp,
            offs,
            mask,
            l00,
            l01,
            l02,
            l10,
            l11,
            l12,
            l20,
            l21,
            l22,
        )
        u1x = x1 - x0
        u1y = y1 - y0
        u1z = z1 - z0
        u2x = x2 - x1
        u2y = y2 - y1
        u2z = z2 - z1
        u3x = x3 - x2
        u3y = y3 - y2
        u3z = z3 - z2
        n1x, n1y, n1z = _cross3(u1x, u1y, u1z, u2x, u2y, u2z)
        n2x, n2y, n2z = _cross3(u2x, u2y, u2z, u3x, u3y, u3z)
        an = tl.sqrt(n1x * n1x + n1y * n1y + n1z * n1z)
        bn = tl.sqrt(n2x * n2x + n2y * n2y + n2z * n2z)
        l2 = tl.sqrt(u2x * u2x + u2y * u2y + u2z * u2z)
        denom = an * bn
        sinphi = l2 * _dot3(u1x, u1y, u1z, n2x, n2y, n2z) / denom
        cosphi = _dot3(n1x, n1y, n1z, n2x, n2y, n2z) / denom
        s_err = sinphi - tl.load(t_sin_ptr + r)
        c_err = cosphi - tl.load(t_cos_ptr + r)
        w = tl.load(t_w_ptr + r)
        acc += w * (s_err * s_err + c_err * c_err)
    tl.store(out_ptr + offs, acc, mask=mask)


@triton.jit
def _restraint_backward_kernel(
    coords_ptr: tl.tensor,
    lattice_ptr: tl.tensor,
    d_atom_ptr: tl.tensor,
    d_val_ptr: tl.tensor,
    d_w_ptr: tl.tensor,
    a_atom_ptr: tl.tensor,
    a_cos_ptr: tl.tensor,
    a_w_ptr: tl.tensor,
    t_atom_ptr: tl.tensor,
    t_sin_ptr: tl.tensor,
    t_cos_ptr: tl.tensor,
    t_w_ptr: tl.tensor,
    grad_out_ptr: tl.tensor,
    grad_coords_ptr: tl.tensor,
    n_samples: tl.tensor,
    n_d: tl.tensor,
    n_a: tl.tensor,
    n_t: tl.tensor,
    BLOCK_S: tl.constexpr,
) -> None:
    """Accumulate coordinate gradients for a block of samples."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_S + tl.arange(0, BLOCK_S)
    mask = offs < n_samples
    l00 = tl.load(lattice_ptr + 0)
    l01 = tl.load(lattice_ptr + 1)
    l02 = tl.load(lattice_ptr + 2)
    l10 = tl.load(lattice_ptr + 3)
    l11 = tl.load(lattice_ptr + 4)
    l12 = tl.load(lattice_ptr + 5)
    l20 = tl.load(lattice_ptr + 6)
    l21 = tl.load(lattice_ptr + 7)
    l22 = tl.load(lattice_ptr + 8)
    go = tl.load(grad_out_ptr + offs, mask=mask, other=0.0)
    stride_comp = n_samples
    stride_atom = 3 * n_samples
    for r in range(0, n_d):
        i0 = tl.load(d_atom_ptr + 2 * r)
        i1 = tl.load(d_atom_ptr + 2 * r + 1)
        x0, y0, z0 = _load_cart(
            coords_ptr,
            i0,
            stride_atom,
            stride_comp,
            offs,
            mask,
            l00,
            l01,
            l02,
            l10,
            l11,
            l12,
            l20,
            l21,
            l22,
        )
        x1, y1, z1 = _load_cart(
            coords_ptr,
            i1,
            stride_atom,
            stride_comp,
            offs,
            mask,
            l00,
            l01,
            l02,
            l10,
            l11,
            l12,
            l20,
            l21,
            l22,
        )
        dx = x1 - x0
        dy = y1 - y0
        dz = z1 - z0
        dist = tl.sqrt(dx * dx + dy * dy + dz * dz)
        scale = go * 2.0 * tl.load(d_w_ptr + r) * (dist - tl.load(d_val_ptr + r)) / dist
        gx = scale * dx
        gy = scale * dy
        gz = scale * dz
        _add_atom_grad(
            grad_coords_ptr,
            i0,
            stride_atom,
            stride_comp,
            offs,
            mask,
            -gx,
            -gy,
            -gz,
            l00,
            l01,
            l02,
            l10,
            l11,
            l12,
            l20,
            l21,
            l22,
        )
        _add_atom_grad(
            grad_coords_ptr,
            i1,
            stride_atom,
            stride_comp,
            offs,
            mask,
            gx,
            gy,
            gz,
            l00,
            l01,
            l02,
            l10,
            l11,
            l12,
            l20,
            l21,
            l22,
        )
    for r in range(0, n_a):
        i0 = tl.load(a_atom_ptr + 4 * r)
        i1 = tl.load(a_atom_ptr + 4 * r + 1)
        i2 = tl.load(a_atom_ptr + 4 * r + 2)
        i3 = tl.load(a_atom_ptr + 4 * r + 3)
        x0, y0, z0 = _load_cart(
            coords_ptr,
            i0,
            stride_atom,
            stride_comp,
            offs,
            mask,
            l00,
            l01,
            l02,
            l10,
            l11,
            l12,
            l20,
            l21,
            l22,
        )
        x1, y1, z1 = _load_cart(
            coords_ptr,
            i1,
            stride_atom,
            stride_comp,
            offs,
            mask,
            l00,
            l01,
            l02,
            l10,
            l11,
            l12,
            l20,
            l21,
            l22,
        )
        x2, y2, z2 = _load_cart(
            coords_ptr,
            i2,
            stride_atom,
            stride_comp,
            offs,
            mask,
            l00,
            l01,
            l02,
            l10,
            l11,
            l12,
            l20,
            l21,
            l22,
        )
        x3, y3, z3 = _load_cart(
            coords_ptr,
            i3,
            stride_atom,
            stride_comp,
            offs,
            mask,
            l00,
            l01,
            l02,
            l10,
            l11,
            l12,
            l20,
            l21,
            l22,
        )
        ux = x1 - x0
        uy = y1 - y0
        uz = z1 - z0
        vx = x3 - x2
        vy = y3 - y2
        vz = z3 - z2
        un2 = ux * ux + uy * uy + uz * uz
        vn2 = vx * vx + vy * vy + vz * vz
        un = tl.sqrt(un2)
        vn = tl.sqrt(vn2)
        inv_ab = 1.0 / (un * vn)
        cosv = (ux * vx + uy * vy + uz * vz) * inv_ab
        scale = go * 2.0 * tl.load(a_w_ptr + r) * (cosv - tl.load(a_cos_ptr + r))
        c_u = cosv / un2
        c_v = cosv / vn2
        dux = (vx * inv_ab - c_u * ux) * scale
        duy = (vy * inv_ab - c_u * uy) * scale
        duz = (vz * inv_ab - c_u * uz) * scale
        dvx = (ux * inv_ab - c_v * vx) * scale
        dvy = (uy * inv_ab - c_v * vy) * scale
        dvz = (uz * inv_ab - c_v * vz) * scale
        _add_atom_grad(
            grad_coords_ptr,
            i0,
            stride_atom,
            stride_comp,
            offs,
            mask,
            -dux,
            -duy,
            -duz,
            l00,
            l01,
            l02,
            l10,
            l11,
            l12,
            l20,
            l21,
            l22,
        )
        _add_atom_grad(
            grad_coords_ptr,
            i1,
            stride_atom,
            stride_comp,
            offs,
            mask,
            dux,
            duy,
            duz,
            l00,
            l01,
            l02,
            l10,
            l11,
            l12,
            l20,
            l21,
            l22,
        )
        _add_atom_grad(
            grad_coords_ptr,
            i2,
            stride_atom,
            stride_comp,
            offs,
            mask,
            -dvx,
            -dvy,
            -dvz,
            l00,
            l01,
            l02,
            l10,
            l11,
            l12,
            l20,
            l21,
            l22,
        )
        _add_atom_grad(
            grad_coords_ptr,
            i3,
            stride_atom,
            stride_comp,
            offs,
            mask,
            dvx,
            dvy,
            dvz,
            l00,
            l01,
            l02,
            l10,
            l11,
            l12,
            l20,
            l21,
            l22,
        )
    for r in range(0, n_t):
        i0 = tl.load(t_atom_ptr + 4 * r)
        i1 = tl.load(t_atom_ptr + 4 * r + 1)
        i2 = tl.load(t_atom_ptr + 4 * r + 2)
        i3 = tl.load(t_atom_ptr + 4 * r + 3)
        x0, y0, z0 = _load_cart(
            coords_ptr,
            i0,
            stride_atom,
            stride_comp,
            offs,
            mask,
            l00,
            l01,
            l02,
            l10,
            l11,
            l12,
            l20,
            l21,
            l22,
        )
        x1, y1, z1 = _load_cart(
            coords_ptr,
            i1,
            stride_atom,
            stride_comp,
            offs,
            mask,
            l00,
            l01,
            l02,
            l10,
            l11,
            l12,
            l20,
            l21,
            l22,
        )
        x2, y2, z2 = _load_cart(
            coords_ptr,
            i2,
            stride_atom,
            stride_comp,
            offs,
            mask,
            l00,
            l01,
            l02,
            l10,
            l11,
            l12,
            l20,
            l21,
            l22,
        )
        x3, y3, z3 = _load_cart(
            coords_ptr,
            i3,
            stride_atom,
            stride_comp,
            offs,
            mask,
            l00,
            l01,
            l02,
            l10,
            l11,
            l12,
            l20,
            l21,
            l22,
        )
        u1x = x1 - x0
        u1y = y1 - y0
        u1z = z1 - z0
        u2x = x2 - x1
        u2y = y2 - y1
        u2z = z2 - z1
        u3x = x3 - x2
        u3y = y3 - y2
        u3z = z3 - z2
        n1x, n1y, n1z = _cross3(u1x, u1y, u1z, u2x, u2y, u2z)
        n2x, n2y, n2z = _cross3(u2x, u2y, u2z, u3x, u3y, u3z)
        an = tl.sqrt(n1x * n1x + n1y * n1y + n1z * n1z)
        bn = tl.sqrt(n2x * n2x + n2y * n2y + n2z * n2z)
        l2 = tl.sqrt(u2x * u2x + u2y * u2y + u2z * u2z)
        denom = an * bn
        s = _dot3(u1x, u1y, u1z, n2x, n2y, n2z)
        sinphi = l2 * s / denom
        cosphi = _dot3(n1x, n1y, n1z, n2x, n2y, n2z) / denom
        w = tl.load(t_w_ptr + r)
        gs = go * 2.0 * w * (sinphi - tl.load(t_sin_ptr + r))
        gc = go * 2.0 * w * (cosphi - tl.load(t_cos_ptr + r))
        inv_denom = 1.0 / denom
        ca = cosphi / (an * an)
        cb = cosphi / (bn * bn)
        sa = sinphi / (an * an)
        sb = sinphi / (bn * bn)
        u2_n2x, u2_n2y, u2_n2z = _cross3(u2x, u2y, u2z, n2x, n2y, n2z)
        u2_n1x, u2_n1y, u2_n1z = _cross3(u2x, u2y, u2z, n1x, n1y, n1z)
        n2_u1x, n2_u1y, n2_u1z = _cross3(n2x, n2y, n2z, u1x, u1y, u1z)
        u3_n1x, u3_n1y, u3_n1z = _cross3(u3x, u3y, u3z, n1x, n1y, n1z)
        n1_u1x, n1_u1y, n1_u1z = _cross3(n1x, n1y, n1z, u1x, u1y, u1z)
        u3_n2x, u3_n2y, u3_n2z = _cross3(u3x, u3y, u3z, n2x, n2y, n2z)
        n1_u2x, n1_u2y, n1_u2z = _cross3(n1x, n1y, n1z, u2x, u2y, u2z)
        n2_u2x, n2_u2y, n2_u2z = _cross3(n2x, n2y, n2z, u2x, u2y, u2z)
        u3_u1x, u3_u1y, u3_u1z = _cross3(u3x, u3y, u3z, u1x, u1y, u1z)
        u1_u2x, u1_u2y, u1_u2z = _cross3(u1x, u1y, u1z, u2x, u2y, u2z)
        dc1x = u2_n2x * inv_denom - ca * u2_n1x
        dc1y = u2_n2y * inv_denom - ca * u2_n1y
        dc1z = u2_n2z * inv_denom - ca * u2_n1z
        dc2x = (n2_u1x + u3_n1x) * inv_denom - ca * n1_u1x - cb * u3_n2x
        dc2y = (n2_u1y + u3_n1y) * inv_denom - ca * n1_u1y - cb * u3_n2y
        dc2z = (n2_u1z + u3_n1z) * inv_denom - ca * n1_u1z - cb * u3_n2z
        dc3x = n1_u2x * inv_denom - cb * n2_u2x
        dc3y = n1_u2y * inv_denom - cb * n2_u2y
        dc3z = n1_u2z * inv_denom - cb * n2_u2z
        L_over_ab = l2 * inv_denom
        S_over_abL = s / (denom * l2)
        ds1x = L_over_ab * n2x - sa * u2_n1x
        ds1y = L_over_ab * n2y - sa * u2_n1y
        ds1z = L_over_ab * n2z - sa * u2_n1z
        ds2x = L_over_ab * u3_u1x + S_over_abL * u2x - sa * n1_u1x - sb * u3_n2x
        ds2y = L_over_ab * u3_u1y + S_over_abL * u2y - sa * n1_u1y - sb * u3_n2y
        ds2z = L_over_ab * u3_u1z + S_over_abL * u2z - sa * n1_u1z - sb * u3_n2z
        ds3x = L_over_ab * u1_u2x - sb * n2_u2x
        ds3y = L_over_ab * u1_u2y - sb * n2_u2y
        ds3z = L_over_ab * u1_u2z - sb * n2_u2z
        df1x = gs * ds1x + gc * dc1x
        df1y = gs * ds1y + gc * dc1y
        df1z = gs * ds1z + gc * dc1z
        df2x = gs * ds2x + gc * dc2x
        df2y = gs * ds2y + gc * dc2y
        df2z = gs * ds2z + gc * dc2z
        df3x = gs * ds3x + gc * dc3x
        df3y = gs * ds3y + gc * dc3y
        df3z = gs * ds3z + gc * dc3z
        _add_atom_grad(
            grad_coords_ptr,
            i0,
            stride_atom,
            stride_comp,
            offs,
            mask,
            -df1x,
            -df1y,
            -df1z,
            l00,
            l01,
            l02,
            l10,
            l11,
            l12,
            l20,
            l21,
            l22,
        )
        _add_atom_grad(
            grad_coords_ptr,
            i1,
            stride_atom,
            stride_comp,
            offs,
            mask,
            df1x - df2x,
            df1y - df2y,
            df1z - df2z,
            l00,
            l01,
            l02,
            l10,
            l11,
            l12,
            l20,
            l21,
            l22,
        )
        _add_atom_grad(
            grad_coords_ptr,
            i2,
            stride_atom,
            stride_comp,
            offs,
            mask,
            df2x - df3x,
            df2y - df3y,
            df2z - df3z,
            l00,
            l01,
            l02,
            l10,
            l11,
            l12,
            l20,
            l21,
            l22,
        )
        _add_atom_grad(
            grad_coords_ptr,
            i3,
            stride_atom,
            stride_comp,
            offs,
            mask,
            df3x,
            df3y,
            df3z,
            l00,
            l01,
            l02,
            l10,
            l11,
            l12,
            l20,
            l21,
            l22,
        )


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
    if block_s <= 0:
        raise Unsupported("block size must be positive")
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
        block_s,
    )
