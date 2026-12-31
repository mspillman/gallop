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

The flexible chain and rigid transform are fused; quaternion handling performs
the rotation and inverse-lattice transform in-register, so no separate Python
rotation preparation is needed on the fused path.

Falls back to the reference implementation for anything it cannot handle:
non-CUDA devices, non-float32, torsion shadowing, or refinable torsions defined
on the first three atoms.
"""

import logging
from collections.abc import Callable
from typing import Any, cast

import torch
import triton

from gallop.core import geometry
from gallop.core.backends import state as backend_state
from gallop.core.backends.cache import backend_cache
from gallop.core.backends.state import BackendAnnouncement
from gallop.core.backends.zmchain_triton_kernels import (
    rigid_backward_kernel,
    rigid_forward_kernel,
    zm_backward_kernel,
    zm_forward_kernel,
)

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


# ---------------------------------------------------------------------------
# backward kernel
# ---------------------------------------------------------------------------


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


def _build_fragment(
    initial_D2: torch.Tensor,
    ref_indices: torch.Tensor,
    bond: torch.Tensor,
    angle: torch.Tensor,
    tors: torch.Tensor,
) -> _Fragment:
    """Validate inputs and build the cached topology holder for one flexible fragment."""
    D2_all = initial_D2
    if D2_all.ndim != 3 or D2_all.shape[2] != 3:
        raise Unsupported("unexpected initial_D2 shape")
    n_samples = D2_all.shape[0]
    # initial_D2 is built with .repeat() from a single template, so every sample
    # is identical. Verify the full tensor rather than assuming or spot-checking.
    if n_samples > 1 and not torch.equal(D2_all, D2_all[:1].expand_as(D2_all)):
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
    cache = backend_cache("fragment")
    frag: _Fragment | None = cache.get(key)
    if frag is not None:
        return frag
    frag = _build_fragment(initial_D2, ref_indices, bond, angle, tors)
    cache[key] = frag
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
# rigid-body transform: cart coords are shared across samples (gallop.core.chisqd_inputs
# builds them by repeating the Z-matrix's initial_cartesian), so only the
# quaternion -> R -> A -> transform runs per sample. Reuses the same
# _quat_to_A / _store_out / _rigid_grad_epilogue helpers as the chain kernels.
# ---------------------------------------------------------------------------


def _cart_cache_key(cart: torch.Tensor) -> tuple[Any, ...]:
    """Return the shared-cartesian cache key including shape, strides, dtype and device."""
    return (
        cart.data_ptr(),
        tuple(cart.shape),
        tuple(cart.stride()),
        str(cart.device),
        str(cart.dtype),
    )


def _shared_cart(cart: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """Collapse a sample-repeated (n_samples, n_atoms, 3) rigid-coordinate
    tensor to the shared (n_atoms, 3), verifying sample-invariance once per
    tensor (cached, so the torch.equal sync runs once, not per iteration)."""
    key = _cart_cache_key(cart)
    cache = backend_cache("cart")
    hit: tuple[torch.Tensor, tuple[torch.Tensor, ...]] | None = cache.get(key)
    if hit is not None:
        return hit
    if cart.dim() != 3 or cart.shape[2] != 3:
        raise Unsupported("unexpected init_cart_coords shape")
    if cart.shape[0] > 1 and not torch.equal(cart, cart[:1].expand_as(cart)):
        raise Unsupported("rigid cart coords are not sample-invariant")
    shared = cart[0].contiguous()
    hit = (shared, (cart,))  # keepalive: data_ptr is part of the key
    cache[key] = hit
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
def _announce(block_s: int) -> None:
    """Log the one-time notice that the fused Triton ZM-to-Cart path is active."""
    if backend_state.announce_once(BackendAnnouncement.GEOMETRY_FUSED_ACTIVE):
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
    block = int(block_s)
    if block <= 0:
        raise Unsupported("block size must be positive")
    if block & (block - 1):
        raise Unsupported("block size must be a power of two")

    flexible = [i for i, dof in enumerate(zmatrices_degrees_of_freedom) if dof > 7]
    total_tors = sum(int(torsion_refinable_indices[i].numel()) for i in flexible)
    if int(internal.shape[1]) != total_tors:
        # e.g. torsion shadowing, which widens the internal tensor
        raise Unsupported(
            f"internal width {int(internal.shape[1])} != {total_tors} "
            "(torsion shadowing?)"
        )

    _announce(block)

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
                fractional_coords = cast(
                    Callable[..., torch.Tensor], _FusedChain.apply
                )(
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
                    block,
                    atom_major,
                )
            else:
                # rigid body: the Cartesian coordinates already exist (shared
                # across samples), so only the rotation+translation is needed
                cart = cast(torch.Tensor, init_cart_coords[i])
                if (
                    cart.is_cuda
                    and cart.dtype == torch.float32
                    and not cart.requires_grad
                ):
                    try:
                        cart_c, _ = _shared_cart(cart)
                        rot_in = external[:, rotation[i]]
                        t_c = translation.reshape(n_samples, 3).contiguous()
                        fractional_coords = cast(
                            Callable[..., torch.Tensor], _RigidTransform.apply
                        )(
                            cart_c,
                            rot_in,
                            t_c,
                            lattice_inv_matrix,
                            block,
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
                    R = geometry.get_rotation_matrices(rot)
                    cart_coords = init_cart_coords[i]
                    if cart_coords is None:
                        raise Unsupported(
                            "rigid fragment is missing Cartesian coordinates"
                        )
                    fractional_coords = geometry.rotate_and_translate(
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
