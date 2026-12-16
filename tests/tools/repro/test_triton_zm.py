"""Correctness of the prototype Triton ZM->Cart kernels vs the reference.

Forward: values vs gallop.core.geometry.zm_to_cart
Backward: gradients vs autograd through the reference implementation
"""
import os
import sys
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
import triton_zm as tz

from gallop.core.crystal import Crystal
from gallop.core import geometry

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DATA = os.path.join(ROOT, "gallop", "example_data")
torch.manual_seed(0)
dev = torch.device("cuda")

s = Crystal(name="Verapamil", ignore_H_atoms=True)
s.add_data(f"{DATA}/Verap.sdi", source="DASH")
s.add_zmatrix(f"{DATA}/CURHOM_1.zmatrix")
s.add_zmatrix(f"{DATA}/CURHOM_2_13_tors.zmatrix")
zm = s.zmatrices[1]
print(f"fragment: {len(zm.elements_no_H)} atoms, "
      f"{len(zm.torsion_refinable_indices_no_H)} refinable torsions")

frag = tz.Fragment.from_zmatrix(zm, dev)
N = 4096

# ---- forward comparison ------------------------------------------------
tors = (torch.rand((N, frag.n_tors), device=dev, dtype=torch.float32) - 0.5) * 2*np.pi

# an arbitrary but fixed rigid transform
L = torch.randn((N, 9), device=dev, dtype=torch.float32) * 0.1
L[:, 0] += 1.0
L[:, 4] += 1.0
L[:, 8] += 1.0
t = torch.randn((N, 3), device=dev, dtype=torch.float32) * 0.1

scratch, out = tz.forward(frag, tors, L, t, write_out=True)

# reference
init_D2 = torch.from_numpy(zm.initial_D2_no_H).float().to(dev)
init_D2 = init_D2.reshape(1, *init_D2.shape).repeat(N, 1, 1)
bond = torch.from_numpy(zm.bond_connection_no_H).long().to(dev)
angle = torch.from_numpy(zm.angle_connection_no_H).long().to(dev)
tt = torch.from_numpy(zm.torsion_connection_no_H).long().to(dev)
refs = torch.from_numpy(zm.torsion_refinable_indices_no_H).long().to(dev)

cart_ref = geometry.zm_to_cart(tors, init_D2, bond, angle, tt, refs)
out_ref = torch.einsum("bij,bkj->bki", L.view(N, 3, 3), cart_ref) + t[:, None, :]

diff = (out - out_ref).abs()
denom = out_ref.abs().clamp_min(1e-6)
print("\n=== forward ===")
print(f"  max abs diff : {diff.max().item():.3e}")
print(f"  max rel diff : {(diff/denom).max().item():.3e}")
print(f"  output scale : {out_ref.abs().mean().item():.3f} (mean abs)")
ok_fwd = diff.max().item() < 1e-4
print(f"  {'PASS' if ok_fwd else 'FAIL'}")

# ---- backward comparison ----------------------------------------------
print("\n=== backward ===")
for kind in ("linear", "quadratic"):
    t2 = tors.detach().clone().requires_grad_(True)
    cart = geometry.zm_to_cart(t2, init_D2, bond, angle, tt, refs)
    o = torch.einsum("bij,bkj->bki", L.view(N, 3, 3), cart) + t[:, None, :]
    if kind == "linear":
        w = torch.randn_like(o)
        loss = (o * w).sum()
        gout = w
    else:
        target = torch.randn_like(o) * 0.5
        loss = ((o - target) ** 2).sum()
        gout = 2.0 * (o.detach() - target)
    loss.backward()
    g_ref = t2.grad

    gL, gt, gphi = tz.backward(frag, tors, L, scratch,
                               gout.permute(1, 0, 2).contiguous())

    # reference gradients for L and t as a sanity check on the reductions
    gL_ref = torch.einsum("bki,bkj->bij", gout, cart.detach()).reshape(N, 9)
    gt_ref = gout.sum(dim=1)

    e_phi = (gphi - g_ref).abs()
    scale = g_ref.abs().mean().item()
    e_L = (gL - gL_ref).abs().max().item()
    e_t = (gt - gt_ref).abs().max().item()

    print(f"  [{kind}] torsion grad: max abs err {e_phi.max().item():.3e} "
          f"(mean |grad| {scale:.3e})  gL err {e_L:.3e}  gt err {e_t:.3e}")
    rel = e_phi.max().item() / max(scale, 1e-12)
    print(f"           relative to gradient scale: {rel:.3e}  "
          f"{'PASS' if rel < 1e-3 else 'FAIL'}")
