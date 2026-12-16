"""Localise the forward discrepancy atom by atom."""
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

s = Crystal(name="V", ignore_H_atoms=True)
s.add_data(f"{DATA}/Verap.sdi", source="DASH")
s.add_zmatrix(f"{DATA}/CURHOM_1.zmatrix")
s.add_zmatrix(f"{DATA}/CURHOM_2_13_tors.zmatrix")
zm = s.zmatrices[1]
frag = tz.Fragment.from_zmatrix(zm, dev)
N = 8

tors = torch.zeros((N, frag.n_tors), device=dev, dtype=torch.float32)
L = torch.eye(3, device=dev, dtype=torch.float32).reshape(1, 9).repeat(N, 1)
t = torch.zeros((N, 3), device=dev, dtype=torch.float32)
# use the identity transform so we compare raw Cartesian coordinates

scratch, _ = tz.forward(frag, tors, L, t, write_out=False)

init_D2 = torch.from_numpy(zm.initial_D2_no_H).float().to(dev)
init_D2 = init_D2.reshape(1, *init_D2.shape).repeat(N, 1, 1)
bond = torch.from_numpy(zm.bond_connection_no_H).long().to(dev)
angle = torch.from_numpy(zm.angle_connection_no_H).long().to(dev)
tt = torch.from_numpy(zm.torsion_connection_no_H).long().to(dev)
refs = torch.from_numpy(zm.torsion_refinable_indices_no_H).long().to(dev)

cart_ref = geometry.zm_to_cart(tors, init_D2, bond, angle, tt, refs)

mine = scratch.permute(1, 0, 2).contiguous()   # -> (n_samples, n_atoms, 3)

print(f"slot map (atom -> torsion slot): {frag.slot.tolist()[:12]} ...")
print(f"refs: {refs.tolist()}")
print(f"amp  : {frag.amp.tolist()[:8]} ...")
print(f"init_D2[3] = {zm.initial_D2_no_H[3].tolist()}")
print(f"amp[3]     = {frag.amp[3].item()}")
print(f"coords_radians_no_H[3] = {zm.coords_radians_no_H[3].tolist()}\n")

maxd = (mine - cart_ref).abs().amax(dim=(0, 2))
for i in range(min(12, frag.n_atoms)):
    print(f"  atom {i:3d}: max|diff| {maxd[i].item():.6e}   "
          f"mine={mine[0,i].tolist()}  ref={cart_ref[0,i].tolist()}")
bad = (maxd > 1e-4).nonzero().flatten()
print(f"\nfirst bad atom: {bad[0].item() if len(bad) else 'none'}")
print(f"n bad atoms: {len(bad)} / {frag.n_atoms}")
if len(bad):
    i = bad[0].item()
    print(f"  bond[{i}]={bond[i].item()} angle[{i}]={angle[i].item()} tors[{i}]={tt[i].item()}")
