"""Intensity stage: traffic analysis and a fair test of inductor fusion.

Measured at a reduced sample count so it fits alongside a running Streamlit app
(which holds ~2 GB of this 6 GB card). Absolute times therefore reflect a
contended GPU; the per-op split and the eager-vs-compiled ratio are the point.

SG 2 (P-1) branch, as used by Verapamil:
    phase = 2*pi*einsum("ji,klj->kil", hkl, coords)     # (N, n_refl, n_atoms)
    A     = 2*cos(phase)                                # (N, n_refl, n_atoms)
    I     = einsum("ij,bij->bij", prefix, A).sum(2)**2  # (N, n_refl)
"""
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from gallop.core.crystal import Crystal
from gallop.core import chisqd_inputs, intensities, geometry

DEV = torch.device("cuda")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000

s = Crystal(name="Verapamil", ignore_H_atoms=True)
s.add_data("gallop/example_data/Verap.sdi", source="DASH")
s.add_zmatrix("gallop/example_data/CURHOM_1.zmatrix")
s.add_zmatrix("gallop/example_data/CURHOM_2_13_tors.zmatrix")
s.get_total_degrees_of_freedom(verbose=False)

tensors = chisqd_inputs.get_all_required_tensors(
    s, n_samples=N, device=DEV, dtype=torch.float32, verbose=False,
    requires_grad=True)
intt = tensors["int_tensors"]
coords = geometry.get_asymmetric_coords(**tensors["zm"]).detach()
hkl = intt["hkl"]
prefix = intt["intensity_calc_prefix_fs_asymmetric"]
n_refl, n_atoms = hkl.shape[1], coords.shape[1]
big = N * n_refl * n_atoms
MB = big * 4 / 2**20

print(f"N={N}  n_refl={n_refl}  n_atoms={n_atoms}")
print(f"intermediate (N, n_refl, n_atoms) = {big/1e6:.1f}M el = {MB:.0f} MB\n")


def bench(fn, warmup=3, reps=15):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record(); fn(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return float(np.median(ts))


src = torch.empty(big, dtype=torch.float32, device=DEV)
dst = torch.empty_like(src)
t_copy = bench(lambda: dst.copy_(src))
bw = 2 * big * 4 / (t_copy / 1e3) / 1e9
print(f"measured copy bandwidth: {bw:.0f} GB/s  "
      f"(nominal for an RTX 2060 is ~336; this GPU is shared right now)\n")
del src, dst
torch.cuda.empty_cache()

# ---- per-op, each on pre-materialised inputs (no nesting) ---------------
phase = (2 * np.pi * torch.einsum("ji,klj->kil", hkl, coords)).contiguous()
A = (2 * torch.cos(phase)).contiguous()
prod = (prefix[None] * A).contiguous()

ops = {
    "1. einsum -> phase": (lambda: 2 * np.pi * torch.einsum("ji,klj->kil", hkl, coords),
                           MB, 2 * MB),
    "2. cos(phase)*2": (lambda: 2 * torch.cos(phase), MB, 2 * MB),
    "3. prefix * A": (lambda: prefix[None] * A, MB, 2 * MB),
    "4. sum(atoms), **2": (lambda: prod.sum(dim=2) ** 2, MB, N * n_refl * 4 / 2**20),
}
print("=== per-op timings (each measured alone) ===")
tot = 0.0
moved = 0.0
for label, (fn, rd, wr) in ops.items():
    t = bench(fn)
    tot += t
    moved += rd + wr
    print(f"  {label:22s} {t:7.3f} ms   traffic {rd+wr:6.0f} MB   "
          f"{'%.0f' % ((rd+wr)/1e6/(t/1e3)):>5s} GB/s")

print(f"\n  sum of parts        : {tot:7.3f} ms")
print(f"  bytes moved          : {moved/1e3:.2f} GB")
print(f"  roofline at {bw:.0f} GB/s : {moved/1e9/bw*1e3:7.3f} ms")
print(f"  fully fused would move: {(2*MB + N*n_refl*4/2**20 + 4)/1e3:.3f} GB "
      f"(coords + hkl + prefix + output) -> {((2*MB + N*n_refl*4/2**20 + 4)/1e9)/bw*1e3:.3f} ms")
print(f"  cos evaluations      : {big/1e6:.1f}M  <- the irreducible compute")

# ---- inductor ------------------------------------------------------------
print("\n=== torch.compile (inductor) ===")


def sg2(coords_, hkl_, prefix_):
    ph = 2 * torch.pi * torch.einsum("ji,klj->kil", hkl_, coords_)
    A_ = 2 * torch.cos(ph)
    return torch.einsum("ij,bij->bij", prefix_, A_).sum(dim=2) ** 2


ref = sg2(coords, hkl, prefix)
scale = ref.abs().mean().item()
print(f"  reference intensity scale: {scale:.4g}")
t_eager = bench(lambda: sg2(coords, hkl, prefix))

results = {}
for mode in ("default", "max-autotune", "reduce-overhead"):
    try:
        t0 = time.perf_counter()
        comp = torch.compile(sg2, mode=mode, dynamic=False)
        out = comp(coords, hkl, prefix)
        compile_s = time.perf_counter() - t0
        rel = (out - ref).abs().max().item() / scale
        t = bench(lambda: comp(coords, hkl, prefix))
        results[mode] = (t, comp)
        print(f"  [{mode:15s}] {t:7.3f} ms  ({t_eager/t:.2f}x)  "
              f"max rel err {rel:.2e}  (compile {compile_s:.1f} s incl. warmup)")
    except Exception as exc:
        print(f"  [{mode}] failed: {type(exc).__name__} {str(exc)[:120]}")

print(f"  eager           {t_eager:7.3f} ms")

# ---- forward + backward --------------------------------------------------
print("\n=== forward + backward ===")


def fwd_bwd(fn, c):
    g = torch.autograd.grad(fn(c, hkl, prefix).sum(), c)
    return g[0]


c1 = coords.clone().requires_grad_(True)
g_ref = fwd_bwd(sg2, c1)
t_ref = bench(lambda: fwd_bwd(sg2, c1))
print(f"  eager          : {t_ref:7.3f} ms  (grad scale {g_ref.abs().mean().item():.3e})")

if "default" in results:
    comp = results["default"][1]
    c2 = coords.clone().requires_grad_(True)
    g_new = fwd_bwd(comp, c2)
    t_new = bench(lambda: fwd_bwd(comp, c2))
    rel = (g_new - g_ref).abs().max().item() / max(g_ref.abs().mean().item(), 1e-30)
    print(f"  compiled       : {t_new:7.3f} ms  ({t_ref/t_new:.2f}x)  "
          f"grad max rel err {rel:.2e}")
