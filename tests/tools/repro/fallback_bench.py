"""Fallback kernel: cost and memory envelope vs the reference implementation.

The reference fallback materialises the full cell contents (N, n_symops*n_asym, 3)
and, for the backward, keeps the autograd graph through cos/sin of a
(N, n_refl, n_cell) tensor. The kernel never materialises either.

    .venv/bin/python tests/tools/repro/fallback_bench.py [case] [N...]
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from gallop.core.crystal import Crystal
from gallop.core import chisqd_inputs, intensities, geometry
from gallop.core.backends import intensities_triton

CASES = {
    "verap": ("Verapamil", "gallop/example_data/Verap.sdi",
              ["gallop/example_data/CURHOM_1.zmatrix",
               "gallop/example_data/CURHOM_2_13_tors.zmatrix"]),
    "fam": ("Famotidine", "gallop/example_data/Famotidine.sdi",
            ["gallop/example_data/FOGVIG03_1.zmatrix"]),
    "selex": ("Selexipag", "Selexipag.sdi",
              ["selexipag_1.zmatrix", "selexipag_2.zmatrix"]),
}
key = sys.argv[1] if len(sys.argv) > 1 else "selex"
sizes = [int(x) for x in sys.argv[2:]] or [1000, 2000, 10000, 100000]
name, sdi, zms = CASES[key]

DEV = torch.device("cuda")
s = Crystal(name=name, ignore_H_atoms=True)
s.add_data(sdi, source="DASH")
for z in zms:
    s.add_zmatrix(z)
s.get_total_degrees_of_freedom(verbose=False)


def is_oom(e):
    return isinstance(e, torch.OutOfMemoryError) or "out of memory" in str(e).lower()


def bench(fn, warmup=3, reps=8):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record(); fn(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return float(np.median(ts))


for N in sizes:
    torch.cuda.empty_cache()
    t = chisqd_inputs.get_all_required_tensors(
        s, n_samples=N, device=DEV, dtype=torch.float32, verbose=False,
        requires_grad=True)
    intt, base = t["int_tensors"], t["zm"]
    hkl = intt["hkl"]
    fp, ap = intt["intensity_calc_prefix_fs"], intt["intensity_calc_prefix_fs_asymmetric"]
    aff, ns = intt["affine_matrices"], intt["nsamples_ones"]
    with torch.no_grad():
        coords0 = geometry.get_asymmetric_coords(**base).detach()
    n_asym, n_cell = coords0.shape[1], fp.shape[1]
    print(f"\n=== {key}: N={N}  n_asym={n_asym} n_cell={n_cell} "
          f"n_refl={hkl.shape[1]}  n_symops={aff.shape[0]} ===")

    impls = {
        "reference": lambda c: intensities.intensities_from_full_cell_contents(
            intensities.get_symmetry_equivalent_points(c, ns, aff),
            hkl, fp, True),
        "kernel   ": lambda c: intensities_triton.calculate_fallback_intensities(
            c, hkl, fp, aff, True),
    }
    for tag, f in impls.items():
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            with torch.no_grad():
                f(coords0)
            torch.cuda.synchronize()
            peak_f = torch.cuda.max_memory_allocated() / 2**20

            def fb():
                c2 = coords0.clone().requires_grad_(True)
                torch.autograd.grad(f(c2).sum(), c2)

            fb()
            tf, tb = bench(lambda: f(coords0)), bench(fb)
            peak_t = torch.cuda.max_memory_allocated() / 2**20
            print(f"  {tag}: fwd {tf:8.3f} ms  fwd+bwd {tb:9.3f} ms  "
                  f"peak {peak_t:7.0f} MB")
        except Exception as e:
            if not is_oom(e):
                raise
            print(f"  {tag}: OOM")
            torch.cuda.empty_cache()
    del t, intt, base, coords0
    torch.cuda.empty_cache()
