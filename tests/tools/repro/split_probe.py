"""Where the intensity stage's time goes, and what the CPU syncs cost.

Part 1: intensity forward (no grad) vs forward (graph built) vs forward+backward,
        for the TorchScript and compiled paths.
Part 2: cost of the .item() sync points in the optimiser loop
        (optim/local.py:656, 660, 696, 716).
"""
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from gallop.core.crystal import Crystal
from gallop.core import chisqd_inputs, intensities, geometry
from gallop.optim import Swarm, local, seed_everything

DEV = torch.device("cuda")


def bench(fn, warmup=3, reps=12):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record(); fn(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return float(np.median(ts))


s = Crystal(name="Verapamil", ignore_H_atoms=True)
s.add_data("gallop/example_data/Verap.sdi", source="DASH")
s.add_zmatrix("gallop/example_data/CURHOM_1.zmatrix")
s.add_zmatrix("gallop/example_data/CURHOM_2_13_tors.zmatrix")
s.get_total_degrees_of_freedom(verbose=False)

print("=" * 74)
print("PART 1: intensity forward vs backward")
print("=" * 74)
print(f"{'N':>6} {'path':>10} {'fwd(no_grad)':>13} {'fwd(+graph)':>12} "
      f"{'fwd+bwd':>9} {'bwd':>9} {'graph':>8}")

for N in (2000, 5000, 10000):
    try:
        t = chisqd_inputs.get_all_required_tensors(
            s, n_samples=N, device=DEV, dtype=torch.float32, verbose=False,
            requires_grad=True)
        intt, base = t["int_tensors"], t["zm"]
        with torch.no_grad():
            coords0 = geometry.get_asymmetric_coords(**base).detach()

        jit_fn = torch.jit.script(intensities._calculate_intensities_body)
        comp_fn = torch.compile(intensities._calculate_intensities_body,
                                dynamic=False)

        for tag, fn in (("scripted", jit_fn), ("compiled", comp_fn)):
            c = coords0.clone()

            def fwd_nograd():
                with torch.no_grad():
                    return fn(c, **intt)

            def fwd_graph():
                return fn(c, **intt)

            def fwd_bwd():
                c2 = coords0.clone().requires_grad_(True)
                torch.autograd.grad(fn(c2, **intt).sum(), c2)

            fwd_nograd(); fwd_graph(); fwd_bwd()
            t0 = bench(fwd_nograd); t1 = bench(fwd_graph); t2 = bench(fwd_bwd)
            bwd = t2 - t1
            print(f"{N:>6} {tag:>10} {t0:12.3f}m {t1:11.3f}m {t2:8.3f}m "
                  f"{bwd:8.3f}m {t1-t0:7.3f}m")
        del t, intt, base, coords0
        torch.cuda.empty_cache()
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        print(f"{N:>6}  OOM - skipped")

print()
print("=" * 74)
print("PART 2: cost of the .item() sync points in the optimiser loop")
print("=" * 74)
N = 10000
ITERS = 200
seed_everything(1234)
s2 = Crystal(name="V", ignore_H_atoms=True)
s2.add_data("gallop/example_data/Verap.sdi", source="DASH")
s2.add_zmatrix("gallop/example_data/CURHOM_1.zmatrix")
s2.add_zmatrix("gallop/example_data/CURHOM_2_13_tors.zmatrix")
sw = Swarm(s2, n_particles=N, n_swarms=10)
ext, intn = sw.get_initial_positions()
ext, intn = np.asarray(ext), np.asarray(intn)

base_settings = local.get_minimiser_settings(s2)
base_settings.update(dict(n_iterations=ITERS, n_cooldown=20, save_CIF=False,
                          learning_rate=3e-2, verbose=False,
                          use_progress_bar=False, check_min=10 ** 9))

variants = {
    "no syncs at all           ": dict(),
    "check_min=100 (5 syncs)   ": dict(check_min=100),
    "progress bar (20 syncs)   ": dict(use_progress_bar=True),
    "verbose (60 syncs)        ": dict(verbose=True, print_every=10),
    "both (app-like, 25 syncs) ": dict(use_progress_bar=True, check_min=100),
}
results = {}
for tag, extra in variants.items():
    st = dict(base_settings, **extra)
    local.minimise(s2, external=ext, internal=intn, **st)   # warm
    t0 = time.perf_counter()
    local.minimise(s2, external=ext, internal=intn, **st)
    results[tag] = time.perf_counter() - t0
    print(f"  {tag}: {results[tag]:7.2f} s")

ref = results["no syncs at all           "]
print(f"\n  overhead relative to no-syncs (per {ITERS}-iteration run):")
for tag, v in results.items():
    print(f"    {tag}: {(v-ref)*1e3:7.1f} ms  ({v/ref:.3f}x)")
