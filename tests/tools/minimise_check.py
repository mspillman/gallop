"""End-to-end check through the real optimiser loop (the path the app uses).

Runs gallop.optim.local.minimise twice - Triton path and reference path - with a
small iteration count, and compares the optimiser output including the
H-inclusive post-processing.

    .venv/bin/python tests/tools/minimise_check.py [verap|fam] [n_iters]
"""
from typing import Any
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from gallop.structure import Structure
from gallop.optim import Swarm, local, seed_everything

DATA = "gallop/example_data"
which = sys.argv[1] if len(sys.argv) > 1 else "verap"
N_ITERS = int(sys.argv[2]) if len(sys.argv) > 2 else 50

if which == "verap":
    name, sdi = "Verapamil", "Verap.sdi"
    zms = ["CURHOM_1.zmatrix", "CURHOM_2_13_tors.zmatrix"]
else:
    name, sdi = "Famotidine", "Famotidine.sdi"
    zms = ["FOGVIG03_1.zmatrix"]

N_PARTICLES = 10000


def setup() -> Structure:
    """Build a small repository example Structure for a minimise check."""
    s = Structure(name=name, ignore_H_atoms=True)
    s.add_data(f"{DATA}/{sdi}", source="DASH")
    for z in zms:
        s.add_zmatrix(f"{DATA}/{z}")
    return s


def run(use_triton: bool) -> tuple[dict[str, Any], float]:
    """Run minimise in one backend mode and return its output."""
    os.environ["GALLOP_TRITON"] = "1" if use_triton else "0"
    os.environ["GALLOP_TRITON_INTENSITIES"] = "1" if use_triton else "0"
    os.environ["GALLOP_TRITON_FAST_TRIG"] = "1" if use_triton else "0"
    os.environ["GALLOP_COMPILE_INTENSITIES"] = "1" if use_triton else "0"
    seed_everything(1234)
    s = setup()
    swarm = Swarm(s, n_particles=N_PARTICLES, n_swarms=10)
    external, internal = swarm.get_initial_positions()
    settings = local.get_minimiser_settings(s)
    settings.update(dict(n_iterations=N_ITERS, n_cooldown=10, save_CIF=False,
                         learning_rate=3e-2, use_progress_bar=False,
                         verbose=False))
    t0 = time.perf_counter()
    result = local.minimise(s, external=np.asarray(external),
                            internal=np.asarray(internal), **settings)
    dt = time.perf_counter() - t0
    return result, dt


print(f"{name}: {N_PARTICLES} particles, {N_ITERS} iterations")
print("(note: the first Triton call includes one-off JIT compilation)\n")

# measure the one-off Triton JIT compile directly (avoiding minimise, which has
# an unrelated bug when n_particles < n_reflections)
from gallop import tensor_prep
os.environ["GALLOP_TRITON"] = "1"
_w = setup()
_wt = tensor_prep.get_all_required_tensors(_w, n_samples=1024, device="cuda",
                                           dtype=torch.float32, verbose=False,
                                           requires_grad=True)
from gallop import zm_to_cart as _z2c
_t0 = time.perf_counter()
_z2c.get_asymmetric_coords(**_wt["zm"])
torch.cuda.synchronize()
print(f"one-off Triton JIT compile: {time.perf_counter()-_t0:.2f} s (first call; "
      "Triton also caches to disk between runs)\n")
print("--- both optimisations ON (Triton chain + compiled intensities) ---")
res_t, t_t = run(True)
print("\n--- both OFF (original implementation) ---")
res_r, t_r = run(False)

chi_t, chi_r = res_t["chi_2"], res_r["chi_2"]
print("\n=== result agreement ===")
print(f"  best chi2  triton={chi_t.min():.4f}  reference={chi_r.min():.4f}  "
      f"diff={abs(chi_t.min()-chi_r.min()):.3e}")
print(f"  chi2 arrays max abs diff: {np.abs(chi_t - chi_r).max():.3e}")
print(f"  best_chi_2_with_H triton={res_t['best_chi_2_with_H']:.4f} "
      f"reference={res_r['best_chi_2_with_H']:.4f} "
      f"diff={abs(res_t['best_chi_2_with_H']-res_r['best_chi_2_with_H']):.3e}")
print(f"  coords max abs diff      : "
      f"{np.abs(res_t['external'] - res_r['external']).max():.3e} (external)")
print(f"  coords max abs diff      : "
      f"{np.abs(res_t['internal'] - res_r['internal']).max():.3e} (internal)")
print(f"  prof_chi_2 triton={res_t.get('prof_chi_2', float('nan')):.4f} "
      f"reference={res_r.get('prof_chi_2', float('nan')):.4f}")

print("\n=== wall time for the optimiser loop ===")
print(f"  triton    : {t_t:7.2f} s")
print(f"  reference : {t_r:7.2f} s")
print(f"  speedup   : {t_r / t_t:7.2f}x")