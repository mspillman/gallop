"""Inner-loop timing breakdown for the GALLOP local optimiser.

Usage: inner_loop_breakdown.py [dataset] [n_samples] [loop_iters]
  dataset: verap (default) | fam
  n_samples: particles for the stage timings (default 10000)
  loop_iters: iterations for the real-loop timing section (default 200)

Section 1 times each computational stage in isolation (median CUDA-event time),
matching how zmbench.py measures.
Section 2 runs a faithful replica of the minimise() inner loop (forward,
loss = chisqd.sum(), backward, best-tracking .item() sync, Adam step) and reports
wall time per iteration, both with the real sync behaviour (check_min=1) and
without any per-iteration sync.
"""

import os
import sys
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, "src"))

from tool_inputs import (
    chisqd_from_inputs,
    clone_coordinates,
    geometry_from_inputs,
    intensities_from_inputs,
    intensity_chisqd,
)

from gallop.core import chisqd_inputs
from gallop.core.backends.zmchain_triton import (
    _fragment_cache_key,
    _FusedChain,
    _get_fragment,
)
from gallop.core.crystal import Crystal
from gallop.io.zmatrix import add_zmatrix

DATA = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "src",
    "gallop",
    "example_data",
)

DATASETS = {
    "verap": (
        "Verapamil",
        "Verap.sdi",
        ["CURHOM_1.zmatrix", "CURHOM_2_13_tors.zmatrix"],
    ),
    "fam": ("Famotidine", "Famotidine.sdi", ["FOGVIG03_1.zmatrix"]),
}

dataset = sys.argv[1] if len(sys.argv) > 1 else "verap"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
LOOP_ITERS = int(sys.argv[3]) if len(sys.argv) > 3 else 200
REPS = 30
WARMUP = 10

name, sdi, zms = DATASETS[dataset]
s = Crystal(name=name, ignore_H_atoms=True)
s.add_data(f"{DATA}/{sdi}", source="DASH")
for z in zms:
    add_zmatrix(s, f"{DATA}/{z}")
s.get_total_degrees_of_freedom(verbose=False)

device, dtype = torch.device("cuda"), torch.float32
t = chisqd_inputs.build_chisqd_inputs(
    s, n_samples=N, device=device, dtype=dtype, verbose=False, requires_grad=True
)

print(
    f"dataset={dataset} samples={N} n_fragments={len(s.zmatrices)} "
    f"n_refl={len(s.hkl)} ext_dof={s.total_external_degrees_of_freedom} "
    f"int_dof={s.total_internal_degrees_of_freedom}"
)
for i, z in enumerate(s.zmatrices):
    print(
        f"  fragment {i}: {z.filename.split('/')[-1]} "
        f"atoms_no_H={len(z.elements_no_H)} "
        f"dof={t.zmatrices_degrees_of_freedom[i]} "
        f"refinable_torsions={len(z.torsion_refinable_indices_no_H)}"
    )

# Pre-build fragment objects for the fused chain using the same hardened
# cache key as the dispatcher.
FRAGS = {}
for i, dof in enumerate(t.zmatrices_degrees_of_freedom):
    if dof > 7:
        key = _fragment_cache_key(
            (
                t.initial_D2[i],
                t.torsion_refinable_indices[i],
                t.bond_connection[i],
                t.angle_connection[i],
                t.torsion_connection[i],
            )
        )
        FRAGS[i] = _get_fragment(
            key,
            t.initial_D2[i],
            t.torsion_refinable_indices[i],
            t.bond_connection[i],
            t.angle_connection[i],
            t.torsion_connection[i],
        )

zmg = clone_coordinates(t, requires_grad=True)
ext, intn = zmg.external, zmg.internal


def rot_prep() -> list[tuple[torch.Tensor, torch.Tensor, int]]:
    """What remains on the PyTorch side: quaternion/translation slices."""
    outs = []
    for i, dof in enumerate(t.zmatrices_degrees_of_freedom):
        if dof > 7:
            rot_in = ext[:, t.rotation[i]]
            t_c = ext[:, t.position[i]].reshape(N, 3).contiguous()
            outs.append((rot_in, t_c, i))
    return outs


def timed(fn: Callable[[], Any]) -> float:
    """Median serial CUDA-event time per call."""
    for _ in range(WARMUP):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(REPS):
        st, en = torch.cuda.Event(True), torch.cuda.Event(True)
        st.record()
        fn()
        en.record()
        torch.cuda.synchronize()
        times.append(st.elapsed_time(en))
    return float(np.median(times))


results = {}

# slice prep (quat/translation extraction; the quaternion->R->L9 math is now
# fused into the chain kernel)
results["slice prep (quat/trans slices, fwd)"] = timed(lambda: rot_prep())

# fused chain, timed with the slices pre-computed and detached, so the
# chain backward stops at the quat/t leaves - this isolates the fused kernel
_prep_cache = [(q.detach(), t_c.detach(), i) for q, t_c, i in rot_prep()]
torch.cuda.synchronize()


def chain_fwd() -> torch.Tensor:
    """Time the ZM-to-Cart chain forward pass."""
    outs = []
    for q, t_c, i in _prep_cache:
        torsions = intn[:, t.torsion[i]].contiguous()
        f = FRAGS[i]
        outs.append(
            _FusedChain.apply(
                torsions,
                q,
                t_c,
                t.lattice_inv,
                f.D2,
                f.slot,
                f.bond,
                f.angle,
                f.tors,
                f.n_atoms,
                f.n_tors,
                128,
                True,
            )
        )
    return torch.cat(outs, dim=0)


results["zm chain fused (fwd)"] = timed(chain_fwd)


def chain_fwd_bwd() -> None:
    """Time the ZM-to-Cart chain forward and backward pass."""
    intn.grad = None
    out = chain_fwd()
    out.pow(2).sum().backward()


results["zm chain fused (fwd+bwd)"] = timed(chain_fwd_bwd)

# whole ZM->Cart + rotation/translation stage (atom-major output)
results["asymmetric_coords am (fwd)"] = timed(
    lambda: geometry_from_inputs(zmg, atom_major=True)
)


def zm_fwd_bwd() -> None:
    """Time the full coordinate-generation stage."""
    ext.grad = intn.grad = None
    out = geometry_from_inputs(zmg, atom_major=True)
    out.pow(2).sum().backward()


results["asymmetric_coords am (fwd+bwd)"] = timed(zm_fwd_bwd)

# intensities
asym = geometry_from_inputs(zmg).detach().requires_grad_(True)
results["intensities (fwd)"] = timed(lambda: intensities_from_inputs(zmg, asym))


def int_fwd_bwd() -> None:
    """Time the intensity forward and backward pass."""
    asym.grad = None
    c = intensities_from_inputs(zmg, asym)
    c.pow(2).sum().backward()


results["intensities (fwd+bwd)"] = timed(int_fwd_bwd)

# chisqd
calc = intensities_from_inputs(zmg, asym).detach().requires_grad_(True)
results["chisqd (fwd)"] = timed(lambda: intensity_chisqd(zmg, calc))


def chi_fwd_bwd() -> None:
    """Time the chi-squared forward and backward pass."""
    calc.grad = None
    c = intensity_chisqd(zmg, calc)
    c.sum().backward()


results["chisqd (fwd+bwd)"] = timed(chi_fwd_bwd)

# full pipeline


def full_fwd_bwd() -> None:
    """Time the complete optimiser inner step."""
    ext.grad = intn.grad = None
    c = chisqd_from_inputs(zmg)
    c.sum().backward()


results["FULL get_chisqd (fwd+bwd)"] = timed(full_fwd_bwd)

# Adam step (on leaves carrying grads)
opt = torch.optim.Adam([ext, intn], lr=1e-2)
ext.grad = torch.zeros_like(ext)
intn.grad = torch.zeros_like(intn)
torch.cuda.synchronize()
for _ in range(WARMUP):
    opt.step()
torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(REPS * 5):
    opt.step()
torch.cuda.synchronize()
results["Adam step"] = (time.perf_counter() - t0) / (REPS * 5) * 1e3

print("\n=== per-stage timings (median CUDA-event, ms) ===")
for k, v in results.items():
    print(f"  {k:38s} {v:8.3f}")

full = results["FULL get_chisqd (fwd+bwd)"]
print("\n=== share of full fwd+bwd ===")
for k in [
    "asymmetric_coords am (fwd+bwd)",
    "intensities (fwd+bwd)",
    "chisqd (fwd+bwd)",
]:
    print(f"  {k:38s} {results[k]:7.3f} ms  ({results[k] / full * 100:5.1f}%)")
resid = (
    full
    - results["asymmetric_coords am (fwd+bwd)"]
    - results["intensities (fwd+bwd)"]
    - results["chisqd (fwd+bwd)"]
)
print(f"  {'residual (loss, backward glue)':38s} {resid:7.3f} ms")


# --------------------------------------------------------------------------
# section 2: real inner-loop replica
# --------------------------------------------------------------------------
def run_loop(sync_every: int, iters: int) -> None:
    """Run a replica of the minimise inner loop for timing."""
    z = clone_coordinates(t, requires_grad=True)
    e, n = z.external, z.internal
    o = torch.optim.Adam([e, n], lr=1e-2)
    for i in range(1, iters + 1):
        chisqd_values = chisqd_from_inputs(z)
        L = chisqd_values.sum()
        L.backward()
        if sync_every and i % sync_every == 0:
            torch.min(chisqd_values).item()
        o.step()
    torch.cuda.synchronize()


run_loop(None, WARMUP)  # warmup
for label, sync in [
    ("with per-iter .item() sync (check_min=1)", 1),
    ("no per-iter sync (compute only)", 0),
]:
    run_loop(sync if sync else None, 20)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    run_loop(sync if sync else None, LOOP_ITERS)
    dt = (time.perf_counter() - t0) / LOOP_ITERS * 1e3
    print(f"\nreal inner loop, {LOOP_ITERS} iters, {label}:")
    print(
        f"  {dt:8.3f} ms/iteration  -> "
        f"{dt / 1000 * 500:.2f} s per 500-iter optimiser run"
    )
