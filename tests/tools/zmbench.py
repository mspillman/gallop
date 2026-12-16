"""Robust per-stage benchmark of the internal->Cartesian path.

Usage: zmbench.py <dataset> <stage> [n_samples] [iters]
  dataset: verap | fam
  stage:   zm_fwd | zm_fwd_bwd | int_fwd | int_fwd_bwd | chi_fwd_bwd | full_fwd | full_fwd_bwd

Each stage runs in its own process so allocator state cannot contaminate it.
Reports three numbers per stage:
  serial  - median wall time per call with a sync between calls (what the
            optimiser pays when the CPU cannot run ahead)
  gpu     - median GPU time per call measured with CUDA events
  cpu     - time for the CPU to issue the calls without waiting (launch cost)
"""

from collections.abc import Callable
from typing import Any
import os
import sys
import time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

from gallop.core.crystal import Crystal
from gallop.core import chisqd_inputs, geometry, intensities, chisqd
from gallop.io.zmatrix import add_zmatrix

DATA = os.path.join(ROOT, "src", "gallop", "example_data")

DATASETS = {
    "verap": (
        "Verapamil",
        "Verap.sdi",
        ["CURHOM_1.zmatrix", "CURHOM_2_13_tors.zmatrix"],
    ),
    "fam": ("Famotidine", "Famotidine.sdi", ["FOGVIG03_1.zmatrix"]),
}

dataset, stage = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 10000
REPS = int(sys.argv[4]) if len(sys.argv) > 4 else 30
WARMUP = 10

name, sdi, zms = DATASETS[dataset]
s = Crystal(name=name, ignore_H_atoms=True)
s.add_data(f"{DATA}/{sdi}", source="DASH")
for z in zms:
    add_zmatrix(s, f"{DATA}/{z}")
s.get_total_degrees_of_freedom(verbose=False)

device, dtype = torch.device("cuda"), torch.float32
tensors = chisqd_inputs.get_all_required_tensors(
    s, n_samples=N, device=device, dtype=dtype, verbose=False, requires_grad=True
)
zm, intt, chit = tensors["zm"], tensors["int_tensors"], tensors["chisqd_tensors"]

print(
    f"dataset={dataset} samples={N} n_fragments={len(s.zmatrices)} "
    f"ext_dof={s.total_external_degrees_of_freedom} int_dof={s.total_internal_degrees_of_freedom} "
    f"n_refl={len(s.hkl)}"
)
for i, z in enumerate(s.zmatrices):
    print(
        f"  fragment {i}: {z.filename.split('/')[-1]} atoms_no_H={len(z.elements_no_H)} "
        f"refinable_torsions={len(z.torsion_refinable_indices_no_H)}"
    )
print(
    f"  asymmetric atoms (no H) = {zm['nsamples_ones'].shape[1] if 'nsamples_ones' in zm else 'n/a'}"
)


def build(stage: str) -> tuple[Callable[[], Any] | Callable[[], None], Any]:
    """Return (fn, grad_targets)."""
    ext = zm["external"].detach().clone().requires_grad_(True)
    intn = zm["internal"].detach().clone().requires_grad_(True)
    zmg = dict(zm, external=ext, internal=intn)

    if stage == "zm_fwd":
        return (lambda: geometry.asymmetric_coords(**zmg)), None
    if stage == "zm_fwd_bwd":

        def f() -> None:
            """Run the selected benchmark stage once."""
            ext.grad = intn.grad = None
            out = geometry.asymmetric_coords(**zmg)
            out.pow(2).sum().backward()

        return f, None

    asym = geometry.asymmetric_coords(**zmg).detach().requires_grad_(True)
    if stage == "int_fwd":
        return (lambda: intensities.calculate_intensities(asym, **intt)), None
    if stage == "int_fwd_bwd":

        def f() -> None:
            """Run the selected benchmark stage once."""
            asym.grad = None
            c = intensities.calculate_intensities(asym, **intt)
            c.pow(2).sum().backward()

        return f, None

    calc = intensities.calculate_intensities(asym, **intt).detach().requires_grad_(True)
    if stage == "chi_fwd_bwd":

        def f() -> None:
            """Run the selected benchmark stage once."""
            calc.grad = None
            c = chisqd.calc_int_chisqd(calc, **chit)
            c.sum().backward()

        return f, None

    if stage == "full_fwd":
        return (
            lambda: chisqd.get_chisqd(zm=zmg, int_tensors=intt, chisqd_tensors=chit)
        ), None
    if stage == "full_fwd_bwd":

        def f() -> None:
            """Run the selected benchmark stage once."""
            ext.grad = intn.grad = None
            c = chisqd.get_chisqd(zm=zmg, int_tensors=intt, chisqd_tensors=chit)
            c.sum().backward()

        return f, None
    raise SystemExit(f"unknown stage {stage}")


fn, _ = build(stage)

torch.cuda.reset_peak_memory_stats()
for _ in range(WARMUP):
    fn()
torch.cuda.synchronize()

# --- serial per-call time (event-timed) ---------------------------------
serial = []
for _ in range(REPS):
    st, en = torch.cuda.Event(True), torch.cuda.Event(True)
    st.record()
    fn()
    en.record()
    torch.cuda.synchronize()
    serial.append(st.elapsed_time(en))
serial = np.array(serial)

# --- CPU launch cost (issue without waiting) ----------------------------
torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(REPS):
    fn()
t_issue = (time.perf_counter() - t0) / REPS * 1e3
torch.cuda.synchronize()

# --- throughput (GPU can run behind the CPU) ----------------------------
st, en = torch.cuda.Event(True), torch.cuda.Event(True)
st.record()
for _ in range(REPS):
    fn()
en.record()
torch.cuda.synchronize()
t_batch = st.elapsed_time(en) / REPS

print(f"\nstage={stage}")
print(
    f"  serial (median) : {np.median(serial):8.3f} ms   "
    f"[min {serial.min():.3f}, p90 {np.percentile(serial, 90):.3f}]"
)
print(f"  GPU (throughput): {t_batch:8.3f} ms")
print(f"  CPU issue cost  : {t_issue:8.3f} ms per call")
print(f"  -> {'CPU-launch bound' if t_issue > t_batch else 'GPU bound'}")

from torch.profiler import profile, ProfilerActivity

with profile(activities=[ProfilerActivity.CUDA]) as prof:
    fn()
    torch.cuda.synchronize()
n_launch = sum(e.count for e in prof.key_averages() if e.self_device_time_total > 0)
print(f"  kernel launches : {n_launch}")
print(f"  peak memory     : {torch.cuda.max_memory_allocated() / 1e6:.1f} MB")
