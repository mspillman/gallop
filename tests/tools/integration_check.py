"""Integration check for the wired-in Triton ZM->Cart path.

Runs the real chi2 pipeline with GALLOP_TRITON=1 and GALLOP_TRITON=0 and compares
coordinates, chi2 values and gradients. The reference leg also disables the
compiled-intensity tier so it measures the reference implementation throughout.
Also times forward+backward for both.

    .venv/bin/python tests/tools/integration_check.py
"""
from typing import Any
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from gallop.structure import Structure
from gallop import tensor_prep, chi2, zm_to_cart

DATA = "gallop/example_data"
DATASET = sys.argv[1] if len(sys.argv) > 1 else "verap"
if DATASET == "verap":
    name, sdi = "Verapamil", "Verap.sdi"
    zms = ["CURHOM_1.zmatrix", "CURHOM_2_13_tors.zmatrix"]
else:
    name, sdi = "Famotidine", "Famotidine.sdi"
    zms = ["FOGVIG03_1.zmatrix"]

N = int(sys.argv[2]) if len(sys.argv) > 2 else 10000

torch.manual_seed(0)
dev = torch.device("cuda")

s = Structure(name=name, ignore_H_atoms=True)
s.add_data(f"{DATA}/{sdi}", source="DASH")
for z in zms:
    s.add_zmatrix(f"{DATA}/{z}")

tensors = tensor_prep.get_all_required_tensors(
    s, n_samples=N, device=dev, dtype=torch.float32, verbose=False,
    requires_grad=True)
intt = tensors["int_tensors"]
chit = tensors["chisqd_tensors"]
base = tensors["zm"]

print(f"{name}: {len(s.zmatrices)} fragments, "
      f"int_dof={s.total_internal_degrees_of_freedom}, "
      f"ext_dof={s.total_external_degrees_of_freedom}, "
      f"n_refl={len(s.hkl)}, N={N}")


def build() -> tuple[dict[str, Any], torch.Tensor, torch.Tensor]:
    """Build a mode-local Z-matrix dict plus its external and internal gradient leaves."""
    ext = base["external"].detach().clone().requires_grad_(True)
    intn = base["internal"].detach().clone().requires_grad_(True)
    return dict(base, external=ext, internal=intn), ext, intn


def run(use_triton: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the chi-squared pipeline in one backend mode."""
    os.environ["GALLOP_TRITON"] = "1" if use_triton else "0"
    os.environ["GALLOP_TRITON_INTENSITIES"] = "1" if use_triton else "0"
    os.environ["GALLOP_TRITON_FAST_TRIG"] = "1" if use_triton else "0"
    os.environ["GALLOP_COMPILE_INTENSITIES"] = "1" if use_triton else "0"
    zm, ext, intn = build()
    coords = zm_to_cart.get_asymmetric_coords(**zm)
    out = chi2.get_chi_2(zm=zm, int_tensors=intt, chisqd_tensors=chit)
    out.sum().backward()
    return coords.detach(), out.detach(), ext.grad, intn.grad


def timed(use_triton: bool, reps: int = 20, warmup: int = 5) -> float:
    """Time one forward and backward iteration."""
    os.environ["GALLOP_TRITON"] = "1" if use_triton else "0"
    os.environ["GALLOP_TRITON_INTENSITIES"] = "1" if use_triton else "0"
    os.environ["GALLOP_TRITON_FAST_TRIG"] = "1" if use_triton else "0"
    os.environ["GALLOP_COMPILE_INTENSITIES"] = "1" if use_triton else "0"
    zm, ext, intn = build()

    def step() -> None:
        """Execute one forward/backward step."""
        o = chi2.get_chi_2(zm=zm, int_tensors=intt, chisqd_tensors=chit)
        o.sum().backward()
        ext.grad = None
        intn.grad = None

    for _ in range(warmup):
        step()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record(); step(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return float(np.median(ts))


print("\n--- running with GALLOP_TRITON=1 (expect a '[gallop] using ...' line) ---")
c_t, chi_t, ge_t, gi_t = run(True)
print("\n--- running with GALLOP_TRITON=0 (reference) ---")
c_r, chi_r, ge_r, gi_r = run(False)

print("\n=== agreement ===")
print(f"  coords      max abs diff : {(c_t - c_r).abs().max().item():.3e} "
      f"  (scale {c_r.abs().mean().item():.3f})")
print(f"  chi2        max abs diff : {(chi_t - chi_r).abs().max().item():.3e} "
      f"  (scale {chi_r.abs().mean().item():.3f})")
print(f"  grad external max abs diff: {(ge_t - ge_r).abs().max().item():.3e} "
      f"  (scale {ge_r.abs().mean().item():.3e})")
print(f"  grad internal max abs diff: {(gi_t - gi_r).abs().max().item():.3e} "
      f"  (scale {gi_r.abs().mean().item():.3e})")

den = max(gi_r.abs().mean().item(), 1e-12)
rel = (gi_t - gi_r).abs().max().item() / den
print(f"  grad internal relative err: {rel:.3e}  "
      f"{'PASS' if rel < 1e-3 else 'FAIL'}")

print("\n=== timing: full pipeline forward+backward (chi2.get_chi_2) ===")
t_triton = timed(True)
t_ref = timed(False)
print(f"  triton    : {t_triton:8.3f} ms")
print(f"  reference : {t_ref:8.3f} ms")
print(f"  speedup   : {t_ref / t_triton:6.2f}x")

print("\n=== timing: zm_to_cart forward only ===")
os.environ["GALLOP_TRITON"] = "1"
zm, _, _ = build()
for flag, label in ((True, "triton"), (False, "reference")):
    os.environ["GALLOP_TRITON"] = "1" if flag else "0"
    fn = lambda: zm_to_cart.get_asymmetric_coords(**zm)
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(20):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record(); fn(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    print(f"  {label:10s}: {float(np.median(ts)):8.3f} ms")