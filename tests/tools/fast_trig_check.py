"""Fast-trig intensity kernel probe: accuracy and speed.

    .venv/bin/python tests/tools/fast_trig_check.py [N]

Compares GALLOP_TRITON_FAST_TRIG=0 (accurate libdevice trig) with =1
(fast_cosf/fast_sinf after explicit phase reduction) on available datasets,
including weighted gradients and the N=1 path. The repo-owned Verapamil and
Famotidine cases always run; optional local copies of the external datasets
are used when present and reported as skipped otherwise.

This script runs both variants in one process, so its timings are indicative.
For the adoption decision, confirm the winner with a fresh process per
configuration and an idle GPU (the PSO matrices must have finished).

Gates: intensity forward rel <= 2e-4, weighted gradients <= 1e-5,
end-to-end chi2 rel <= 1e-6 (the existing kernel gate).
"""
from collections.abc import Callable
from typing import Any
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from gallop.structure import Structure
from gallop import tensor_prep, chi2, zm_to_cart, intensities_triton
from tool_data import case_available

DEV = torch.device("cuda")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
FLAG = "GALLOP_TRITON_FAST_TRIG"

CASES = {
    "Verapamil   SG 2 ": ("gallop/example_data/Verap.sdi",
        ["gallop/example_data/CURHOM_1.zmatrix",
         "gallop/example_data/CURHOM_2_13_tors.zmatrix"]),
    "Famotidine  SG 14": ("gallop/example_data/Famotidine.sdi",
        ["gallop/example_data/FOGVIG03_1.zmatrix"]),
    "D-sorbitol  SG 18": ("gallop/example_data/100_d-sorbitol/GLUCIT03_refit.sdi",
        [f"gallop/example_data/100_d-sorbitol/GLUCIT03_{i}.zmatrix" for i in (1, 2, 3)]),
    "Ritonavir   SG 19": ("gallop/example_data/6_Ritonavir/ritonavir_refit.sdi",
        ["gallop/example_data/6_Ritonavir/YIGPIO01_1.zmatrix"]),
}


def bench(fn: Callable[[], Any], warmup: int = 3, reps: int = 10) -> float:
    """Return the median CUDA-event time for repeated calls."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record(); fn(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return float(np.median(ts))


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    """Relative error with the mean-|reference| denominator (final_bench's
    convention for forward quantities)."""
    return ((a - b).abs().max() / max(b.abs().mean().item(), 1e-30)).item()


def rel_max(a: torch.Tensor, b: torch.Tensor) -> float:
    """Relative error with the max-|reference| denominator (final_bench's
    convention for gradients)."""
    return ((a - b).abs().max() / max(b.abs().max().item(), 1e-30)).item()


def run(fast: bool, coords: torch.Tensor,
        intt: dict[str, Any]) -> torch.Tensor:
    """Run the fused intensity path in one trig/block mode."""
    os.environ[FLAG] = "1" if fast else "0"
    return intensities_triton.calculate_fallback_intensities(
        coords, intt["hkl"], intt["intensity_calc_prefix_fs"],
        intt["affine_matrices"], bool(intt["centrosymmetric"]))


print(f"N={N}; fast-trig probe (one process; confirm with fresh processes)\n")
print(f"{'case':<20}{'fwd rel':>10}{'wgrad rel':>11}{'wgrad max':>11}"
      f"{'fwd ms':>9}{'fwd+bwd ms':>12}{'speedup':>9}")
print("-" * 84)

failures = []
ran = 0
for label, (sdi, zms) in CASES.items():
    if not case_available(sdi, zms):
        print(f"SKIP {label.strip()}: local-only external dataset is not present")
        continue
    ran += 1
    torch.cuda.empty_cache()
    s = Structure(name="X", ignore_H_atoms=True)
    s.add_data(sdi, source="DASH")
    for z in zms:
        s.add_zmatrix(z)
    s.get_total_degrees_of_freedom(verbose=False)
    t = tensor_prep.get_all_required_tensors(
        s, n_samples=N, device=DEV, dtype=torch.float32, verbose=False)
    intt = t["int_tensors"]
    with torch.no_grad():
        coords0 = zm_to_cart.get_asymmetric_coords(**t["zm"]).detach()

    with torch.no_grad():
        slow = run(False, coords0, intt).clone()
        fast = run(True, coords0, intt).clone()
    e_fwd = rel(fast, slow)

    w = torch.randn(N, device=DEV)

    def wgrad(is_fast: bool) -> torch.Tensor:
        """Return the weighted coordinate gradient for one call."""
        c = coords0.clone().requires_grad_(True)
        out = run(is_fast, c, intt)
        return torch.autograd.grad((out * w[:, None]).sum(), c)[0].detach()

    gs, gf = wgrad(False), wgrad(True)
    e_grad = rel(gf, gs)
    e_grad_max = rel_max(gf, gs)

    # N=1 path (CIF writing uses a single sample).
    with torch.no_grad():
        c1 = coords0[:1].contiguous()
        s1 = run(False, c1, intt).clone()
        f1 = run(True, c1, intt).clone()
    e_n1 = rel(f1, s1)

    # End-to-end chi2 through the real pipeline, both modes.
    def e2e(is_fast: bool) -> torch.Tensor:
        """Run the end-to-end chi-squared calculation for one mode."""
        os.environ[FLAG] = "1" if is_fast else "0"
        return chi2.get_chi_2(zm=t["zm"], int_tensors=intt,
                              chisqd_tensors=t["chisqd_tensors"])
    with torch.no_grad():
        c_slow = e2e(False).detach().clone()
        c_fast = e2e(True).detach().clone()
    e_chi2 = rel(c_fast, c_slow)

    fwd_s = bench(lambda: run(False, coords0, intt))
    fwd_f = bench(lambda: run(True, coords0, intt))
    fb_s = bench(lambda: wgrad(False))
    fb_f = bench(lambda: wgrad(True))
    sp_f = fwd_s / fwd_f
    sp_fb = fb_s / fb_f

    print(f"{label:<20}{e_fwd:10.2e}{e_grad:11.2e}{e_grad_max:11.2e}"
          f"{fwd_s:8.3f}m{fwd_f:11.3f}m{sp_fb:8.2f}x")
    print(f"{'':20}N=1 rel {e_n1:.2e} | e2e chi2 rel {e_chi2:.2e} "
          f"| fwd {fwd_s:.3f}->{fwd_f:.3f} ms ({sp_f:.2f}x), "
          f"fwd+bwd {fb_s:.3f}->{fb_f:.3f} ms ({sp_fb:.2f}x)")

    if e_fwd > 2e-4:
        failures.append(f"{label.strip()}: fwd rel {e_fwd:.2e} > 2e-4")
    if e_grad_max > 1e-5:
        failures.append(f"{label.strip()}: weighted grad rel(max) "
                        f"{e_grad_max:.2e} > 1e-5")
    if e_n1 > 2e-4:
        failures.append(f"{label.strip()}: N=1 rel {e_n1:.2e} > 2e-4")
    if e_chi2 > 1e-6:
        failures.append(
            f"{label.strip()}: end-to-end chi2 rel {e_chi2:.2e} > 1e-6")

    del t, intt, coords0, slow, fast, gs, gf
    torch.cuda.empty_cache()

if ran == 0:
    failures.append("no requested datasets are available locally")
print("\n" + ("PASS: all accuracy gates hold" if not failures
              else "FAIL:\n  " + "\n  ".join(failures)))
sys.exit(1 if failures else 0)
