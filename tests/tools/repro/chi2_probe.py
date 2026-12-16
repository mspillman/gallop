"""Is the chi2 cost inherent, or a bad einsum lowering?

calc_int_chisqd computes two quadratic forms per row:
    sum_2_2 = einsum("ij,jk,ik->i", X, A, X)      == (X @ A * X).sum(-1)
    chi_2   = einsum("ij,jk,ik->i", d, A, d)      == (d @ A * d).sum(-1)

If torch picks a poor contraction order, the intermediate is (N, n, n) - 2.5 GB
at N=10000, n=252 - rather than (N, n). Peak memory tells us which.
"""
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from gallop.core.crystal import Crystal
from gallop.core import chisqd_inputs, chisqd, intensities, geometry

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
intt, chit, base = tensors["int_tensors"], tensors["chisqd_tensors"], tensors["zm"]

with torch.no_grad():
    X = intensities.calculate_intensities(
        geometry.get_asymmetric_coords(**base), **intt).detach()
A = chit["inverse_covariance_matrix"]
obs = chit["observed_intensities"]
s11 = chit["chisqd_scale_sum_1_1"]
n = X.shape[1]
print(f"N={N}  n_refl={n}   X {tuple(X.shape)}  A {tuple(A.shape)}")
print(f"an (N, n, n) intermediate would be {N*n*n*4/2**30:.2f} GB; "
      f"(N, n) is {N*n*4/2**20:.1f} MB\n")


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


def peak_mb(fn):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 2**20


def explicit(X, A, obs, s11):
    """Same maths, with the contraction order made explicit."""
    sum_1_2 = X @ s11
    sum_2_2 = ((X @ A) * X).sum(dim=1)
    scale = (sum_1_2 / sum_2_2).unsqueeze(1)
    diff = obs.unsqueeze(0) - scale * X
    chi = ((diff @ A) * diff).sum(dim=1)
    return chi / (X.shape[1] - 2)


def fused_form(X, A):
    """One quadratic form on its own, for isolation."""
    return ((X @ A) * X).sum(dim=1)


def einsum_form(X, A):
    return torch.einsum("ij,jk,ik->i", X, A, X)


print("=== einsum vs explicit contraction ===")
r_e = einsum_form(X, A); r_x = explicit(X, A, obs, s11)
r_f = fused_form(X, A); r_g = torch.einsum("ij,jk,ik->i", X, A, X)
print(f"  quadratic form: max abs diff {(r_f-r_g).abs().max().item():.3e} "
      f"(scale {r_g.abs().mean().item():.3e})")
print(f"  full chi2     : max abs diff {(r_x-r_e).abs().max().item():.3e} "
      f"(scale {r_e.abs().mean().item():.3e})")
print(f"  einsum form  : {bench(lambda: einsum_form(X, A)):7.3f} ms   "
      f"peak {peak_mb(lambda: einsum_form(X, A)):7.1f} MB")
print(f"  explicit form: {bench(lambda: fused_form(X, A)):7.3f} ms   "
      f"peak {peak_mb(lambda: fused_form(X, A)):7.1f} MB")
print(f"  chi2 as-is   : {bench(lambda: chisqd.calc_int_chisqd(X, A, obs, s11)):7.3f} ms   "
      f"peak {peak_mb(lambda: chisqd.calc_int_chisqd(X, A, obs, s11)):7.1f} MB")
print(f"  chi2 explicit: {bench(lambda: explicit(X, A, obs, s11)):7.3f} ms   "
      f"peak {peak_mb(lambda: explicit(X, A, obs, s11)):7.1f} MB")

print("\n=== torch.compile on chi2 ===")
for tag, fn in (("as-is", lambda X_, A_, o_, s_: chisqd.calc_int_chisqd(X_, A_, o_, s_)),
                ("explicit", explicit)):
    try:
        c = torch.compile(fn, dynamic=False)
        out = c(X, A, obs, s11)
        err = (out - r_e).abs().max().item()
        t0 = time.perf_counter(); c(X, A, obs, s11); tr = time.perf_counter() - t0
        t = bench(lambda: c(X, A, obs, s11))
        print(f"  {tag:9s}: {t:7.3f} ms  (trace {tr:.1f} s)  max abs err {err:.3e}  "
              f"peak {peak_mb(lambda: c(X, A, obs, s11)):7.1f} MB")
    except Exception as exc:
        print(f"  {tag:9s}: failed {type(exc).__name__} {str(exc)[:120]}")

# ---------------------------------------------------------------- backward
print("\n=== where does the *intensity backward* go? ===")
os.environ["GALLOP_COMPILE_INTENSITIES"] = "1"
c1 = X.detach().clone().requires_grad_(True)
coords = geometry.get_asymmetric_coords(**base).detach()


def int_fwd_bwd(compiled):
    c = coords.clone().requires_grad_(True)
    fn = (torch.compile(intensities._calculate_intensities_body, dynamic=False)
          if compiled else
          torch.jit.script(intensities._calculate_intensities_body))
    out = fn(c, **intt)
    out.sum().backward()
    return c.grad


g_c = int_fwd_bwd(True)
g_j = int_fwd_bwd(False)
print(f"  grad agreement (compiled vs scripted): "
      f"{(g_c-g_j).abs().max().item()/g_j.abs().mean().item():.3e} relative")
t_c = bench(lambda: int_fwd_bwd(True), reps=8)
t_j = bench(lambda: int_fwd_bwd(False), reps=8)
print(f"  intensity fwd+bwd: compiled {t_c:7.3f} ms   scripted {t_j:7.3f} ms   "
      f"{t_j/t_c:.2f}x")

from torch.profiler import profile, ProfilerActivity
fn_c = torch.compile(intensities._calculate_intensities_body, dynamic=False)
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    c = coords.clone().requires_grad_(True)
    fn_c(c, **intt).sum().backward()
    torch.cuda.synchronize()
print("\n  top kernels in the *compiled* intensity fwd+bwd:")
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
