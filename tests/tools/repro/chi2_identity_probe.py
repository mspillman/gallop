"""Can the second quadratic form in calc_int_chisqd be eliminated algebraically?

    chi2 = d^T A d,  d = obs - s*X
         = obs^T A obs  -  2 s (A obs)^T X  +  s^2 (X^T A X)
           ^ scalar        ^ GEMV            ^ already computed as sum_2_2

That removes a full (N,n)@(n,n) GEMM. The question is whether the cancellation
between those three large terms destroys the accuracy in float32.
"""
import os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from gallop.core.crystal import Crystal
from gallop.core import chisqd_inputs, intensities, chisqd, geometry

DEV = torch.device("cuda")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
def bench(fn, warmup=3, reps=12):
    for _ in range(warmup): fn()
    torch.cuda.synchronize(); ts=[]
    for _ in range(reps):
        a,b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record(); fn(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b))
    return float(np.median(ts))

s = Crystal(name="Verapamil", ignore_H_atoms=True)
s.add_data("gallop/example_data/Verap.sdi", source="DASH")
for z in ["CURHOM_1.zmatrix", "CURHOM_2_13_tors.zmatrix"]:
    s.add_zmatrix(f"gallop/example_data/{z}")
s.get_total_degrees_of_freedom(verbose=False)
t = chisqd_inputs.get_all_required_tensors(s, n_samples=N, device=DEV, dtype=torch.float32,
                                         verbose=False, requires_grad=False)
intt, chit, base = t["int_tensors"], t["chisqd_tensors"], t["zm"]
with torch.no_grad():
    X = intensities.calculate_intensities(geometry.get_asymmetric_coords(**base), **intt).detach()
A, obs, s11 = chit["inverse_covariance_matrix"], chit["observed_intensities"], chit["chisqd_scale_sum_1_1"]
n = X.shape[1]
print(f"N={N} n_refl={n}")
print(f"symmetry of A: max|A - A.T| = {(A-A.T).abs().max().item():.3e} "
      f"(scale {A.abs().mean().item():.2e})")

def standard(X):
    sum_1_2 = X @ s11
    sum_2_2 = ((X @ A) * X).sum(dim=1)
    sc = sum_1_2 / sum_2_2
    d = obs.unsqueeze(0) - sc.unsqueeze(1) * X
    return ((d @ A) * d).sum(dim=1) / (n - 2)

def identity(X):
    sum_1_2 = X @ s11
    sum_2_2 = ((X @ A) * X).sum(dim=1)
    sc = sum_1_2 / sum_2_2
    return (C0 - 2 * sc * sum_1_2 + sc * sc * sum_2_2) / (n - 2)

C0 = (obs @ (A @ obs))          # precomputable scalar
print(f"c0 = obs^T A obs = {C0.item():.6e}   (chi2 scale ~1e3, so ~6 digits of cancellation)")

r_std, r_id = standard(X), identity(X)
print(f"\nfwd:  standard {bench(lambda: standard(X)):6.3f} ms   "
      f"identity {bench(lambda: identity(X)):6.3f} ms")
err = (r_id - r_std)
print(f"\naccuracy over {N} samples:")
print(f"  chi2 standard : min {r_std.min():.4f}  mean {r_std.mean():.1f}")
print(f"  chi2 identity : min {r_id.min():.4f}  mean {r_id.mean():.1f}")
print(f"  max abs error : {err.abs().max().item():.4f}")
print(f"  max rel error : {(err.abs()/r_std).max().item():.3e}")
print(f"  mean |rel err : {(err.abs()/r_std).mean().item():.3e}")
# what the optimiser actually needs: can it rank particles?
o_s = torch.argsort(r_std)[:50]; o_i = torch.argsort(r_id)[:50]
print(f"  overlap of the best-50 particles: {len(set(o_s.tolist()) & set(o_i.tolist()))}/50")

def std_fb(X0):
    Xv = X0.clone().requires_grad_(True)
    torch.autograd.grad(standard(Xv).sum(), Xv)
def id_fb(X0):
    Xv = X0.clone().requires_grad_(True)
    torch.autograd.grad(identity(Xv).sum(), Xv)
std_fb(X); id_fb(X)
print(f"\nfwd+bwd: standard {bench(lambda: std_fb(X)):6.3f} ms   "
      f"identity {bench(lambda: id_fb(X)):6.3f} ms")
