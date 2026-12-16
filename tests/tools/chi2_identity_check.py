"""Verify the algebraic chi2 identity against the original.

Checks values, gradients and - most importantly - whether the optimiser still
ranks particles the same way. Then times both forms, with and without inductor.

    .venv/bin/python tests/tools/chi2_identity_check.py [verap|fam] [N]
"""
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from gallop.structure import Structure
from gallop import tensor_prep, intensities, chi2, zm_to_cart

DATA = "gallop/example_data"
which = sys.argv[1] if len(sys.argv) > 1 else "verap"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
if which == "verap":
    name, sdi, zms = "Verapamil", "Verap.sdi", ["CURHOM_1.zmatrix", "CURHOM_2_13_tors.zmatrix"]
else:
    name, sdi, zms = "Famotidine", "Famotidine.sdi", ["FOGVIG03_1.zmatrix"]

DEV = torch.device("cuda")
torch.manual_seed(0)
s = Structure(name=name, ignore_H_atoms=True)
s.add_data(f"{DATA}/{sdi}", source="DASH")
for z in zms:
    s.add_zmatrix(f"{DATA}/{z}")

t = tensor_prep.get_all_required_tensors(
    s, n_samples=N, device=DEV, dtype=torch.float32, verbose=False,
    requires_grad=True)
intt, chit, base = t["int_tensors"], t["chisqd_tensors"], t["zm"]
with torch.no_grad():
    X = intensities.calculate_intensities(
        zm_to_cart.get_asymmetric_coords(**base), **intt).detach()
A, obs, s11 = (chit["inverse_covariance_matrix"], chit["observed_intensities"],
               chit["chisqd_scale_sum_1_1"])
print(f"{name}: SG {int(intt['space_group_number'])}, n_refl={X.shape[1]}, N={N}")


def bench(fn, warmup=4, reps=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record(); fn(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return float(np.median(ts))


def run(tag):
    os.environ["GALLOP_CHI2_IDENTITY"] = "1" if tag == "identity" else "0"

    def f():
        return chi2.calc_int_chisqd(X, A, obs, s11)

    def fb():
        Xv = X.clone().requires_grad_(True)
        return torch.autograd.grad(chi2.calc_int_chisqd(Xv, A, obs, s11).sum(), Xv)[0]

    r, g = f(), fb()
    return r.detach(), g.detach(), bench(f), bench(fb)


r_id, g_id, t_f_id, t_fb_id = run("identity")
r_ref, g_ref, t_f_ref, t_fb_ref = run("reference")

print("\n=== agreement ===")
print(f"  chi2 values : max abs {(r_id-r_ref).abs().max().item():.3e}   "
      f"max rel {((r_id-r_ref).abs()/r_ref).max().item():.3e}   "
      f"(scale {r_ref.mean().item():.1f})")
print(f"  gradients   : max abs {(g_id-g_ref).abs().max().item():.3e}   "
      f"max rel {((g_id-g_ref).abs()/g_ref.abs().clamp_min(1e-30)).max().item():.3e}")
o_ref = torch.argsort(r_ref)[:50].tolist()
o_id = torch.argsort(r_id)[:50].tolist()
print(f"  best-50 particle ranking overlap: {len(set(o_ref) & set(o_id))}/50")

print("\n=== timing ===")
print(f"  forward      : original {t_f_ref:6.3f} ms   identity {t_f_id:6.3f} ms   "
      f"({t_f_ref/t_f_id:.2f}x)")
print(f"  forward+backward: original {t_fb_ref:6.3f} ms   identity {t_fb_id:6.3f} ms   "
      f"({t_fb_ref/t_fb_id:.2f}x)")

# ---- does inductor still help the rearranged form? ----------------------
print("\n=== inductor on the identity form ===")
os.environ["GALLOP_CHI2_IDENTITY"] = "1"
for mode in ("default", "max-autotune"):
    try:
        c = torch.compile(chi2._calc_int_chisqd_identity, mode=mode, dynamic=False)

        def cf():
            return c(X, A, obs, s11)

        def cfb():
            Xv = X.clone().requires_grad_(True)
            return torch.autograd.grad(c(Xv, A, obs, s11).sum(), Xv)[0]

        rc = cf(); gc = cfb()
        t0 = time.perf_counter(); cf(); trace = time.perf_counter() - t0
        tf, tfb = bench(cf), bench(cfb)
        print(f"  [{mode:13s}] fwd {tf:6.3f} ms ({t_f_id/tf:.2f}x)   "
              f"fwd+bwd {tfb:6.3f} ms ({t_fb_id/tfb:.2f}x)   "
              f"err {((rc-r_ref).abs()/r_ref).max().item():.2e} rel   "
              f"grad err {((gc-g_ref).abs().max()/g_ref.abs().max()).item():.2e}")
    except Exception as exc:
        print(f"  [{mode}] failed: {type(exc).__name__} {str(exc)[:140]}")

# ---- whole-pipeline effect ---------------------------------------------
print("\n=== through the real pipeline (chi2.get_chi_2) ===")
os.environ["GALLOP_TRITON"] = "1"
os.environ["GALLOP_COMPILE_INTENSITIES"] = "1"
for tag in ("reference", "identity"):
    os.environ["GALLOP_CHI2_IDENTITY"] = "1" if tag == "identity" else "0"
    zm, ext, intn = None, None, None

    def build():
        e = base["external"].detach().clone().requires_grad_(True)
        i = base["internal"].detach().clone().requires_grad_(True)
        return dict(base, external=e, internal=i), e, i

    def step(bs=None):
        d, e, i = bs if bs else build()
        o = chi2.get_chi_2(zm=d, int_tensors=intt, chisqd_tensors=chit)
        o.sum().backward()
        e.grad = None
        i.grad = None
        return o.detach()

    out = step()
    tt = bench(lambda: step(), reps=15)
    print(f"  {tag:9s}: {tt:6.3f} ms   (chi2 min {out.min().item():.4f})")