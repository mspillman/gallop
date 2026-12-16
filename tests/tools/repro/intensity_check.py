"""Check the torch.compile'd intensity path against the TorchScript one.

    .venv/bin/python tests/tools/repro/intensity_check.py [verap|fam] [N]
"""
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from gallop.core.crystal import Crystal
from gallop.core import chisqd_inputs, chisqd, geometry

DATA = "gallop/example_data"
which = sys.argv[1] if len(sys.argv) > 1 else "verap"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 10000

if which == "verap":
    name, sdi = "Verapamil", "Verap.sdi"
    zms = ["CURHOM_1.zmatrix", "CURHOM_2_13_tors.zmatrix"]
else:
    name, sdi = "Famotidine", "Famotidine.sdi"
    zms = ["FOGVIG03_1.zmatrix"]

DEV = torch.device("cuda")
torch.manual_seed(0)

s = Crystal(name=name, ignore_H_atoms=True)
s.add_data(f"{DATA}/{sdi}", source="DASH")
for z in zms:
    s.add_zmatrix(f"{DATA}/{z}")

tensors = chisqd_inputs.get_all_required_tensors(
    s, n_samples=N, device=DEV, dtype=torch.float32, verbose=False,
    requires_grad=True)
intt, chit, base = tensors["int_tensors"], tensors["chisqd_tensors"], tensors["zm"]
sg = int(intt["space_group_number"])
print(f"{name}: SG {sg}, n_refl={intt['hkl'].shape[1]}, "
      f"n_atoms={intt['intensity_calc_prefix_fs_asymmetric'].shape[1]}, N={N}")


def build():
    ext = base["external"].detach().clone().requires_grad_(True)
    intn = base["internal"].detach().clone().requires_grad_(True)
    return dict(base, external=ext, internal=intn), ext, intn


def run(compile_flag):
    os.environ["GALLOP_COMPILE_INTENSITIES"] = "1" if compile_flag else "0"
    zm, ext, intn = build()
    coords = geometry.get_asymmetric_coords(**zm)
    out = chisqd.get_chisqd(zm=zm, int_tensors=intt, chisqd_tensors=chit)
    out.sum().backward()
    return coords.detach(), out.detach(), ext.grad, intn.grad


def timed(compile_flag, reps=15, warmup=4):
    os.environ["GALLOP_COMPILE_INTENSITIES"] = "1" if compile_flag else "0"
    zm, ext, intn = build()

    def step():
        o = chisqd.get_chisqd(zm=zm, int_tensors=intt, chisqd_tensors=chit)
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


def timed_fwd(compile_flag, reps=15, warmup=4):
    os.environ["GALLOP_COMPILE_INTENSITIES"] = "1" if compile_flag else "0"
    zm, _, _ = build()
    coords = geometry.get_asymmetric_coords(**zm).detach()
    fn = lambda: chisqd.get_chisqd(zm=zm, int_tensors=intt, chisqd_tensors=chit)
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record(); fn(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return float(np.median(ts))


# isolate the intensity change: Triton chain off for both
os.environ["GALLOP_TRITON"] = "0"

print("\n--- GALLOP_COMPILE_INTENSITIES=1 ---")
t0 = time.perf_counter()
c_c, chi_c, ge_c, gi_c = run(True)
print(f"    (first call incl. tracing took {time.perf_counter()-t0:.1f} s)")
print("\n--- GALLOP_COMPILE_INTENSITIES=0 (TorchScript) ---")
c_j, chi_j, ge_j, gi_j = run(False)

print("\n=== agreement ===")
print(f"  chi2   max abs diff: {(chi_c - chi_j).abs().max().item():.3e}  "
      f"(scale {chi_j.abs().mean().item():.3f})")
print(f"  grad internal  rel : "
      f"{(gi_c - gi_j).abs().max().item() / max(gi_j.abs().mean().item(), 1e-30):.3e}")
print(f"  grad external  rel : "
      f"{(ge_c - ge_j).abs().max().item() / max(ge_j.abs().mean().item(), 1e-30):.3e}")

t_f_c, t_f_j = timed_fwd(True), timed_fwd(False)
t_fb_c, t_fb_j = timed(True), timed(False)
print("\n=== timing (chi2 pipeline, Triton chain disabled to isolate) ===")
print(f"  forward        compiled {t_f_c:7.3f} ms   scripted {t_f_j:7.3f} ms   "
      f"speedup {t_f_j/t_f_c:5.2f}x")
print(f"  forward+backward compiled {t_fb_c:7.3f} ms   scripted {t_fb_j:7.3f} ms   "
      f"speedup {t_fb_j/t_fb_c:5.2f}x")

print("\n=== combined effect (the app's configuration) ===")
res = {}
for tag, triton, comp in (("both optimisations on", "1", "1"),
                          ("both off (original)", "0", "0")):
    os.environ["GALLOP_TRITON"] = triton
    os.environ["GALLOP_COMPILE_INTENSITIES"] = comp
    zm, ext, intn = build()

    def step():
        o = chisqd.get_chisqd(zm=zm, int_tensors=intt, chisqd_tensors=chit)
        o.sum().backward()
        ext.grad = None
        intn.grad = None

    for _ in range(4):
        step()
    torch.cuda.synchronize()
    ts = []
    for _ in range(15):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record(); step(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    res[tag] = float(np.median(ts))
    print(f"  {tag:22s}: {res[tag]:7.3f} ms per iteration")
print(f"  overall speedup       : "
      f"{res['both off (original)']/res['both optimisations on']:.2f}x")
