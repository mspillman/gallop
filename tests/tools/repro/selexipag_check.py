"""Selexipag (SG 14, P21/c, Z'=2, two 67-atom Z-matrices).

The reference intensity implementation cannot run this at 10k samples on a 6 GB
card - the (N, n_refl, n_atoms) intermediates are too large. The fused kernels
never materialise them, so this also measures what that buys in memory.

    .venv/bin/python tests/tools/repro/selexipag_check.py
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from gallop.core.crystal import Crystal
from gallop.core import chisqd_inputs, intensities, chisqd, geometry
from gallop.core.backends import intensities_triton

DEV = torch.device("cuda")

s = Crystal(name="Selexipag", ignore_H_atoms=True)
s.add_data("Selexipag.sdi", source="DASH")
s.add_zmatrix("selexipag_1.zmatrix")
s.add_zmatrix("selexipag_2.zmatrix")
s.get_total_degrees_of_freedom(verbose=False)


def is_oom(exc):
    """TorchScript wraps CUDA OOM in a plain RuntimeError, so check the text."""
    return (isinstance(exc, torch.OutOfMemoryError)
            or "out of memory" in str(exc).lower())


def bench(fn, warmup=4, reps=15):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record(); fn(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return float(np.median(ts))


def measure(N):
    torch.cuda.empty_cache()
    t = chisqd_inputs.get_all_required_tensors(
        s, n_samples=N, device=DEV, dtype=torch.float32, verbose=False,
        requires_grad=True)
    intt, chit, base = t["int_tensors"], t["chisqd_tensors"], t["zm"]
    sg = int(intt["space_group_number"])
    hkl, prefix = intt["hkl"], intt["intensity_calc_prefix_fs_asymmetric"]
    with torch.no_grad():
        coords0 = geometry.get_asymmetric_coords(**base).detach()
    return t, intt, chit, base, sg, hkl, prefix, coords0


for N in (10000, 3000):
    t, intt, chit, base, sg, hkl, prefix, coords0 = measure(N)
    big = N * hkl.shape[1] * prefix.shape[1] * 4 / 2**20
    print(f"\n{'=' * 72}")
    print(f"N={N}  SG {sg}  n_refl={hkl.shape[1]}  n_atoms={prefix.shape[1]}  "
          f"coords {tuple(coords0.shape)}")
    print(f"one (N, n_refl, n_atoms) tensor = {big:.0f} MB "
          f"(the reference branch materialises several)")
    print(f"{'=' * 72}")

    impls = {
        "torchscript": lambda c: torch.jit.script(
            intensities._calculate_intensities_body)(
                c, hkl, intt["intensity_calc_prefix_fs"], prefix,
                intt["nsamples_ones"], intt["affine_matrices"],
                intt["centrosymmetric"], sg),
        "inductor   ": lambda c: torch.compile(
            intensities._calculate_intensities_body, dynamic=False)(
                c, hkl, intt["intensity_calc_prefix_fs"], prefix,
                intt["nsamples_ones"], intt["affine_matrices"],
                intt["centrosymmetric"], sg),
        "triton     ": lambda c: intensities_triton.calculate_intensities(
            c, hkl, None, prefix, None, None, False, sg),
    }

    print(f"{'impl':<13}{'fwd':>9}{'fwd+bwd':>11}{'peakMB':>9}{'vs ref':>16}")
    ref = None
    for name, f in impls.items():
        c = coords0.clone()
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            with torch.no_grad():
                out = f(c)
            torch.cuda.synchronize()
            peak_fwd = torch.cuda.max_memory_allocated() / 2**20
            if ref is None:
                ref = out.clone()
                agree = ""
            else:
                agree = f"max rel {((out-ref).abs().max()/ref.abs().mean()).item():.2e}"

            t_fwd = bench(lambda: f(c))

            torch.cuda.reset_peak_memory_stats()
            def fb():
                c2 = coords0.clone().requires_grad_(True)
                torch.autograd.grad(f(c2).sum(), c2)
            try:
                fb()
                t_fb = bench(fb)
                peak_tot = torch.cuda.max_memory_allocated() / 2**20
                print(f"{name:<13}{t_fwd:8.3f}m{t_fb:10.3f}m{peak_tot:9.0f}{agree:>16}")
            except Exception as exc:
                if not is_oom(exc):
                    raise
                print(f"{name:<13}{t_fwd:8.3f}m{'OOM':>10}   {peak_fwd:9.0f}{agree:>16}")
        except Exception as exc:
            if not is_oom(exc):
                raise
            print(f"{name:<13}{'OOM':>9}{'OOM':>11}   {'-':>7}{'cannot run at this N':>16}")
        torch.cuda.empty_cache()

    del t, intt, chit, base, coords0
    torch.cuda.empty_cache()

# ---- end to end at the feasible size ------------------------------------
print(f"\n{'=' * 72}\nend to end, N=3000 (chisqd.get_chisqd, forward + backward)")
print(f"{'=' * 72}")
t, intt, chit, base, sg, hkl, prefix, coords0 = measure(3000)


def run(on):
    for k, v in (("GALLOP_TRITON", "1" if on else "0"),
                 ("GALLOP_COMPILE_INTENSITIES", "1" if on else "0"),
                 ("GALLOP_CHISQD_IDENTITY", "1" if on else "0"),
                 ("GALLOP_TRITON_INTENSITIES", "1" if on else "0")):
        os.environ[k] = v
    e = base["external"].detach().clone().requires_grad_(True)
    i = base["internal"].detach().clone().requires_grad_(True)
    d = dict(base, external=e, internal=i)
    o = chisqd.get_chisqd(zm=d, int_tensors=intt, chisqd_tensors=chit)
    o.sum().backward()
    return o.detach(), e.grad.detach(), i.grad.detach()


o_on, ge_on, gi_on = run(True)
o_off, ge_off, gi_off = run(False)
print(f"  chi2     max rel diff: {((o_on-o_off).abs().max()/o_off.abs().mean()).item():.3e}")
print(f"  grad ext max rel diff: {((ge_on-ge_off).abs().max()/ge_off.abs().mean()).item():.3e}")
print(f"  grad int max rel diff: {((gi_on-gi_off).abs().max()/gi_off.abs().mean()).item():.3e}")
t_off = bench(lambda: run(False))
t_on = bench(lambda: run(True))
print(f"  per iteration: original {t_off:7.3f} ms  ->  optimised {t_on:6.3f} ms  = "
      f"{t_off/t_on:.2f}x")
