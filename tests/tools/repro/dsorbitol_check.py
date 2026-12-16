"""D-sorbitol (SG 18, P2(1)2(1)2, acentric, Z'=3, three 12-atom fragments).

Two things this exercises that nothing else does:
  * it is ACENTRIC, so the fallback kernel's sin/B branch and the full
    A^2 + B^2 path run on real data (all the other cases are centrosymmetric)
  * SG 18 is not in the kernel table, so the dispatcher routes it through the
    general P1 fallback automatically

The reference has a dedicated ITA equation for SG 18, so comparing against it is
a genuine cross-check of the general path against independent maths.

    .venv/bin/python tests/tools/repro/dsorbitol_check.py [N...]
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from gallop.core.crystal import Crystal
from gallop.core import chisqd_inputs, intensities, chisqd, geometry
from gallop.core.backends import intensities_triton

D = "gallop/example_data/100_d-sorbitol"
SIZES = [int(x) for x in sys.argv[1:]] or [1000, 10000]
DEV = torch.device("cuda")


def is_oom(e):
    return isinstance(e, torch.OutOfMemoryError) or "out of memory" in str(e).lower()


def bench(fn, warmup=3, reps=8):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record(); fn(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return float(np.median(ts))


s = Crystal(name="D-sorbitol", ignore_H_atoms=True)
s.add_data(f"{D}/GLUCIT03_refit.sdi", source="DASH")
for i in (1, 2, 3):
    s.add_zmatrix(f"{D}/GLUCIT03_{i}.zmatrix")
s.get_total_degrees_of_freedom(verbose=False)
print(f"fragments={len(s.zmatrices)} ext_dof={s.total_external_degrees_of_freedom} "
      f"int_dof={s.total_internal_degrees_of_freedom} n_refl={len(s.hkl)}")

for N in SIZES:
    torch.cuda.empty_cache()
    t = chisqd_inputs.get_all_required_tensors(
        s, n_samples=N, device=DEV, dtype=torch.float32, verbose=False,
        requires_grad=True)
    intt, chit, base = t["int_tensors"], t["chisqd_tensors"], t["zm"]
    sg = int(intt["space_group_number"])
    hkl = intt["hkl"]
    fp, ap = intt["intensity_calc_prefix_fs"], intt["intensity_calc_prefix_fs_asymmetric"]
    aff, ns = intt["affine_matrices"], intt["nsamples_ones"]
    centric = bool(intt["centrosymmetric"])
    with torch.no_grad():
        coords0 = geometry.get_asymmetric_coords(**base).detach()

    routed = "general P1/P-1 fallback kernel (all space groups)"
    print(f"\n{'=' * 74}")
    print(f"N={N}  SG {sg}  acentric={not centric}  n_symops={aff.shape[0]}  "
          f"n_asym={coords0.shape[1]} n_cell={fp.shape[1]}  n_refl={hkl.shape[1]}")
    print(f"dispatcher routes to: {routed}")
    print(f"{'=' * 74}")

    ref = lambda c: intensities._calculate_intensities_body(
        c, hkl, fp, ap, ns, aff, centric, sg)
    mine = lambda c: intensities_triton.calculate_intensities(
        c, hkl, fp, ap, ns, aff, centric, sg)

    # ---- correctness
    with torch.no_grad():
        o_ref, o_mine = ref(coords0), mine(coords0)
    print(f"  forward vs reference (SG {sg} ITA equation): "
          f"{(o_mine-o_ref).abs().max().item()/o_ref.abs().mean().item():.3e} relative")

    def fb(f):
        c2 = coords0.clone().requires_grad_(True)
        return torch.autograd.grad(f(c2).sum(), c2)[0].detach()

    g_ref, g_mine = fb(ref), fb(mine)
    print(f"  gradient vs reference: "
          f"{(g_mine-g_ref).abs().max().item()/g_ref.abs().mean().item():.3e} relative")

    w = torch.randn_like(coords0)
    def wfb(f):
        c2 = coords0.clone().requires_grad_(True)
        return torch.autograd.grad((f(c2) * w.sum(dim=(1, 2))[:, None]).sum(), c2)[0].detach()
    print(f"  weighted gradient: "
          f"{(wfb(mine)-wfb(ref)).abs().max().item()/wfb(ref).abs().mean().item():.3e} relative")

    # ---- cost
    for tag, f in (("reference (ITA SG 18)", ref), ("kernel (fallback)  ", mine)):
        try:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            with torch.no_grad():
                f(coords0)
            def fbb():
                c2 = coords0.clone().requires_grad_(True)
                torch.autograd.grad(f(c2).sum(), c2)
            fbb()
            tf, tb = bench(lambda: f(coords0)), bench(fbb)
            print(f"  {tag}: fwd {tf:8.2f} ms  fwd+bwd {tb:9.2f} ms  "
                  f"peak {torch.cuda.max_memory_allocated()/2**20:6.0f} MB")
        except Exception as e:
            if not is_oom(e):
                raise
            print(f"  {tag}: OOM")
            torch.cuda.empty_cache()

    # ---- end to end
    if N <= 10000:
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
        print(f"  end to end chi2 diff: {((o_on-o_off).abs().max()/o_off.abs().mean()).item():.3e}")
        print(f"  end to end grad diff: "
              f"{((gi_on-gi_off).abs().max()/gi_off.abs().mean()).item():.3e} (internal)")
        t_off, t_on = bench(lambda: run(False)), bench(lambda: run(True))
        print(f"  per iteration: original {t_off:7.2f} ms -> optimised {t_on:6.2f} ms "
              f"= {t_off/t_on:.2f}x")

    del t, intt, chit, base, coords0
    torch.cuda.empty_cache()
