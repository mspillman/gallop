"""Follow-up: chi2's *backward*, and the size of the materialised clone in the
intensity backward."""
import os, sys, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from gallop.core.crystal import Crystal
from gallop.core import chisqd_inputs, chisqd, intensities, geometry
from torch.profiler import profile, ProfilerActivity

DEV = torch.device("cuda")
def bench(fn, warmup=3, reps=12):
    for _ in range(warmup): fn()
    torch.cuda.synchronize(); ts=[]
    for _ in range(reps):
        a,b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record(); fn(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b))
    return float(np.median(ts))

s = Crystal(name="Verapamil", ignore_H_atoms=True)
s.add_data("gallop/example_data/Verap.sdi", source="DASH")
s.add_zmatrix("gallop/example_data/CURHOM_1.zmatrix")
s.add_zmatrix("gallop/example_data/CURHOM_2_13_tors.zmatrix")
s.get_total_degrees_of_freedom(verbose=False)

for N in (2000, 5000):
    t = chisqd_inputs.get_all_required_tensors(s, n_samples=N, device=DEV,
        dtype=torch.float32, verbose=False, requires_grad=True)
    intt, chit, base = t["int_tensors"], t["chisqd_tensors"], t["zm"]
    with torch.no_grad():
        X0 = intensities.calculate_intensities(
            geometry.get_asymmetric_coords(**base), **intt).detach()
    A, obs, s11 = (chit["inverse_covariance_matrix"], chit["observed_intensities"],
                   chit["chisqd_scale_sum_1_1"])
    n = X0.shape[1]
    big = N * n * intt["intensity_calc_prefix_fs_asymmetric"].shape[1] * 4 / 2**20
    print(f"\n########## N={N}  (N,n_refl,n_atoms) = {big:.0f} MB ##########")

    # ---- chi2 fwd and fwd+bwd, jit vs compiled
    def fb(fn, need_grad=True):
        X = X0.clone().requires_grad_(need_grad)
        out = fn(X)
        if need_grad:
            torch.autograd.grad(out.sum(), X)
        return out.detach()

    jit_fn = lambda X: chisqd.calc_int_chisqd(X, A, obs, s11)
    comp_fn = torch.compile(jit_fn, dynamic=False)
    r_j = fb(jit_fn); r_c = fb(comp_fn)
    rel = (r_c - r_j).abs().max().item() / r_j.abs().mean().item()
    print(f"  chi2 eager fwd      : {bench(lambda: fb(jit_fn, False)):7.3f} ms")
    print(f"  chi2 compiled fwd   : {bench(lambda: fb(comp_fn, False)):7.3f} ms")
    print(f"  chi2 eager fwd+bwd  : {bench(lambda: fb(jit_fn, True)):7.3f} ms")
    print(f"  chi2 compiled fwd+bwd: {bench(lambda: fb(comp_fn, True)):7.3f} ms"
          f"   (agreement {rel:.2e} relative)")

    # ---- intensity fwd+bwd: where does the time go, compiled
    os.environ["GALLOP_COMPILE_INTENSITIES"] = "1"
    coords = geometry.get_asymmetric_coords(**base).detach()
    cjit = torch.jit.script(intensities._calculate_intensities_body)
    ccomp = torch.compile(intensities._calculate_intensities_body, dynamic=False)
    def intfb(fn):
        c = coords.clone().requires_grad_(True)
        torch.autograd.grad(fn(c, **intt).sum(), c)
    intfb(cjit); intfb(ccomp)
    tj = bench(lambda: intfb(cjit)); tc = bench(lambda: intfb(ccomp))
    print(f"  intensity fwd+bwd scripted: {tj:7.3f} ms   compiled: {tc:7.3f} ms"
          f"   ({tj/tc:.2f}x)")
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        intfb(ccomp); torch.cuda.synchronize()
    tot = sum(e.self_device_time_total for e in prof.key_averages())
    print("  compiled intensity fwd+bwd, top kernels:")
    for e in sorted(prof.key_averages(), key=lambda x: -x.self_device_time_total)[:5]:
        share = e.self_device_time_total / max(tot, 1e-9) * 100
        print(f"    {e.key[:52]:52s} {e.self_device_time_total:8.0f} us {share:5.1f}%")
