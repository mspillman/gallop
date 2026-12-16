"""Profile-chisqd benchmark: where does the time go?

    .venv/bin/python tests/tools/profile_bench.py [N] [step]

Measures, for verapamil and famotidine:
  * the profile GEMM `calculated_intensities @ baseline_peaks`
  * the scale + weighted-residual elementwise stage
  * the intensity stage (for reference)
  * the full `chisqd.get_chisqd(..., profile=...)` forward and forward+backward
  * sparsity of `baseline_peaks`
  * accuracy of the algebraic identity (`M = B W B^T`, `b`, `c`, `D`) against
    the current formulation, in float32 and float64

No optimisations are applied here; this is the measurement that should decide
which ones are worth doing.
"""

from collections.abc import Callable
from typing import Any
import os
import sys

import numpy as np
import torch

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, "src"))

from gallop.core.crystal import Crystal
from gallop.core import chisqd_inputs, chisqd, geometry, intensities
from gallop.io.zmatrix import add_zmatrix

DEV = torch.device("cuda")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
STEP = int(sys.argv[2]) if len(sys.argv) > 2 else 1
REPS, WARM = 9, 3
DATA = "src/gallop/example_data"
CASES = {
    "Verapamil": (
        f"{DATA}/Verap.sdi",
        [f"{DATA}/CURHOM_1.zmatrix", f"{DATA}/CURHOM_2_13_tors.zmatrix"],
    ),
    "Famotidine": (f"{DATA}/Famotidine.sdi", [f"{DATA}/FOGVIG03_1.zmatrix"]),
}


def timed(fn: Callable[[], Any]) -> float:
    """Return the median CUDA-event time for repeated calls."""
    for _ in range(WARM):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(REPS):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return float(np.median(ts))


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    """Return max relative error against a reference array."""
    return ((a - b).abs().max() / max(b.abs().mean().item(), 1e-30)).item()


print(f"N={N} step={STEP} reps={REPS}")
# Assigned per case and read by the timing callbacks inside the loop.
I = B = Pmat = w = obs = prof = asymg = zmg = t = pt = None
for label, (sdi, zms) in CASES.items():
    torch.cuda.empty_cache()
    s = Crystal(name=label, ignore_H_atoms=True)
    s.add_data(sdi, source="DASH")
    for z in zms:
        add_zmatrix(s, z)
    s.get_total_degrees_of_freedom(verbose=False)
    t = chisqd_inputs.get_all_required_tensors(
        s,
        n_samples=N,
        device=DEV,
        dtype=torch.float32,
        verbose=False,
        requires_grad=True,
    )
    pt = chisqd_inputs.get_profile_tensors(s, STEP, torch.float32, DEV)
    B = pt["baseline_peaks"]
    prof = pt["profile"]
    w = pt["weights"]
    obs = prof[:, 1]
    k = pt["scale_numerator"]
    intt = t["int_tensors"]

    with torch.no_grad():
        asym = geometry.asymmetric_coords(**t["zm"]).detach()
        I = intensities.calculate_intensities(asym, **intt).detach()
    R, P = B.shape
    nz = B.abs() > 1e-6
    per_row = nz.sum(dim=1)
    print(f"\n=== {label} ===")
    print(f"  n_refl={R} n_points={P} n_particles={N}")
    print(
        f"  B sparsity: {100 * nz.float().mean().item():.2f}% nonzero (>1e-6); "
        f"per-reflection points mean={per_row.float().mean().item():.1f} "
        f"min={int(per_row.min())} max={int(per_row.max())}"
    )
    print(
        f"  profile tensor would be {N * R * 4 / 2**20:.0f} MB (I), "
        f"{N * P * 4 / 2**20:.0f} MB (calc_profiles), "
        f"{N * R * 4 / 2**20:.0f} MB (I @ M)"
    )

    # --- pure GEMM
    t_gemm = timed(lambda: torch.matmul(I, B))
    # --- elementwise stage on a precomputed profile matrix
    Pmat = torch.matmul(I, B)

    def elementwise() -> torch.Tensor:
        """Evaluate the profile chi-squared elementwise formulation."""
        scale = k / Pmat.sum(dim=1).unsqueeze(1)
        return (
            (w * ((scale * Pmat - obs) ** 2)).sum(dim=1).reshape(-1, 1) / (P - 2)
        ).squeeze(1)

    t_elem = timed(elementwise)
    # --- full profile chisqd fwd
    t_prof_f = timed(lambda: chisqd.calc_prof_chisqd(I, B, k, w, prof))

    # --- full profile chisqd fwd+bwd
    def prof_fb() -> None:
        """Time the profile chi-squared forward and backward pass."""
        x = I.clone().requires_grad_(True)
        chisqd.calc_prof_chisqd(x, B, k, w, prof).pow(2).sum().backward()

    t_prof_fb = timed(prof_fb)
    # --- intensity fwd+bwd for reference
    asymg = asym.clone().requires_grad_(True)

    def int_fb() -> None:
        """Time the intensity forward and backward pass."""
        asymg.grad = None
        intensities.calculate_intensities(asymg, **intt).pow(2).sum().backward()

    t_int_fb = timed(int_fb)
    # --- full pipeline through get_chisqd with profile
    ext0 = t["zm"]["external"].detach().clone().requires_grad_(True)
    intn0 = t["zm"]["internal"].detach().clone().requires_grad_(True)
    zmg = dict(t["zm"], external=ext0, internal=intn0)

    def full_prof() -> None:
        """Time the complete profile chi-squared pipeline."""
        ext0.grad = intn0.grad = None
        chisqd.get_chisqd(
            zm=zmg, int_tensors=intt, chisqd_tensors=t["chisqd_tensors"], profile=pt
        ).pow(2).sum().backward()

    t_full = timed(full_prof)

    print(f"  profile GEMM                  {t_gemm:8.3f} ms")
    print(f"  elementwise (scale+residual)  {t_elem:8.3f} ms")
    print(f"  profile chisqd fwd              {t_prof_f:8.3f} ms")
    print(f"  profile chisqd fwd+bwd          {t_prof_fb:8.3f} ms")
    print(f"  intensity fwd+bwd (reference) {t_int_fb:8.3f} ms")
    print(f"  FULL get_chisqd(profile) f+b    {t_full:8.3f} ms")

    # --- algebraic identity: M = B W B^T, b = B 1, c = B (w*obs), D = obs^T W obs
    def identity(
        Ix: torch.Tensor | None = None, ww: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Evaluate the profile chi-squared algebraic identity."""
        Iw = Ix if Ix is not None else I
        w_ = ww if ww is not None else w
        Bd = B.to(torch.float64) if Iw.dtype == torch.float64 else B
        wd = w_.to(torch.float64) if Iw.dtype == torch.float64 else w_
        od = obs.to(torch.float64) if Iw.dtype == torch.float64 else obs
        M = Bd @ (wd[:, None] * Bd.T)
        bb = Bd @ torch.ones(P, device=Bd.device, dtype=Bd.dtype)
        cc = Bd @ (wd * od)
        D = (wd * od * od).sum()
        S = Iw @ bb
        C = Iw @ cc
        A = ((Iw @ M) * Iw).sum(dim=1)
        scale = k / S
        return (scale * scale * A - 2 * scale * C + D) / (P - 2)

    ref = chisqd.calc_prof_chisqd(I, B, k, w, prof)
    id32 = identity(I, w)
    print(f"  identity float32 rel error   {rel(id32, ref):8.2e}")
    I64 = I.to(torch.float64)
    B64 = B.to(torch.float64)
    w64 = w.to(torch.float64)
    prof64 = prof.to(torch.float64)
    ref64 = chisqd.calc_prof_chisqd(I64, B64, k.to(torch.float64), w64, prof64)
    id64 = identity(I64, w64)
    print(f"  identity float64 rel error   {rel(id64, ref64):8.2e}")
    print(f"  identity fwd time (f32)      {timed(lambda: identity(I, w)):8.3f} ms")

    torch.cuda.empty_cache()
