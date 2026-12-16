"""Selexipag: profile chisqd vs intensity chisqd, single/few-point timing.

    .venv/bin/python tests/tools/profile_selex_bench.py

Measures, for N = 1, 10, 100, 1000:
  * intensity structure-factor calculation (fwd / fwd+bwd)
  * intensity chisqd (default algebraic identity) fwd / fwd+bwd
  * profile chisqd current formulation fwd / fwd+bwd
  * profile chisqd algebraic identity fwd / fwd+bwd
and separately the one-off profile-constant (M, b, c, D) precompute.

The point is the ratio between the profile and intensity chisqd stages, not the
absolute times: at N=1 kernel-launch overhead dominates, so N=100/1000 are the
more meaningful comparison.

Selexipag is a local-only external dataset, so this tool exits with an explicit
skip message on a clean checkout without it.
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
from tool_data import case_available

DEV = torch.device("cuda")
DATA = "src/gallop/example_data"
SDI = f"{DATA}/Selexipag/Selexipag.sdi"
ZMS = [f"{DATA}/Selexipag/{z}" for z in ["selexipag_1.zmatrix", "selexipag_2.zmatrix"]]
if not case_available(SDI, ZMS):
    raise SystemExit("SKIPPED: Selexipag requires a local-only external dataset copy")
s = Crystal(name="Selexipag", ignore_H_atoms=True)
s.add_data(SDI, source="DASH")
for z in ZMS:
    add_zmatrix(s, z)
s.get_total_degrees_of_freedom(verbose=False)
import time

_t0 = time.perf_counter()
pt = chisqd_inputs.get_profile_tensors(s, 1, torch.float32, DEV)
t_cold = (time.perf_counter() - _t0) * 1000
B, prof = pt["baseline_peaks"], pt["profile"]
R, P = B.shape
print(
    f"Selexipag: n_refl={R} n_points={P}  R*P={R * P / 1e6:.2f}M  R^2={R * R / 1e6:.2f}M"
)


def timed(fn: Callable[[], Any], reps: int = 20, warm: int = 5) -> float:
    """Return the median CUDA-event time for repeated calls."""
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return float(np.median(ts))


# one-off M/b/c/D cost (get_profile_tensors includes it)
t_const = timed(
    lambda: chisqd_inputs.get_profile_tensors(s, 1, torch.float32, DEV), reps=10, warm=2
)
print(f"profile constants: cold {t_cold:.3f} ms, cached {t_const:.3f} ms\n")
print(
    f"{'N':>6}{'int calc':>10}{'int chisqd':>10}{'prof cur':>10}"
    f"{'prof id':>10}{'id/cur':>8}{'prof id/int':>12}"
)
# Assigned per case and read by the timing callbacks inside the loop.
asym = intt = I0 = t = None
for N in (1, 10, 100, 1000):
    t = chisqd_inputs.get_all_required_tensors(
        s,
        n_samples=N,
        device=DEV,
        dtype=torch.float32,
        verbose=False,
        requires_grad=True,
    )
    intt = t["int_tensors"]
    with torch.no_grad():
        asym_d = geometry.asymmetric_coords(**t["zm"]).detach()
        I0 = intensities.calculate_intensities(asym_d, **intt).detach()
    asym = asym_d.clone().requires_grad_(True)

    # intensity structure factors (backward w.r.t. coordinates)
    def int_calc() -> None:
        """Time intensity calculation for the profile benchmark."""
        asym.grad = None
        intensities.calculate_intensities(asym, **intt).pow(2).sum().backward()

    t_ic = timed(int_calc)

    # intensity chisqd (default identity formulation)
    def int_chi() -> None:
        """Time the profile chi-squared calculation."""
        x = I0.clone().requires_grad_(True)
        chisqd.calc_int_chisqd(x, **t["chisqd_tensors"]).pow(2).sum().backward()

    t_ix = timed(int_chi)

    # canonical profile chi-squared path (timed twice for the historical ratio column)
    def pcur() -> None:
        """Time the canonical profile chi-squared path."""
        x = I0.clone().requires_grad_(True)
        chisqd.calc_prof_chisqd(x, **pt).pow(2).sum().backward()

    t_pc = timed(pcur)

    def pid() -> None:
        """Time the canonical profile chi-squared path again."""
        x = I0.clone().requires_grad_(True)
        chisqd.calc_prof_chisqd(x, **pt).pow(2).sum().backward()

    t_pi = timed(pid)

    print(
        f"{N:>6}{t_ic:>10.3f}{t_ix:>10.3f}{t_pc:>10.3f}{t_pi:>10.3f}"
        f"{t_pc / t_pi:>8.2f}{t_pi / t_ix:>12.2f}"
    )
    torch.cuda.empty_cache()
