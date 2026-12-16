"""Definitive kernel comparison with everything tuned.

    .venv/bin/python tests/tools/final_bench.py [N]

Runs the repo-owned Verapamil and Famotidine cases; optional local copies of
external datasets are included when present and skipped otherwise.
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
from gallop.core import chisqd_inputs, geometry, intensities
from gallop.core.backends import intensities_triton
from gallop.io.zmatrix import add_zmatrix
from tool_data import case_available

DEV = torch.device("cuda")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000

CASES = {
    "Verapamil   SG 2 ": (
        "src/gallop/example_data/Verap.sdi",
        [
            "src/gallop/example_data/CURHOM_1.zmatrix",
            "src/gallop/example_data/CURHOM_2_13_tors.zmatrix",
        ],
    ),
    "Famotidine  SG 14": (
        "src/gallop/example_data/Famotidine.sdi",
        ["src/gallop/example_data/FOGVIG03_1.zmatrix"],
    ),
    "D-sorbitol  SG 18": (
        "src/gallop/example_data/100_d-sorbitol/GLUCIT03_refit.sdi",
        [
            f"src/gallop/example_data/100_d-sorbitol/GLUCIT03_{i}.zmatrix"
            for i in (1, 2, 3)
        ],
    ),
    "Ritonavir   SG 19": (
        "src/gallop/example_data/6_Ritonavir/ritonavir_refit.sdi",
        ["src/gallop/example_data/6_Ritonavir/YIGPIO01_1.zmatrix"],
    ),
}


def is_oom(e: BaseException) -> bool:
    """Return whether an exception indicates out-of-memory failure."""
    return isinstance(e, torch.OutOfMemoryError) or "out of memory" in str(e).lower()


def bench(fn: Callable[[], Any], warmup: int = 3, reps: int = 10) -> float:
    """Return the median CUDA-event time for repeated calls."""
    for _ in range(warmup):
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


print(f"N={N}, fwd+bwd in ms, peak memory for fwd+bwd\n")
ran = 0
# Assigned per case and read by the timing callbacks inside the loop.
coords0 = None
for label, (sdi, zms) in CASES.items():
    if not case_available(sdi, zms):
        print(f"SKIP {label.strip()}: local-only external dataset is not present")
        continue
    ran += 1
    torch.cuda.empty_cache()
    s = Crystal(name="X", ignore_H_atoms=True)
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
    intt, chit, base = t["int_tensors"], t["chisqd_tensors"], t["zm"]
    sg = int(intt["space_group_number"])
    hkl = intt["hkl"]
    fp, ap = (
        intt["intensity_calc_prefix_fs"],
        intt["intensity_calc_prefix_fs_asymmetric"],
    )
    aff, ns = intt["affine_matrices"], intt["nsamples_ones"]
    cen = bool(intt["centrosymmetric"])
    with torch.no_grad():
        coords0 = geometry.asymmetric_coords(**base).detach()

    impls = [
        (
            "reference ITA",
            lambda c: intensities._calculate_intensities_body(
                c, hkl, fp, ap, ns, aff, cen, sg
            ),
        ),
        (
            "fallback kernel",
            lambda c: intensities_triton.calculate_fallback_intensities(
                c, hkl, fp, aff, cen
            ),
        ),
        (
            "dispatched",
            lambda c: intensities_triton.calculate_intensities(
                c, hkl, fp, ap, ns, aff, cen, sg
            ),
        ),
    ]

    print(f"{'=' * 76}")
    print(
        f"{label}  n_asym={coords0.shape[1]} n_cell={fp.shape[1]} "
        f"n_refl={hkl.shape[1]} acentric={not cen}"
    )
    print(f"{'=' * 76}")
    print(f"{'impl':<18}{'fwd':>8}{'fwd+bwd':>10}{'peak MB':>9}{'vs ref':>10}")
    with torch.no_grad():
        ref = next(f for tag, f in impls if tag == "reference ITA")(coords0).clone()
    for tag, f in impls:
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            with torch.no_grad():
                out = f(coords0)
            agree = f"{(out - ref).abs().max().item() / max(ref.abs().mean().item(), 1e-30):.1e}"

            def g() -> None:
                """Return the unweighted coordinate gradient for timing."""
                c = coords0.clone().requires_grad_(True)
                torch.autograd.grad(f(c).sum(), c)

            g()
            tf = bench(lambda: f(coords0))
            tfb = bench(g)
            peak = torch.cuda.max_memory_allocated() / 2**20
            print(f"{tag:<18}{tf:7.3f}m{tfb:9.3f}m{peak:9.0f}{agree:>10}")
        except Exception as e:
            if not is_oom(e):
                raise
            print(f"{tag:<18}{'OOM':>8}")
            torch.cuda.empty_cache()

    # weighted-gradient agreement (what the pipeline actually feeds in)
    w = torch.randn(N, device=DEV)

    def wg(f: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
        """Return the weighted coordinate gradient for timing."""
        c = coords0.clone().requires_grad_(True)
        return torch.autograd.grad((f(c) * w[:, None]).sum(), c)[0].detach()

    ref_w = wg(
        lambda c: intensities._calculate_intensities_body(
            c, hkl, fp, ap, ns, aff, cen, sg
        )
    )
    e = (
        wg(
            lambda c: intensities_triton.calculate_intensities(
                c, hkl, fp, ap, ns, aff, cen, sg
            )
        )
        - ref_w
    )
    print(
        f"  weighted gradient, kernel vs reference: "
        f"{e.abs().max().item() / max(ref_w.abs().max().item(), 1e-30):.2e}"
    )

    torch.cuda.empty_cache()

if ran == 0:
    raise SystemExit("No requested datasets are available locally")
