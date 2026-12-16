"""Block-size re-sweep for the intensity kernels with fast trig on.

    .venv/bin/python tests/tools/fast_trig_blocks.py [verap|sorb|riton] [N]

Defaults to the repo-owned Verapamil example; sorb and riton require local-only
external dataset copies and are skipped with an explicit message if absent.

Twelve earlier intensity block sizes were tuned when the libdevice trig was the
bottleneck; the optimum can move once cos/sin are cheap. Sweeps the forward
tile (S x R) and the backward tile (S x atoms) separately. Indicative timings
(one process, kernels already JIT-cached per config); confirm the winner in a
fresh process.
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

os.environ["GALLOP_TRITON_FAST_TRIG"] = "1"

from gallop.core.crystal import Crystal
from gallop.core import chisqd_inputs, geometry
from gallop.core.backends import intensities_triton as ti
from tool_data import case_available

DEV = torch.device("cuda")
target = sys.argv[1] if len(sys.argv) > 1 else "verap"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
REPS, WARMUP = 7, 3

CASES = {
    "verap": (
        "src/gallop/example_data/Verap.sdi",
        [
            "src/gallop/example_data/CURHOM_1.zmatrix",
            "src/gallop/example_data/CURHOM_2_13_tors.zmatrix",
        ],
    ),
    "sorb": (
        "src/gallop/example_data/100_d-sorbitol/GLUCIT03_refit.sdi",
        [
            f"src/gallop/example_data/100_d-sorbitol/GLUCIT03_{i}.zmatrix"
            for i in (1, 2, 3)
        ],
    ),
    "riton": (
        "src/gallop/example_data/6_Ritonavir/ritonavir_refit.sdi",
        ["src/gallop/example_data/6_Ritonavir/YIGPIO01_1.zmatrix"],
    ),
}
sdi, zms = CASES[target]
if not case_available(sdi, zms):
    raise SystemExit(f"SKIPPED: {target} requires a local-only external dataset copy")

s = Crystal(name="X", ignore_H_atoms=True)
s.add_data(sdi, source="DASH")
for z in zms:
    s.add_zmatrix(z)
s.get_total_degrees_of_freedom(verbose=False)
t = chisqd_inputs.get_all_required_tensors(
    s, n_samples=N, device=DEV, dtype=torch.float32, verbose=False
)
intt = t["int_tensors"]
with torch.no_grad():
    asym = geometry.get_asymmetric_coords(**t["zm"]).detach()
asymg = asym.clone().requires_grad_(True)


def timed(fn: Callable[[], Any]) -> float:
    """Return the median CUDA-event wall time for repeated calls."""
    for _ in range(WARMUP):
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


def fwd(bs: int, br: int) -> torch.Tensor:
    """Time the intensity forward pass for this block configuration."""
    ti.BLOCK_S_FB, ti.BLOCK_R_FB = bs, br
    return ti.calculate_fallback_intensities(
        asym,
        intt["hkl"],
        intt["intensity_calc_prefix_fs"],
        intt["affine_matrices"],
        bool(intt["centrosymmetric"]),
    )


def fwd_bwd(bs: int, br: int, sbb: int, ba: int) -> None:
    """Time the intensity forward and backward pass for this block configuration."""
    ti.BLOCK_S_FB, ti.BLOCK_R_FB = bs, br
    ti.BLOCK_S_FBB, ti.BLOCK_A_FB = sbb, ba
    asymg.grad = None
    ti.calculate_fallback_intensities(
        asymg,
        intt["hkl"],
        intt["intensity_calc_prefix_fs"],
        intt["affine_matrices"],
        bool(intt["centrosymmetric"]),
    ).pow(2).sum().backward()


print(
    f"{target} N={N} fast_trig=ON n_refl={intt['hkl'].shape[1]} "
    f"n_atoms={asym.shape[1]} acentric={not bool(intt['centrosymmetric'])}"
)
print(
    f"current defaults: S_R={ti.BLOCK_S_FB}x{ti.BLOCK_R_FB} "
    f"S_A={ti.BLOCK_S_FBB}x{ti.BLOCK_A_FB}\n"
)

base_sf, base_rf = ti.BLOCK_S_FB, ti.BLOCK_R_FB
base_sbb, base_a = ti.BLOCK_S_FBB, ti.BLOCK_A_FB
try:
    print("forward sweep (backward held at default)")
    best_f = None
    for bs, br in [
        (16, 16),
        (32, 16),
        (32, 32),
        (64, 16),
        (64, 32),
        (128, 16),
        (16, 32),
    ]:
        ms = timed(lambda: fwd(bs, br))
        fwd(bs, br)
        acc = None
        print(f"  S={bs:<4}R={br:<4} {ms:7.3f} ms")
        if best_f is None or ms < best_f[0]:
            best_f = (ms, bs, br)

    bs, br = best_f[1], best_f[2]
    ti.BLOCK_S_FB, ti.BLOCK_R_FB = bs, br
    print(f"  -> best forward {bs}x{br} ({best_f[0]:.3f} ms)\n")

    print(f"backward sweep (forward held at {bs}x{br})")
    best_b = None
    for sbb, ba in [(128, 4), (64, 4), (128, 8), (256, 4), (64, 8), (256, 2), (128, 2)]:
        ms = timed(lambda: fwd_bwd(bs, br, sbb, ba))
        print(f"  S={sbb:<4}A={ba:<4} {ms:7.3f} ms (fwd+bwd)")
        if best_b is None or ms < best_b[0]:
            best_b = (ms, sbb, ba)

    print(f"  -> best backward {best_b[1]}x{best_b[2]} ({best_b[0]:.3f} ms)\n")
    print(
        f"RECOMMENDED: BLOCK_S_FB={bs} BLOCK_R_FB={br} "
        f"BLOCK_S_FBB={best_b[1]} BLOCK_A_FB={best_b[2]}"
    )
finally:
    ti.BLOCK_S_FB, ti.BLOCK_R_FB = base_sf, base_rf
    ti.BLOCK_S_FBB, ti.BLOCK_A_FB = base_sbb, base_a
