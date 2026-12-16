"""Fast-trig timing: intensity stage and end-to-end, fresh process per config.

    .venv/bin/python tests/tools/fast_trig_bench.py <verap|fam|sorb|riton|all> <N> <reps>

Measures FAST_TRIG=0 vs 1 on available datasets. Repo-owned
Verapamil and Famotidine always run; external cases run only when a local copy
is present and are reported as skipped otherwise. Run ONE config per process
for the adoption decision (allocator state and JIT caching otherwise leak
between configs):

    FAST_TRIG=0 .venv/bin/python tests/tools/fast_trig_bench.py all 10000 15
    FAST_TRIG=1 .venv/bin/python tests/tools/fast_trig_bench.py all 10000 15

Also reports the stage split (chain / intensities / chisqd / glue) so the share
being changed is explicit.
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
from gallop.core import chisqd_inputs, geometry, intensities, chisqd
from tool_data import case_available

DEV = torch.device("cuda")
target = sys.argv[1] if len(sys.argv) > 1 else "all"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
REPS = int(sys.argv[3]) if len(sys.argv) > 3 else 15
WARMUP = 5

CASES = {
    "verap": (
        "Verapamil   SG 2 ",
        "src/gallop/example_data/Verap.sdi",
        [
            "src/gallop/example_data/CURHOM_1.zmatrix",
            "src/gallop/example_data/CURHOM_2_13_tors.zmatrix",
        ],
    ),
    "fam": (
        "Famotidine  SG 14",
        "src/gallop/example_data/Famotidine.sdi",
        ["src/gallop/example_data/FOGVIG03_1.zmatrix"],
    ),
    "sorb": (
        "D-sorbitol  SG 18",
        "src/gallop/example_data/100_d-sorbitol/GLUCIT03_refit.sdi",
        [
            f"src/gallop/example_data/100_d-sorbitol/GLUCIT03_{i}.zmatrix"
            for i in (1, 2, 3)
        ],
    ),
    "riton": (
        "Ritonavir   SG 19",
        "src/gallop/example_data/6_Ritonavir/ritonavir_refit.sdi",
        ["src/gallop/example_data/6_Ritonavir/YIGPIO01_1.zmatrix"],
    ),
}
requested = list(CASES) if target == "all" else [target]
keys = []
for _key in requested:
    _label, _sdi, _zms = CASES[_key]
    if case_available(_sdi, _zms):
        keys.append(_key)
    else:
        print(
            f"SKIP {_key} ({_label.strip()}): local-only external dataset "
            "is not present"
        )
if not keys:
    raise SystemExit("No requested cases are available locally")

fast = os.environ.get("FAST_TRIG", "0") != "0"
_blocks_text = os.environ.get("INT_BLOCKS", "").strip()
blocks = tuple(int(v) for v in _blocks_text.split(",")) if _blocks_text else None
from gallop.core.backends import intensities_triton as _ti
from gallop.io.zmatrix import add_zmatrix

_ti.configure_kernel_options(fast_trig=fast, blocks=blocks)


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


print(
    f"N={N}, reps={REPS}, FAST_TRIG={'ON' if fast else 'OFF'}, "
    f"triton={__import__('triton').__version__}, torch={torch.__version__}"
)
print(f"device={torch.cuda.get_device_name(0)}\n")
print(
    f"{'case':<20}{'int fwd':>9}{'int fwd+bwd':>13}{'chain':>8}{'chisqd':>8}{'e2e':>8}"
)

# Names assigned inside the loop and read by the timing callbacks below.
asym = intt = ext = intn = zmg = calc = None

for key in keys:
    label, sdi, zms = CASES[key]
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
    ext = base["external"].detach().clone().requires_grad_(True)
    intn = base["internal"].detach().clone().requires_grad_(True)
    zmg = dict(base, external=ext, internal=intn)
    with torch.no_grad():
        asym = geometry.asymmetric_coords(**zmg).detach()

    int_f = timed(lambda: intensities.calculate_intensities(asym, **intt))

    asymg = asym.clone().requires_grad_(True)

    def int_fb() -> None:
        """Run intensity forward and backward for timing."""
        asymg.grad = None
        intensities.calculate_intensities(asymg, **intt).pow(2).sum().backward()

    int_fb = timed(int_fb)

    def chain_fb() -> None:
        """Run the ZM-to-Cart chain forward and backward for timing."""
        ext.grad = intn.grad = None
        geometry.asymmetric_coords(**zmg).pow(2).sum().backward()

    chain = timed(chain_fb)

    calc = intensities.calculate_intensities(asym, **intt).detach().requires_grad_(True)

    def chi_fb() -> None:
        """Run chi-squared forward and backward for timing."""
        calc.grad = None
        chisqd.calc_int_chisqd(calc, **chit).sum().backward()

    chi = timed(chi_fb)

    def e2e() -> None:
        """Run the full optimiser-step pipeline for timing."""
        ext.grad = intn.grad = None
        chisqd.get_chisqd(
            zm=zmg, int_tensors=intt, chisqd_tensors=chit
        ).sum().backward()

    e2e = timed(e2e)

    print(f"{label:<20}{int_f:8.3f}m{int_fb:12.3f}m{chain:7.3f}m{chi:7.3f}m{e2e:7.3f}m")
    import json as _json

    print(
        "JSON "
        + _json.dumps(
            dict(
                case=key,
                fast_trig=fast,
                n=N,
                int_fwd=int_f,
                int_fwb=int_fb,
                chain=chain,
                chisqd=chi,
                e2e=e2e,
                blocks=",".join(str(v) for v in blocks) if blocks else "default",
            )
        ),
        flush=True,
    )

    torch.cuda.empty_cache()
