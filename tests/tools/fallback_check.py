"""Validate the general P1/P-1 fallback kernel against references and branches.

Three independent checks per repo-owned dataset:
  1. centric   vs the reference fallback (get_symmetry_equivalent_points +
               intensities_from_full_cell_contents with centrosymmetric=True)
  2. acentric  vs the same reference with centrosymmetric=False - exercises the
               sin/B branch, which the packaged examples never do (they are all
               centrosymmetric)
  3. the general fallback kernel vs the dedicated space-group branch for the
     same input, on reflections allowed by the fallback - an independent check
     of the branch maths

Every check is gated with the documented max-|reference| denominator and exits
non-zero if any gate fails. Both max- and mean-|reference| gradient errors are
reported so the denominator convention is explicit.

    .venv/bin/python tests/tools/fallback_check.py [N]
"""
from collections.abc import Callable
from typing import Any
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from gallop.structure import Structure
from gallop import (tensor_prep, intensities, intensities_triton, zm_to_cart)

DEV = torch.device("cuda")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
FWD_GATE = 2e-4
GRAD_GATE = 1e-5
BRANCH_GATE = 2e-4

# Pin the TorchScript branch body when comparing the fallback kernel with the
# dedicated space-group equations.
os.environ["GALLOP_COMPILE_INTENSITIES"] = "0"
os.environ["GALLOP_TRITON_INTENSITIES"] = "0"
os.environ["GALLOP_TRITON"] = "0"

CASES = {
    "Verapamil  (SG 2,  n_symops=2)": dict(
        name="Verapamil", sdi="gallop/example_data/Verap.sdi",
        zms=["gallop/example_data/CURHOM_1.zmatrix",
             "gallop/example_data/CURHOM_2_13_tors.zmatrix"]),
    "Famotidine (SG 14, n_symops=4)": dict(
        name="Famotidine", sdi="gallop/example_data/Famotidine.sdi",
        zms=["gallop/example_data/FOGVIG03_1.zmatrix"]),
}


def rel_max(a: torch.Tensor, b: torch.Tensor) -> float:
    """Return max error relative to the max reference magnitude."""
    return float((a - b).abs().max().item() / max(b.abs().max().item(), 1e-30))


def rel_mean(a: torch.Tensor, b: torch.Tensor) -> float:
    """Return max error relative to the mean reference magnitude."""
    return float((a - b).abs().max().item() / max(b.abs().mean().item(), 1e-30))


def gradient(fn: Callable[[torch.Tensor], torch.Tensor],
        coords: torch.Tensor) -> torch.Tensor:
    """Return the gradient of fn's output sum with respect to a fresh copy of coords."""
    c2 = coords.clone().requires_grad_(True)
    return torch.autograd.grad(fn(c2).sum(), c2)[0]


def mine(coords: torch.Tensor, hkl: torch.Tensor, full_prefix: torch.Tensor,
         affine: torch.Tensor, centric: bool) -> torch.Tensor:
    """Call the public fused fallback entry point."""
    return intensities_triton.calculate_fallback_intensities(
        coords, hkl, full_prefix, affine, centric)


failures: list[str] = []

for label, cfg in CASES.items():
    s = Structure(name=cfg["name"], ignore_H_atoms=True)
    s.add_data(cfg["sdi"], source="DASH")
    for z in cfg["zms"]:
        s.add_zmatrix(z)
    s.get_total_degrees_of_freedom(verbose=False)
    t = tensor_prep.get_all_required_tensors(
        s, n_samples=N, device=DEV, dtype=torch.float32, verbose=False,
        requires_grad=True)
    intt, base = t["int_tensors"], t["zm"]
    sg = int(intt["space_group_number"])
    hkl = intt["hkl"]
    full_prefix = intt["intensity_calc_prefix_fs"]
    asym_prefix = intt["intensity_calc_prefix_fs_asymmetric"]
    affine = intt["affine_matrices"]
    ns = intt["nsamples_ones"]
    with torch.no_grad():
        coords0 = zm_to_cart.get_asymmetric_coords(**base).detach()

    print(f"\n{'=' * 74}\n{label}: n_refl={hkl.shape[1]} "
          f"n_asym={asym_prefix.shape[1]} n_cell={full_prefix.shape[1]} N={N}")
    print(f"{'=' * 74}")

    frac_all = intensities.get_symmetry_equivalent_points(coords0, ns, affine)

    for centric in (True, False):
        ref = intensities.intensities_from_full_cell_contents(
            frac_all, hkl, full_prefix, centric)
        with torch.no_grad():
            out = mine(coords0, hkl, full_prefix, affine, centric)

        g_mine = gradient(
            lambda c: mine(c, hkl, full_prefix, affine, centric), coords0)
        g_ref = gradient(
            lambda c: intensities.intensities_from_full_cell_contents(
                intensities.get_symmetry_equivalent_points(c, ns, affine),
                hkl, full_prefix, centric), coords0)
        fwd_err = rel_max(out, ref)
        grad_err_max = rel_max(g_mine, g_ref)
        grad_err_mean = rel_mean(g_mine, g_ref)
        tag = "centric  " if centric else "acentric "
        ok = fwd_err <= FWD_GATE and grad_err_max <= GRAD_GATE
        status = "PASS" if ok else "FAIL"
        print(f"  [{tag}] {status}: forward max rel {fwd_err:.3e} "
              f"(gate {FWD_GATE:.1e}); gradient max rel {grad_err_max:.3e}, "
              f"mean rel {grad_err_mean:.3e} (gate {GRAD_GATE:.1e})")
        if not ok:
            failures.append(f"{label} {tag.strip()}: forward={fwd_err:.3e}, "
                            f"grad_max={grad_err_max:.3e}")

    # ---- check 3: general fallback kernel vs dedicated space-group branch
    ref_centric = intensities.intensities_from_full_cell_contents(
        frac_all, hkl, full_prefix, True)
    threshold = 1e-8 * max(float(ref_centric.max().item()), 1e-30)
    allowed = (ref_centric > threshold).any(dim=0)
    branch = intensities.calculate_intensities(
        coords0, hkl, full_prefix, asym_prefix, ns, affine, True, sg)
    fallback = mine(coords0, hkl, full_prefix, affine, True)
    mask = allowed
    branch_err = rel_max(branch[:, mask], fallback[:, mask])
    branch_ok = branch_err <= BRANCH_GATE
    print(f"  [branch vs fallback] {'PASS' if branch_ok else 'FAIL'}: "
          f"max rel {branch_err:.3e} on {int(mask.sum())} allowed reflections "
          f"(gate {BRANCH_GATE:.1e})")
    if not branch_ok:
        failures.append(f"{label} branch-vs-fallback: max_rel={branch_err:.3e}")

    # ---- the dispatched entry point must agree with the direct kernel call
    via_dispatch = intensities_triton.calculate_intensities(
        coords0, hkl, full_prefix, asym_prefix, ns, affine, True, sg)
    direct = intensities_triton.calculate_fallback_intensities(
        coords0, hkl, full_prefix, affine, True)
    route_err = rel_max(via_dispatch, direct)
    route_ok = route_err <= FWD_GATE
    print(f"  [dispatched routing] {'PASS' if route_ok else 'FAIL'}: "
          f"max rel {route_err:.3e}")
    if not route_ok:
        failures.append(f"{label} dispatched routing: max_rel={route_err:.3e}")

    del t, intt, base, coords0, frac_all
    torch.cuda.empty_cache()

if failures:
    print("\nFAILURES:")
    for failure in failures:
        print(f"  - {failure}")
    sys.exit(1)
print("\nAll fallback checks passed.")
