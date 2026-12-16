"""Validate the general P1/P-1 fallback kernel.

Three independent checks per dataset:
  1. centric   vs the reference fallback (get_symmetry_equivalent_points +
               intensities_from_full_cell_contents with centrosymmetric=True)
  2. acentric  vs the same reference with centrosymmetric=False - exercises the
               sin/B branch, which the packaged examples never do (they are all
               centrosymmetric)
  3. the general kernel vs the *dedicated* space-group equations, which are
     derived independently - a real cross-check of the maths

    .venv/bin/python tests/tools/fallback_check.py [N]
"""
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

CASES = {
    "Verapamil  (SG 2,  n_symops=2)": dict(
        name="Verapamil", sdi="gallop/example_data/Verap.sdi",
        zms=["gallop/example_data/CURHOM_1.zmatrix",
             "gallop/example_data/CURHOM_2_13_tors.zmatrix"]),
    "Famotidine (SG 14, n_symops=4)": dict(
        name="Famotidine", sdi="gallop/example_data/Famotidine.sdi",
        zms=["gallop/example_data/FOGVIG03_1.zmatrix"]),
    "Selexipag  (SG 14, n_symops=4)": dict(
        name="Selexipag", sdi="Selexipag.sdi",
        zms=["selexipag_1.zmatrix", "selexipag_2.zmatrix"]),
}


def rel(a: Any, b: Any) -> Any:
    """Return max error relative to mean reference magnitude."""
    return (a - b).abs().max().item() / max(b.abs().mean().item(), 1e-30)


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

    # ---- reference fallback (this is the memory-hungry one)
    frac_all = intensities.get_symmetry_equivalent_points(coords0, ns, affine)

    for centric in (True, False):
        ref = intensities.intensities_from_full_cell_contents(
            frac_all, hkl, full_prefix, centric)

        def mine(c: Any) -> Any:
            """Call the public fallback entry point."""
            # go through the public entry point: it normalises hkl (which
            # arrives as a transposed view) and the other inputs
            return intensities_triton.calculate_fallback_intensities(
                c, hkl, full_prefix, affine, centric)

        with torch.no_grad():
            out = mine(coords0)

        def fb(fn: Any, c: Any) -> Any:
            """Return a gradient with respect to coordinates."""
            c2 = c.clone().requires_grad_(True)
            return torch.autograd.grad(fn(c2).sum(), c2)[0]

        g_mine = fb(mine, coords0)
        g_ref = fb(lambda c: intensities.intensities_from_full_cell_contents(
            intensities.get_symmetry_equivalent_points(c, ns, affine),
            hkl, full_prefix, centric), coords0)
        tag = "centric  " if centric else "acentric "
        print(f"  [{tag}] forward max rel {rel(out, ref):.3e}   "
              f"gradient max rel {rel(g_mine, g_ref):.3e}")

    # ---- the dispatched entry point must agree with the direct kernel call
    via_dispatch = intensities_triton.calculate_intensities(
        coords0, hkl, full_prefix, asym_prefix, ns, affine, True, sg)
    direct = intensities_triton.calculate_fallback_intensities(
        coords0, hkl, full_prefix, affine, True)
    print(f"  [dispatched routing] max rel {rel(via_dispatch, direct):.3e}")

    del t, intt, base, coords0, frac_all
    torch.cuda.empty_cache()