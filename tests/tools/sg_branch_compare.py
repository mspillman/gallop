#!/usr/bin/env python3
"""Per-SG fused-vs-branch comparison for the 22 hard-coded space groups.

Phase 1.4 evidence. Companion to `sg_oracle_probe.py` (branch vs generic
fallback). Here we compare, for each of the 22 hard-coded branches:

  * the production branch body (`gallop.intensities` with torch.compile and
    fused Triton disabled, so the reference is the branch equation itself);
  * the fused Triton kernel (`gallop.intensities_triton.calculate_intensities`,
    which implements the generic full-cell symmetry-expansion fallback);
  * the plain CPU fallback (`get_symmetry_equivalent_points` +
    `intensities_from_full_cell_contents`), to show which implementation the
    fused kernel reproduces.

Forward and weighted gradients (non-uniform `grad_out` with a zero row and a
negative row) are compared on reflections that are not systematically absent
(allowed mask derived from the fallback over three random coordinate sets, as
in `sg_oracle_probe.py`). A full-pool forward comparison is also recorded so
that systematic-absence leakage (SG 5, D20) is visible.

Inputs are synthetic random coordinates/scattering factors (3 atoms, 2
samples, one seed, repo-owned nothing external) — this is a small-N numerical
probe, not a real-data verification. The committed JSON output is the record;
see `tests/tools/SG_RECONCILIATION.md`.

Usage:
    .venv/bin/python tests/tools/sg_branch_compare.py \\
        [--json tests/tools/sg_branch_compare_results.json]

Small-N CUDA run; safe to run alongside other GPU work (tiny tensors, no
large intermediates).
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import sys
from pathlib import Path

# Pin the branch tier before importing gallop. Fused Triton is called directly
# below; fast trig follows the production default unless the caller overrides
# GALLOP_TRITON_FAST_TRIG.
os.environ["GALLOP_COMPILE_INTENSITIES"] = "0"
os.environ["GALLOP_TRITON_INTENSITIES"] = "0"
os.environ.setdefault("GALLOP_TRITON_FAST_TRIG", "1")

import numpy as np
import torch
from pymatgen.symmetry import groups

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import gallop.intensities as I  # noqa: E402
import gallop.intensities_triton as TI  # noqa: E402
import sg_oracle_probe as probe  # noqa: E402


def _rel_max(a: torch.Tensor, b: torch.Tensor) -> float:
    """max|a-b| / max|b| (the §10 max|ref| denominator convention)."""
    scale = float(b.abs().max().item())
    if scale == 0.0:
        scale = 1.0
    return float((a - b).abs().max().item() / scale)


def _weighted_grad_output(n_samples: int, n_refl: int, seed: int, device: torch.device) -> torch.Tensor:
    """Non-uniform upstream gradient: linspace + seeded jitter, zero row, negative rows."""
    g = torch.Generator().manual_seed(seed)
    w = torch.linspace(-1.0, 2.0, n_refl).unsqueeze(0).expand(n_samples, n_refl).clone()
    w[:, 0] = 0.0
    w = w + 0.1 * torch.randn(w.shape, generator=g)
    return w.to(device)


def compare_sg(sg_number: int, hkl_pool: np.ndarray, device: torch.device) -> dict:
    space_group = groups.SpaceGroup.from_int_number(sg_number)
    n_ops = len(space_group.symmetry_ops)
    affine_np = np.array([op.affine_matrix for op in space_group.symmetry_ops])
    centrosymmetric = space_group.point_group in probe.LAUE

    allowed = probe._allowed_reflections(sg_number, hkl_pool, space_group)
    hkl_allowed = hkl_pool[allowed]
    rng = np.random.default_rng(1000 + sg_number)
    coords_np = rng.random((probe.N_SAMPLES, probe.N_ATOMS, 3)).astype(np.float32)
    factors_np = (rng.random(probe.N_ATOMS) + 0.5).astype(np.float32)

    n_allowed = len(hkl_allowed)
    n_cell = n_ops * probe.N_ATOMS
    full_prefix_np = np.tile(np.tile(factors_np, n_ops), (n_allowed, 1)).astype(np.float32)
    asym_prefix_np = np.tile(factors_np, (n_allowed, 1)).astype(np.float32)
    ones_np = np.ones((probe.N_SAMPLES, probe.N_ATOMS, 1), dtype=np.float32)

    coords = torch.from_numpy(coords_np).to(device)
    hkl_t = torch.from_numpy(hkl_allowed.T.astype(np.float32)).to(device)
    full_prefix = torch.from_numpy(full_prefix_np).to(device)
    asym_prefix = torch.from_numpy(asym_prefix_np).to(device)
    ones = torch.from_numpy(ones_np).to(device)
    affine = torch.from_numpy(affine_np.astype(np.float32)).to(device)

    # Branch body reference: compiled/Triton tiers are pinned off in env, and we
    # call the public dispatch so normalisation/routing matches production.
    coords_b = coords.clone().requires_grad_(True)
    branch = I.calculate_intensities(
        coords_b, hkl_t, full_prefix, asym_prefix, ones, affine,
        centrosymmetric, sg_number)
    # Fused kernel directly (does not read GALLOP_TRITON_INTENSITIES).
    coords_f = coords.clone().requires_grad_(True)
    fused = TI.calculate_intensities(
        coords_f, hkl_t, full_prefix, asym_prefix, ones, affine,
        centrosymmetric, sg_number)

    weights = _weighted_grad_output(probe.N_SAMPLES, n_allowed, 2000 + sg_number, device)
    grad_branch = torch.autograd.grad(branch, coords_b, grad_outputs=weights)[0]
    grad_fused = torch.autograd.grad(fused, coords_f, grad_outputs=weights)[0]

    # CPU fallback (float32) for the same fixed coords, to identify whether the
    # fused kernel reproduces the generic formula or the dedicated branch.
    frac_all = I.get_symmetry_equivalent_points(
        torch.from_numpy(coords_np),
        torch.from_numpy(ones_np),
        torch.from_numpy(affine_np.astype(np.float32)))
    fallback_cpu = I.intensities_from_full_cell_contents(
        frac_all,
        torch.from_numpy(hkl_allowed.T.astype(np.float32)),
        torch.from_numpy(full_prefix_np),
        centrosymmetric)

    # Full-pool forward comparison exposes systematic-absence leakage (SG 5).
    full_prefix_all = np.tile(np.tile(factors_np, n_ops), (len(hkl_pool), 1)).astype(np.float32)
    asym_prefix_all = np.tile(factors_np, (len(hkl_pool), 1)).astype(np.float32)
    hkl_all_t = torch.from_numpy(hkl_pool.T.astype(np.float32)).to(device)
    branch_all = I.calculate_intensities(
        coords, hkl_all_t, torch.from_numpy(full_prefix_all).to(device),
        torch.from_numpy(asym_prefix_all).to(device), ones, affine,
        centrosymmetric, sg_number)
    fused_all = TI.calculate_intensities(
        coords, hkl_all_t, torch.from_numpy(full_prefix_all).to(device),
        torch.from_numpy(asym_prefix_all).to(device), ones, affine,
        centrosymmetric, sg_number)

    return dict(
        sg=sg_number,
        symbol=space_group.symbol,
        n_ops=n_ops,
        n_allowed=n_allowed,
        n_cell=n_cell,
        centrosymmetric=centrosymmetric,
        fused_vs_branch_fwd=_rel_max(fused, branch),
        fused_vs_branch_grad=_rel_max(grad_fused, grad_branch),
        fused_vs_fallback_fwd=_rel_max(fused.detach().cpu(), fallback_cpu),
        branch_vs_fallback_fwd_f32=_rel_max(branch.detach().cpu(), fallback_cpu),
        branch_vs_fused_full_pool_fwd=_rel_max(branch_all, fused_all),
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Per-SG fused-vs-branch comparison.")
    parser.add_argument("--json", dest="json_path", default=None,
                        help="write structured results JSON to this path")
    args = parser.parse_args(argv)

    if not torch.cuda.is_available():
        print("sg_branch_compare: CUDA is required for the fused kernel leg", file=sys.stderr)
        return 2
    device = torch.device("cuda")
    rng = np.random.default_rng(2024)
    hkl_pool = rng.integers(-8, 9, size=(1200, 3)).astype(float)
    hkl_pool = hkl_pool[~np.all(hkl_pool == 0, axis=1)]

    rows = []
    print(f"{'SG':>4} {'symbol':<10} {'n_allowed':>8} "
          f"{'fused-branch fwd':>16} {'fused-branch grad':>16} "
          f"{'fused-fallback':>14} {'full-pool fwd':>13}")
    for sg_number in probe.HARD_CODED:
        row = compare_sg(sg_number, hkl_pool, device)
        rows.append(row)
        print(f"{row['sg']:>4} {row['symbol']:<10} {row['n_allowed']:>8} "
              f"{row['fused_vs_branch_fwd']:>16.3e} {row['fused_vs_branch_grad']:>16.3e} "
              f"{row['fused_vs_fallback_fwd']:>14.3e} "
              f"{row['branch_vs_fused_full_pool_fwd']:>13.3e}")

    disagreeing = [r["sg"] for r in rows
                   if r["fused_vs_branch_fwd"] > 1e-3 or r["fused_vs_branch_grad"] > 1e-3]
    max_fused_fallback = max(r["fused_vs_fallback_fwd"] for r in rows)
    print(f"\nfused-vs-branch mismatches (>1e-3): {disagreeing}")
    print(f"max fused-vs-fallback fwd rel: {max_fused_fallback:.3e}")
    print(f"GALLOP_TRITON_FAST_TRIG={os.environ.get('GALLOP_TRITON_FAST_TRIG')}")

    payload = dict(
        probe="sg_branch_compare",
        generated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        parameters=dict(seed=2024, n_atoms=probe.N_ATOMS, n_samples=probe.N_SAMPLES,
                        hkl_pool=1200, hkl_range=[-8, 8],
                        grad_out="linspace(-1,2) + seeded jitter 0.1, zero row 0, non-uniform"),
        settings=dict(
            GALLOP_COMPILE_INTENSITIES=os.environ.get("GALLOP_COMPILE_INTENSITIES"),
            GALLOP_TRITON_INTENSITIES=os.environ.get("GALLOP_TRITON_INTENSITIES"),
            GALLOP_TRITON_FAST_TRIG=os.environ.get("GALLOP_TRITON_FAST_TRIG"),
        ),
        versions=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            torch=torch.__version__,
            triton=getattr(__import__("triton"), "__version__", None),
            cuda_device=torch.cuda.get_device_name(0),
            cuda_arch=".".join(str(v) for v in torch.cuda.get_device_capability(0)),
        ),
        caveat=("small synthetic probe: 3 asymmetric atoms, 2 samples, one seed, "
                "random scattering factors; not a real-data verification"),
        rows=rows,
        disagreeing_sg=disagreeing,
        max_fused_vs_fallback_fwd_rel=max_fused_fallback,
    )
    if args.json_path:
        Path(args.json_path).write_text(json.dumps(payload, indent=2) + "\n")
        print(f"wrote {args.json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
