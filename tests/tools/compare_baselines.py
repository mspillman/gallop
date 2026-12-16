#!/usr/bin/env python3
"""Compare current code against the golden fixtures.

The gates are the documented maximum-relative-error tolerances. CUDA is
non-deterministic: fixtures are per-backend and comparisons are tolerance
based, never bitwise across runs/devices. The only exact comparisons are input
arrays and pure integer indices.

Usage:
    .venv/bin/python tests/tools/compare_baselines.py [--backend reference|fused|all]
                                                      [--dataset verap|fam|all]
                                                      [--suite chain|intensity|minimise|all]
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "src"))
import generate_baselines as G  # noqa: E402  (stdlib/numpy only at import)

# documented tolerance gates (relative, max-denominator convention)
REL_GATES = {
    # suite A: chain + chi2
    "chain_coords": 1e-5,
    "chain_grad_external": 5e-5,
    "chain_grad_internal": 5e-5,
    "iteration_chi2": 1e-6,
    "iteration_grad_norm_external": 2e-4,
    "iteration_grad_norm_internal": 2e-4,
    "chi2_grad_external_0": 2e-4,
    "chi2_grad_internal_0": 2e-4,
    "chi2_input_intensities": 2e-4,
    "chi2_identity_values": 1e-6,
    "chi2_original_values": 1e-6,
    "chi2_n1": 1e-6,
    "chi2_cif": 1e-6,
    # suite B: intensities
    "intensities": 2e-4,
    "intensity_grad_coords": 1e-5,
    "hkl_noncontig_intensities": 2e-4,
    "hkl_noncontig_grad_coords": 1e-5,
    "cif_intensities": 2e-4,
    "cif_chi2": 1e-6,
    # suite B: minimise (not in the section-10 table; chosen loose enough for
    # CUDA non-determinism, tight enough to catch semantic changes)
    "external_final": 1e-4,
    "internal_final": 1e-4,
    "chi2_final": 1e-4,
    "best_external": 1e-4,
    "best_internal": 1e-4,
    "best_chi2_with_H": 1e-4,
    "prof_chi2": 1e-4,
    "best_asymmetric_coords": 1e-4,
    "best_intensities": 2e-4,
}

EXACT_KEYS = {
    "iteration_external",
    "iteration_internal",
    "chi2_grad_out_0",
    "chain_grad_out",
    "chi2_identity_rank",
    "external",
    "internal",
    "intensity_grad_out",
    "cif_frac_coords_no_H",
    "initial_external",
    "initial_internal",
    "best_index",
}


def rel_err(new: np.ndarray, ref: np.ndarray) -> float:
    """Return max error relative to the reference magnitude."""
    new = np.asarray(new, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    if ref.shape != new.shape:
        return float("inf")
    denom = float(np.max(np.abs(ref))) if ref.size else 0.0
    return float(np.max(np.abs(new - ref)) / max(denom, 1e-30))


def _rank_check(
    old_id: np.ndarray, new_id: np.ndarray, old_rank: np.ndarray, gate: float = 1e-6
) -> tuple[bool, str]:
    """Best-50 ranking gate with the rank-boundary tie rule."""
    order_old = np.argsort(old_id, kind="stable")
    order_new = np.argsort(new_id, kind="stable")
    scale = max(float(np.max(np.abs(old_id))), 1e-30)
    tol = gate * scale
    # gap across the rank-50 boundary (index 49 vs 50, ascending chi2)
    gap_old = float(old_id[order_old[50]] - old_id[order_old[49]])
    gap_new = float(new_id[order_new[50]] - new_id[order_new[49]])
    same = np.array_equal(order_old[:50], order_new[:50])
    same_fix = np.array_equal(np.asarray(old_rank), order_new[:50])
    if min(gap_old, gap_new) <= tol:
        old_cut = float(old_id[order_old[49]])
        new_cut = float(new_id[order_new[49]])
        old_tied = {
            int(i) for i in range(len(old_id)) if abs(float(old_id[i]) - old_cut) <= tol
        }
        new_tied = {
            int(i) for i in range(len(new_id)) if abs(float(new_id[i]) - new_cut) <= tol
        }
        old_top = set(int(i) for i in order_old[:50])
        new_top = set(int(i) for i in order_new[:50])
        ties_match = old_tied == new_tied and (old_top - old_tied) == (
            new_top - new_tied
        )
        if ties_match and same_fix:
            return True, (
                f"near-tie at rank 50 (gaps {gap_old:.3e}/{gap_new:.3e} "
                f"<= {tol:.3e}); tied index set matched"
            )
        return False, (
            f"ranking mismatch on near-tie at rank 50: tied sets match="
            f"{old_tied == new_tied}, fixture rank equal={same_fix}"
        )
    if same and same_fix:
        return True, f"top-50 identical (boundary gap {min(gap_old, gap_new):.3e})"
    return False, (
        f"ranking mismatch: old/new top50 equal={same}, fixture rank equal={same_fix}"
    )


def compare_suite(stem: str, new_arrays: dict[str, np.ndarray], backend: str) -> bool:
    """Compare one recomputed suite against stored fixtures."""
    path = G.FIXTURES / f"{stem}.npz"
    if not path.exists():
        raise SystemExit(f"missing fixture {path}; run generate_baselines.py first")
    ref = np.load(path)
    failures, lines = [], []
    for key in sorted(ref.files):
        if key not in new_arrays:
            failures.append(f"{key}: missing from recomputation")
            continue
        old_v = ref[key]
        new_v = np.asarray(new_arrays[key])
        if key in EXACT_KEYS:
            ok = old_v.shape == new_v.shape and np.array_equal(old_v, new_v)
            lines.append(f"  {'PASS' if ok else 'FAIL'} {key:32s} exact")
            if not ok:
                failures.append(f"{key}: exact mismatch")
            continue
        gate = REL_GATES.get(key)
        if gate is None:
            failures.append(f"{key}: no gate defined")
            continue
        err = rel_err(new_v, old_v)
        ok = err <= gate
        lines.append(
            f"  {'PASS' if ok else 'FAIL'} {key:32s} rel={err:.3e} gate={gate:.1e}"
        )
        if not ok:
            failures.append(f"{key}: rel={err:.3e} > gate={gate:.1e}")
    # special ranking check
    if "chi2_identity_values" in ref.files:
        ok, msg = _rank_check(
            np.asarray(ref["chi2_identity_values"], dtype=np.float64),
            np.asarray(new_arrays["chi2_identity_values"], dtype=np.float64),
            np.asarray(ref["chi2_identity_rank"]),
        )
        lines.append(f"  {'PASS' if ok else 'FAIL'} chi2_identity_rank: {msg}")
        if not ok:
            failures.append(f"chi2_identity_rank: {msg}")
        # identity vs original form on the current run (same device)
        id_v = np.asarray(new_arrays["chi2_identity_values"], dtype=np.float64)
        orig_v = np.asarray(new_arrays["chi2_original_values"], dtype=np.float64)
        err = rel_err(id_v, orig_v)
        ok2 = err <= 1e-6
        lines.append(
            f"  {'PASS' if ok2 else 'FAIL'} identity-vs-original rel={err:.3e} gate=1.0e-06"
        )
        if not ok2:
            failures.append(f"identity-vs-original rel={err:.3e} > 1e-6")

    status = "PASS" if not failures else "FAIL"
    print(f"[{status}] {stem} ({backend})")
    for line in lines:
        if "FAIL" in line or not failures:
            print(line)
    if failures:
        print("  FAILURES:")
        for f in failures:
            print(f"    - {f}")
    return not failures


def _run_leaf(backend: str, dataset: str, suite: str) -> bool:
    """Run one backend/dataset/suite comparison."""
    G.configure_backend(backend)
    suites = list(G.SUITES) if suite == "all" else [suite]
    ok = True
    for name in suites:
        stem, arrays, _meta = G.SUITES[name](dataset, backend)
        ok = compare_suite(stem, arrays, backend) and ok
    return ok


def _run_all(backend: str, dataset: str, suite: str) -> bool:
    """Re-run comparisons in clean subprocesses."""
    args = [sys.executable, str(Path(__file__).resolve())]
    backends = ["reference", "fused"] if backend == "all" else [backend]
    datasets = list(G.CASES) if dataset == "all" else [dataset]
    ok = True
    for b in backends:
        for ds in datasets:
            env = {k: v for k, v in os.environ.items() if not k.startswith("GALLOP_")}
            rc = subprocess.run(
                args + ["--backend", b, "--dataset", ds, "--suite", suite],
                cwd=str(REPO),
                env=env,
            )
            ok = ok and (rc.returncode == 0)
    return ok


def main(argv: list[str] | None = None) -> int:
    """Parse CLI options and run the requested comparison."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", choices=["reference", "fused", "all"], default="all")
    ap.add_argument("--dataset", choices=["verap", "fam", "all"], default="all")
    ap.add_argument(
        "--suite", choices=["chain", "intensity", "minimise", "all"], default="all"
    )
    args = ap.parse_args(argv)
    if args.backend == "all" or args.dataset == "all":
        return 0 if _run_all(args.backend, args.dataset, args.suite) else 1
    return 0 if _run_leaf(args.backend, args.dataset, args.suite) else 1


if __name__ == "__main__":
    raise SystemExit(main())
