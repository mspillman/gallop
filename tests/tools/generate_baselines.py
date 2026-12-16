#!/usr/bin/env python3
"""Capture the golden fixtures for the chain, intensity and minimise suites.

Fixtures are small numerical snapshots (tests/fixtures/*.npz) plus metadata
(tests/baselines/*.json), captured from the current code using repo-owned data:

  chain_*      suite A: chain forward + weighted gradients, per-iteration chi2
               and gradient norms (fixed DoF states), chi2-identity ranking,
               N=1 and CIF paths.
  intensity_*  suite B: intensity forward + weighted gradients, non-contiguous
               hkl case, CIF-path intensities/coordinates.
  minimise_*   suite B: short deterministic local.minimise run - final arrays,
               best external/internal, best coordinates/intensities.

Data policy: repo-owned Verapamil (SG 2) / Famotidine (SG 14) and the synthetic
CIFs under tests/data/cif only. External datasets are never used.

Backends: reference = original implementation on CPU (all Triton/compile/identity
flags off); fused = Triton chain + fused intensities + fast trig + identities on
CUDA. Each fixture is per-backend and compared with tolerance gates; CUDA is
non-deterministic, so never compare bitwise across runs/devices.

Usage:
    .venv/bin/python tests/tools/generate_baselines.py [--backend reference|fused|all]
                                                        [--dataset verap|fam|all]
                                                        [--suite chain|intensity|minimise|all]
"""

from __future__ import annotations
from typing import TYPE_CHECKING, Any
import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

if TYPE_CHECKING:
    from types import ModuleType

    import torch
    from gallop.core.crystal import Crystal

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "src" / "gallop" / "example_data"
CIF_DIR = REPO / "tests" / "data" / "cif"
FIXTURES = REPO / "tests" / "fixtures"
BASELINES = REPO / "tests" / "baselines"

CASES = {
    "verap": {
        "name": "Verapamil",
        "sdi": "Verap.sdi",
        "zms": ["CURHOM_1.zmatrix", "CURHOM_2_13_tors.zmatrix"],
        "cif": "synthetic_verap.cif",
    },
    "fam": {
        "name": "Famotidine",
        "sdi": "Famotidine.sdi",
        "zms": ["FOGVIG03_1.zmatrix"],
        "cif": "synthetic_famotidine.cif",
    },
}

BACKEND_ENV = {
    "reference": {
        "GALLOP_TRITON": "0",
        "GALLOP_TRITON_INTENSITIES": "0",
        "GALLOP_COMPILE_INTENSITIES": "0",
        "GALLOP_CHISQD_IDENTITY": "0",
        "GALLOP_PROFILE_IDENTITY": "0",
    },
    "fused": {
        "GALLOP_TRITON": "1",
        "GALLOP_TRITON_INTENSITIES": "1",
        "GALLOP_TRITON_FAST_TRIG": "1",
        "GALLOP_COMPILE_INTENSITIES": "0",
        "GALLOP_CHISQD_IDENTITY": "1",
        "GALLOP_PROFILE_IDENTITY": "1",
    },
}

FIXED_N = 64
ITER_STEPS = 3
MIN_N = 256
MIN_ITERS = 10
SEED = 1234
MIN_SEED = 2345
DTYPE = "float32"


def configure_backend(backend: str) -> None:
    """Set the environment for a backend and make sure the repo root imports."""
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    if str(REPO / "src") not in sys.path:
        sys.path.insert(0, str(REPO / "src"))
    for key in [k for k in os.environ if k.startswith("GALLOP_")]:
        del os.environ[key]
    os.environ.update(BACKEND_ENV[backend])
    if backend == "reference":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""


def _device(torch: ModuleType, backend: str) -> torch.device:
    """Select the torch device requested by the backend name."""
    if backend == "reference":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise SystemExit("fused backend requires CUDA")
    return torch.device("cuda")


def _load_structure(dataset: str) -> Crystal:
    """Load a repository example structure and its Z-matrices."""
    from gallop.core.crystal import Crystal

    case = CASES[dataset]
    s = Crystal(name=case["name"], ignore_H_atoms=True)
    s.add_data(str(DATA / case["sdi"]), source="DASH")
    for z in case["zms"]:
        s.add_zmatrix(str(DATA / z))
    s.get_total_degrees_of_freedom(verbose=False)
    return s


def _load_cif_structure(dataset: str) -> Crystal:
    """Load a structure from the synthetic CIF inputs."""
    from gallop.report import cif as report_cif
    from gallop.core.crystal import Crystal

    case = CASES[dataset]
    s = Crystal(name=case["name"], ignore_H_atoms=True)
    s.add_data(str(DATA / case["sdi"]), source="DASH")
    report_cif.get_CIF_atomic_coords_and_species(s, str(CIF_DIR / case["cif"]))
    return s


def _fixed_dofs(s: Crystal, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic input DoFs, independent of backend/device."""
    rng = np.random.default_rng(seed)
    pos = rng.random((n, s.total_position_degrees_of_freedom))
    rot = rng.uniform(-1.0, 1.0, (n, s.total_rotation_degrees_of_freedom))
    ext = np.concatenate([pos, rot], axis=1).astype(np.float32)
    internal = rng.uniform(
        -np.pi, np.pi, (n, s.total_internal_degrees_of_freedom)
    ).astype(np.float32)
    return ext, internal


def _weighted_grad(shape: tuple[int, ...], seed: int) -> np.ndarray:
    """Create a seeded non-uniform upstream gradient."""
    rng = np.random.default_rng(seed)
    g = rng.standard_normal(shape).astype(np.float32)
    flat = g.reshape(-1)
    flat[0] = 0.0
    flat[1] = -abs(flat[1]) * 0.5
    return g


def _tensors(
    s: Crystal,
    ext: np.ndarray,
    internal: np.ndarray,
    torch: ModuleType,
    dev: torch.device,
    requires_grad: bool,
) -> dict[str, Any]:
    """Gather tensors required for the fixture suite."""
    from gallop.core import chisqd_inputs

    return chisqd_inputs.get_all_required_tensors(
        s,
        external=ext,
        internal=internal,
        n_samples=len(ext),
        device=dev,
        dtype=torch.float32,
        verbose=False,
        requires_grad=requires_grad,
    )


def _metadata(
    dataset: str,
    backend: str,
    suite: str,
    torch: ModuleType,
    triton_version: str | None,
    arrays: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build fixture metadata including versions and environment."""

    def _sha() -> str | None:
        """Return the current git commit SHA."""
        try:
            return subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
            ).strip()
        except Exception:
            return None

    meta = {
        "fixture": f"{suite}_{dataset}_{backend}",
        "suite": suite,
        "dataset": dataset,
        "backend": backend,
        "device": "cpu" if backend == "reference" else "cuda",
        "dtype": DTYPE,
        "seed": SEED if suite != "minimise" else MIN_SEED,
        "n_samples": FIXED_N if suite != "minimise" else MIN_N,
        "git_sha": _sha(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "triton_version": (triton_version if triton_version is not None else "absent"),
        "cuda_arch": (
            "sm_{}{}".format(*torch.cuda.get_device_capability())
            if backend != "reference" and torch.cuda.is_available()
            else "cpu"
        ),
        "resolved_dispatcher": "fused" if backend != "reference" else "reference",
        "env": {
            k: os.environ.get(k)
            for k in sorted(os.environ)
            if k.startswith("GALLOP_") or k == "CUDA_VISIBLE_DEVICES"
        },
        "array_shapes": {
            k: [int(x) for x in np.asarray(v).shape] for k, v in sorted(arrays.items())
        },
        "array_dtypes": {
            k: str(np.asarray(v).dtype) for k, v in sorted(arrays.items())
        },
        "notes": (
            "Per-backend tolerance fixture. "
            "CUDA is non-deterministic: never compare bitwise across devices/runs. "
            "Generated from this repository using repo-owned data only."
        ),
    }
    if extra:
        meta.update(extra)
    return meta


def _save(stem: str, arrays: dict[str, Any], meta: dict[str, Any]) -> None:
    """Save fixture arrays and metadata to the baseline directories."""
    FIXTURES.mkdir(parents=True, exist_ok=True)
    BASELINES.mkdir(parents=True, exist_ok=True)
    np.savez(
        FIXTURES / f"{stem}.npz", **{k: np.asarray(arrays[k]) for k in sorted(arrays)}
    )
    with open(BASELINES / f"{stem}.json", "w") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
        f.write("\n")
    print(f"wrote {stem}.npz ({len(arrays)} arrays) + metadata")


def compute_chain(
    dataset: str, backend: str
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Suite A: chain forward/grads, chi2 iteration snapshots, identity, N=1/CIF."""
    configure_backend(backend)
    import torch
    from gallop.core import chisqd, intensities, geometry

    try:
        import triton

        triton_version = triton.__version__
    except Exception:
        triton_version = None

    dev = _device(torch, backend)
    s = _load_structure(dataset)
    arrays = {}

    # --- fixed DoF states (no optimiser feedback; avoids trajectory chaos) ---
    iters_ext, iters_int = [], []
    for k in range(ITER_STEPS):
        e, i = _fixed_dofs(s, FIXED_N, SEED + k)
        iters_ext.append(e)
        iters_int.append(i)
    arrays["iteration_external"] = np.stack(iters_ext)
    arrays["iteration_internal"] = np.stack(iters_int)

    # --- per-iteration chi2 + weighted gradient norms -----------------------
    chi2_iters = np.zeros((ITER_STEPS, FIXED_N), dtype=np.float64)
    grad_norm_ext = np.zeros(ITER_STEPS, dtype=np.float64)
    grad_norm_int = np.zeros(ITER_STEPS, dtype=np.float64)
    for k in range(ITER_STEPS):
        e, i = iters_ext[k], iters_int[k]
        w_np = _weighted_grad((FIXED_N,), SEED + 100 + k)
        if k == 0:
            arrays["chi2_grad_out_0"] = w_np
        t = _tensors(s, e, i, torch, dev, requires_grad=True)
        chi = chisqd.get_chisqd(**t)
        chi2_iters[k] = chi.detach().cpu().numpy()
        w = torch.from_numpy(w_np).to(dev)
        (chi * w).sum().backward()
        ge = t["zm"]["external"].grad.detach()
        gi = t["zm"]["internal"].grad.detach()
        grad_norm_ext[k] = ge.norm().item()
        grad_norm_int[k] = gi.norm().item()
        if k == 0:
            arrays["chi2_grad_external_0"] = ge.cpu().numpy()
            arrays["chi2_grad_internal_0"] = gi.cpu().numpy()
        del t, chi, w
    arrays["iteration_chi2"] = chi2_iters
    arrays["iteration_grad_norm_external"] = grad_norm_ext
    arrays["iteration_grad_norm_internal"] = grad_norm_int

    # --- chain forward + weighted gradients (fixed state k=0) --------------
    e, i = iters_ext[0], iters_int[0]
    t = _tensors(s, e, i, torch, dev, requires_grad=True)
    coords = geometry.get_asymmetric_coords(**t["zm"])
    arrays["chain_coords"] = coords.detach().cpu().numpy()
    go_np = _weighted_grad(tuple(coords.shape), SEED + 200)
    arrays["chain_grad_out"] = go_np
    go = torch.from_numpy(go_np).to(dev)
    (coords * go).sum().backward()
    arrays["chain_grad_external"] = t["zm"]["external"].grad.cpu().numpy()
    arrays["chain_grad_internal"] = t["zm"]["internal"].grad.cpu().numpy()
    with torch.no_grad():
        X = intensities.calculate_intensities(
            coords.detach(), **t["int_tensors"]
        ).detach()
    arrays["chi2_input_intensities"] = X.cpu().numpy()
    del coords, go, t

    # --- chi2 identity vs original form on fixed calculated intensities -----
    t0 = _tensors(s, e, i, torch, dev, requires_grad=False)
    ct = t0["chisqd_tensors"]
    X_dev = torch.from_numpy(arrays["chi2_input_intensities"]).to(dev)
    prev = os.environ.get("GALLOP_CHISQD_IDENTITY", "1")
    try:
        os.environ["GALLOP_CHISQD_IDENTITY"] = "1"
        with torch.no_grad():
            id_vals = chisqd.calc_int_chisqd(
                X_dev,
                ct["inverse_covariance_matrix"],
                ct["observed_intensities"],
                ct["chisqd_scale_sum_1_1"],
            )
        os.environ["GALLOP_CHISQD_IDENTITY"] = "0"
        with torch.no_grad():
            orig_vals = chisqd.calc_int_chisqd(
                X_dev,
                ct["inverse_covariance_matrix"],
                ct["observed_intensities"],
                ct["chisqd_scale_sum_1_1"],
            )
    finally:
        os.environ["GALLOP_CHISQD_IDENTITY"] = prev
    id_np = id_vals.detach().cpu().numpy().astype(np.float64)
    orig_np = orig_vals.detach().cpu().numpy().astype(np.float64)
    arrays["chi2_identity_values"] = id_np
    arrays["chi2_original_values"] = orig_np
    arrays["chi2_identity_rank"] = np.argsort(id_np, kind="stable")[:50]

    # --- N=1 path -----------------------------------------------------------
    e1, i1 = e[:1], i[:1]
    t1 = _tensors(s, e1, i1, torch, dev, requires_grad=False)
    with torch.no_grad():
        arrays["chi2_n1"] = (
            chisqd.get_chisqd(**t1).detach().cpu().numpy().astype(np.float64)
        )
    del t0, t1, X_dev, id_vals, orig_vals

    # --- CIF path -----------------------------------------------------------
    s_cif = _load_cif_structure(dataset)
    arrays["cif_frac_coords_no_H"] = np.asarray(
        s_cif.cif_frac_coords_no_H, dtype=np.float64
    )
    cif_chi2 = chisqd.get_chisqd_from_cif(s_cif, dtype=torch.float32, device=dev)
    arrays["chi2_cif"] = np.asarray(cif_chi2, dtype=np.float64).reshape(-1)

    identity_margin = float(
        np.max(np.abs(id_np - orig_np)) / max(float(np.max(np.abs(orig_np))), 1e-30)
    )
    meta = _metadata(
        dataset,
        backend,
        "chain",
        torch,
        triton_version,
        arrays,
        {
            "iteration_steps": ITER_STEPS,
            "iteration_basis": "fixed DoF states (no optimiser steps)",
            "identity_original_max_rel_error": identity_margin,
        },
    )
    return f"chain_{dataset}_{backend}", arrays, meta


def compute_intensity(
    dataset: str, backend: str
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Suite B: intensity forward/grads, non-contiguous hkl, CIF intensities."""
    configure_backend(backend)
    import torch
    from gallop.core import chisqd, intensities, chisqd_inputs, geometry

    try:
        import triton

        triton_version = triton.__version__
    except Exception:
        triton_version = None

    dev = _device(torch, backend)
    s = _load_structure(dataset)
    e, i = _fixed_dofs(s, FIXED_N, SEED)
    arrays = {"external": e, "internal": i}
    t = _tensors(s, e, i, torch, dev, requires_grad=True)
    coords = geometry.get_asymmetric_coords(**t["zm"])
    coords_leaf = coords.detach().clone().requires_grad_(True)
    I = intensities.calculate_intensities(coords_leaf, **t["int_tensors"])
    arrays["intensities"] = I.detach().cpu().numpy()
    go_np = _weighted_grad(tuple(I.shape), SEED + 300)
    arrays["intensity_grad_out"] = go_np
    go = torch.from_numpy(go_np).to(dev)
    (I * go).sum().backward()
    arrays["intensity_grad_coords"] = coords_leaf.grad.cpu().numpy()
    del I, coords_leaf, coords, go, t

    # --- non-contiguous hkl (Fortran-ordered Crystal.hkl) ----------------
    s_nc = _load_structure(dataset)
    s_nc.hkl = np.asfortranarray(s_nc.hkl)
    t = _tensors(s_nc, e, i, torch, dev, requires_grad=True)
    coords = geometry.get_asymmetric_coords(**t["zm"])
    coords_leaf = coords.detach().clone().requires_grad_(True)
    I = intensities.calculate_intensities(coords_leaf, **t["int_tensors"])
    arrays["hkl_noncontig_intensities"] = I.detach().cpu().numpy()
    go_nc = torch.from_numpy(go_np).to(dev)
    (I * go_nc).sum().backward()
    arrays["hkl_noncontig_grad_coords"] = coords_leaf.grad.cpu().numpy()
    del I, coords_leaf, coords, t

    # --- CIF path forward ---------------------------------------------------
    s_cif = _load_cif_structure(dataset)
    arrays["cif_frac_coords_no_H"] = np.asarray(
        s_cif.cif_frac_coords_no_H, dtype=np.float64
    )
    t_cif = chisqd_inputs.get_all_required_tensors(
        s_cif,
        device=dev,
        dtype=torch.float32,
        verbose=False,
        requires_grad=False,
        from_CIF=True,
    )
    with torch.no_grad():
        I_cif = intensities.calculate_intensities(**t_cif["int_tensors"])
    arrays["cif_intensities"] = I_cif.detach().cpu().numpy()
    arrays["cif_chi2"] = np.asarray(
        chisqd.get_chisqd_from_cif(s_cif, dtype=torch.float32, device=dev),
        dtype=np.float64,
    ).reshape(-1)

    meta = _metadata(
        dataset,
        backend,
        "intensity",
        torch,
        triton_version,
        arrays,
        {"noncontiguous_hkl": "Crystal.hkl = np.asfortranarray(hkl)"},
    )
    return f"intensity_{dataset}_{backend}", arrays, meta


def compute_minimise(
    dataset: str, backend: str
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Suite B: short local.minimise run and its final/best outputs."""
    configure_backend(backend)
    import torch
    from gallop.core import intensities, chisqd_inputs, geometry
    from gallop.optim import local, seed_everything

    try:
        import triton

        triton_version = triton.__version__
    except Exception:
        triton_version = None

    dev = _device(torch, backend)
    s = _load_structure(dataset)
    e, i = _fixed_dofs(s, MIN_N, MIN_SEED)
    arrays = {"initial_external": e, "initial_internal": i}
    seed_everything(MIN_SEED)
    settings = local.get_minimiser_settings(s)
    settings.update(
        {
            "n_iterations": MIN_ITERS,
            "n_cooldown": 3,
            "save_CIF": False,
            "use_progress_bar": False,
            "verbose": False,
            "print_every": 1000,
            "device": dev,
            "dtype": torch.float32,
        }
    )
    res = local.minimise(s, external=e, internal=i, **settings)
    chi = np.asarray(res["chi_2"], dtype=np.float64)
    ext_f = np.asarray(res["external"], dtype=np.float32)
    int_f = np.asarray(res["internal"], dtype=np.float32)
    best_idx = int(np.argmin(chi))
    best_ext = ext_f[best_idx]
    best_int = int_f[best_idx]
    arrays.update(
        {
            "external_final": ext_f,
            "internal_final": int_f,
            "chi2_final": chi,
            "best_index": np.asarray(best_idx, dtype=np.int64),
            "best_external": best_ext,
            "best_internal": best_int,
            "best_chi2_with_H": np.asarray(res["best_chi_2_with_H"], dtype=np.float64),
            "prof_chi2": np.asarray(res.get("prof_chi_2", np.nan), dtype=np.float64),
        }
    )
    # best coordinates and intensities (no optimiser involved)
    t_best = chisqd_inputs.get_all_required_tensors(
        s,
        external=best_ext[None, :],
        internal=best_int[None, :],
        n_samples=1,
        device=dev,
        dtype=torch.float32,
        verbose=False,
        requires_grad=False,
    )
    with torch.no_grad():
        coords = geometry.get_asymmetric_coords(**t_best["zm"])
        I_best = intensities.calculate_intensities(coords, **t_best["int_tensors"])
    arrays["best_asymmetric_coords"] = coords[0].detach().cpu().numpy()
    arrays["best_intensities"] = I_best[0].detach().cpu().numpy()

    meta = _metadata(
        dataset,
        backend,
        "minimise",
        torch,
        triton_version,
        arrays,
        {
            "n_iterations": MIN_ITERS,
            "n_cooldown": 3,
            "optimizer": settings.get("optimizer"),
            "loss": settings.get("loss"),
            "learning_rate": settings.get("learning_rate"),
            "learning_rate_schedule": settings.get("learning_rate_schedule"),
        },
    )
    return f"minimise_{dataset}_{backend}", arrays, meta


SUITES = {
    "chain": compute_chain,
    "intensity": compute_intensity,
    "minimise": compute_minimise,
}


def _run_all(backend: str, dataset: str, suite: str) -> None:
    """Spawn one clean subprocess per (backend, dataset)."""
    args = [sys.executable, str(Path(__file__).resolve())]
    if backend != "all":
        datasets = list(CASES) if dataset == "all" else [dataset]
        for ds in datasets:
            env = {k: v for k, v in os.environ.items() if not k.startswith("GALLOP_")}
            subprocess.run(
                args + ["--backend", backend, "--dataset", ds, "--suite", suite],
                cwd=str(REPO),
                env=env,
                check=True,
            )
        return
    backends = ["reference", "fused"] if backend == "all" else [backend]
    datasets = list(CASES) if dataset == "all" else [dataset]
    for b in backends:
        for ds in datasets:
            env = {k: v for k, v in os.environ.items() if not k.startswith("GALLOP_")}
            subprocess.run(
                args + ["--backend", b, "--dataset", ds, "--suite", suite],
                cwd=str(REPO),
                env=env,
                check=True,
            )


def main(argv: list[str] | None = None) -> None:
    """Parse CLI options and capture the requested golden fixtures."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", choices=["reference", "fused", "all"], default="all")
    ap.add_argument("--dataset", choices=["verap", "fam", "all"], default="all")
    ap.add_argument(
        "--suite", choices=["chain", "intensity", "minimise", "all"], default="all"
    )
    args = ap.parse_args(argv)

    if args.backend == "all" or args.dataset == "all":
        _run_all(args.backend, args.dataset, args.suite)
        return
    # leaf process: one backend, one dataset
    configure_backend(args.backend)
    suites = list(SUITES) if args.suite == "all" else [args.suite]
    for name in suites:
        stem, arrays, meta = SUITES[name](args.dataset, args.backend)
        _save(stem, arrays, meta)


if __name__ == "__main__":
    main()
