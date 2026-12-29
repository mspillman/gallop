#!/usr/bin/env python3
"""Profile the restraint penalty path on CPU and CUDA.

Records the one-time input container setup cost, reference and fused penalty forward /
backward timings, component and layout overheads, host dispatch time, and how
the penalty sits inside a full-forward/backward local-optimiser iteration for
high-count realistic and low-count sensitivity workloads. It also records
fused-vs-reference forward and weighted-gradient errors, clean-tree provenance
and the compiled Triton kernel identifiers, then derives the go/no-go decision
from the documented thresholds in ``DECISION_THRESHOLDS``. Accuracy floors are
evaluated on the high-count workload only; the low-count arm gates only
end-to-end loop non-regression because its smaller mean|reference| penalty
denominator amplifies fixed float32 absolute error. The output is a concise
JSON report under ``tests/baselines/`` and uses only repository-owned
Famotidine data.

Usage:
    .venv/bin/python tests/tools/profile_restraints.py
    .venv/bin/python tests/tools/profile_restraints.py --n-samples 4096
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gallop.core import chisqd as chisqd_core  # noqa: E402
from gallop.core import chisqd_inputs, geometry, intensities, restraints  # noqa: E402
from gallop.core.crystal import Crystal  # noqa: E402
from gallop.io.zmatrix import add_zmatrix  # noqa: E402

DATA = SRC / "gallop" / "example_data"
DEFAULT_OUTPUT = REPO / "tests" / "baselines" / "restraint_profile.json"
RESTRAINT_ARM_COUNTS: dict[str, dict[str, int]] = {
    "high": {"distance": 20, "angle": 12, "torsion": 8},
    "low": {"distance": 2, "angle": 1, "torsion": 1},
}
ARM_DESCRIPTIONS: dict[str, str] = {
    "high": "realistic restraint workload (20 distance, 12 angle, 8 torsion)",
    "low": "low-count sensitivity workload (2 distance, 1 angle, 1 torsion)",
}
# Adoption is gated on the realistic high-count workload meeting materiality
# and accuracy floors, plus the low-count sensitivity arm not regressing. The
# floors are deliberately conservative relative to the measured clean-head
# baseline so ordinary timing noise cannot flip the decision.
DECISION_THRESHOLDS: dict[str, float] = {
    "min_penalty_forward_backward_speedup": 2.0,
    "min_high_count_loop_saving_ms": 0.25,
    "min_high_count_loop_saving_percent": 10.0,
    "max_forward_error_over_max_ref": 5e-5,
    "max_forward_error_over_mean_ref": 5e-5,
    "max_gradient_error_over_max_ref": 5e-5,
    "max_gradient_error_over_mean_ref": 5e-5,
    "min_low_count_loop_saving_percent": 0.0,
}
DECISION_THRESHOLD_DESCRIPTIONS: dict[str, str] = {
    "min_penalty_forward_backward_speedup": (
        "minimum fused/reference penalty forward+backward speedup on the "
        "high-count workload"
    ),
    "min_high_count_loop_saving_ms": (
        "minimum merged end-to-end loop saving per iteration on the high-count workload"
    ),
    "min_high_count_loop_saving_percent": (
        "minimum merged end-to-end loop saving percentage on the high-count workload"
    ),
    "max_forward_error_over_max_ref": (
        "maximum high-count fused-vs-reference forward error divided by max|reference|"
    ),
    "max_forward_error_over_mean_ref": (
        "maximum high-count fused-vs-reference forward error divided by mean|reference|"
    ),
    "max_gradient_error_over_max_ref": (
        "maximum high-count fused-vs-reference weighted-gradient error divided by "
        "max|reference|"
    ),
    "max_gradient_error_over_mean_ref": (
        "maximum high-count fused-vs-reference weighted-gradient error divided by "
        "mean|reference|"
    ),
    "min_low_count_loop_saving_percent": (
        "minimum end-to-end loop saving percentage on the low-count sensitivity "
        "workload; accuracy floors are evaluated on the high-count workload only "
        "because the low-count mean|reference| denominator amplifies fixed "
        "float32 absolute error"
    ),
}


def _version(package: str) -> str:
    """Return an installed distribution version, or 'absent' when unavailable."""
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "absent"


def _sha256_file(path: Path) -> str | None:
    """Return the SHA-256 hex digest of one file, or None when unavailable."""
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _git_provenance() -> dict[str, Any]:
    """Return revision, dirty status and diff identity for the measured tree."""
    provenance: dict[str, Any] = {
        "git_sha": None,
        "git_dirty": None,
        "git_status": [],
        "git_diff_sha256": None,
    }
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=REPO, text=True
        )
        diff = subprocess.check_output(["git", "diff", "HEAD", "--binary"], cwd=REPO)
    except Exception:
        return provenance
    status_lines = [line for line in status.splitlines() if line.strip()]
    provenance["git_sha"] = sha
    provenance["git_dirty"] = bool(status_lines)
    provenance["git_status"] = status_lines
    provenance["git_diff_sha256"] = hashlib.sha256(diff).hexdigest() if diff else None
    return provenance


def _compiled_kernel_records(jit_fn: Any) -> list[dict[str, Any]]:
    """Return sorted, de-duplicated compiled-kernel metadata for one JIT function."""
    records: dict[str, dict[str, Any]] = {}
    try:
        device_caches = jit_fn.device_caches
    except Exception:
        return []
    for device_index, cache in device_caches.items():
        try:
            cache_dict = cache[0]
        except Exception:
            continue
        if not hasattr(cache_dict, "values"):
            continue
        for compiled in cache_dict.values():
            metadata = getattr(compiled, "metadata", None)
            record = {
                "device_index": device_index,
                "name": getattr(compiled, "name", None),
                "hash": getattr(compiled, "hash", None),
                "arch": getattr(metadata, "arch", None),
                "backend": getattr(metadata, "backend_name", None),
                "n_regs": getattr(compiled, "n_regs", None),
                "n_spills": getattr(compiled, "n_spills", None),
            }
            records[str(record["hash"])] = record
    return [records[key] for key in sorted(records)]


def _triton_kernel_provenance() -> dict[str, Any]:
    """Return source and compiled-kernel identifiers for the fused restraint kernels."""
    source_path = SRC / "gallop" / "core" / "backends" / "restraints_triton_kernels.py"
    info: dict[str, Any] = {
        "module": "gallop.core.backends.restraints_triton_kernels",
        "source_sha256": _sha256_file(source_path),
        "kernels": {},
    }
    try:
        from gallop.core.backends import restraints_triton_kernels as rt
    except Exception as exc:
        info["import_error"] = f"{type(exc).__name__}: {exc}"
        return info
    try:
        from triton.runtime import driver

        info["triton_target"] = str(driver.active.get_current_target())
    except Exception as exc:
        info["triton_target_error"] = f"{type(exc).__name__}: {exc}"
    for label, attr in (
        ("forward", "_restraint_forward_kernel"),
        ("backward", "_restraint_backward_kernel"),
    ):
        jit_fn = getattr(rt, attr, None)
        if jit_fn is None:
            info["kernels"][label] = {"name": attr, "missing": True}
            continue
        fn = getattr(jit_fn, "fn", None)
        info["kernels"][label] = {
            "name": attr,
            "entry_point": getattr(fn, "__name__", None) if fn is not None else None,
            "module": getattr(jit_fn, "module", None),
            "jit_hash": getattr(jit_fn, "hash", None),
            "compiled": _compiled_kernel_records(jit_fn),
        }
    return info


def _n_atoms_asymmetric(structure: Crystal) -> int:
    """Return the asymmetric-unit atom count addressed by restraint indices."""
    if structure.ignore_H_atoms:
        return sum(len(zmat.atom_names_no_H) for zmat in structure.zmatrices)
    return sum(len(zmat.atom_names) for zmat in structure.zmatrices)


def _load_structure(restraint_counts: dict[str, int]) -> Crystal:
    """Load packaged Famotidine and add the requested distance, angle and torsion restraints."""
    structure = Crystal(name="Famotidine", ignore_H_atoms=True)
    structure.add_data(str(DATA / "Famotidine.sdi"), source="DASH")
    add_zmatrix(structure, str(DATA / "FOGVIG03_1.zmatrix"), verbose=False)
    structure.get_total_degrees_of_freedom(verbose=False)
    names = list(structure.zmatrices[0].atom_names_no_H)
    n_atoms = len(names)
    for index in range(restraint_counts["distance"]):
        atom1 = names[index % n_atoms]
        atom2 = names[(index * 7 + 3) % n_atoms]
        if atom1 == atom2:
            atom2 = names[(index + 1) % n_atoms]
        structure.add_restraint(
            {
                "type": "distance",
                "atom1": atom1,
                "atom2": atom2,
                "value": 2.5,
                "weight": 0.5,
            }
        )
    for index in range(restraint_counts["angle"]):
        indices = [(index * 3 + offset * 5) % n_atoms for offset in range(4)]
        if len(set(indices)) < 4:
            indices = [(index + offset) % n_atoms for offset in range(4)]
        structure.add_restraint(
            {
                "type": "angle",
                "atom1": names[indices[0]],
                "atom2": names[indices[1]],
                "atom3": names[indices[2]],
                "atom4": names[indices[3]],
                "value": 109.5,
                "weight": 0.25,
            }
        )
    for index in range(restraint_counts["torsion"]):
        indices = [(index * 4 + offset * 3) % n_atoms for offset in range(4)]
        if len(set(indices)) < 4:
            indices = [(index + offset) % n_atoms for offset in range(4)]
        structure.add_restraint(
            {
                "type": "torsion",
                "atom1": names[indices[0]],
                "atom2": names[indices[1]],
                "atom3": names[indices[2]],
                "atom4": names[indices[3]],
                "value": 60.0,
                "weight": 0.1,
            }
        )
    return structure


def _empty_inputs(inputs: restraints.RestraintInputs) -> restraints.RestraintInputs:
    """Return a well-shaped empty input container sharing an input container's lattice, device and dtype."""
    device = inputs.lattice_matrix.device
    dtype = inputs.lattice_matrix.dtype
    return restraints.RestraintInputs(
        lattice_matrix=inputs.lattice_matrix,
        active_types=frozenset(),
        distance_atoms=torch.empty((0, 2), dtype=torch.long, device=device),
        distances=torch.empty((0,), dtype=dtype, device=device),
        distance_weights=torch.empty((0,), dtype=dtype, device=device),
        angle_atoms=torch.empty((0, 4), dtype=torch.long, device=device),
        cos_angles=torch.empty((0,), dtype=dtype, device=device),
        angle_weights=torch.empty((0,), dtype=dtype, device=device),
        torsion_atoms=torch.empty((0, 4), dtype=torch.long, device=device),
        sin_torsions=torch.empty((0,), dtype=dtype, device=device),
        cos_torsions=torch.empty((0,), dtype=dtype, device=device),
        torsion_weights=torch.empty((0,), dtype=dtype, device=device),
    )


def _only_family(
    inputs: restraints.RestraintInputs, kind: restraints.RestraintType
) -> restraints.RestraintInputs:
    """Return an input container retaining only one restraint family."""
    device = inputs.lattice_matrix.device
    dtype = inputs.lattice_matrix.dtype
    empty_d_atoms = torch.empty((0, 2), dtype=torch.long, device=device)
    empty_d_values = torch.empty((0,), dtype=dtype, device=device)
    empty_a_atoms = torch.empty((0, 4), dtype=torch.long, device=device)
    empty_a_values = torch.empty((0,), dtype=dtype, device=device)
    empty_t_atoms = torch.empty((0, 4), dtype=torch.long, device=device)
    empty_t_values = torch.empty((0,), dtype=dtype, device=device)
    return restraints.RestraintInputs(
        lattice_matrix=inputs.lattice_matrix,
        active_types=frozenset({kind}),
        distance_atoms=(
            inputs.distance_atoms
            if kind is restraints.RestraintType.DISTANCE
            else empty_d_atoms
        ),
        distances=(
            inputs.distances
            if kind is restraints.RestraintType.DISTANCE
            else empty_d_values
        ),
        distance_weights=(
            inputs.distance_weights
            if kind is restraints.RestraintType.DISTANCE
            else empty_d_values
        ),
        angle_atoms=(
            inputs.angle_atoms
            if kind is restraints.RestraintType.ANGLE
            else empty_a_atoms
        ),
        cos_angles=(
            inputs.cos_angles
            if kind is restraints.RestraintType.ANGLE
            else empty_a_values
        ),
        angle_weights=(
            inputs.angle_weights
            if kind is restraints.RestraintType.ANGLE
            else empty_a_values
        ),
        torsion_atoms=(
            inputs.torsion_atoms
            if kind is restraints.RestraintType.TORSION
            else empty_t_atoms
        ),
        sin_torsions=(
            inputs.sin_torsions
            if kind is restraints.RestraintType.TORSION
            else empty_t_values
        ),
        cos_torsions=(
            inputs.cos_torsions
            if kind is restraints.RestraintType.TORSION
            else empty_t_values
        ),
        torsion_weights=(
            inputs.torsion_weights
            if kind is restraints.RestraintType.TORSION
            else empty_t_values
        ),
    )


def _fixed_dofs(structure: Crystal, n_samples: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate deterministic external and internal degrees of freedom for one run."""
    rng = np.random.default_rng(1234)
    external = rng.random(
        (n_samples, structure.total_external_degrees_of_freedom)
    ).astype(np.float32)
    n_pos = structure.total_position_degrees_of_freedom
    external[:, n_pos:] = rng.uniform(
        -1.0, 1.0, (n_samples, structure.total_rotation_degrees_of_freedom)
    ).astype(np.float32)
    internal = rng.uniform(
        -np.pi, np.pi, (n_samples, structure.total_internal_degrees_of_freedom)
    ).astype(np.float32)
    return external, internal


def _sync(device: torch.device) -> None:
    """Synchronise CUDA work when timing on a CUDA device."""
    if device.type == "cuda":
        torch.cuda.synchronize()


def _median_ms(
    fn: Callable[[], Any],
    device: torch.device,
    *,
    warmup: int,
    repeats: int,
    synchronise: bool = True,
) -> dict[str, float]:
    """Measure a callable on CUDA events or CPU wall time and return median/std ms."""
    for _ in range(warmup):
        fn()
    _sync(device)
    samples: list[float] = []
    if device.type == "cuda":
        events = [torch.cuda.Event(True) for _ in range(repeats * 2)]
        for index in range(repeats):
            events[2 * index].record()
            fn()
            events[2 * index + 1].record()
        torch.cuda.synchronize()
        samples = [
            float(events[2 * index].elapsed_time(events[2 * index + 1]))
            for index in range(repeats)
        ]
    else:
        for _ in range(repeats):
            start = time.perf_counter()
            fn()
            if synchronise:
                _sync(device)
            samples.append((time.perf_counter() - start) * 1e3)
    return {
        "median_ms": round(float(statistics.median(samples)), 4),
        "std_ms": round(float(statistics.pstdev(samples)), 4),
        "repeats": repeats,
    }


def _host_enqueue_ms(
    fn: Callable[[], Any],
    device: torch.device,
    *,
    warmup: int = 5,
    repeats: int = 20,
) -> float:
    """Measure median host-side enqueue time without waiting for device completion."""
    for _ in range(warmup):
        fn()
    _sync(device)
    samples: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1e3)
    _sync(device)
    return round(float(statistics.median(samples)), 4)


def _measure_penalty(
    coords: torch.Tensor,
    inputs: restraints.RestraintInputs,
    *,
    backend: str,
    coords_sample_major: bool = True,
    repeats: int,
    reps_warmup: int,
) -> dict[str, Any]:
    """Measure forward, forward+backward and host enqueue time for a penalty backend."""
    device = coords.device
    leaf = coords.detach().clone().requires_grad_(True)
    if coords_sample_major:
        leaf_input = leaf
    else:
        leaf_input = (
            coords.permute(1, 2, 0).contiguous().detach().clone().requires_grad_(True)
        )

    def forward() -> torch.Tensor:
        """Evaluate the penalty without building an autograd graph."""
        with torch.no_grad():
            return restraints.get_restraint_penalties(
                leaf_input,
                inputs,
                coords_sample_major=coords_sample_major,
                backend=backend,
            )

    def forward_backward() -> None:
        """Evaluate the penalty and backpropagate a scalar objective."""
        leaf_input.grad = None
        penalty = restraints.get_restraint_penalties(
            leaf_input,
            inputs,
            coords_sample_major=coords_sample_major,
            backend=backend,
        )
        penalty.sum().backward()

    forward_stats = _median_ms(forward, device, warmup=reps_warmup, repeats=repeats)
    fb_stats = _median_ms(forward_backward, device, warmup=reps_warmup, repeats=repeats)
    host_ms = _host_enqueue_ms(forward_backward, device)
    return {
        "forward": forward_stats,
        "forward_backward": fb_stats,
        "backward_derived_ms": round(
            max(fb_stats["median_ms"] - forward_stats["median_ms"], 0.0), 4
        ),
        "host_enqueue_ms": host_ms,
    }


def _error_metrics(new: torch.Tensor, reference: torch.Tensor) -> dict[str, float]:
    """Return max-abs error and both max|ref| and mean|ref| relative errors."""
    new64 = new.detach().to(torch.float64)
    ref64 = reference.detach().to(torch.float64)
    if new64.numel() == 0:
        return {
            "max_abs_error": 0.0,
            "max_abs_reference": 0.0,
            "mean_abs_reference": 0.0,
            "error_over_max_abs_reference": 0.0,
            "error_over_mean_abs_reference": 0.0,
        }
    max_abs_error = float((new64 - ref64).abs().max().item())
    max_abs_reference = float(ref64.abs().max().item())
    mean_abs_reference = float(ref64.abs().mean().item())
    return {
        "max_abs_error": round(max_abs_error, 12),
        "max_abs_reference": round(max_abs_reference, 12),
        "mean_abs_reference": round(mean_abs_reference, 12),
        "error_over_max_abs_reference": max_abs_error / max(max_abs_reference, 1e-30),
        "error_over_mean_abs_reference": max_abs_error / max(mean_abs_reference, 1e-30),
    }


def _measure_accuracy(
    coords: torch.Tensor, inputs: restraints.RestraintInputs
) -> dict[str, Any]:
    """Measure fused-vs-reference forward and weighted-gradient errors on CUDA."""
    n_samples = int(coords.shape[0])
    gradient_output = torch.linspace(-1.2, 0.9, steps=n_samples, device=coords.device)
    if n_samples > 0:
        gradient_output[0] = 0.0
    fused_leaf = coords.detach().clone().requires_grad_(True)
    reference_leaf = coords.detach().clone().requires_grad_(True)
    fused_penalty = restraints.get_restraint_penalties(
        fused_leaf, inputs, coords_sample_major=True, backend="fused"
    )
    reference_penalty = restraints.get_restraint_penalties(
        reference_leaf, inputs, coords_sample_major=True, backend="reference"
    )
    fused_grad = torch.autograd.grad(
        (fused_penalty * gradient_output).sum(), fused_leaf
    )[0]
    reference_grad = torch.autograd.grad(
        (reference_penalty * gradient_output).sum(), reference_leaf
    )[0]
    return {
        "gradient_output": (
            "non-uniform linspace(-1.2, 0.9) across samples with zero first entry"
        ),
        "forward": _error_metrics(fused_penalty, reference_penalty),
        "weighted_gradient": _error_metrics(fused_grad, reference_grad),
    }


def _measure_layout_conversion(
    coords: torch.Tensor, device: torch.device, repeats: int
) -> dict[str, float]:
    """Measure sample-major to atom-major and reverse contiguous conversions."""
    to_atom = _median_ms(
        lambda: coords.permute(1, 2, 0).contiguous(),
        device,
        warmup=5,
        repeats=repeats,
    )
    atom_coords = coords.permute(1, 2, 0).contiguous()
    to_sample = _median_ms(
        lambda: atom_coords.permute(2, 0, 1).contiguous(),
        device,
        warmup=5,
        repeats=repeats,
    )
    return {
        "sample_to_atom_major_ms": to_atom["median_ms"],
        "atom_to_sample_major_ms": to_sample["median_ms"],
    }


def _measure_full_iteration(
    tensors: chisqd_inputs.ChisqdInputs,
    inputs: restraints.RestraintInputs,
    device: torch.device,
    *,
    restraint_backend: str | None,
) -> dict[str, Any]:
    """Measure full geometry, intensity, chi-squared and restraint forward/backward time."""
    geometry_backend = "reference" if device.type == "cpu" else "fused"
    intensity_backend = "reference" if device.type == "cpu" else "fused"

    def call() -> None:
        """Run one full forward and backward pass."""
        tensors.external.grad = None
        tensors.internal.grad = None
        asymmetric = geometry.asymmetric_coords(
            tensors, atom_major=True, backend=geometry_backend
        )
        calculated = intensities.calculate_intensities(
            tensors,
            asymmetric,
            coords_sample_major=False,
            backend=intensity_backend,
        )
        chisqd = chisqd_core.calc_int_chisqd(
            calculated,
            inverse_covariance_matrix=tensors.inv_cov,
            observed_intensities=tensors.observed,
            chisqd_scale_sum_1_1=tensors.chisqd_scale_sum_1_1,
        )
        if restraint_backend is None:
            (chisqd).sum().backward()
            return
        penalty = restraints.get_restraint_penalties(
            asymmetric,
            inputs,
            coords_sample_major=False,
            backend=restraint_backend,
        )
        weighted = chisqd.detach() * penalty
        (chisqd + weighted).sum().backward()

    return _median_ms(call, device, warmup=2, repeats=3 if device.type == "cpu" else 20)


def _measure_loop(
    structure: Crystal,
    inputs: restraints.RestraintInputs,
    external: np.ndarray,
    internal: np.ndarray,
    device: torch.device,
    *,
    restraint_backend: str | None,
    sync_every: bool,
    iterations: int,
) -> float:
    """Measure wall-clock ms per iteration of a local-optimiser-like loop."""
    tensors = chisqd_inputs.build_chisqd_inputs(
        structure,
        external=external,
        internal=internal,
        device=device,
        dtype=torch.float32,
        verbose=False,
        requires_grad=True,
    )
    geometry_backend = "reference" if device.type == "cpu" else "fused"
    intensity_backend = "reference" if device.type == "cpu" else "fused"
    optimizer = torch.optim.Adam([tensors.external, tensors.internal], lr=0.02)
    for _ in range(5 if device.type == "cuda" else 1):
        optimizer.zero_grad()
        asymmetric = geometry.asymmetric_coords(
            tensors, atom_major=True, backend=geometry_backend
        )
        calculated = intensities.calculate_intensities(
            tensors,
            asymmetric,
            coords_sample_major=False,
            backend=intensity_backend,
        )
        chisqd = chisqd_core.calc_int_chisqd(
            calculated,
            inverse_covariance_matrix=tensors.inv_cov,
            observed_intensities=tensors.observed,
            chisqd_scale_sum_1_1=tensors.chisqd_scale_sum_1_1,
        )
        if restraint_backend is None:
            chisqd.sum().backward()
        else:
            penalty = restraints.get_restraint_penalties(
                asymmetric,
                inputs,
                coords_sample_major=False,
                backend=restraint_backend,
            )
            (chisqd + chisqd.detach() * penalty).sum().backward()
        optimizer.step()
    _sync(device)
    start = time.perf_counter()
    for _ in range(iterations):
        optimizer.zero_grad()
        asymmetric = geometry.asymmetric_coords(
            tensors, atom_major=True, backend=geometry_backend
        )
        calculated = intensities.calculate_intensities(
            tensors,
            asymmetric,
            coords_sample_major=False,
            backend=intensity_backend,
        )
        chisqd = chisqd_core.calc_int_chisqd(
            calculated,
            inverse_covariance_matrix=tensors.inv_cov,
            observed_intensities=tensors.observed,
            chisqd_scale_sum_1_1=tensors.chisqd_scale_sum_1_1,
        )
        if restraint_backend is None:
            chisqd.sum().backward()
        else:
            penalty = restraints.get_restraint_penalties(
                asymmetric,
                inputs,
                coords_sample_major=False,
                backend=restraint_backend,
            )
            (chisqd + chisqd.detach() * penalty).sum().backward()
        if sync_every:
            float(torch.min(chisqd).item())
        optimizer.step()
    _sync(device)
    return round((time.perf_counter() - start) / iterations * 1e3, 3)


def _profile_device(
    structure: Crystal,
    device: torch.device,
    n_samples: int,
    repeats: int,
) -> dict[str, Any]:
    """Profile setup, penalty paths and iteration context on one device."""
    dtype = torch.float32
    external, internal = _fixed_dofs(structure, n_samples)
    tensors = chisqd_inputs.build_chisqd_inputs(
        structure,
        external=external,
        internal=internal,
        device=device,
        dtype=dtype,
        verbose=False,
        requires_grad=True,
    )
    with torch.no_grad():
        asymmetric = geometry.asymmetric_coords(
            tensors,
            atom_major=True,
            backend="reference" if device.type == "cpu" else "fused",
        )
    coords = asymmetric.permute(2, 0, 1).contiguous().detach()
    inputs = chisqd_inputs.get_restraint_tensors(structure, dtype, device)
    empty_inputs = _empty_inputs(inputs)
    accuracy = _measure_accuracy(coords, inputs) if device.type == "cuda" else None

    setup_samples = []
    for _ in range(10):
        start = time.perf_counter()
        chisqd_inputs.get_restraint_tensors(structure, dtype, device)
        _sync(device)
        setup_samples.append((time.perf_counter() - start) * 1e3)

    empty_leaf = coords.clone().requires_grad_(True)
    empty_ms = _median_ms(
        lambda: restraints.get_restraint_penalties(
            empty_leaf, empty_inputs, backend="reference"
        ),
        device,
        warmup=5,
        repeats=min(repeats, 20),
    )
    reference = _measure_penalty(
        coords,
        inputs,
        backend="reference",
        repeats=repeats,
        reps_warmup=5,
    )
    fused: dict[str, Any] | None = None
    fused_atom_major: dict[str, Any] | None = None
    if device.type == "cuda":
        fused = _measure_penalty(
            coords, inputs, backend="fused", repeats=repeats, reps_warmup=5
        )
        fused_atom_major = _measure_penalty(
            coords,
            inputs,
            backend="fused",
            coords_sample_major=False,
            repeats=repeats,
            reps_warmup=5,
        )

    components: dict[str, Any] = {}
    family_inputs = {
        "distance": _only_family(inputs, restraints.RestraintType.DISTANCE),
        "angle": _only_family(inputs, restraints.RestraintType.ANGLE),
        "torsion": _only_family(inputs, restraints.RestraintType.TORSION),
    }
    for name, family_inputs in family_inputs.items():
        components[name] = _measure_penalty(
            coords,
            family_inputs,
            backend="reference",
            repeats=min(repeats, 20),
            reps_warmup=5,
        )
    cartesian_ms = _median_ms(
        lambda: coords @ inputs.lattice_matrix,
        device,
        warmup=5,
        repeats=min(repeats, 20),
    )
    layout = _measure_layout_conversion(coords, device, repeats=min(repeats, 20))

    iteration = {
        "no_restraints": _measure_full_iteration(
            tensors, inputs, device, restraint_backend=None
        ),
        "reference_restraints": _measure_full_iteration(
            tensors, inputs, device, restraint_backend="reference"
        ),
    }
    if device.type == "cuda":
        iteration["fused_restraints"] = _measure_full_iteration(
            tensors, inputs, device, restraint_backend="fused"
        )
    loop_iterations = 3 if device.type == "cpu" else 20
    loop_reference = _measure_loop(
        structure,
        inputs,
        external,
        internal,
        device,
        restraint_backend="reference",
        sync_every=True,
        iterations=loop_iterations,
    )
    loop_fused: float | None = None
    loop_no_sync: float | None = None
    if device.type == "cuda":
        loop_fused = _measure_loop(
            structure,
            inputs,
            external,
            internal,
            device,
            restraint_backend="fused",
            sync_every=True,
            iterations=loop_iterations,
        )
        loop_no_sync = _measure_loop(
            structure,
            inputs,
            external,
            internal,
            device,
            restraint_backend="fused",
            sync_every=False,
            iterations=loop_iterations,
        )

    return {
        "n_samples": n_samples,
        "setup_once_ms": {
            "median_ms": round(float(statistics.median(setup_samples)), 4),
            "std_ms": round(float(statistics.pstdev(setup_samples)), 4),
        },
        "empty_fast_path": empty_ms,
        "reference_penalty": reference,
        "fused_penalty": fused,
        "fused_penalty_atom_major": fused_atom_major,
        "fused_vs_reference_accuracy": accuracy,
        "reference_components_forward": {
            "cartesian_conversion": cartesian_ms,
            "distance": components["distance"]["forward"],
            "angle": components["angle"]["forward"],
            "torsion": components["torsion"]["forward"],
        },
        "reference_components_forward_backward": {
            name: values["forward_backward"]["median_ms"]
            for name, values in components.items()
        },
        "layout_conversion": layout,
        "iteration_full_forward_backward": iteration,
        "iteration_loop_ms_per_iteration": {
            "reference_restraints_with_sync": loop_reference,
            "fused_restraints_with_sync": loop_fused,
            "fused_restraints_no_sync": loop_no_sync,
        },
    }


def _loop_saving(
    device_data: dict[str, Any],
) -> tuple[float, float] | None:
    """Return (saving_ms, saving_percent) for the fused loop, or None without CUDA data."""
    loop = device_data.get("iteration_loop_ms_per_iteration", {})
    reference = loop.get("reference_restraints_with_sync")
    fused = loop.get("fused_restraints_with_sync")
    if reference is None or fused is None:
        return None
    reference_ms = float(reference)
    fused_ms = float(fused)
    saving_ms = reference_ms - fused_ms
    saving_percent = saving_ms / reference_ms * 100.0 if reference_ms > 0 else 0.0
    return saving_ms, saving_percent


def _decision_report(workloads: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Build the written go/no-go decision from explicit documented thresholds."""
    thresholds = DECISION_THRESHOLDS
    high_cuda = workloads.get("high", {}).get("devices", {}).get("cuda")
    if high_cuda is None:
        return {
            "fused_triton_restraint_kernel": "not evaluated",
            "thresholds": thresholds,
            "checks": {},
            "failed_checks": [],
            "rationale": "CUDA device unavailable; CPU profiling only.",
        }
    reference_ms = float(
        high_cuda["reference_penalty"]["forward_backward"]["median_ms"]
    )
    fused_ms = float(high_cuda["fused_penalty"]["forward_backward"]["median_ms"])
    speedup = reference_ms / fused_ms if fused_ms > 0 else float("inf")
    high_saving = _loop_saving(high_cuda)
    if high_saving is None:
        return {
            "fused_triton_restraint_kernel": "no-go",
            "thresholds": thresholds,
            "checks": {},
            "failed_checks": ["missing_high_count_loop_measurements"],
            "rationale": "Fused loop timing is missing from the high-count workload.",
        }
    saving_ms, saving_percent = high_saving
    accuracy = high_cuda.get("fused_vs_reference_accuracy") or {}
    forward_errors = accuracy.get("forward", {})
    gradient_errors = accuracy.get("weighted_gradient", {})
    low_cuda = workloads.get("low", {}).get("devices", {}).get("cuda")
    low_saving = _loop_saving(low_cuda) if low_cuda is not None else None
    low_saving_percent = None if low_saving is None else low_saving[1]
    low_saving_ms = None if low_saving is None else low_saving[0]

    checks = {
        "penalty_forward_backward_speedup": (
            speedup >= thresholds["min_penalty_forward_backward_speedup"]
        ),
        "high_count_loop_saving_ms": (
            saving_ms >= thresholds["min_high_count_loop_saving_ms"]
        ),
        "high_count_loop_saving_percent": (
            saving_percent >= thresholds["min_high_count_loop_saving_percent"]
        ),
        "forward_error_over_max_ref": (
            float(forward_errors.get("error_over_max_abs_reference", float("inf")))
            <= thresholds["max_forward_error_over_max_ref"]
        ),
        "forward_error_over_mean_ref": (
            float(forward_errors.get("error_over_mean_abs_reference", float("inf")))
            <= thresholds["max_forward_error_over_mean_ref"]
        ),
        "gradient_error_over_max_ref": (
            float(gradient_errors.get("error_over_max_abs_reference", float("inf")))
            <= thresholds["max_gradient_error_over_max_ref"]
        ),
        "gradient_error_over_mean_ref": (
            float(gradient_errors.get("error_over_mean_abs_reference", float("inf")))
            <= thresholds["max_gradient_error_over_mean_ref"]
        ),
        "low_count_loop_saving_percent": (
            low_saving_percent is not None
            and low_saving_percent >= thresholds["min_low_count_loop_saving_percent"]
        ),
    }
    failed_checks = [name for name, passed in checks.items() if not passed]
    adopted = not failed_checks
    if adopted:
        rationale = (
            "Fused restraint penalty and end-to-end loop savings meet the "
            "documented materiality thresholds, fused-vs-reference forward and "
            "weighted-gradient errors are within the oracle tolerance, and the "
            "low-count sensitivity arm does not regress; the eager reference "
            "path remains the CPU/oracle path."
        )
    else:
        rationale = (
            "Failed documented go/no-go checks: "
            + ", ".join(failed_checks)
            + "; do not adopt the fused restraint kernel on these measurements."
        )
    return {
        "fused_triton_restraint_kernel": "adopted" if adopted else "no-go",
        "thresholds": thresholds,
        "accuracy_threshold_workload": "high",
        "checks": checks,
        "failed_checks": failed_checks,
        "restraint_forward_backward_speedup": round(speedup, 2),
        "iteration_saving_ms": round(saving_ms, 3),
        "iteration_saving_percent": round(saving_percent, 2),
        "low_count_iteration_saving_ms": (
            None if low_saving_ms is None else round(low_saving_ms, 3)
        ),
        "low_count_iteration_saving_percent": (
            None if low_saving_percent is None else round(low_saving_percent, 2)
        ),
        "rationale": rationale,
    }


def _parse_args() -> argparse.Namespace:
    """Parse command-line options for the profiling tool."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-samples", type=int, default=10000)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    """Run CPU and CUDA profiles for both workloads and write the JSON report."""
    args = _parse_args()
    provenance = _git_provenance()
    workloads: dict[str, dict[str, Any]] = {}
    for arm_name, counts in RESTRAINT_ARM_COUNTS.items():
        structure = _load_structure(counts)
        devices: dict[str, dict[str, Any]] = {
            "cpu": _profile_device(structure, torch.device("cpu"), args.n_samples, 5),
        }
        if torch.cuda.is_available():
            devices["cuda"] = _profile_device(
                structure, torch.device("cuda"), args.n_samples, args.repeats
            )
        workloads[arm_name] = {
            "description": ARM_DESCRIPTIONS[arm_name],
            "restraint_counts": counts,
            "n_atoms_asymmetric": _n_atoms_asymmetric(structure),
            "devices": devices,
        }
    decision = _decision_report(workloads)
    cuda_device: dict[str, Any] | None = None
    if torch.cuda.is_available():
        capability = torch.cuda.get_device_capability(0)
        cuda_device = {
            "name": torch.cuda.get_device_name(0),
            "capability": f"sm{capability[0]}{capability[1]}",
        }
    report = {
        "measurement": "restraint_pipeline_cost_breakdown",
        "dataset": "Famotidine",
        "primary_workload": "high",
        "sensitivity_workload": "low",
        "dtype": "float32",
        "n_atoms_asymmetric": workloads["high"]["n_atoms_asymmetric"],
        "git_sha": provenance["git_sha"],
        "git_dirty": provenance["git_dirty"],
        "git_status": provenance["git_status"],
        "git_diff_sha256": provenance["git_diff_sha256"],
        "python": platform.python_version(),
        "torch": torch.__version__,
        "triton": _version("triton"),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device": cuda_device,
        "triton_kernels": _triton_kernel_provenance(),
        "decision_thresholds": {
            "values": DECISION_THRESHOLDS,
            "descriptions": DECISION_THRESHOLD_DESCRIPTIONS,
        },
        "workloads": workloads,
        "decision": decision,
        "notes": (
            "Restraint inputs are a frozen input container built once per run, so the "
            "per-iteration dictionary/tensor setup cost is zero. The eager "
            "reference path remains the CPU and oracle path; the fused Triton "
            "kernels are selected only when the CUDA float32 capability predicate "
            "holds. Atom-major coordinates flow directly from the fused chain "
            "into the fused restraint kernel, avoiding layout conversion at "
            "restraint consumption. The decision is derived in code from "
            "decision_thresholds: accuracy floors are evaluated on the "
            "high-count realistic workload, while the low-count sensitivity arm "
            "gates only end-to-end loop non-regression because its small "
            "mean|reference| penalty denominator amplifies fixed float32 "
            "absolute error in mean-denominated relative error."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))
    for arm_name, arm_data in workloads.items():
        print(f"\nworkload={arm_name} ({arm_data['description']})")
        for device_name, device_data in arm_data["devices"].items():
            print(f" {device_name}: n_samples={device_data['n_samples']}")
            print(
                "  setup once ms:",
                device_data["setup_once_ms"]["median_ms"],
                "empty fast path ms:",
                device_data["empty_fast_path"]["median_ms"],
            )
            print(
                "  reference fwd/fb ms:",
                device_data["reference_penalty"]["forward"]["median_ms"],
                device_data["reference_penalty"]["forward_backward"]["median_ms"],
            )
            if device_data["fused_penalty"] is not None:
                print(
                    "  fused fwd/fb ms:",
                    device_data["fused_penalty"]["forward"]["median_ms"],
                    device_data["fused_penalty"]["forward_backward"]["median_ms"],
                )
            print(
                "  full fwd+bwd ms:",
                {
                    key: value["median_ms"]
                    for key, value in device_data[
                        "iteration_full_forward_backward"
                    ].items()
                },
            )
            print(
                "  loop ms/iter:",
                device_data["iteration_loop_ms_per_iteration"],
            )
            accuracy = device_data.get("fused_vs_reference_accuracy")
            if accuracy is not None:
                print(
                    "  fused-vs-ref rel errors:",
                    {
                        "forward_max": accuracy["forward"][
                            "error_over_max_abs_reference"
                        ],
                        "forward_mean": accuracy["forward"][
                            "error_over_mean_abs_reference"
                        ],
                        "grad_max": accuracy["weighted_gradient"][
                            "error_over_max_abs_reference"
                        ],
                        "grad_mean": accuracy["weighted_gradient"][
                            "error_over_mean_abs_reference"
                        ],
                    },
                )
    if decision["fused_triton_restraint_kernel"] == "no-go":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
