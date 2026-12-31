#!/usr/bin/env python3
"""Benchmark Triton block-size candidates on repository-owned GALLOP examples.

The tool loads the shipped Famotidine and Verapamil examples, adds a small
representative set of distance, angle and torsion restraints, builds real CUDA
run inputs and calls :func:`gallop.core.backends.triton_tuning.tune_triton_kernels`
for the geometry/ZM, restraint and fast/accurate intensity families. Output is
a summary table or, with ``--json``, a summary JSON document printed to stdout
only; no timing files are written.

Usage:
    .venv/bin/python tests/tools/triton_block_bench.py --n-samples 512
    .venv/bin/python tests/tools/triton_block_bench.py --dataset verap --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SRC = REPO / "src"
for _path in (REPO, SRC):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from gallop.core import backends, chisqd_inputs  # noqa: E402
from gallop.core.backends import triton_tuning  # noqa: E402
from gallop.core.crystal import Crystal  # noqa: E402
from gallop.core.restraints import RestraintInputs  # noqa: E402
from gallop.io.zmatrix import add_zmatrix  # noqa: E402

DATASETS: dict[str, tuple[str, str, list[str]]] = {
    "fam": (
        "Famotidine",
        "src/gallop/example_data/Famotidine.sdi",
        ["src/gallop/example_data/FOGVIG03_1.zmatrix"],
    ),
    "verap": (
        "Verapamil",
        "src/gallop/example_data/Verap.sdi",
        [
            "src/gallop/example_data/CURHOM_1.zmatrix",
            "src/gallop/example_data/CURHOM_2_13_tors.zmatrix",
        ],
    ),
}


def _pick_atoms(n_atoms: int, seed: int, count: int) -> list[int]:
    """Return ``count`` distinct atom indices starting from a deterministic seed."""
    indices: list[int] = []
    candidate = seed % n_atoms
    stride = count + 1
    while len(indices) < count:
        if candidate not in indices:
            indices.append(candidate)
        candidate = (candidate + stride) % n_atoms
    return indices


def _add_sample_restraints(structure: Crystal) -> None:
    """Add a small mixed restraint set when the structure has enough atom labels."""
    names = [
        name for zmatrix in structure.zmatrices for name in zmatrix.atom_names_no_H
    ]
    n_atoms = len(names)
    if n_atoms < 4:
        return
    for index in range(4):
        atom1, atom2 = _pick_atoms(n_atoms, index, 2)
        structure.add_restraint(
            {
                "type": "distance",
                "atom1": names[atom1],
                "atom2": names[atom2],
                "value": 2.5,
                "weight": 0.5,
            }
        )
    for index in range(4):
        indices = _pick_atoms(n_atoms, index * 3, 4)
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
    for index in range(3):
        indices = _pick_atoms(n_atoms, index * 5 + 1, 4)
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


def _load_case(
    key: str, n_samples: int, *, include_restraints: bool
) -> tuple[Crystal, chisqd_inputs.ChisqdInputs, RestraintInputs | None]:
    """Load one repository-owned example and build CUDA inputs and restraints."""
    _name, sdi, zmatrices = DATASETS[key]
    structure = Crystal(name=f"{key}_triton_tuning", ignore_H_atoms=True)
    structure.add_data(str(REPO / sdi), source="DASH")
    for zmatrix in zmatrices:
        add_zmatrix(structure, str(REPO / zmatrix), verbose=False)
    if include_restraints:
        _add_sample_restraints(structure)
    structure.get_total_degrees_of_freedom(verbose=False)
    device = torch.device("cuda")
    inputs = chisqd_inputs.build_chisqd_inputs(
        structure,
        n_samples=n_samples,
        device=device,
        dtype=torch.float32,
        verbose=False,
        requires_grad=False,
    )
    restraint_inputs = (
        chisqd_inputs.get_restraint_tensors(structure, torch.float32, device)
        if include_restraints and _has_restraints(structure)
        else None
    )
    return structure, inputs, restraint_inputs


def _has_restraints(structure: Crystal) -> bool:
    """Return whether the structure carries any active restraint rows."""
    return bool(
        structure.distance_restraints
        or structure.angle_restraints
        or structure.torsion_restraints
    )


def _default_block_map(family: str) -> dict[str, int]:
    """Return the tested default block map for one kernel family."""
    if family == triton_tuning.INTENSITY_FAST_TRIG_FAMILY:
        return dict(
            zip(
                triton_tuning.INTENSITY_BLOCK_SIZE_NAMES,
                triton_tuning.default_intensity_blocks(True),
                strict=True,
            )
        )
    if family == triton_tuning.INTENSITY_ACCURATE_TRIG_FAMILY:
        return dict(
            zip(
                triton_tuning.INTENSITY_BLOCK_SIZE_NAMES,
                triton_tuning.default_intensity_blocks(False),
                strict=True,
            )
        )
    return {"triton_block_s": triton_tuning.DEFAULT_SAMPLE_BLOCK_S}


def _default_measurement(result: Any, default_map: dict[str, int]) -> Any:
    """Return the measurement matching the tested default block candidate."""
    if len(default_map) == 1:
        default_id = default_map["triton_block_s"]
    else:
        blocks = tuple(
            default_map[name] for name in triton_tuning.INTENSITY_BLOCK_SIZE_NAMES
        )
        default_id = triton_tuning.encode_intensity_blocks(blocks)
    for measurement in result.measurements:
        if measurement.candidate == default_id:
            return measurement
    return None


def _summarise_result(
    dataset_key: str,
    n_samples: int,
    family: str,
    result: Any,
) -> dict[str, Any]:
    """Build one summary-only row for a family tuning result."""
    default_map = _default_block_map(family)
    default_measurement = _default_measurement(result, default_map)
    selected_measurement = result.selected_measurement
    default_step = (
        None
        if default_measurement is None or not default_measurement.succeeded
        else default_measurement.step_time_seconds
    )
    selected_step = (
        None if selected_measurement is None else selected_measurement.step_time_seconds
    )
    speedup = (
        default_step / selected_step
        if default_step is not None
        and selected_step is not None
        and selected_step > 0.0
        else None
    )
    failed = sum(1 for item in result.measurements if not item.succeeded)
    return {
        "dataset": dataset_key,
        "samples": n_samples,
        "family": family,
        "selected": dict(result.block_sizes),
        "default": default_map,
        "selected_step_ms": (
            None if selected_step is None else round(selected_step * 1000.0, 4)
        ),
        "default_step_ms": (
            None if default_step is None else round(default_step * 1000.0, 4)
        ),
        "speedup_vs_default": None if speedup is None else round(speedup, 4),
        "source": result.provenance.source.value,
        "candidates": len(result.measurements),
        "failed_candidates": failed,
    }


def _print_table(rows: list[dict[str, Any]], device_name: str) -> None:
    """Print summary rows as an aligned text table."""
    print(f"device={device_name}")
    header = (
        f"{'dataset':<8}{'family':<25}{'source':<10}"
        f"{'default_ms':>11}{'selected_ms':>12}{'speedup':>9}"
        f"  selected_blocks / default_blocks"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        default_ms = (
            "n/a" if row["default_step_ms"] is None else f"{row['default_step_ms']:.4f}"
        )
        selected_ms = (
            "n/a"
            if row["selected_step_ms"] is None
            else f"{row['selected_step_ms']:.4f}"
        )
        speedup = (
            "n/a"
            if row["speedup_vs_default"] is None
            else f"{row['speedup_vs_default']:.3f}x"
        )
        selected = ",".join(str(value) for value in row["selected"].values())
        default = ",".join(str(value) for value in row["default"].values())
        print(
            f"{row['dataset']:<8}{row['family']:<25}{row['source']:<10}"
            f"{default_ms:>11}{selected_ms:>12}{speedup:>9}"
            f"  {selected} / {default}"
        )


def main() -> None:
    """Parse arguments, run the bounded benchmark and print the summary."""
    parser = argparse.ArgumentParser(
        description="Benchmark Triton block candidates on repository-owned examples."
    )
    parser.add_argument(
        "--dataset",
        choices=("fam", "verap", "all"),
        default="all",
        help="Repository-owned example to benchmark (default: all).",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=512,
        help="Particle/sample count for the probe inputs (default: 512).",
    )
    parser.add_argument(
        "--fast-trig",
        choices=("fast", "accurate", "both"),
        default="both",
        help="Intensity trig path(s) to tune (default: both).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="Untimed warm-up calls per candidate (default: 1).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Timed repeats per candidate (default: 3).",
    )
    parser.add_argument(
        "--candidate-timeout",
        type=float,
        default=60.0,
        help="Per-candidate timeout in seconds (default: 60).",
    )
    parser.add_argument(
        "--time-budget",
        type=float,
        default=600.0,
        help="Family probe time budget in seconds (default: 600).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional persistent tuning cache directory; no cache is used by default.",
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Ignore cached entries and run fresh probes.",
    )
    parser.add_argument(
        "--no-restraints",
        action="store_true",
        help="Skip the restraint family probe.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print summary JSON instead of a text table.",
    )
    args = parser.parse_args()
    if args.n_samples <= 0:
        parser.error("--n-samples must be positive")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA device is required for Triton block benchmarking")
    if not backends.triton_available():
        raise SystemExit("Triton package is required for Triton block benchmarking")
    if args.fast_trig == "fast":
        modes = (True,)
    elif args.fast_trig == "accurate":
        modes = (False,)
    else:
        modes = (True, False)
    dataset_keys = ("fam", "verap") if args.dataset == "all" else (args.dataset,)
    policy = triton_tuning.TritonProbePolicy(
        warmup=args.warmup,
        repeats=args.repeats,
        candidate_timeout_seconds=args.candidate_timeout,
        probe_time_budget_seconds=args.time_budget,
    )
    rows: list[dict[str, Any]] = []
    for key in dataset_keys:
        _structure, inputs, restraint_inputs = _load_case(
            key,
            args.n_samples,
            include_restraints=not args.no_restraints,
        )
        results = triton_tuning.tune_triton_kernels(
            inputs,
            restraint_inputs=restraint_inputs,
            fast_trig_modes=modes,
            cache_dir=args.cache_dir,
            force_refresh=args.force_refresh,
            policy=policy,
        )
        for family, result in results.items():
            rows.append(_summarise_result(key, args.n_samples, family, result))
    device_name = triton_tuning.detect_triton_device_info().name
    if args.json:
        print(
            json.dumps(
                {
                    "device": device_name,
                    "rows": rows,
                },
                indent=2,
                sort_keys=True,
            )
        )
    else:
        _print_table(rows, device_name)


if __name__ == "__main__":
    main()
