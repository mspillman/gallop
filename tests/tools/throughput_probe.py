#!/usr/bin/env python3
"""Standalone particle-count throughput probe for repository-owned examples.

Usage:
    .venv/bin/python tests/tools/throughput_probe.py --dataset famotidine \
        --candidates 10000,20000 --warmup-steps 1 --timed-steps 3

The tool loads the repository-owned Famotidine or Verapamil example through
the real GALLOP parser, runs the production particle-throughput probe on the
available single CUDA device, and prints a compact summary table or JSON
document. It never writes timing artifacts unless ``--output`` is passed and
never requires external/local-only datasets.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
_SRC = _REPO / "src"
for _entry in (_REPO, _SRC):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import torch  # noqa: E402
from tool_data import repo_path  # noqa: E402

import gallop  # noqa: E402
from gallop.api.particle_tuning import (  # noqa: E402
    DEFAULT_PROBE_MIN_CANDIDATES,
    DEFAULT_PROBE_PLATEAU_CONFIRMATIONS,
    DEFAULT_PROBE_PLATEAU_GAIN,
    DEFAULT_PROBE_TIMED_STEPS,
    DEFAULT_PROBE_WARMUP_STEPS,
    ParticleTuningValidationError,
    tune_particle_count,
)
from gallop.core.crystal import Crystal  # noqa: E402
from gallop.core.device import resolve_device  # noqa: E402
from gallop.io.zmatrix import add_zmatrix  # noqa: E402
from gallop.optim.settings import Settings  # noqa: E402
from gallop.tuning import ParticleTuningResult  # noqa: E402

DATASETS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "famotidine": (
        "Famotidine",
        "Famotidine.sdi",
        ("FOGVIG03_1.zmatrix",),
    ),
    "verapamil": (
        "Verapamil",
        "Verap.sdi",
        ("CURHOM_1.zmatrix", "CURHOM_2_13_tors.zmatrix"),
    ),
}
LOSS_CHOICES = ("sum", "sse", "xlogx", "log_sum", "log_mean")


def _parse_args() -> argparse.Namespace:
    """Parse command-line options for a bounded throughput probe."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="famotidine")
    parser.add_argument(
        "--candidates",
        default=None,
        help="comma-separated explicit total particle counts; omit to generate a log-spaced set",
    )
    parser.add_argument(
        "--n-swarms",
        type=int,
        default=10,
        help="manual/fallback number of PSO swarms; auto ignores it for the grid, cache key and selection",
    )
    parser.add_argument(
        "--swarm-size",
        type=int,
        default=1000,
        help="fixed particles per swarm kept constant during auto selection",
    )
    parser.add_argument(
        "--max-particles",
        type=int,
        default=20000,
        help="user particle cap for generated or explicit candidates; 0 means no cap",
    )
    parser.add_argument("--warmup-steps", type=int, default=DEFAULT_PROBE_WARMUP_STEPS)
    parser.add_argument("--timed-steps", type=int, default=DEFAULT_PROBE_TIMED_STEPS)
    parser.add_argument("--probe-seconds", type=float, default=30.0)
    parser.add_argument("--memory-fraction", type=float, default=0.8)
    parser.add_argument(
        "--plateau-gain", type=float, default=DEFAULT_PROBE_PLATEAU_GAIN
    )
    parser.add_argument(
        "--plateau-confirmations",
        type=int,
        default=DEFAULT_PROBE_PLATEAU_CONFIRMATIONS,
    )
    parser.add_argument(
        "--min-candidates", type=int, default=DEFAULT_PROBE_MIN_CANDIDATES
    )
    parser.add_argument("--n-reflections", type=int, default=None)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--backend",
        choices=("auto", "reference", "fused", "compile"),
        default="auto",
    )
    parser.add_argument("--triton-block-s", type=int, default=128)
    parser.add_argument(
        "--no-compile",
        action="store_false",
        dest="allow_compile",
        help="disable torch.compile for the compile intensity tier",
    )
    parser.add_argument(
        "--compile-mode",
        choices=("default", "reduce-overhead"),
        default="default",
    )
    parser.add_argument("--loss", choices=LOSS_CHOICES, default="sum")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--force-refresh", action="store_true")
    parser.add_argument("--format", choices=("table", "json"), default="table")
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def _parse_candidates(value: str | None) -> tuple[int, ...] | None:
    """Parse a comma-separated candidate list into sorted unique positive integers."""
    if value is None:
        return None
    parts = [part.strip() for part in value.split(",") if part.strip()]
    if not parts:
        raise ValueError("--candidates must contain at least one positive integer")
    parsed = sorted({int(part) for part in parts})
    if any(candidate <= 0 for candidate in parsed):
        raise ValueError("--candidates values must be positive integers")
    return tuple(parsed)


def _load_structure(dataset: str) -> Crystal:
    """Load one repository-owned example structure with its Z-matrices."""
    name, sdi, zmatrices = DATASETS[dataset]
    sdi_path = repo_path(f"src/gallop/example_data/{sdi}")
    if not sdi_path.is_file():
        raise SystemExit(f"missing repository example data: {sdi_path}")
    structure = Crystal(name=name, ignore_H_atoms=True)
    structure.add_data(str(sdi_path), source="DASH")
    for zmatrix in zmatrices:
        zmatrix_path = repo_path(f"src/gallop/example_data/{zmatrix}")
        if not zmatrix_path.is_file():
            raise SystemExit(f"missing repository example Z-matrix: {zmatrix_path}")
        add_zmatrix(structure, str(zmatrix_path), verbose=False)
    structure.get_total_degrees_of_freedom(verbose=False)
    return structure


def _build_settings(args: argparse.Namespace) -> Settings:
    """Build frozen optimiser settings from parsed command-line arguments."""
    return Settings(
        device=args.device,
        backend=args.backend,
        triton_block_s=args.triton_block_s,
        allow_compile=args.allow_compile,
        compile_mode=args.compile_mode,
        loss=args.loss,
        n_swarms=args.n_swarms,
        swarm_size=args.swarm_size,
        particle_count_mode="auto_throughput",
        auto_max_particles=args.max_particles,
        auto_memory_fraction=args.memory_fraction,
        auto_probe_seconds=args.probe_seconds,
    )


def _device_summary(requested_device: str = "auto") -> dict[str, Any]:
    """Return a compact summary of the device actually used by the probe.

    Resolves the same requested device string as the tuner so ``--device
    cuda:1`` reports GPU 1 rather than always reporting the first device.
    """
    if not torch.cuda.is_available():
        return {"device": "cpu", "name": None, "compute_capability": None}
    try:
        resolved = resolve_device(requested_device)
    except Exception:
        return {
            "device": requested_device,
            "name": None,
            "compute_capability": None,
        }
    if resolved.type != "cuda":
        return {"device": "cpu", "name": None, "compute_capability": None}
    index = 0 if resolved.index is None else int(resolved.index)
    try:
        capability = torch.cuda.get_device_capability(index)
        name = str(torch.cuda.get_device_name(index))
    except Exception:
        return {
            "device": f"cuda:{index}",
            "name": None,
            "compute_capability": None,
        }
    return {
        "device": f"cuda:{index}",
        "name": name,
        "compute_capability": f"sm_{capability[0]}{capability[1]}",
    }


def _result_summary(
    args: argparse.Namespace,
    result: ParticleTuningResult,
    candidates: tuple[int, ...] | None,
) -> dict[str, Any]:
    """Return the compact JSON/table summary for one tuning result."""
    measurements = []
    for item in result.measurements:
        step_time = item.step_time_seconds
        memory = item.peak_memory_bytes
        mad = item.step_time_mad_seconds
        spread = item.step_time_range_seconds
        measurements.append(
            {
                "candidate": item.candidate,
                "succeeded": item.succeeded,
                "step_time_seconds": step_time,
                "step_time_ms": (
                    None if step_time is None else round(step_time * 1000.0, 4)
                ),
                "step_time_mad_ms": (None if mad is None else round(mad * 1000.0, 4)),
                "step_time_range_ms": (
                    None if spread is None else round(spread * 1000.0, 4)
                ),
                "sample_count": item.sample_count,
                "throughput_particles_per_s": (
                    None if not item.succeeded else round(item.throughput, 2)
                ),
                "predicted_iteration_seconds": item.predicted_iteration_seconds,
                "peak_memory_bytes": memory,
                "peak_memory_mib": (
                    None if memory is None else round(memory / (1024.0 * 1024.0), 2)
                ),
                "failure_reason": item.failure_reason,
            }
        )
    provenance = result.provenance
    probe_triton = None
    if (
        result.probe_triton_block_s is not None
        or result.probe_intensity_blocks is not None
        or result.probe_fast_trig is not None
    ):
        probe_triton = {
            "triton_block_s": result.probe_triton_block_s,
            "intensity_blocks": (
                None
                if result.probe_intensity_blocks is None
                else list(result.probe_intensity_blocks)
            ),
            "fast_trig": result.probe_fast_trig,
        }
    return {
        "measurement": "particle_throughput_probe",
        "dataset": args.dataset,
        "device": _device_summary(str(args.device)),
        "versions": {
            "gallop": gallop.__version__,
            "torch": torch.__version__,
            "triton": _triton_version(),
        },
        "settings": {
            "backend": args.backend,
            "triton_block_s": args.triton_block_s,
            "allow_compile": args.allow_compile,
            "compile_mode": args.compile_mode,
            "loss": args.loss,
            "swarm_size": args.swarm_size,
            "max_particles": args.max_particles,
            "n_reflections": args.n_reflections,
            "profile": args.profile,
            "step": args.step,
            "warmup_steps": args.warmup_steps,
            "timed_steps": args.timed_steps,
            "probe_seconds": args.probe_seconds,
            "memory_fraction": args.memory_fraction,
            "plateau_gain": args.plateau_gain,
            "plateau_confirmations": args.plateau_confirmations,
            "min_candidates": args.min_candidates,
            "explicit_candidates": None if candidates is None else list(candidates),
        },
        "n_swarms": result.n_swarms,
        "swarm_size": result.selected_swarm_size,
        "total_particles": result.selected_particles,
        "predicted_iteration_seconds": result.predicted_iteration_seconds,
        "predicted_iteration_scope": "local_optimisation_phase",
        "predicted_throughput_particles_per_s": (
            None
            if result.predicted_throughput is None
            else round(result.predicted_throughput, 2)
        ),
        "peak_memory_bytes": result.peak_memory_bytes,
        "stop_reason": result.stop_reason,
        "probe_elapsed_seconds": result.probe_elapsed_seconds,
        "probe_triton": probe_triton,
        "provenance": {
            "source": str(provenance.source.value),
            "cache_key": provenance.cache_key,
            "cache_age_seconds": provenance.cache_age_seconds,
            "fallback_reason": provenance.fallback_reason,
            "requested_mode": provenance.requested_mode,
        },
        "measurements": measurements,
    }


def _triton_version() -> str:
    """Return the installed triton version or 'absent' without importing triton."""
    from gallop.api.runner_devices import triton_version

    return triton_version()


def _format_optional(value: Any, pattern: str = ".4f") -> str:
    """Format an optional numeric table cell, using '-' when missing."""
    if value is None:
        return "-"
    return format(value, pattern)


def _format_table(summary: dict[str, Any]) -> str:
    """Format a compact human-readable table from the summary dictionary."""
    device = summary["device"]
    settings = summary["settings"]
    lines = [
        (
            f"dataset={summary['dataset']} device={device['device']} "
            f"gpu={device['name']} backend={settings['backend']} "
            f"profile={settings['profile']} n_refl={settings['n_reflections']}"
        ),
        (
            f"total_particles={summary['total_particles']} "
            f"n_swarms={summary['n_swarms']} "
            f"swarm_size={summary['swarm_size']} "
            f"predicted_local_phase_s={_format_optional(summary['predicted_iteration_seconds'], '.6f')} "
            f"stop_reason={summary['stop_reason']} "
            f"source={summary['provenance']['source']}"
        ),
        (
            f"{'candidate':>10} {'status':>8} {'step_ms':>10} "
            f"{'particles/s':>12} {'pred_iter_s':>12} {'peak_MiB':>10} "
            f"{'samples':>8}"
        ),
    ]
    for item in summary["measurements"]:
        status = "ok" if item["succeeded"] else "failed"
        lines.append(
            f"{item['candidate']:>10} {status:>8} "
            f"{_format_optional(item['step_time_ms'], '.4f'):>10} "
            f"{_format_optional(item['throughput_particles_per_s'], '.2f'):>12} "
            f"{_format_optional(item['predicted_iteration_seconds'], '.6f'):>12} "
            f"{_format_optional(item['peak_memory_mib'], '.2f'):>10} "
            f"{_format_optional(item['sample_count'], '.0f'):>8}"
        )
        if item["failure_reason"] is not None:
            lines.append(f"  failure: {item['failure_reason']}")
    if summary["provenance"]["fallback_reason"] is not None:
        lines.append(f"fallback_reason={summary['provenance']['fallback_reason']}")
    return "\n".join(lines)


def main() -> None:
    """Run the standalone throughput probe and emit the requested summary format."""
    args = _parse_args()
    try:
        candidates = _parse_candidates(args.candidates)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if args.swarm_size <= 0:
        raise SystemExit("--swarm-size must be a positive integer")
    if args.n_swarms <= 0:
        raise SystemExit("--n-swarms must be a positive integer")
    if args.max_particles > 0 and args.max_particles < args.swarm_size:
        raise SystemExit("--max-particles must be 0 or at least --swarm-size")
    if candidates is not None and any(
        candidate % args.swarm_size != 0 for candidate in candidates
    ):
        raise SystemExit(
            "--candidates values must be positive multiples of --swarm-size"
        )
    if (
        candidates is not None
        and args.max_particles > 0
        and any(candidate > args.max_particles for candidate in candidates)
    ):
        raise SystemExit(
            "--candidates contains counts above --max-particles; "
            "raise --max-particles or pass --max-particles 0 to disable the cap"
        )
    structure = _load_structure(args.dataset)
    settings = _build_settings(args)
    try:
        result = tune_particle_count(
            structure,
            settings,
            cache_dir=args.cache_dir,
            candidates=candidates,
            requested_n_swarms=args.n_swarms,
            device=args.device,
            n_reflections=args.n_reflections,
            profile=args.profile,
            step=args.step,
            force_refresh=args.force_refresh,
            warmup_steps=args.warmup_steps,
            timed_steps=args.timed_steps,
            probe_seconds=args.probe_seconds,
            plateau_gain_threshold=args.plateau_gain,
            plateau_confirmations=args.plateau_confirmations,
            min_candidates=args.min_candidates,
        )
    except ParticleTuningValidationError as exc:
        raise SystemExit(f"ERROR: {exc}") from exc
    summary = _result_summary(args, result, candidates)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.format == "json":
        print(json.dumps(summary, indent=2))
    else:
        print(_format_table(summary))


if __name__ == "__main__":
    main()
