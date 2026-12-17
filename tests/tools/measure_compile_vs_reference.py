#!/usr/bin/env python3
"""Measure the torch.compile intensity tier against the eager reference.

Records first-call and warm forward/backward timings plus relative errors on
CPU and non-Triton CUDA using the packaged Famotidine example only. Each device
runs in a fresh subprocess with its own TorchInductor/Triton cache directory so
the first compiled call includes tracing and compilation without contamination
from another device or an earlier run.

Usage:
    .venv/bin/python tests/tools/measure_compile_vs_reference.py
    .venv/bin/python tests/tools/measure_compile_vs_reference.py --device cpu
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

DATA = SRC / "gallop" / "example_data"
DEFAULT_OUTPUT = REPO / "tests" / "baselines" / "compile_vs_reference.json"

from gallop.core import chisqd_inputs, geometry, intensities  # noqa: E402
from gallop.core.crystal import Crystal  # noqa: E402
from gallop.core.device import resolve_device  # noqa: E402
from gallop.io.zmatrix import add_zmatrix  # noqa: E402


def _version(package: str) -> str:
    """Return the installed distribution version, or 'absent' when unavailable."""
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "absent"


def _load_famotidine() -> Crystal:
    """Load the packaged Famotidine structure with its Z-matrix."""
    structure = Crystal(name="Famotidine", ignore_H_atoms=True)
    structure.add_data(str(DATA / "Famotidine.sdi"), source="DASH")
    add_zmatrix(structure, str(DATA / "FOGVIG03_1.zmatrix"), verbose=False)
    structure.get_total_degrees_of_freedom(verbose=False)
    return structure


def _grad_output(
    shape: tuple[int, ...], dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """Return a deterministic non-uniform upstream gradient with zero and negative entries."""
    count = int(np.prod(shape))
    values = torch.linspace(-1.0, 1.0, steps=count, dtype=torch.float32).reshape(shape)
    values.view(-1)[0] = 0.0
    return values.to(device=device, dtype=dtype)


def _sync(device: torch.device) -> None:
    """Synchronise CUDA work when timing a CUDA device."""
    if device.type == "cuda":
        torch.cuda.synchronize()


def _relative_error(new: torch.Tensor, reference: torch.Tensor) -> float:
    """Return max|new-reference| divided by max|reference|."""
    scale = max(float(reference.abs().max().item()), 1e-30)
    return float((new - reference).abs().max().item() / scale)


def _break_even_calls(
    compile_first_ms: float,
    compile_warm_ms: float,
    reference_first_ms: float,
    reference_warm_ms: float,
) -> float | None:
    """Return calls needed to repay compile first-call overhead, or None when there is no saving."""
    extra_first_ms = compile_first_ms - reference_first_ms
    saving_per_call_ms = reference_warm_ms - compile_warm_ms
    if extra_first_ms <= 0.0 or saving_per_call_ms <= 0.0:
        return None
    return round(extra_first_ms / saving_per_call_ms, 1)


def _compiled_callable_name() -> str:
    """Return the name of the packaged intensity callable compiled by the compile tier."""
    return intensities._intensities_from_symmetry_expansion.__name__


def _timed_call(
    inputs: chisqd_inputs.ChisqdInputs,
    leaf: torch.Tensor,
    weights: torch.Tensor,
    backend: str,
    compile_mode: str,
) -> tuple[float, float, float, torch.Tensor, torch.Tensor]:
    """Time separate forward and backward calls and return outputs and coordinate gradients."""
    leaf.grad = None
    device = leaf.device
    _sync(device)
    start = time.perf_counter()
    out = intensities.calculate_intensities(
        inputs, leaf, backend=backend, compile_mode=compile_mode
    )
    _sync(device)
    forward_ms = (time.perf_counter() - start) * 1e3
    start = time.perf_counter()
    grad = torch.autograd.grad((out * weights).sum(), leaf)[0]
    _sync(device)
    backward_ms = (time.perf_counter() - start) * 1e3
    return (
        forward_ms,
        backward_ms,
        forward_ms + backward_ms,
        out.detach(),
        grad.detach(),
    )


def _measure_variant(
    inputs: chisqd_inputs.ChisqdInputs,
    coords: torch.Tensor,
    weights: torch.Tensor,
    backend: str,
    *,
    compile_mode: str,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    """Measure first-call and warm timings plus outputs for one backend."""
    first_leaf = coords.detach().clone().requires_grad_(True)
    first_fwd, first_bwd, first_total, first_out, first_grad = _timed_call(
        inputs, first_leaf, weights, backend, compile_mode
    )
    for _ in range(warmup):
        warm_leaf = coords.detach().clone().requires_grad_(True)
        _timed_call(inputs, warm_leaf, weights, backend, compile_mode)
    forward_samples: list[float] = []
    backward_samples: list[float] = []
    total_samples: list[float] = []
    last_out = first_out
    last_grad = first_grad
    for _ in range(repeats):
        rep_leaf = coords.detach().clone().requires_grad_(True)
        fwd_ms, bwd_ms, total_ms, last_out, last_grad = _timed_call(
            inputs, rep_leaf, weights, backend, compile_mode
        )
        forward_samples.append(fwd_ms)
        backward_samples.append(bwd_ms)
        total_samples.append(total_ms)
    return {
        "first_call": {
            "fwd_ms": round(first_fwd, 4),
            "bwd_ms": round(first_bwd, 4),
            "fwd_bwd_ms": round(first_total, 4),
            "output": first_out,
            "grad": first_grad,
        },
        "warm": {
            "fwd_ms": round(float(statistics.median(forward_samples)), 4),
            "bwd_ms": round(float(statistics.median(backward_samples)), 4),
            "fwd_bwd_ms": round(float(statistics.median(total_samples)), 4),
            "output": last_out,
            "grad": last_grad,
        },
    }


def _reset_compile_state() -> None:
    """Clear the compile-tier process cache and Dynamo caches for a first-call measurement."""
    intensities._compiled_intensities = None
    intensities._compiled_mode = None
    intensities._compile_warmed = False
    intensities._compile_disabled = False
    torch._dynamo.reset()


def _attach_errors(
    measured: dict[str, Any],
    reference_out: torch.Tensor,
    reference_grad: torch.Tensor,
) -> dict[str, Any]:
    """Add relative forward and gradient errors against the reference outputs."""
    result: dict[str, Any] = {}
    for phase, values in measured.items():
        result[phase] = {
            "fwd_ms": values["fwd_ms"],
            "bwd_ms": values["bwd_ms"],
            "fwd_bwd_ms": values["fwd_bwd_ms"],
            "rel_error_intensities": _relative_error(values["output"], reference_out),
            "rel_error_grad_coords": _relative_error(values["grad"], reference_grad),
        }
    return result


def _measure_device(
    device_name: str,
    *,
    n_samples: int,
    n_reflections: int,
    seed: int,
    warmup: int,
    repeats: int,
    compile_mode: str,
) -> dict[str, Any]:
    """Measure reference and compile tiers on one device."""
    torch.manual_seed(seed)
    device = resolve_device(device_name)
    structure = _load_famotidine()
    inputs = chisqd_inputs.build_chisqd_inputs(
        structure,
        n_samples=n_samples,
        n_reflections=n_reflections,
        device=device,
        dtype=torch.float32,
        verbose=False,
        requires_grad=False,
    )
    coords = (
        geometry.asymmetric_coords(inputs, backend="reference").detach().contiguous()
    )
    weights = _grad_output((n_samples, n_reflections), coords.dtype, coords.device)

    reference = _measure_variant(
        inputs,
        coords,
        weights,
        "reference",
        compile_mode=compile_mode,
        warmup=warmup,
        repeats=repeats,
    )
    reference_out = reference["first_call"]["output"]
    reference_grad = reference["first_call"]["grad"]
    reference_summary = {
        phase: {
            "fwd_ms": values["fwd_ms"],
            "bwd_ms": values["bwd_ms"],
            "fwd_bwd_ms": values["fwd_bwd_ms"],
        }
        for phase, values in reference.items()
    }

    _reset_compile_state()
    measured_compile = _measure_variant(
        inputs,
        coords,
        weights,
        "compile",
        compile_mode=compile_mode,
        warmup=warmup,
        repeats=repeats,
    )
    if intensities.compilation_disabled():
        raise RuntimeError("compile tier was disabled during measurement")
    compiled_summary = _attach_errors(measured_compile, reference_out, reference_grad)
    entry: dict[str, Any] = {
        "device": device_name,
        "device_name": (
            torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else platform.processor() or platform.machine()
        ),
        "dtype": "float32",
        "n_samples": n_samples,
        "n_reflections": n_reflections,
        "example": "Famotidine",
        "compile_mode": compile_mode,
        "first_call": compiled_summary["first_call"],
        "warm": compiled_summary["warm"],
        "reference": reference_summary,
        "break_even_calls": _break_even_calls(
            compiled_summary["first_call"]["fwd_bwd_ms"],
            compiled_summary["warm"]["fwd_bwd_ms"],
            reference_summary["first_call"]["fwd_bwd_ms"],
            reference_summary["warm"]["fwd_bwd_ms"],
        ),
        "warm_compile_over_reference_ratio": {
            "fwd": round(
                compiled_summary["warm"]["fwd_ms"]
                / max(reference_summary["warm"]["fwd_ms"], 1e-12),
                4,
            ),
            "bwd": round(
                compiled_summary["warm"]["bwd_ms"]
                / max(reference_summary["warm"]["bwd_ms"], 1e-12),
                4,
            ),
            "fwd_bwd": round(
                compiled_summary["warm"]["fwd_bwd_ms"]
                / max(reference_summary["warm"]["fwd_bwd_ms"], 1e-12),
                4,
            ),
        },
    }
    if device.type == "cuda":
        major, minor = torch.cuda.get_device_capability(device)
        entry["cuda_arch"] = f"sm_{major}{minor}"
        entry["tier"] = "non-Triton CUDA (explicit reference and compile backends)"
    else:
        entry["cuda_arch"] = "cpu"
        entry["tier"] = "CPU (explicit reference and compile backends)"
    return entry


def _run_leaf(args: argparse.Namespace) -> int:
    """Measure one device and write its JSON entry to the requested path."""
    entry = _measure_device(
        args.device,
        n_samples=args.n_samples,
        n_reflections=args.n_reflections,
        seed=args.seed,
        warmup=args.warmup,
        repeats=args.repeats,
        compile_mode=args.compile_mode,
    )
    output = Path(args.leaf_output)
    output.write_text(json.dumps(entry, indent=2, sort_keys=True), encoding="utf-8")
    return 0


def _available_devices(requested: str) -> list[str]:
    """Return the requested device list, filtering CUDA when no GPU is available."""
    if requested == "cpu":
        return ["cpu"]
    if requested == "cuda":
        return ["cuda"]
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    return devices


def _git_sha() -> str | None:
    """Return the current git commit SHA, or None when unavailable."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
        ).strip()
    except Exception:
        return None


def _git_dirty() -> bool | None:
    """Return whether the working tree has uncommitted changes, or None when unavailable."""
    try:
        output = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=REPO, text=True
        )
    except Exception:
        return None
    return bool(output.strip())


def _policy_rationale_note(devices: dict[str, Any]) -> str:
    """Build the artifact note recording the measured rationale for compile selection."""
    parts = [
        "Indicative measurements, not CI gates. Uses the packaged Famotidine "
        "example only. CPU automatic selection uses the eager reference; the "
        "compile tier is measured with an explicit backend request on both "
        "devices. CUDA measurements use the explicit non-Triton reference and "
        "compile tiers."
    ]
    cpu = devices.get("cpu")
    if cpu is not None:
        ratio = float(cpu["warm_compile_over_reference_ratio"]["fwd_bwd"])
        first_seconds = float(cpu["first_call"]["fwd_bwd_ms"]) / 1e3
        break_even = cpu.get("break_even_calls")
        speedup = 1.0 / ratio if ratio > 0.0 else float("inf")
        if break_even is None:
            break_even_text = "with no positive break-even in this measurement"
        else:
            break_even_text = (
                f"a break-even of ~{float(break_even):.0f} calls versus ~50,000 "
                "intensity calls in a default 100-iteration x 500-local-iteration run"
            )
        parts.append(
            f"Measured CPU warm compile is {speedup:.1f}x faster than the eager "
            f"reference (ratio {ratio:.3f}), but the first compiled call takes "
            f"{first_seconds:.2f} s, {break_even_text}. Automatic CPU compilation "
            "would impose that multi-second first call and a C++/Inductor "
            "toolchain dependency on every CPU install and single-call use, so "
            "CPU auto-selection stays on the eager reference and explicit "
            "backend='compile' remains available for long CPU runs."
        )
    cuda = devices.get("cuda")
    if cuda is not None:
        ratio = float(cuda["warm_compile_over_reference_ratio"]["fwd_bwd"])
        parts.append(
            f"Measured non-Triton CUDA warm compile/reference ratio is "
            f"{ratio:.3f}; automatic CUDA selection uses the compiled tier when "
            "the fused Triton tier is unavailable."
        )
    return " ".join(parts)


def _run_parent(args: argparse.Namespace) -> int:
    """Spawn one fresh process per device and write the combined baseline JSON."""
    devices: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as tmp:
        for device_name in _available_devices(args.device):
            leaf_path = Path(tmp) / f"{device_name}.json"
            env = os.environ.copy()
            env["TORCHINDUCTOR_CACHE_DIR"] = str(Path(tmp) / f"inductor_{device_name}")
            env["TRITON_CACHE_DIR"] = str(Path(tmp) / f"triton_{device_name}")
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--device",
                device_name,
                "--n-samples",
                str(args.n_samples),
                "--n-reflections",
                str(args.n_reflections),
                "--seed",
                str(args.seed),
                "--warmup",
                str(args.warmup),
                "--repeats",
                str(args.repeats),
                "--compile-mode",
                args.compile_mode,
                "--leaf-output",
                str(leaf_path),
            ]
            subprocess.run(command, cwd=str(REPO), check=True, env=env)
            devices[device_name] = json.loads(leaf_path.read_text(encoding="utf-8"))
    artifact: dict[str, Any] = {
        "dataset": "Famotidine",
        "example": "Famotidine",
        "dtype": "float32",
        "n_samples": args.n_samples,
        "n_reflections": args.n_reflections,
        "seed": args.seed,
        "compile_mode": args.compile_mode,
        "torch_version": torch.__version__,
        "triton_version": _version("triton"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "git_sha": _git_sha(),
        "git_dirty": _git_dirty(),
        "compiled_callable": _compiled_callable_name(),
        "measurement": "compile_vs_reference_first_call_and_warm",
        "protocol": (
            "fresh subprocess per device with isolated TorchInductor/Triton cache "
            "directories; first call includes torch.compile tracing/compilation; "
            "warm timings are medians over "
            f"{args.repeats} calls after {args.warmup} warmup calls; separate "
            "forward and backward timings; non-uniform grad_out with zero and "
            "negative entries; CUDA synchronised; relative error is "
            "max|compile-reference|/max|reference|; compiled callable name, git "
            "SHA and working-tree dirty flag recorded for provenance"
        ),
        "note": _policy_rationale_note(devices),
        "devices": devices,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"wrote {output}")
    for name, entry in sorted(devices.items()):
        print(
            f"  {name}: compile first fwd+bwd={entry['first_call']['fwd_bwd_ms']:.2f} ms, "
            f"warm fwd+bwd={entry['warm']['fwd_bwd_ms']:.2f} ms, "
            f"reference warm fwd+bwd={entry['reference']['warm']['fwd_bwd_ms']:.2f} ms, "
            f"rel I={entry['warm']['rel_error_intensities']:.3e}, "
            f"rel grad={entry['warm']['rel_error_grad_coords']:.3e}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parse CLI options and run either the leaf or parent measurement path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["all", "cpu", "cuda"], default="all")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--leaf-output", default=None)
    parser.add_argument("--n-samples", type=int, default=1024)
    parser.add_argument("--n-reflections", type=int, default=64)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--compile-mode", default="default")
    args = parser.parse_args(argv)
    if args.leaf_output is not None:
        if args.device == "all":
            parser.error("--leaf-output requires a concrete device")
        return _run_leaf(args)
    return _run_parent(args)


if __name__ == "__main__":
    raise SystemExit(main())
