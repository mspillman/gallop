"""Supervised compute worker: one process per active run invoking ``Runner``.

This module is imported by the server and spawned as a child process. It owns
the scientific execution path: it builds the ``RunRequest`` from the run
snapshot, calls ``gallop.api.Runner`` unchanged, bridges ``Reporter`` callbacks
into typed events, writes CIFs/series inside the run directory, and terminates
cleanly on cancellation or failure. It does not implement optimisation logic.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from gallop.api.runner import LearningRateSweep, ProgressUpdate, Runner
from gallop.config import RunRequest

LOCAL_PROGRESS_MIN_INTERVAL_SECONDS = 0.2


class RunCancelled(Exception):
    """Raised from the reporter at an iteration boundary after cancel request."""


def _should_emit_local_progress(
    last_emitted: float, now: float, iteration: int, total_iterations: int
) -> bool:
    """Return whether a local-progress sample is due (~5 Hz plus each final step)."""
    if total_iterations > 0 and iteration >= total_iterations:
        return True
    return (now - last_emitted) >= LOCAL_PROGRESS_MIN_INTERVAL_SECONDS


def _now() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _tuning_modes_requested(settings_payload: dict[str, Any]) -> bool:
    """Return whether requested settings enable particle or Triton auto-tuning."""
    pso = settings_payload.get("pso")
    backend = settings_payload.get("backend")
    particle_mode = pso.get("particle_count_mode") if isinstance(pso, dict) else None
    triton_mode = (
        backend.get("triton_block_mode") if isinstance(backend, dict) else None
    )
    intensity_mode = (
        backend.get("intensity_triton_blocks") if isinstance(backend, dict) else None
    )
    return (
        particle_mode == "auto_throughput"
        or triton_mode == "auto"
        or intensity_mode == "auto"
    )


def _safe_float(value: Any) -> float | None:
    """Convert a numeric value into a finite float or None."""
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result):
        return None
    return result


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write a JSON document atomically to the run series directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


class _Emitter:
    """Push typed events into the supervisor queue and keep local counts."""

    def __init__(self, event_queue: Any, cancel_event: Any) -> None:
        """Store the multiprocessing queue and cancellation event."""
        self.event_queue = event_queue
        self.cancel_event = cancel_event
        self.completed_iterations = 0
        self.warnings: list[str] = []

    def emit(self, event_type: str, **data: Any) -> None:
        """Send one typed event to the supervisor."""
        self.event_queue.put({"type": event_type, "data": data, "timestamp": _now()})

    def log(self, level: str, message: str) -> None:
        """Emit one live log line."""
        self.emit("log", level=level, message=message)

    def warn(self, message: str) -> None:
        """Record and emit a non-fatal Runner warning."""
        if message not in self.warnings:
            self.warnings.append(message)
        self.emit("warning", message=message, persistent=True)
        self.log("warning", message)


def _get_value(container: Any, key: str, default: Any) -> Any:
    """Read a value from either a dict or an attribute-based settings object."""
    if isinstance(container, dict):
        return container.get(key, default)
    return getattr(container, key, default)


def _markers_for(
    iteration_zero_based: int, settings: Any, run_index: int, total_runs: int
) -> dict[str, Any]:
    """Compute scheduled PSO event markers for the current iteration."""
    number = iteration_zero_based + 1
    pso = _get_value(settings, "pso", None)
    pso_dict = pso if isinstance(pso, dict) else {}
    kinds: list[str] = []
    labels: list[str] = []
    global_update = bool(
        pso_dict.get("global_update")
        if isinstance(pso, dict)
        else _get_value(pso, "global_update", False)
    )
    global_update_freq = int(
        pso_dict.get("global_update_freq", 0)
        if isinstance(pso, dict)
        else _get_value(pso, "global_update_freq", 0)
    )
    if (
        global_update
        and global_update_freq > 0
        and iteration_zero_based != 0
        and number % global_update_freq == 0
    ):
        kinds.append("global_update")
        labels.append(f"Global update after iteration {number}")
    randomise_worst = bool(
        pso_dict.get("randomise_worst")
        if isinstance(pso, dict)
        else _get_value(pso, "randomise_worst", False)
    )
    randomise_freq = int(
        pso_dict.get("randomise_freq", 0)
        if isinstance(pso, dict)
        else _get_value(pso, "randomise_freq", 0)
    )
    percentage = float(
        pso_dict.get("randomise_percentage", 0)
        if isinstance(pso, dict)
        else _get_value(pso, "randomise_percentage", 0)
    )
    if (
        randomise_worst
        and randomise_freq > 0
        and percentage > 0.0
        and number % randomise_freq == 0
    ):
        kinds.append("randomise_worst")
        labels.append(f"Randomise worst {percentage:g}% after iteration {number}")
    return {
        "kinds": kinds,
        "labels": labels,
        "run_index": run_index,
        "total_runs": total_runs,
        "iteration": number,
    }


def _move_iteration_cif(
    work_dir: Path,
    cifs_dir: Path,
    slug: str,
    run_index: int,
    iteration: int,
    best_chisqd: float,
) -> dict[str, Any] | None:
    """Move the CIF written by the optimiser into the run outputs directory."""
    candidates = sorted(work_dir.glob("*.cif"))
    if not candidates:
        return None
    cifs_dir.mkdir(parents=True, exist_ok=True)
    source = candidates[0]
    base_name = (
        f"{slug}_run{run_index + 1}_iter{iteration + 1}_{best_chisqd:.3f}_chisqd.cif"
    )
    target = cifs_dir / base_name
    counter = 2
    while target.exists():
        target = (
            cifs_dir
            / f"{slug}_run{run_index + 1}_iter{iteration + 1}_{best_chisqd:.3f}_chisqd_{counter}.cif"
        )
        counter += 1
    shutil.move(str(source), str(target))
    for leftover in candidates[1:]:
        try:
            leftover.unlink()
        except OSError:
            pass
    return {
        "filename": target.name,
        "best_chisqd": best_chisqd,
        "run_index": run_index,
        "iteration": iteration + 1,
        "size": target.stat().st_size,
    }


KDE_GRID_POINTS = 160


def _silverman_bandwidth(log_values: np.ndarray) -> float:
    """Return a robust Silverman bandwidth for log-space KDE samples."""
    count = int(log_values.size)
    if count <= 1:
        return 0.1
    std = float(np.std(log_values, ddof=1))
    q25, q75 = np.percentile(log_values, [25, 75])
    iqr_scaled = float(q75 - q25) / 1.34
    candidates = [
        value for value in (std, iqr_scaled) if math.isfinite(value) and value > 0
    ]
    spread = min(candidates) if candidates else 0.1
    data_range = float(log_values.max() - log_values.min())
    if data_range > 0:
        spread = min(spread, data_range)
    bandwidth = 0.9 * spread * count ** (-0.2)
    return max(float(bandwidth), 1e-6)


def _compute_swarm_density(
    chisqd: np.ndarray,
    n_swarms: int,
    swarm_size: int,
    n_points: int = KDE_GRID_POINTS,
) -> dict[str, Any]:
    """Compute log10-space Gaussian KDE curves from the full particle swarm."""
    values = np.asarray(chisqd, dtype=float).reshape(-1)
    positive = values[np.isfinite(values) & (values > 0)]
    empty: dict[str, Any] = {
        "method": "kde",
        "space": "log10",
        "bandwidth": None,
        "x": [],
        "per_swarm": [],
        "totals": [],
    }
    if positive.size == 0:
        return empty
    log_values = np.log10(positive)
    bandwidth = _silverman_bandwidth(log_values)
    log_low = float(log_values.min()) - 2.5 * bandwidth
    log_high = float(log_values.max()) + 2.5 * bandwidth
    if log_high <= log_low:
        log_high = log_low + 1.0
    log_grid = np.linspace(log_low, log_high, n_points)
    norm = 1.0 / (bandwidth * math.sqrt(2.0 * math.pi))

    def evaluate(block: np.ndarray) -> np.ndarray:
        """Evaluate the Gaussian KDE on the shared log grid for one particle block."""
        block_positive = block[np.isfinite(block) & (block > 0)]
        if block_positive.size == 0:
            return np.zeros(n_points, dtype=float)
        sample_log = np.log10(block_positive)
        scaled = (log_grid[:, None] - sample_log[None, :]) / bandwidth
        kernels = np.exp(-0.5 * scaled * scaled)
        return np.asarray(
            kernels.sum(axis=1) * (norm / block_positive.size), dtype=float
        )

    curves: list[list[float]] = []
    for swarm in range(n_swarms):
        start = swarm * swarm_size
        end = min((swarm + 1) * swarm_size, values.size)
        block = values[start:end] if end > start else np.empty(0, dtype=float)
        curves.append([float(value) for value in evaluate(block)])
    total_curve = evaluate(values)

    def rounded(sequence: np.ndarray) -> list[float]:
        """Round values to eight significant digits for stable JSON output."""
        return [float(f"{value:.8g}") for value in sequence]

    return {
        "method": "kde",
        "space": "log10",
        "bandwidth": float(f"{bandwidth:.8g}"),
        "x": rounded(np.power(10.0, log_grid)),
        "per_swarm": [rounded(np.asarray(curve)) for curve in curves],
        "totals": rounded(total_curve),
    }


def _write_swarm_series(
    series_dir: Path,
    index: int,
    chisqd: np.ndarray,
    settings: Any,
    markers: dict[str, Any],
    elapsed_seconds: float,
    iteration_seconds: float | None = None,
) -> str:
    """Write a downsampled swarm distribution series for one iteration."""
    values = np.asarray(chisqd, dtype=float).reshape(-1)
    n_total = int(values.shape[0])
    n_swarms = max(1, int(settings.n_swarms))
    swarm_size = max(1, int(settings.swarm_size))
    max_points = 2000
    per_swarm = max(1, max_points // max(1, n_swarms))
    points: list[dict[str, Any]] = []
    for swarm in range(n_swarms):
        start = swarm * swarm_size
        end = min((swarm + 1) * swarm_size, n_total)
        if end <= start:
            continue
        block = values[start:end]
        if block.shape[0] <= per_swarm:
            indices = list(range(start, end))
        else:
            # Stratified quantile sample: choose particles at evenly spaced
            # quantile ranks of the swarm's chi-squared distribution, plus the
            # swarm's best particle. This is deterministic and representative
            # rather than an arbitrary linspace slice of particle indices.
            order = np.argsort(block, kind="stable")
            ranks = np.floor(
                (np.arange(per_swarm, dtype=float) + 0.5) * block.shape[0] / per_swarm
            ).astype(int)
            ranks = np.clip(ranks, 0, block.shape[0] - 1)
            chosen = sorted({int(order[rank]) for rank in ranks})
            best_local = int(np.argmin(block))
            if best_local not in chosen:
                chosen.append(best_local)
            indices = [start + offset for offset in sorted(set(chosen))]
        for offset in indices:
            points.append(
                {
                    "particle": int(offset),
                    "swarm": swarm + 1,
                    "chisqd": round(float(values[offset]), 6),
                }
            )
    best_index = int(np.argmin(values))
    points.sort(key=lambda item: (item["swarm"], item["particle"]))
    sorted_values = np.sort(values)
    percentiles = {
        "min": round(float(sorted_values[0]), 6),
        "p10": round(float(np.percentile(sorted_values, 10)), 6),
        "p25": round(float(np.percentile(sorted_values, 25)), 6),
        "p50": round(float(np.percentile(sorted_values, 50)), 6),
        "p75": round(float(np.percentile(sorted_values, 75)), 6),
        "p90": round(float(np.percentile(sorted_values, 90)), 6),
        "max": round(float(sorted_values[-1]), 6),
    }
    per_swarm_stats: list[dict[str, Any]] = []
    for swarm in range(n_swarms):
        start = swarm * swarm_size
        end = min((swarm + 1) * swarm_size, n_total)
        if end <= start:
            continue
        block = values[start:end]
        block_sorted = np.sort(block)
        local_best = int(np.argmin(block))
        per_swarm_stats.append(
            {
                "swarm": swarm + 1,
                "count": int(block.shape[0]),
                "min": round(float(block_sorted[0]), 6),
                "p25": round(float(np.percentile(block_sorted, 25)), 6),
                "median": round(float(np.percentile(block_sorted, 50)), 6),
                "p75": round(float(np.percentile(block_sorted, 75)), 6),
                "p90": round(float(np.percentile(block_sorted, 90)), 6),
                "max": round(float(block_sorted[-1]), 6),
                "best_chisqd": round(float(block[local_best]), 6),
                "best_particle": int(start + local_best),
            }
        )
    density = _compute_swarm_density(values, n_swarms, swarm_size)
    # Full particle list for on-demand whole-swarm inspection.
    full_particles = [
        [
            int(particle),
            int(particle // swarm_size) + 1,
            round(float(values[particle]), 6),
        ]
        for particle in range(n_total)
    ]
    _write_json(
        series_dir / f"swarm_full_{index}.json",
        {
            "iteration_index": index,
            "total_particles": n_total,
            "particles": full_particles,
        },
    )
    filename = f"swarm_{index}.json"
    _write_json(
        series_dir / filename,
        {
            "iteration_index": index,
            "n_swarms": n_swarms,
            "swarm_size": swarm_size,
            "total_particles": n_total,
            "sampled": len(points) < n_total,
            "sampling": "quantile",
            "per_swarm_sample": per_swarm,
            "best_particle": best_index,
            "best_chisqd": round(float(values[best_index]), 6),
            "percentiles": percentiles,
            "per_swarm": per_swarm_stats,
            "density": density,
            "full_available": True,
            "markers": markers.get("kinds", []),
            "elapsed_seconds": round(float(elapsed_seconds), 3),
            "iteration_seconds": (
                round(float(iteration_seconds), 3)
                if iteration_seconds is not None
                else None
            ),
            "points": points,
        },
    )
    return filename


def _write_profile_series(
    structure: Any,
    result: Any,
    series_dir: Path,
    index: int,
    program: str,
) -> str | None:
    """Write observed/calculated/residual profile series for DASH data."""
    if program != "DASH":
        return None
    profile = getattr(structure, "profile", None)
    calculated = getattr(result, "calculated_profile", None)
    if profile is None or calculated is None:
        return None
    profile_array = np.asarray(profile, dtype=float)
    calc_array = np.asarray(calculated, dtype=float).reshape(-1)
    if profile_array.ndim != 2 or profile_array.shape[1] < 3:
        return None
    n_points = min(profile_array.shape[0], calc_array.shape[0])
    if n_points == 0:
        return None
    x = profile_array[:n_points, 0]
    observed = profile_array[:n_points, 1]
    sigma = profile_array[:n_points, 2]
    calc = calc_array[:n_points]
    safe_sigma = np.where(np.abs(sigma) < 1e-12, 1.0, sigma)
    residual = (observed - calc) / safe_sigma
    indices = list(range(n_points))
    xs = [round(float(x[i]), 5) for i in indices]
    obs = [round(float(observed[i]), 6) for i in indices]
    calc_vals = [round(float(calc[i]), 6) for i in indices]
    resid = [round(float(residual[i]), 5) for i in indices]
    pawley_raw = getattr(structure, "pawley_chisq", None)
    pawley = _safe_float(pawley_raw)
    profile_chisqd = _safe_float(getattr(result, "profile_chisqd", None))
    ratio = (
        profile_chisqd / pawley
        if profile_chisqd is not None and pawley not in (None, 0.0)
        else None
    )
    filename = f"profile_{index}.json"
    _write_json(
        series_dir / filename,
        {
            "iteration_index": index,
            "program": program,
            "x": xs,
            "observed": obs,
            "calculated": calc_vals,
            "residual": resid,
            "downsampled": False,
            "stride": 1,
            "x_label": "2θ (°)",
            "stats": {
                "chisqd_int": _safe_float(getattr(result, "best_chisqd_with_h", None)),
                "profile_chisqd": profile_chisqd,
                "pawley_chisqd": pawley,
                "ratio": ratio,
            },
        },
    )
    return filename


def _write_gpx_profile_series(
    run_dir: Path, series_dir: Path, program: str
) -> str | None:
    """Write the static observed/calculated profile stored in a GSAS-II .gpx input."""
    from .gpx_profile import write_gpx_profile_series

    return write_gpx_profile_series(run_dir, series_dir, program)


def run_job(payload: dict[str, Any], event_queue: Any, cancel_event: Any) -> None:
    """Execute one run in a spawned worker process and emit terminal events."""
    emitter = _Emitter(event_queue, cancel_event)
    phase = "preparing"
    start_time = time.monotonic()
    runner: Runner | None = None
    best_chisqd: float | None = None
    best_iteration_index: int | None = None
    best_run_index: int | None = None
    best_iteration_number: int | None = None
    best_with_h: float | None = None
    best_profile: float | None = None
    best_profile_ratio: float | None = None
    best_md_factor: float | None = None
    cif_artifacts: list[dict[str, Any]] = []
    current_markers: dict[str, dict[str, Any]] = {}
    global_index = 0
    total_runs = 1
    total_iterations = 1
    pawley: float | None = None
    phase_logged = {"value": ""}
    last_progress = {"run_index": 0}
    iteration_starts: dict[tuple[int, int], float] = {}
    last_local_emit = -LOCAL_PROGRESS_MIN_INTERVAL_SECONDS
    run_dir = Path(str(payload.get("run_dir") or "."))
    work_dir = Path(str(payload.get("work_dir") or "."))
    outputs_dir = Path(str(payload.get("outputs_dir") or "."))
    cifs_dir = outputs_dir / "cifs"
    series_dir = outputs_dir / "series"
    slug = str(payload.get("slug") or "run")
    program = str(payload.get("program", "DASH"))
    gpx_profile_file: str | None = None
    launch: dict[str, Any] = {}
    settings_payload: dict[str, Any] = {}
    pso_payload: dict[str, Any] = {}

    def set_phase(next_phase: str) -> None:
        """Update the current phase and emit an event when it changes."""
        nonlocal phase
        phase = next_phase
        if phase_logged["value"] != next_phase:
            phase_logged["value"] = next_phase
            emitter.emit("phase.changed", phase=next_phase)
            emitter.log("info", f"Phase: {next_phase.replace('_', ' ')}")

    class Reporter:
        """Bridge Runner callbacks into queue events and series artifacts."""

        def warn(self, message: str) -> None:
            """Forward a non-fatal Runner warning."""
            emitter.warn(message)

        def phase(self, name: str) -> None:
            """Mirror a Runner-reported phase transition."""
            set_phase(name)
            if name == "learning_rate":
                emitter.log(
                    "info",
                    "Learning-rate search started (selected rate is recorded on completion).",
                )

        def local_progress(
            self, iteration: int, total_iterations: int, min_chisqd: float
        ) -> None:
            """Forward throttled inner local-optimiser progress samples."""
            nonlocal last_local_emit
            now = time.monotonic()
            if not _should_emit_local_progress(
                last_local_emit, now, int(iteration), int(total_iterations)
            ):
                return
            last_local_emit = now
            emitter.emit(
                "local.progress",
                phase="learning_rate" if phase == "learning_rate" else "optimise",
                run_index=int(last_progress["run_index"]) + 1,
                local_iteration=int(iteration),
                local_total_iterations=int(total_iterations),
                min_chisqd=_safe_float(min_chisqd),
                elapsed_seconds=round(now - start_time, 3),
            )

        def learning_rate(self, search: LearningRateSweep) -> None:
            """Emit the completed learning-rate sweep with full trial and loss arrays."""
            payload = {
                "trial_values": [
                    float(value)
                    for value in np.asarray(search.trial_values, dtype=float).reshape(
                        -1
                    )
                ],
                "losses": [
                    float(value)
                    for value in np.asarray(search.losses, dtype=float).reshape(-1)
                ],
                "multiplication_factor": _safe_float(search.multiplication_factor),
                "learning_rate": _safe_float(search.learning_rate),
            }
            emitter.emit("learning_rate.completed", **payload)
            selected = payload["learning_rate"]
            if selected is not None:
                emitter.log("info", f"Learning-rate search selected lr={selected:.5g}.")
            else:
                emitter.log("info", "Learning-rate search completed.")

        def progress(self, update: ProgressUpdate) -> None:
            """Handle pre/post iteration progress updates from Runner."""
            nonlocal best_chisqd, best_iteration_index, best_run_index
            nonlocal best_iteration_number, best_with_h, best_profile
            nonlocal best_profile_ratio, best_md_factor, global_index, pawley
            last_progress["run_index"] = int(update.run_index)
            iteration_key = (int(update.run_index), int(update.iteration))
            if update.result is None:
                if cancel_event.is_set():
                    raise RunCancelled("Cancelled before next iteration")
                iteration_starts[iteration_key] = time.monotonic()
                if phase != "running":
                    set_phase("running")
                markers = _markers_for(
                    update.iteration,
                    settings_payload,
                    update.run_index,
                    update.total_runs,
                )
                current_markers[f"{update.run_index}:{update.iteration}"] = markers
                emitter.emit(
                    "iteration.started",
                    run_index=update.run_index,
                    total_runs=update.total_runs,
                    iteration=update.iteration + 1,
                    iteration_zero_based=update.iteration,
                    total_iterations=update.total_iterations,
                    markers=markers["kinds"],
                    marker_labels=markers["labels"],
                )
                suffix = (
                    f" ({'; '.join(markers['labels'])})" if markers["labels"] else ""
                )
                emitter.log(
                    "info",
                    f"GALLOP run {update.run_index + 1}/{update.total_runs} · iteration {update.iteration + 1}/{update.total_iterations} started{suffix}",
                )
                return
            result = update.result
            assert runner is not None
            iteration_started = iteration_starts.pop(iteration_key, None)
            iteration_seconds = (
                round(max(0.0, time.monotonic() - iteration_started), 3)
                if iteration_started is not None
                else None
            )
            values = np.asarray(result.chisqd, dtype=float).reshape(-1)
            local_best = float(np.min(values))
            local_mean = float(np.mean(values))
            markers = current_markers.pop(
                f"{update.run_index}:{update.iteration}",
                _markers_for(
                    update.iteration,
                    settings_payload,
                    update.run_index,
                    update.total_runs,
                ),
            )
            cif = _move_iteration_cif(
                work_dir,
                cifs_dir,
                slug,
                update.run_index,
                update.iteration,
                local_best,
            )
            if cif is not None:
                cif["index"] = global_index
                cif_artifacts.append(cif)
            elif launch.get("save_cif", True):
                emitter.log(
                    "warning",
                    f"No CIF was produced for iteration {update.iteration + 1}; check the optimiser output.",
                )
            swarm_file = _write_swarm_series(
                series_dir,
                global_index,
                values,
                type(
                    "PsoView",
                    (),
                    {
                        "n_swarms": int(pso_payload.get("n_swarms", 1)),
                        "swarm_size": int(pso_payload.get("swarm_size", 1)),
                    },
                )(),
                markers,
                update.elapsed_seconds,
                iteration_seconds,
            )
            profile_file = (
                gpx_profile_file
                if program == "GSAS-II"
                else _write_profile_series(
                    runner.structure, result, series_dir, global_index, program
                )
            )
            if pawley is None:
                pawley = _safe_float(getattr(runner.structure, "pawley_chisq", None))
            profile_ratio: float | None = None
            if result.profile_chisqd is not None and pawley not in (None, 0.0):
                profile_ratio = float(result.profile_chisqd) / float(pawley)
            best_with_h_iter = _safe_float(result.best_chisqd_with_h)
            profile_iter = _safe_float(result.profile_chisqd)
            md_factor = _safe_float(
                float(np.mean(result.md_factor))
                if result.md_factor is not None
                else None
            )
            if best_chisqd is None or local_best < best_chisqd:
                best_chisqd = local_best
                best_iteration_index = global_index
                best_run_index = update.run_index
                best_iteration_number = update.iteration + 1
                best_with_h = best_with_h_iter
                best_profile = profile_iter
                best_profile_ratio = profile_ratio
                best_md_factor = md_factor
            emitter.completed_iterations += 1
            emitter.emit(
                "iteration.completed",
                index=global_index,
                run_index=update.run_index,
                total_runs=update.total_runs,
                iteration=update.iteration + 1,
                iteration_zero_based=update.iteration,
                total_iterations=update.total_iterations,
                best_chisqd=local_best,
                mean_chisqd=local_mean,
                best_chisqd_with_h=best_with_h_iter,
                profile_chisqd=profile_iter,
                profile_ratio=profile_ratio,
                elapsed_seconds=update.elapsed_seconds,
                iteration_seconds=iteration_seconds,
                artifacts=[cif] if cif is not None else [],
                series={"swarm": swarm_file, "profile": profile_file},
                markers=markers["kinds"],
                marker_labels=markers["labels"],
                best_so_far=best_chisqd,
                best_iteration_index=best_iteration_index,
                resolved_backend=str(
                    result.metadata.get("resolved_backend")
                    or runner.metadata.get("resolved_backend")
                ),
            )
            marker_suffix = (
                f" | {', '.join(markers['labels'])}" if markers["labels"] else ""
            )
            iteration_text = (
                f"{iteration_seconds:.2f}s" if iteration_seconds is not None else "n/a"
            )
            emitter.log(
                "info",
                f"Run {update.run_index + 1}/{update.total_runs} · iteration {update.iteration + 1}/{update.total_iterations}: best χ² {local_best:.3f}, iteration {iteration_text}, elapsed {update.elapsed_seconds:.1f}s{marker_suffix}",
            )
            global_index += 1

    try:
        run_dir = Path(payload["run_dir"])
        work_dir = Path(payload["work_dir"])
        outputs_dir = Path(payload["outputs_dir"])
        cifs_dir = outputs_dir / "cifs"
        series_dir = outputs_dir / "series"
        series_dir.mkdir(parents=True, exist_ok=True)
        slug = str(payload["slug"])
        program = str(payload.get("program", "DASH"))
        raw_request = payload["request"]
        if not isinstance(raw_request, dict):
            raise ValueError("Worker payload request must be an object")
        raw_settings = raw_request.get("settings")
        if not isinstance(raw_settings, dict):
            raise ValueError("Worker payload is missing request settings")
        settings_payload = raw_settings
        pso_payload = settings_payload.get("pso", {})
        launch = payload.get("launch", {})
        total_runs = int(settings_payload.get("run", {}).get("n_GALLOP_runs", 1))
        total_iterations = int(settings_payload.get("run", {}).get("n_GALLOP_iters", 1))
        gpx_profile_file = _write_gpx_profile_series(run_dir, series_dir, program)
        if cancel_event.is_set():
            raise RunCancelled("Cancelled before preparation")
        work_dir.mkdir(parents=True, exist_ok=True)
        cifs_dir.mkdir(parents=True, exist_ok=True)
        series_dir.mkdir(parents=True, exist_ok=True)
        try:
            stderr_path = run_dir / "worker_output.log"
            handle = stderr_path.open("a", encoding="utf-8")
            sys.stdout = handle
            sys.stderr = handle
        except OSError:
            pass
        os.chdir(work_dir)
        set_phase("preparing")
        emitter.log(
            "info",
            f"Preparing structure {payload.get('display_name', slug)} ({program}).",
        )
        request = RunRequest.model_validate(raw_request)
        tuning_cache_dir = payload.get("tuning_cache")
        if _tuning_modes_requested(settings_payload):
            set_phase("tuning")
        if cancel_event.is_set():
            raise RunCancelled("Cancelled before tuning preparation")
        runner = Runner(
            request,
            reporter=Reporter(),
            tuning_cache_dir=tuning_cache_dir,
        )
        if cancel_event.is_set():
            raise RunCancelled("Cancelled before tuning preparation")
        resolution = runner.prepare_tuning()
        if cancel_event.is_set():
            raise RunCancelled("Cancelled after tuning preparation")
        if resolution is not None:
            tuning_summary = resolution.to_dict()
            runner.metadata["tuning"] = tuning_summary
            for message in resolution.warnings:
                if message not in emitter.warnings:
                    emitter.warn(message)
            emitter.emit(
                "tuning.resolved",
                tuning=tuning_summary,
                warnings=list(resolution.warnings),
            )
            emitter.log(
                "info",
                "Tuning resolved: "
                f"{resolution.resolved_particles} particles "
                f"(source {resolution.particle_source.value}); "
                f"triton block {resolution.triton_selection.triton_block_s}, "
                f"intensity blocks {list(resolution.triton_selection.intensity_blocks)}.",
            )
            resolved_swarm = _get_value(
                runner.settings, "swarm_size", pso_payload.get("swarm_size")
            )
            resolved_swarms = _get_value(
                runner.settings, "n_swarms", pso_payload.get("n_swarms")
            )
            if isinstance(resolved_swarm, int):
                pso_payload["swarm_size"] = resolved_swarm
            if isinstance(resolved_swarms, int):
                pso_payload["n_swarms"] = resolved_swarms
        if phase == "tuning":
            set_phase("preparing")
        emitter.emit(
            "run.metadata",
            metadata=runner.metadata,
            n_reflections=int(runner.n_reflections),
            use_multi_gpu=bool(runner.use_multi_gpu),
            total_runs=total_runs,
            total_iterations=total_iterations,
        )
        emitter.log(
            "info",
            f"Resolved backend {runner.metadata.get('resolved_backend')} on {runner.metadata.get('device')} (seed {runner.metadata.get('seed')}, {runner.n_reflections} reflections).",
        )
        if launch.get("memory_opt"):
            emitter.log(
                "info",
                "Running memory-friendly warm-up evaluation (one gradient-free particle).",
            )
            try:
                runner.warm_memory()
                emitter.log("info", "Memory warm-up evaluation completed.")
            except Exception as exc:
                emitter.warn(
                    f"Memory warm-up evaluation failed: {exc}; continuing with the run."
                )
        if cancel_event.is_set():
            raise RunCancelled("Cancelled before optimisation")
        result = runner.run()
        set_phase("finalising")
        elapsed_total = time.monotonic() - start_time
        metadata = dict(runner.metadata)
        if result.metadata:
            metadata.update(result.metadata)
        if emitter.completed_iterations == 0:
            raise RuntimeError("Runner completed no optimisation iterations")
        emitter.log(
            "info",
            f"Run completed: best χ² {best_chisqd:.3f} at iteration {best_iteration_number} (run {int(best_run_index or 0) + 1}), {elapsed_total:.1f}s.",
        )
        emitter.emit(
            "run.completed",
            summary={
                "best_chisqd": best_chisqd,
                "best_chisqd_with_h": best_with_h,
                "profile_chisqd": best_profile,
                "profile_ratio": best_profile_ratio,
                "md_factor": best_md_factor,
                "best_iteration_index": best_iteration_index,
                "best_run_index": best_run_index,
                "best_iteration": best_iteration_number,
                "completed_iterations": emitter.completed_iterations,
                "total_iterations": total_runs * total_iterations,
                "selected_lr": _safe_float(runner.learning_rate),
                "elapsed_seconds": elapsed_total,
                "resolved_backend": metadata.get("resolved_backend"),
                "device": metadata.get("device"),
                "seed": metadata.get("seed"),
            },
            metadata=metadata,
            artifacts=cif_artifacts,
            warnings=emitter.warnings,
        )

    except RunCancelled as exc:
        emitter.log("warning", f"Run cancelled: {exc}.")
        emitter.emit(
            "run.cancelled",
            message=str(exc),
            completed_iterations=emitter.completed_iterations,
            best_chisqd=best_chisqd,
            artifacts=cif_artifacts,
            warnings=emitter.warnings,
        )
    except Exception as exc:  # noqa: BLE001 - structured failure boundary
        raw = f"{type(exc).__name__}: {exc}"
        trace = traceback.format_exc(limit=6)
        lower = raw.lower()
        is_oom = (
            isinstance(exc, MemoryError)
            or type(exc).__name__ == "OutOfMemoryError"
            or "out of memory" in lower
            or "outofmemory" in lower
        )
        if is_oom:
            code = "oom"
            message = "GPU or host memory ran out during the run."
            recovery = [
                "Reduce total particles (swarms × particles per swarm).",
                "Reduce the reflection percentage or enable memory-friendly warm-up.",
                "Switch to CPU or a single GPU, or use Duplicate run with reduced load.",
            ]
        elif phase in {"preparing", "tuning"}:
            code = "prepare_failed"
            message = "Could not prepare the structure for this run."
            recovery = [
                "Check the input files and validation issues, then try again.",
                "Open the run log for the raw error details.",
            ]
        elif phase == "learning_rate":
            code = "learning_rate_failed"
            message = "The learning-rate search failed."
            recovery = [
                "Turn off Find learning rate and set a manual learning rate.",
                "Reduce particles or reflections, or try a different device/backend.",
            ]
        else:
            code = "runtime_error"
            message = "The optimisation failed with an unexpected error."
            recovery = [
                "Open the run log for the raw error details.",
                "Duplicate the run with adjusted settings or backend Auto.",
            ]
        emitter.log("error", f"Run failed ({code}): {raw}")
        emitter.emit(
            "run.failed",
            error={
                "code": code,
                "message": message,
                "phase": phase,
                "recovery": recovery,
                "raw": (raw + "\n" + trace)[:4000],
            },
            completed_iterations=emitter.completed_iterations,
            best_chisqd=best_chisqd,
            artifacts=cif_artifacts,
            warnings=emitter.warnings,
        )
    finally:
        try:
            event_queue.close()
            event_queue.join_thread()
        except Exception:
            pass
