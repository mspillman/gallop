"""Particle-count throughput probing and standalone auto-population selection.

The module owns the device-side measurement path for opt-in automatic particle
population tuning. It reuses the real local-optimiser configuration, input
preparation, forward/backward step, loss, restraint, preferred-orientation,
profile and backend dispatch path, then predicts a full GALLOP iteration time
from the measured step time and PSO-update overhead. Candidate peak memory is
recorded as the incremental peak above the pre-candidate allocation baseline;
per-step wall timing brackets each step with explicit device synchronisation so
host dispatch overhead is included in the measured step duration.

Public integration surface:

* :func:`validate_particle_tuning_context` rejects CPU and multi-GPU contexts
  with :class:`ParticleTuningValidationError` before any probe or cache work.
* :func:`generate_particle_candidates` builds a bounded, log-spaced candidate
  list of totals that are positive multiples of fixed ``swarm_size``,
  including the requested swarm count and nearby larger swarm-count multiples.
* :func:`probe_particle_throughput` measures an explicit or generated candidate
  set with warm-up, explicit device synchronisation, robust median step timing,
  incremental peak-memory capture, OOM handling and time/memory/plateau stop
  rules.
* :func:`tune_particle_count` wraps the probe with the schema-versioned tuning
  cache, plateau selection, fixed-``swarm_size`` rounding and a clean manual
  fallback. Automatic population tuning selects the number of swarms while
  keeping particles per swarm fixed.
  Callers supply the cache directory (for example a workspace tuning folder).

Auto probing requires a single CUDA device. The configured structure must
already carry its PXRD data, Z-matrices and any restraints, matching the
structure prepared by the run orchestrator. Probe functions do not mutate the
structure and preserve PyTorch/NumPy/Python random state so probing cannot
alter subsequent optimisation trajectories.
"""

from __future__ import annotations

import hashlib
import logging
import math
import random
import statistics
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum, StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch

import gallop
from gallop.api.metadata import resolved_backend_metadata
from gallop.api.runner_devices import triton_version
from gallop.api.runner_models import is_out_of_memory_error
from gallop.core import restraints as restraints_core
from gallop.core.backends import run_cache_scope, triton_available
from gallop.core.device import resolve_device
from gallop.optim.local.config import (
    MinimiseConfig,
    MinimiseOverrides,
    resolve_config,
)
from gallop.optim.local.loop import evaluate_chisqd
from gallop.optim.local.losses import get_loss
from gallop.optim.local.preparation import (
    PreparedRun,
    iteration_geometry_inputs,
    prepare_run,
)
from gallop.optim.schedules import update_learning_rate
from gallop.optim.settings import Settings
from gallop.optim.swarm import Swarm
from gallop.tuning import (
    TUNING_CACHE_SCHEMA_VERSION,
    CandidateMeasurement,
    ParticleTuningResult,
    TuningCache,
    TuningCacheEntry,
    TuningProvenance,
    TuningSource,
    cache_key_for,
    derive_swarm_count,
    payload_fingerprint,
    predict_iteration_seconds,
    round_particles_to_swarm_size_multiple,
    select_plateau_candidate,
)

if TYPE_CHECKING:
    from gallop.core.crystal import Crystal

logger = logging.getLogger(__name__)

DEFAULT_PROBE_WARMUP_STEPS = 2
DEFAULT_PROBE_TIMED_STEPS = 5
DEFAULT_PROBE_CANDIDATE_START = 1000
DEFAULT_PROBE_MAX_CANDIDATES = 20
DEFAULT_PROBE_PLATEAU_GAIN = 0.03
DEFAULT_PSO_OVERHEAD_TIMED_STEPS = 3

_CACHE_LAYER = "particle_count_swarms"
_CACHE_PAYLOAD_VERSION = 2
_TIME_BUDGET_FAILURE = "probe time budget exhausted"
_MEMORY_BUDGET_FAILURE = "peak memory exceeds configured memory budget"


class ParticleTuningValidationError(ValueError):
    """Raised when automatic particle tuning is requested in an unsupported context."""


class ProbeStopReason(StrEnum):
    """Reason the candidate sweep stopped probing."""

    COMPLETED = "completed"
    PLATEAU = "plateau"
    MEMORY_BUDGET = "memory_budget"
    OUT_OF_MEMORY = "out_of_memory"
    TIME_BUDGET = "time_budget"


@dataclass(frozen=True, slots=True)
class ParticleProbeResult:
    """Summary-only result of measuring a sequence of particle-count candidates.

    Attributes:
        measurements: Candidate measurements in probe order, including failed
            candidates with their failure reasons.
        requested_particles: Configured total particle count the probe included
            as its reference candidate (``requested_n_swarms * swarm_size``).
        requested_n_swarms: Configured number of PSO swarms at probe time.
        swarm_size: Fixed particles per swarm used for every candidate and for
            deriving each candidate's PSO overhead swarm count.
        n_local_iterations: Configured local-optimiser steps per GALLOP
            iteration used for iteration-time predictions.
        device: Resolved CUDA device string used for the probe.
        gpu_name: Device name reported by PyTorch, when available.
        stop_reason: Why candidate probing stopped.
        elapsed_seconds: Wall-clock duration of the probe sweep.
        memory_budget_bytes: Effective incremental memory budget, when known.
        pso_overhead_seconds: Measured PSO update overhead for the
            highest-throughput candidate, when measurable.
        candidate_particles: Candidate totals actually attempted or queued;
            every total is a positive multiple of ``swarm_size``.
    """

    measurements: tuple[CandidateMeasurement, ...]
    requested_particles: int
    requested_n_swarms: int
    swarm_size: int
    n_local_iterations: int
    device: str
    gpu_name: str | None
    stop_reason: ProbeStopReason
    elapsed_seconds: float
    memory_budget_bytes: int | None = None
    pso_overhead_seconds: float | None = None
    candidate_particles: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class _CandidateProbeOutcome:
    """One candidate measurement paired with its measured PSO update overhead."""

    measurement: CandidateMeasurement
    pso_overhead_seconds: float | None


def validate_particle_tuning_context(
    settings: Settings,
    device: torch.device | str | None = None,
) -> torch.device:
    """Resolve and validate a single-CUDA context for automatic particle tuning.

    Args:
        settings: Frozen optimiser settings whose ``device`` field supplies the
            default device request.
        device: Optional explicit device override taking precedence over
            ``settings.device``.

    Returns:
        Concrete CUDA :class:`torch.device` suitable for probing.

    Raises:
        ParticleTuningValidationError: If the run requests multi-GPU dispatch,
            resolves to CPU, or cannot resolve CUDA.
    """
    if settings.device == "multi":
        raise ParticleTuningValidationError(
            "automatic particle-count tuning supports a single CUDA device; "
            "multi-GPU tuning is not supported"
        )
    requested: torch.device | str | None = settings.device if device is None else device
    if isinstance(requested, str) and requested.strip().lower() in {
        "multi",
        "multiple gpus",
    }:
        raise ParticleTuningValidationError(
            "automatic particle-count tuning supports a single CUDA device; "
            "multi-GPU tuning is not supported"
        )
    try:
        resolved = resolve_device(requested)
    except ValueError as exc:
        raise ParticleTuningValidationError(str(exc)) from exc
    if resolved.type != "cuda":
        raise ParticleTuningValidationError(
            "automatic particle-count tuning requires a single CUDA device; "
            f"resolved device is {resolved}"
        )
    return resolved


def generate_particle_candidates(
    requested_n_swarms: int,
    swarm_size: int,
    *,
    max_particles: int | None = None,
    max_candidates: int = DEFAULT_PROBE_MAX_CANDIDATES,
) -> tuple[int, ...]:
    """Generate a bounded, sorted, de-duplicated swarm-multiple candidate set.

    Every returned total is a positive integer multiple of the fixed
    ``swarm_size``. Absolute log-spaced totals double from one swarm or roughly
    ``DEFAULT_PROBE_CANDIDATE_START`` particles up to ``max_candidates``
    entries, and the requested swarm count, nearby half/double/quadruple swarm
    counts and the largest whole-swarm multiple at or below ``max_particles``
    are added when in bounds.

    Args:
        requested_n_swarms: Currently configured number of PSO swarms.
        swarm_size: Fixed positive particles per PSO swarm.
        max_particles: Optional user maximum total particle count; ``None`` has
            no user cap.
        max_candidates: Maximum number of log-spaced base candidates to emit.

    Returns:
        Sorted tuple of candidate total particle counts within
        ``[swarm_size, max_particles]``; empty when ``max_particles`` is
        smaller than ``swarm_size``.

    Raises:
        ValueError: If a count is non-positive, ``max_particles`` is
            non-positive, or ``max_candidates`` is non-positive.
    """
    _require_positive_int("requested_n_swarms", requested_n_swarms)
    _require_positive_int("swarm_size", swarm_size)
    _require_positive_int("max_candidates", max_candidates)
    if max_particles is not None:
        _require_positive_int("max_particles", max_particles)
        if max_particles < swarm_size:
            return ()
    limit = max_particles
    start_swarms = max(1, math.ceil(DEFAULT_PROBE_CANDIDATE_START / swarm_size))
    raw: list[int] = []
    value = start_swarms * swarm_size
    for _ in range(max_candidates):
        if limit is not None and value > limit:
            break
        raw.append(value)
        value *= 2

    def add_swarm_count(count: int) -> None:
        """Append one whole-swarm total when it satisfies the user bounds."""
        if count <= 0:
            return
        candidate = count * swarm_size
        if limit is None or candidate <= limit:
            raw.append(candidate)

    add_swarm_count(max(1, requested_n_swarms // 2))
    add_swarm_count(requested_n_swarms)
    add_swarm_count(requested_n_swarms * 2)
    add_swarm_count(requested_n_swarms * 4)
    if limit is not None:
        add_swarm_count(limit // swarm_size)
    return tuple(sorted(set(raw)))


def probe_particle_throughput(
    structure: Crystal,
    settings: Settings,
    *,
    candidates: Sequence[int] | None = None,
    requested_n_swarms: int | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
    n_reflections: int | None = None,
    profile: bool = False,
    step: int = 1,
    learning_rate: float | None = None,
    warmup_steps: int = DEFAULT_PROBE_WARMUP_STEPS,
    timed_steps: int = DEFAULT_PROBE_TIMED_STEPS,
    probe_seconds: float | None = None,
    max_particles: int | None = None,
    memory_fraction: float | None = None,
    plateau_gain_threshold: float = DEFAULT_PROBE_PLATEAU_GAIN,
) -> ParticleProbeResult:
    """Measure local-optimiser throughput for candidate total particle counts.

    Each candidate runs the real local-optimiser step path (configuration,
    prepared inputs, geometry, intensities, chi-square, optional preferred
    orientation/profile, restraints, loss, backward pass, host minimum sync and
    optimiser step) with neighbour candidates sharing the same configuration.
    Compilation and allocator warm-up happen outside timing; each timed step is
    bracketed by explicit device synchronisation and the median wall duration
    is used for throughput and iteration-time prediction.

    Args:
        structure: Prepared GALLOP structure with data, Z-matrices and any
            restraints already attached.
        settings: Frozen optimiser/PSO/backend settings.
        candidates: Optional explicit candidate total particle counts. Every
            candidate must be a positive multiple of ``settings.swarm_size``;
            when omitted, :func:`generate_particle_candidates` builds the set.
        requested_n_swarms: Configured number of PSO swarms included in the
            generated candidate set; defaults to ``settings.n_swarms``. Each
            candidate total is ``candidate_swarms * settings.swarm_size``.
        device: Optional single CUDA device override.
        dtype: Floating-point dtype used by the local optimiser.
        n_reflections: Optional reflection subset size.
        profile: Whether to use profile chi-squared.
        step: Profile sampling step used with ``profile``.
        learning_rate: Optional explicit learning rate; defaults to
            ``settings.lr``.
        warmup_steps: Number of unmeasured warm-up optimiser steps per candidate.
        timed_steps: Maximum number of measured optimiser steps per candidate.
        probe_seconds: Total probe time budget; defaults to
            ``settings.auto_probe_seconds``.
        max_particles: Optional user maximum total particle count; defaults to
            ``settings.auto_max_particles`` where ``0`` means no limit.
        memory_fraction: Fraction of free device memory usable for one
            candidate; defaults to ``settings.auto_memory_fraction``.
        plateau_gain_threshold: Stop when a candidate's throughput gain over the
            previous successful candidate is below this fraction.

    Returns:
        Summary-only :class:`ParticleProbeResult` with candidate measurements,
        stop reason, memory budget and PSO overhead estimate.

    Raises:
        ParticleTuningValidationError: If the device context is not a single
            CUDA device.
        ValueError: If probe options are invalid or explicit candidates are
            non-positive.
    """
    resolved_device = validate_particle_tuning_context(settings, device)
    resolved_n_swarms, swarm_size = _resolve_requested_population(
        settings, requested_n_swarms
    )
    resolved_requested = resolved_n_swarms * swarm_size
    effective_probe_seconds = _resolve_probe_seconds(settings, probe_seconds)
    effective_max_particles = _resolve_max_particles(settings, max_particles)
    effective_memory_fraction = _resolve_memory_fraction(settings, memory_fraction)
    _validate_probe_options(
        warmup_steps=warmup_steps,
        timed_steps=timed_steps,
        probe_seconds=effective_probe_seconds,
        memory_fraction=effective_memory_fraction,
        plateau_gain_threshold=plateau_gain_threshold,
        n_local_iterations=settings.n_LO_iters,
    )
    candidate_particles = _resolve_candidate_list(
        candidates,
        requested_n_swarms=resolved_n_swarms,
        swarm_size=swarm_size,
        max_particles=effective_max_particles,
    )
    _clear_cuda_cache()
    free_bytes = _cuda_free_memory(resolved_device)
    memory_budget_bytes = (
        None if free_bytes is None else int(free_bytes * effective_memory_fraction)
    )
    start = time.monotonic()
    deadline = start + effective_probe_seconds

    def measure(candidate: int) -> _CandidateProbeOutcome:
        """Run one real candidate measurement on the resolved CUDA device."""
        return _measure_real_candidate(
            structure,
            settings,
            candidate,
            device=resolved_device,
            dtype=dtype,
            n_reflections=n_reflections,
            profile=profile,
            step=step,
            learning_rate=learning_rate,
            warmup_steps=warmup_steps,
            timed_steps=timed_steps,
            deadline=deadline,
            memory_budget_bytes=memory_budget_bytes,
        )

    with _preserve_rng_state():
        measurements, stop_reason, pso_overhead_seconds = _probe_candidates(
            candidate_particles,
            measure=measure,
            deadline=deadline,
            clock=time.monotonic,
            memory_budget_bytes=memory_budget_bytes,
            plateau_gain_threshold=plateau_gain_threshold,
        )
    elapsed_seconds = max(0.0, time.monotonic() - start)
    gpu_name: str | None
    try:
        gpu_name = str(_gpu_metadata(resolved_device)["name"])
    except Exception:
        gpu_name = None
    return ParticleProbeResult(
        measurements=measurements,
        requested_particles=resolved_requested,
        requested_n_swarms=resolved_n_swarms,
        swarm_size=swarm_size,
        n_local_iterations=int(settings.n_LO_iters),
        device=str(resolved_device),
        gpu_name=gpu_name,
        stop_reason=stop_reason,
        elapsed_seconds=elapsed_seconds,
        memory_budget_bytes=memory_budget_bytes,
        pso_overhead_seconds=pso_overhead_seconds,
        candidate_particles=candidate_particles,
    )


def tune_particle_count(
    structure: Crystal,
    settings: Settings,
    *,
    cache_dir: Path | str | None = None,
    candidates: Sequence[int] | None = None,
    requested_n_swarms: int | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
    n_reflections: int | None = None,
    profile: bool = False,
    step: int = 1,
    learning_rate: float | None = None,
    force_refresh: bool = False,
    warmup_steps: int = DEFAULT_PROBE_WARMUP_STEPS,
    timed_steps: int = DEFAULT_PROBE_TIMED_STEPS,
    probe_seconds: float | None = None,
    plateau_gain_threshold: float = DEFAULT_PROBE_PLATEAU_GAIN,
) -> ParticleTuningResult:
    """Resolve an automatic particle population using cache, probe or fallback.

    In ``manual`` mode the configured population (``settings.n_swarms *
    settings.swarm_size``) is returned with :class:`TuningSource.MANUAL`
    provenance without touching the CUDA device or cache. In
    ``auto_throughput`` mode the function validates a single-CUDA context,
    reads a valid cache entry when available unless ``force_refresh`` is true,
    otherwise probes candidate totals that are whole multiples of the fixed
    ``settings.swarm_size`` and selects the smallest candidate whose measured
    local-step throughput is within 5% of the maximum observed throughput. The
    selected total is rounded to the nearest positive multiple of the fixed
    ``swarm_size``; the resolved number of swarms is ``selected_particles //
    swarm_size``. Failed or unusable probes return the configured manual
    population with :class:`TuningSource.FALLBACK` and a reason instead of
    raising.

    Args:
        structure: Prepared GALLOP structure with data, Z-matrices and any
            restraints already attached.
        settings: Frozen optimiser/PSO/backend settings; ``particle_count_mode``
            determines manual versus automatic resolution.
        cache_dir: Caller-supplied tuning cache directory; when ``None`` no
            cache entry is read or written.
        candidates: Optional explicit candidate total particle counts, each a
            positive multiple of ``settings.swarm_size``.
        requested_n_swarms: Configured number of PSO swarms; defaults to
            ``settings.n_swarms``. Particles per swarm stay fixed at
            ``settings.swarm_size`` and automatic resolution selects the
            resolved number of swarms.
        device: Optional single CUDA device override.
        dtype: Floating-point dtype used by the local optimiser.
        n_reflections: Optional reflection subset size.
        profile: Whether to use profile chi-squared.
        step: Profile sampling step used with ``profile``.
        learning_rate: Optional explicit learning rate; defaults to
            ``settings.lr``.
        force_refresh: Ignore any cached result and recompute from a fresh probe.
        warmup_steps: Number of unmeasured warm-up optimiser steps per candidate.
        timed_steps: Maximum number of measured optimiser steps per candidate.
        probe_seconds: Total probe time budget; defaults to
            ``settings.auto_probe_seconds``.
        plateau_gain_threshold: Probe stop threshold passed to
            :func:`probe_particle_throughput`.

    Returns:
        :class:`ParticleTuningResult` carrying resolved particles, fixed
        particles per swarm and resolved swarm count, measurements, predicted
        iteration time/throughput, memory and provenance. Never raises for
        probe failure or empty candidate sets.

    Raises:
        ParticleTuningValidationError: In automatic mode when the context is
            not a single CUDA device.
        ValueError: If option or count arguments are invalid.
    """
    resolved_requested_n_swarms, swarm_size = _resolve_requested_population(
        settings, requested_n_swarms
    )
    requested_mode = str(settings.particle_count_mode)
    if settings.particle_count_mode != "auto_throughput":
        return _manual_result(
            resolved_requested_n_swarms,
            swarm_size,
            source=TuningSource.MANUAL,
            requested_mode=requested_mode,
            fallback_reason=None,
        )
    resolved_device = validate_particle_tuning_context(settings, device)
    effective_probe_seconds = _resolve_probe_seconds(settings, probe_seconds)
    effective_max_particles = _resolve_max_particles(settings, max_particles=None)
    effective_memory_fraction = _resolve_memory_fraction(settings, memory_fraction=None)
    _validate_probe_options(
        warmup_steps=warmup_steps,
        timed_steps=timed_steps,
        probe_seconds=effective_probe_seconds,
        memory_fraction=effective_memory_fraction,
        plateau_gain_threshold=plateau_gain_threshold,
        n_local_iterations=int(settings.n_LO_iters),
    )
    effective_candidates = (
        None
        if candidates is None
        else tuple(sorted({int(candidate) for candidate in candidates}))
    )
    cache_key_payload = _build_cache_key_payload(
        structure,
        settings,
        device=resolved_device,
        dtype=dtype,
        n_reflections=n_reflections,
        profile=profile,
        step=step,
        learning_rate=learning_rate,
        requested_n_swarms=resolved_requested_n_swarms,
        probe_seconds=effective_probe_seconds,
        warmup_steps=warmup_steps,
        timed_steps=timed_steps,
        plateau_gain_threshold=plateau_gain_threshold,
        candidates=effective_candidates,
    )
    cache_key = cache_key_for(cache_key_payload)
    cache = None if cache_dir is None else TuningCache(cache_dir)
    if cache is not None and not force_refresh:
        entry = cache.read(cache_key)
        if entry is not None:
            cached = _result_from_cache_entry(
                entry,
                cache_key=cache_key,
                requested_mode=requested_mode,
                requested_n_swarms=resolved_requested_n_swarms,
                swarm_size=swarm_size,
            )
            if cached is not None:
                return cached
    probe_result = probe_particle_throughput(
        structure,
        settings,
        candidates=candidates,
        requested_n_swarms=resolved_requested_n_swarms,
        device=resolved_device,
        dtype=dtype,
        n_reflections=n_reflections,
        profile=profile,
        step=step,
        learning_rate=learning_rate,
        warmup_steps=warmup_steps,
        timed_steps=timed_steps,
        probe_seconds=effective_probe_seconds,
        max_particles=effective_max_particles,
        memory_fraction=effective_memory_fraction,
        plateau_gain_threshold=plateau_gain_threshold,
    )
    selected = select_plateau_candidate(probe_result.measurements)
    if selected is None:
        reason = _fallback_reason(probe_result)
        return _manual_result(
            resolved_requested_n_swarms,
            swarm_size,
            source=TuningSource.FALLBACK,
            requested_mode=requested_mode,
            fallback_reason=reason,
            measurements=probe_result.measurements,
            cache_key=cache_key,
        )
    selected_particles = round_particles_to_swarm_size_multiple(
        selected.candidate, swarm_size, rounding="nearest"
    )
    if (
        effective_max_particles is not None
        and selected_particles > effective_max_particles
    ):
        bounded = round_particles_to_swarm_size_multiple(
            effective_max_particles, swarm_size, rounding="down"
        )
        if bounded >= swarm_size:
            selected_particles = bounded
    selected_n_swarms = derive_swarm_count(selected_particles, swarm_size)
    predicted_iteration_seconds = selected.predicted_iteration_seconds
    predicted_throughput: float | None = None
    if (
        predicted_iteration_seconds is not None
        and math.isfinite(predicted_iteration_seconds)
        and predicted_iteration_seconds > 0.0
    ):
        predicted_throughput = selected_particles / predicted_iteration_seconds
    result = ParticleTuningResult(
        selected_particles=selected_particles,
        provenance=TuningProvenance(
            source=TuningSource.PROBE,
            cache_key=cache_key,
            requested_mode=requested_mode,
        ),
        selected_measurement=selected,
        measurements=probe_result.measurements,
        predicted_iteration_seconds=predicted_iteration_seconds,
        predicted_throughput=predicted_throughput,
        peak_memory_bytes=selected.peak_memory_bytes,
        n_swarms=selected_n_swarms,
        selected_swarm_size=swarm_size,
    )
    if cache is not None:
        try:
            cache.write(
                cache_key,
                _result_to_cache_payload(
                    result,
                    requested_n_swarms=resolved_requested_n_swarms,
                    swarm_size=swarm_size,
                ),
            )
        except OSError as exc:
            logger.warning("Could not write particle tuning cache entry: %s", exc)
    return result


def _require_positive_int(name: str, value: Any) -> int:
    """Validate and return a positive integer argument."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _resolve_requested_population(
    settings: Settings, requested_n_swarms: int | None
) -> tuple[int, int]:
    """Resolve requested swarm count and fixed particles per swarm."""
    swarm_size = _require_positive_int("swarm_size", int(settings.swarm_size))
    value: Any = (
        int(settings.n_swarms) if requested_n_swarms is None else requested_n_swarms
    )
    n_swarms = _require_positive_int("requested_n_swarms", value)
    return n_swarms, swarm_size


def _resolve_probe_seconds(settings: Settings, probe_seconds: float | None) -> float:
    """Resolve and validate the effective probe time budget."""
    value: Any = settings.auto_probe_seconds if probe_seconds is None else probe_seconds
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) <= 0.0
    ):
        raise ValueError("probe_seconds must be positive and finite")
    return float(value)


def _resolve_max_particles(settings: Settings, max_particles: int | None) -> int | None:
    """Resolve the effective user particle cap, treating zero as unlimited."""
    value: Any = settings.auto_max_particles if max_particles is None else max_particles
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("max_particles must be a non-negative integer or None")
    return None if value == 0 else int(value)


def _resolve_memory_fraction(
    settings: Settings, memory_fraction: float | None
) -> float:
    """Resolve and validate the usable free-memory fraction."""
    value: Any = (
        settings.auto_memory_fraction if memory_fraction is None else memory_fraction
    )
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) <= 0.0
        or float(value) > 1.0
    ):
        raise ValueError("memory_fraction must be finite and in (0, 1]")
    return float(value)


def _validate_probe_options(
    *,
    warmup_steps: int,
    timed_steps: int,
    probe_seconds: float,
    memory_fraction: float,
    plateau_gain_threshold: float,
    n_local_iterations: int,
) -> None:
    """Validate probe step, budget and plateau options."""
    _require_positive_int("warmup_steps", warmup_steps)
    _require_positive_int("timed_steps", timed_steps)
    _require_positive_int("n_LO_iters", n_local_iterations)
    if not math.isfinite(probe_seconds) or probe_seconds <= 0.0:
        raise ValueError("probe_seconds must be positive and finite")
    if not math.isfinite(memory_fraction) or not 0.0 < memory_fraction <= 1.0:
        raise ValueError("memory_fraction must be finite and in (0, 1]")
    if (
        not math.isfinite(plateau_gain_threshold)
        or plateau_gain_threshold < 0.0
        or plateau_gain_threshold > 1.0
    ):
        raise ValueError("plateau_gain_threshold must be finite and in [0, 1]")


def _resolve_candidate_list(
    candidates: Sequence[int] | None,
    *,
    requested_n_swarms: int,
    swarm_size: int,
    max_particles: int | None,
) -> tuple[int, ...]:
    """Resolve explicit swarm-multiple candidates or generate a bounded sequence."""
    if candidates is None:
        return generate_particle_candidates(
            requested_n_swarms,
            swarm_size,
            max_particles=max_particles,
        )
    resolved: list[int] = []
    for candidate in candidates:
        if isinstance(candidate, bool) or not isinstance(candidate, int):
            raise ValueError("candidate particle counts must be positive integers")
        if candidate <= 0:
            raise ValueError("candidate particle counts must be positive integers")
        if candidate % swarm_size != 0:
            raise ValueError(
                "candidate particle counts must be positive multiples of swarm_size"
            )
        if max_particles is not None and candidate > max_particles:
            continue
        resolved.append(candidate)
    return tuple(sorted(set(resolved)))


def _manual_result(
    requested_n_swarms: int,
    swarm_size: int,
    *,
    source: TuningSource,
    requested_mode: str,
    fallback_reason: str | None,
    measurements: tuple[CandidateMeasurement, ...] = (),
    cache_key: str | None = None,
) -> ParticleTuningResult:
    """Build a manual or fallback result keeping configured swarms and swarm size."""
    return ParticleTuningResult(
        selected_particles=requested_n_swarms * swarm_size,
        provenance=TuningProvenance(
            source=source,
            cache_key=cache_key,
            fallback_reason=fallback_reason,
            requested_mode=requested_mode,
        ),
        measurements=measurements,
        n_swarms=requested_n_swarms,
        selected_swarm_size=swarm_size,
    )


def _fallback_reason(probe_result: ParticleProbeResult) -> str:
    """Describe why a probe could not supply a usable candidate."""
    if not probe_result.measurements:
        if not probe_result.candidate_particles:
            return "no candidate particle counts within the configured bounds"
        return f"particle throughput probe produced no measurements ({probe_result.stop_reason.value})"
    failures = [
        f"{measurement.candidate}: {measurement.failure_reason}"
        for measurement in probe_result.measurements
        if not measurement.succeeded and measurement.failure_reason
    ]
    reason = (
        "particle throughput probe produced no usable candidate "
        f"({probe_result.stop_reason.value})"
    )
    if failures:
        reason = f"{reason}; " + "; ".join(failures[:3])
    return reason


def _build_probe_overrides(
    *,
    n_iterations: int,
    device: torch.device,
    dtype: torch.dtype,
    n_reflections: int | None,
    profile: bool,
    step: int,
    learning_rate: float | None,
) -> MinimiseOverrides:
    """Build explicit local-optimiser overrides for one probe candidate."""
    return MinimiseOverrides(
        n_iterations=n_iterations,
        n_cooldown=None,
        device=device,
        dtype=dtype,
        n_reflections=n_reflections,
        learning_rate_schedule=None,
        b_bounds_1_cycle=None,
        check_min=1,
        optimizer=None,
        verbose=False,
        print_every=10,
        learning_rate=learning_rate,
        betas=None,
        eps=1e-8,
        loss=None,
        start_time=None,
        run=1,
        torsion_shadowing=None,
        Z_prime=None,
        mapping=False,
        save_trajectories=False,
        save_grad=False,
        save_loss=False,
        include_dw_factors=None,
        chisqd_solved=None,
        use_progress_bar=False,
        save_cif=False,
        progress_callback=None,
        use_restraints=None,
        restraint_weight_type=None,
        include_PO=None,
        po_axis=None,
        notebook=False,
        profile=profile,
        step=step,
    )


def _run_optimisation_step(
    prepared: PreparedRun,
    config: MinimiseConfig,
    step_index: int,
) -> None:
    """Execute one local-optimiser forward/backward/update step like the real loop."""
    optimiser = config.optimiser
    model = config.model
    optimizer = prepared.optimizer
    tensors = prepared.tensors
    optimizer.zero_grad()
    update_learning_rate(
        step_index,
        optimizer,
        optimiser.learning_rate,
        optimiser.learning_rate_schedule,
        optimiser.n_iterations,
        optimiser.n_cooldown,
        optimiser.b_bounds_1_cycle,
    )
    geometry_inputs = iteration_geometry_inputs(
        tensors,
        prepared.torsion_permutations,
        model.Z_prime,
    )
    chisqd, asymmetric_frac_coords = evaluate_chisqd(
        geometry_inputs.tensors,
        prepared.profile_tensors,
        prepared.po_tensors,
        config,
        prefer_atom_major=prepared.prefer_atom_major,
    )
    if model.use_restraints:
        if prepared.restraint_inputs is None:
            raise RuntimeError("restraint inputs were not prepared")
        restraint_penalty: torch.Tensor | int = restraints_core.get_restraint_penalties(
            asymmetric_frac_coords,
            prepared.restraint_inputs,
            coords_sample_major=not prepared.prefer_atom_major,
            backend=config.backend.restraint_backend,
            triton_block_s=config.backend.triton_block_s,
        )
    else:
        restraint_penalty = 0
    loss_value = get_loss(
        chisqd,
        restraint_penalty,
        optimiser.loss,
        model.restraint_weight_type,
    )
    torch.autograd.backward(loss_value)
    if step_index == 0 or step_index % optimiser.check_min == 0:
        torch.min(chisqd.detach()).item()
    optimizer.step()


def _measure_real_candidate(
    structure: Crystal,
    settings: Settings,
    candidate: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    n_reflections: int | None,
    profile: bool,
    step: int,
    learning_rate: float | None,
    warmup_steps: int,
    timed_steps: int,
    deadline: float | None,
    memory_budget_bytes: int | None,
) -> _CandidateProbeOutcome:
    """Measure one candidate on the configured device through the real step path."""
    baseline_allocated = _cuda_memory_allocated(device)
    _reset_cuda_peak_memory_stats(device)
    prepared: PreparedRun | None = None
    step_times: list[float] = []
    peak_memory_bytes: int | None = None
    try:
        with run_cache_scope():
            probe_iterations = max(
                int(settings.n_LO_iters), warmup_steps + timed_steps + 1
            )
            overrides = _build_probe_overrides(
                n_iterations=probe_iterations,
                device=device,
                dtype=dtype,
                n_reflections=n_reflections,
                profile=profile,
                step=step,
                learning_rate=learning_rate,
            )
            config = resolve_config(structure, settings, overrides)
            prepared = prepare_run(
                structure,
                config,
                external=None,
                internal=None,
                n_samples=candidate,
            )
            step_index = 0
            for _ in range(warmup_steps):
                if deadline is not None and time.monotonic() >= deadline:
                    peak_memory_bytes = _peak_memory_incremental(
                        device, baseline_allocated
                    )
                    return _CandidateProbeOutcome(
                        CandidateMeasurement.failed(
                            candidate,
                            _TIME_BUDGET_FAILURE,
                            peak_memory_bytes=peak_memory_bytes,
                        ),
                        None,
                    )
                _run_optimisation_step(prepared, config, step_index)
                step_index += 1
            _synchronize_device(device)
            _reset_cuda_peak_memory_stats(device)
            for _ in range(timed_steps):
                if deadline is not None and time.monotonic() >= deadline:
                    break
                _synchronize_device(device)
                step_start = time.perf_counter()
                _run_optimisation_step(prepared, config, step_index)
                _synchronize_device(device)
                elapsed = time.perf_counter() - step_start
                step_index += 1
                if math.isfinite(elapsed) and elapsed > 0.0:
                    step_times.append(elapsed)
            _synchronize_device(device)
            peak_memory_bytes = _peak_memory_incremental(device, baseline_allocated)
            if not step_times:
                reason = (
                    _TIME_BUDGET_FAILURE
                    if deadline is not None and time.monotonic() >= deadline
                    else "candidate completed no timed optimiser steps"
                )
                return _CandidateProbeOutcome(
                    CandidateMeasurement.failed(
                        candidate,
                        reason,
                        peak_memory_bytes=peak_memory_bytes,
                    ),
                    None,
                )
            if (
                memory_budget_bytes is not None
                and peak_memory_bytes is not None
                and peak_memory_bytes > memory_budget_bytes
            ):
                return _CandidateProbeOutcome(
                    CandidateMeasurement.failed(
                        candidate,
                        (
                            f"{_MEMORY_BUDGET_FAILURE}: peak {peak_memory_bytes} "
                            f"bytes exceeds budget {memory_budget_bytes} bytes"
                        ),
                        peak_memory_bytes=peak_memory_bytes,
                    ),
                    None,
                )
            median_step_seconds = float(statistics.median(step_times))
            external = prepared.tensors.external
            internal = prepared.tensors.internal
            pso_overhead_seconds: float | None = None
            if external is not None and internal is not None:
                pso_overhead_seconds = _measure_pso_overhead_seconds(
                    structure,
                    settings,
                    candidate,
                    external.detach().cpu().numpy(),
                    internal.detach().cpu().numpy(),
                    swarm_size=int(settings.swarm_size),
                    deadline=deadline,
                )
            predicted_iteration_seconds = predict_iteration_seconds(
                median_step_seconds,
                int(settings.n_LO_iters),
                pso_overhead_seconds=(
                    0.0 if pso_overhead_seconds is None else pso_overhead_seconds
                ),
                host_overhead_seconds=0.0,
            )
            throughput = float(candidate) / median_step_seconds
            return _CandidateProbeOutcome(
                CandidateMeasurement(
                    candidate=int(candidate),
                    throughput=throughput,
                    step_time_seconds=median_step_seconds,
                    predicted_iteration_seconds=predicted_iteration_seconds,
                    peak_memory_bytes=peak_memory_bytes,
                    succeeded=True,
                ),
                pso_overhead_seconds,
            )
    except (torch.cuda.OutOfMemoryError, MemoryError) as exc:
        peak_memory_bytes = _peak_memory_incremental(device, baseline_allocated)
        reason = f"out of memory: {exc}"
        return _CandidateProbeOutcome(
            CandidateMeasurement.failed(
                candidate,
                reason,
                peak_memory_bytes=peak_memory_bytes,
            ),
            None,
        )
    except RuntimeError as exc:
        if not is_out_of_memory_error(exc):
            raise
        peak_memory_bytes = _peak_memory_incremental(device, baseline_allocated)
        return _CandidateProbeOutcome(
            CandidateMeasurement.failed(
                candidate,
                f"out of memory: {exc}",
                peak_memory_bytes=peak_memory_bytes,
            ),
            None,
        )
    finally:
        prepared = None
        _safe_cleanup_device(device)


def _measure_pso_overhead_seconds(
    structure: Crystal,
    settings: Settings,
    candidate: int,
    external: np.ndarray,
    internal: np.ndarray,
    *,
    swarm_size: int,
    deadline: float | None,
    timed_steps: int = DEFAULT_PSO_OVERHEAD_TIMED_STEPS,
) -> float | None:
    """Measure PSO position-update time using the candidate's derived swarm count."""
    if swarm_size <= 0 or candidate <= 0:
        return None
    if candidate % swarm_size != 0:
        return None
    n_swarms = derive_swarm_count(candidate, swarm_size)
    effective_particles = candidate
    if deadline is not None and time.monotonic() >= deadline:
        return None
    try:
        if (
            structure.total_external_degrees_of_freedom is None
            or structure.total_internal_degrees_of_freedom is None
        ):
            structure.get_total_degrees_of_freedom(verbose=False)
        swarm = Swarm(
            crystal=structure,
            n_particles=effective_particles,
            n_swarms=n_swarms,
            settings=settings,
        )
        ext = np.ascontiguousarray(external[:effective_particles])
        intn = np.ascontiguousarray(internal[:effective_particles])
        chisqd = np.ones(effective_particles, dtype=np.float32)
        swarm.update_position(
            external=ext,
            internal=intn,
            chisqd=chisqd,
            run=1,
            verbose=False,
        )
        samples: list[float] = []
        for _ in range(max(1, timed_steps)):
            if deadline is not None and time.monotonic() >= deadline:
                break
            start = time.perf_counter()
            swarm.update_position(
                external=ext,
                internal=intn,
                chisqd=chisqd,
                run=1,
                verbose=False,
            )
            elapsed = time.perf_counter() - start
            if math.isfinite(elapsed) and elapsed > 0.0:
                samples.append(elapsed)
        if not samples:
            return None
        return float(statistics.median(samples))
    except Exception:
        return None


def _probe_candidates(
    candidates: Sequence[int],
    *,
    measure: Callable[[int], _CandidateProbeOutcome],
    deadline: float | None,
    clock: Callable[[], float],
    memory_budget_bytes: int | None,
    plateau_gain_threshold: float,
) -> tuple[tuple[CandidateMeasurement, ...], ProbeStopReason, float | None]:
    """Run candidate measurements with budget, memory, OOM and plateau stop rules."""
    measurements: list[CandidateMeasurement] = []
    previous_throughput: float | None = None
    stop_reason = ProbeStopReason.COMPLETED
    best_pso: tuple[float, float] | None = None
    for candidate in candidates:
        if deadline is not None and clock() >= deadline:
            stop_reason = ProbeStopReason.TIME_BUDGET
            break
        outcome = measure(candidate)
        measurement = outcome.measurement
        if (
            measurement.succeeded
            and memory_budget_bytes is not None
            and measurement.peak_memory_bytes is not None
            and measurement.peak_memory_bytes > memory_budget_bytes
        ):
            measurement = CandidateMeasurement.failed(
                measurement.candidate,
                (
                    f"{_MEMORY_BUDGET_FAILURE}: peak {measurement.peak_memory_bytes} "
                    f"bytes exceeds budget {memory_budget_bytes} bytes"
                ),
                peak_memory_bytes=measurement.peak_memory_bytes,
            )
        measurements.append(measurement)
        if measurement.succeeded:
            throughput = measurement.throughput
            if outcome.pso_overhead_seconds is not None and (
                best_pso is None or throughput > best_pso[0]
            ):
                best_pso = (throughput, outcome.pso_overhead_seconds)
            if previous_throughput is not None and previous_throughput > 0.0:
                gain = (throughput - previous_throughput) / previous_throughput
                if gain < plateau_gain_threshold:
                    stop_reason = ProbeStopReason.PLATEAU
                    break
            previous_throughput = throughput
            if deadline is not None and clock() >= deadline:
                stop_reason = ProbeStopReason.TIME_BUDGET
                break
            continue
        failure_reason = (measurement.failure_reason or "").lower()
        if "out of memory" in failure_reason:
            stop_reason = ProbeStopReason.OUT_OF_MEMORY
            break
        if "memory budget" in failure_reason:
            stop_reason = ProbeStopReason.MEMORY_BUDGET
            break
        if "time budget" in failure_reason:
            stop_reason = ProbeStopReason.TIME_BUDGET
            break
        if deadline is not None and clock() >= deadline:
            stop_reason = ProbeStopReason.TIME_BUDGET
            break
    pso_overhead = None if best_pso is None else best_pso[1]
    return tuple(measurements), stop_reason, pso_overhead


def _cuda_device_index(device: torch.device) -> int:
    """Return a concrete integer CUDA device index."""
    return 0 if device.index is None else int(device.index)


def _synchronize_device(device: torch.device) -> None:
    """Explicitly synchronize a CUDA device; no-op on CPU."""
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(_cuda_device_index(device))


def _clear_cuda_cache() -> None:
    """Release cached CUDA allocator blocks when CUDA is available."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _cuda_memory_allocated(device: torch.device) -> int | None:
    """Return current CUDA allocated bytes for a device, or None on CPU."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    return int(torch.cuda.memory_allocated(_cuda_device_index(device)))


def _cuda_max_memory_allocated(device: torch.device) -> int | None:
    """Return peak CUDA allocated bytes for a device, or None on CPU."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    return int(torch.cuda.max_memory_allocated(_cuda_device_index(device)))


def _reset_cuda_peak_memory_stats(device: torch.device) -> None:
    """Reset CUDA peak memory counters for a device when available."""
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(_cuda_device_index(device))


def _cuda_free_memory(device: torch.device) -> int | None:
    """Return free CUDA memory bytes for a device, or None on CPU."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    free, _total = torch.cuda.mem_get_info(_cuda_device_index(device))
    return int(free)


def _peak_memory_incremental(
    device: torch.device, baseline_allocated: int | None
) -> int | None:
    """Return incremental peak CUDA memory above the pre-candidate baseline."""
    if baseline_allocated is None:
        return None
    peak_allocated = _cuda_max_memory_allocated(device)
    if peak_allocated is None:
        return None
    return max(0, peak_allocated - baseline_allocated)


def _safe_cleanup_device(device: torch.device) -> None:
    """Synchronize and clear the CUDA cache after one candidate, swallowing cleanup errors."""
    try:
        _synchronize_device(device)
    except Exception:
        pass
    try:
        _clear_cuda_cache()
    except Exception:
        pass


def _gpu_metadata(device: torch.device) -> dict[str, Any]:
    """Return GPU name, compute capability and memory for a CUDA device."""
    index = _cuda_device_index(device)
    name = torch.cuda.get_device_name(index)
    major, minor = torch.cuda.get_device_capability(index)
    total_memory: int | None = None
    try:
        total_memory = int(torch.cuda.get_device_properties(index).total_memory)
    except Exception:
        total_memory = None
    return {
        "name": str(name),
        "compute_capability": f"sm_{major}{minor}",
        "total_memory_bytes": total_memory,
    }


def _runtime_metadata() -> dict[str, Any]:
    """Return runtime versions that affect kernel performance."""
    return {
        "torch": str(torch.__version__),
        "cuda": None if torch.version.cuda is None else str(torch.version.cuda),
        "triton": triton_version(),
    }


def _json_normalise(value: Any) -> Any:
    """Convert numpy and mapping values into strict JSON-serialisable structures."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(key): _json_normalise(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_normalise(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    as_dict = getattr(value, "as_dict", None)
    if callable(as_dict):
        return _json_normalise(as_dict())
    return str(value)


def _array_digest(value: Any) -> str:
    """Return a stable SHA-256 digest of one array's dtype, shape and bytes."""
    array = np.ascontiguousarray(np.asarray(value))
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("utf-8"))
    digest.update(str(array.shape).encode("utf-8"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def _sequence_length(value: Any) -> int:
    """Return a sequence length, treating None as empty."""
    if value is None:
        return 0
    return int(len(value))


def _structure_has_restraints(structure: Crystal, settings: Settings) -> bool:
    """Return whether settings or the structure declare any restraints."""
    return bool(
        settings.restraints
        or structure.distance_restraints
        or structure.angle_restraints
        or structure.torsion_restraints
    )


def _structure_degrees_of_freedom(structure: Crystal) -> dict[str, int | None]:
    """Return stable structure DoF totals, deriving them from fragments if unset."""
    totals: dict[str, int | None] = {
        "total": getattr(structure, "total_degrees_of_freedom", None),
        "external": getattr(structure, "total_external_degrees_of_freedom", None),
        "internal": getattr(structure, "total_internal_degrees_of_freedom", None),
        "position": getattr(structure, "total_position_degrees_of_freedom", None),
        "rotation": getattr(structure, "total_rotation_degrees_of_freedom", None),
    }
    if any(value is None for value in totals.values()) and structure.zmatrices:
        zmatrices = structure.zmatrices
        totals["total"] = sum(
            int(getattr(zmat, "degrees_of_freedom", 0) or 0) for zmat in zmatrices
        )
        totals["external"] = sum(
            int(getattr(zmat, "external_degrees_of_freedom", 0) or 0)
            for zmat in zmatrices
        )
        totals["internal"] = sum(
            int(getattr(zmat, "internal_degrees_of_freedom", 0) or 0)
            for zmat in zmatrices
        )
        totals["position"] = sum(
            int(getattr(zmat, "position_degrees_of_freedom", 0) or 0)
            for zmat in zmatrices
        )
        totals["rotation"] = sum(
            int(getattr(zmat, "rotation_degrees_of_freedom", 0) or 0)
            for zmat in zmatrices
        )
    return {key: None if value is None else int(value) for key, value in totals.items()}


def _structure_fingerprint_payload(structure: Crystal) -> dict[str, Any]:
    """Return the performance-relevant structure fingerprint payload."""
    zmatrices = []
    for zmat in structure.zmatrices:
        try:
            serialised = zmat.to_json(return_json=False)
        except Exception:
            serialised = {
                name: getattr(zmat, name)
                for name in (
                    "elements",
                    "elements_no_H",
                    "coords",
                    "coords_no_H",
                    "torsion_refinable_indices",
                    "torsion_refinable_indices_no_H",
                    "degrees_of_freedom",
                    "internal_degrees_of_freedom",
                )
                if hasattr(zmat, name)
            }
        zmatrices.append(_json_normalise(serialised))
    space_group = getattr(structure, "space_group", None)
    lattice = getattr(structure, "lattice", None)
    hkl = getattr(structure, "hkl", None)
    affine = getattr(structure, "affine_matrices", None)
    dof_totals = _structure_degrees_of_freedom(structure)
    payload: dict[str, Any] = {
        "ignore_H_atoms": bool(getattr(structure, "ignore_H_atoms", True)),
        "absorb_H_Z_increase": bool(getattr(structure, "absorb_H_Z_increase", False)),
        "absorb_H_occu_increase": bool(
            getattr(structure, "absorb_H_occu_increase", False)
        ),
        "radiation": str(getattr(structure, "radiation", "")),
        "temperature": getattr(structure, "temperature", None),
        "sg_number": getattr(structure, "sg_number", None),
        "sg_setting": getattr(structure, "sg_setting", None),
        "wavelength": getattr(structure, "wavelength", None),
        "centrosymmetric": getattr(structure, "centrosymmetric", None),
        "space_group": (
            None
            if space_group is None
            else _json_normalise(
                space_group.as_dict()
                if hasattr(space_group, "as_dict")
                else str(space_group)
            )
        ),
        "lattice": (
            None
            if lattice is None
            else _json_normalise(
                lattice.as_dict() if hasattr(lattice, "as_dict") else str(lattice)
            )
        ),
        "affine_matrices_digest": (None if affine is None else _array_digest(affine)),
        "hkl_shape": (None if hkl is None else list(np.asarray(hkl).shape)),
        "hkl_digest": None if hkl is None else _array_digest(hkl),
        "profile_length": _sequence_length(getattr(structure, "profile", None)),
        "baseline_peaks_length": _sequence_length(
            getattr(structure, "baseline_peaks", None)
        ),
        "n_contributing_peaks_length": _sequence_length(
            getattr(structure, "n_contributing_peaks", None)
        ),
        "zmatrices": zmatrices,
        "restraints": {
            "distance": _json_normalise(
                np.asarray(structure.distance_restraints).tolist()
                if structure.distance_restraints
                else []
            ),
            "angle": _json_normalise(
                np.asarray(structure.angle_restraints).tolist()
                if structure.angle_restraints
                else []
            ),
            "torsion": _json_normalise(
                np.asarray(structure.torsion_restraints).tolist()
                if structure.torsion_restraints
                else []
            ),
            "distance_no_H": _json_normalise(
                np.asarray(structure.distance_restraints_no_H).tolist()
                if structure.distance_restraints_no_H
                else []
            ),
            "angle_no_H": _json_normalise(
                np.asarray(structure.angle_restraints_no_H).tolist()
                if structure.angle_restraints_no_H
                else []
            ),
            "torsion_no_H": _json_normalise(
                np.asarray(structure.torsion_restraints_no_H).tolist()
                if structure.torsion_restraints_no_H
                else []
            ),
        },
        "total_degrees_of_freedom": dof_totals["total"],
        "total_external_degrees_of_freedom": dof_totals["external"],
        "total_internal_degrees_of_freedom": dof_totals["internal"],
        "total_position_degrees_of_freedom": dof_totals["position"],
        "total_rotation_degrees_of_freedom": dof_totals["rotation"],
        "cif_frac_coords_no_H_digest": (
            None
            if getattr(structure, "cif_frac_coords_no_H", None) is None
            else _array_digest(structure.cif_frac_coords_no_H)
        ),
        "cif_frac_coords_digest": (
            None
            if getattr(structure, "cif_frac_coords", None) is None
            else _array_digest(structure.cif_frac_coords)
        ),
    }
    return cast(dict[str, Any], _json_normalise(payload))


def _structure_fingerprint(structure: Crystal) -> str:
    """Return the canonical SHA-256 fingerprint for one prepared structure."""
    return payload_fingerprint(_structure_fingerprint_payload(structure))


def _settings_fingerprint_payload(
    settings: Settings,
    *,
    learning_rate: float | None,
    requested_n_swarms: int,
    n_reflections: int | None,
    profile: bool,
    step: int,
    probe_seconds: float,
    warmup_steps: int,
    timed_steps: int,
    plateau_gain_threshold: float,
    candidates: Sequence[int] | None,
) -> dict[str, Any]:
    """Return the performance-relevant settings and probe-policy payload."""
    return {
        "n_LO_iters": settings.n_LO_iters,
        "optim": settings.optim,
        "learning_rate": settings.lr if learning_rate is None else learning_rate,
        "learning_rate_schedule": settings.learning_rate_schedule,
        "n_cooldown": settings.n_cooldown,
        "loss": settings.loss,
        "restraint_weight_type": settings.restraint_weight_type,
        "restraints": settings.restraints,
        "torsion_shadowing": settings.torsion_shadowing,
        "Z_prime": settings.Z_prime,
        "shadow_iters": settings.shadow_iters,
        "include_PO": settings.include_PO,
        "PO_axis": settings.PO_axis,
        "include_dw_factors": settings.include_dw_factors,
        "reflection_percentage": settings.reflection_percentage,
        "ignore_H_atoms": settings.ignore_H_atoms,
        "temperature": settings.temperature,
        "backend": settings.backend,
        "geometry_backend": settings.geometry_backend,
        "intensities_backend": settings.intensities_backend,
        "triton_block_s": settings.triton_block_s,
        "triton_block_mode": settings.triton_block_mode,
        "intensity_triton_blocks": settings.intensity_triton_blocks,
        "allow_compile": settings.allow_compile,
        "compile_mode": settings.compile_mode,
        "n_swarms": settings.n_swarms,
        "swarm_size": settings.swarm_size,
        "global_update": settings.global_update,
        "global_update_freq": settings.global_update_freq,
        "randomise_worst": settings.randomise_worst,
        "randomise_percentage": settings.randomise_percentage,
        "randomise_freq": settings.randomise_freq,
        "c1": settings.c1,
        "c2": settings.c2,
        "inertia_type": settings.inertia_type,
        "inertia": settings.inertia,
        "inertia_bounds": settings.inertia_bounds,
        "limit_velocity": settings.limit_velocity,
        "vmax": settings.vmax,
        "pso_representation": settings.pso_representation,
        "pso_quat_correct": settings.pso_quat_correct,
        "pso_haar_init": settings.pso_haar_init,
        "pso_asu": settings.pso_asu,
        "pso_perm": settings.pso_perm,
        "pso_clamp_frac": settings.pso_clamp_frac,
        "auto_max_particles": settings.auto_max_particles,
        "auto_memory_fraction": settings.auto_memory_fraction,
        "auto_probe_seconds": settings.auto_probe_seconds,
        "probe_seconds": probe_seconds,
        "requested_n_swarms": requested_n_swarms,
        "requested_particles": requested_n_swarms * int(settings.swarm_size),
        "n_reflections": n_reflections,
        "profile": profile,
        "step": step,
        "warmup_steps": warmup_steps,
        "timed_steps": timed_steps,
        "plateau_gain_threshold": plateau_gain_threshold,
        "candidates": None if candidates is None else list(candidates),
    }


def _build_cache_key_payload(
    structure: Crystal,
    settings: Settings,
    *,
    device: torch.device,
    dtype: torch.dtype,
    n_reflections: int | None,
    profile: bool,
    step: int,
    learning_rate: float | None,
    requested_n_swarms: int,
    probe_seconds: float,
    warmup_steps: int,
    timed_steps: int,
    plateau_gain_threshold: float,
    candidates: Sequence[int] | None,
) -> dict[str, Any]:
    """Build the canonical cache-key payload for one particle tuning context."""
    backend_metadata = resolved_backend_metadata(
        settings,
        is_cuda=True,
        triton_available=triton_available(),
        has_restraints=_structure_has_restraints(structure, settings),
        strict=True,
    )
    settings_payload = _json_normalise(
        _settings_fingerprint_payload(
            settings,
            learning_rate=learning_rate,
            requested_n_swarms=requested_n_swarms,
            n_reflections=n_reflections,
            profile=profile,
            step=step,
            probe_seconds=probe_seconds,
            warmup_steps=warmup_steps,
            timed_steps=timed_steps,
            plateau_gain_threshold=plateau_gain_threshold,
            candidates=candidates,
        )
    )
    payload = _json_normalise(
        {
            "layer": _CACHE_LAYER,
            "payload_version": _CACHE_PAYLOAD_VERSION,
            "schema_version": TUNING_CACHE_SCHEMA_VERSION,
            "gallop_version": str(gallop.__version__),
            "gpu": _gpu_metadata(device),
            "runtime": _runtime_metadata(),
            "backend": backend_metadata,
            "dtype": str(dtype),
            "device": str(device),
            "structure_fingerprint": _structure_fingerprint(structure),
            "settings_fingerprint": payload_fingerprint(settings_payload),
            "requested_n_swarms": requested_n_swarms,
            "swarm_size": int(settings.swarm_size),
            "requested_particles": requested_n_swarms * int(settings.swarm_size),
        }
    )
    return cast(dict[str, Any], payload)


def _measurement_to_payload(measurement: CandidateMeasurement) -> dict[str, Any]:
    """Serialise one candidate measurement into a compact cache payload."""
    return {
        "candidate": int(measurement.candidate),
        "throughput": float(measurement.throughput),
        "step_time_seconds": measurement.step_time_seconds,
        "predicted_iteration_seconds": measurement.predicted_iteration_seconds,
        "peak_memory_bytes": measurement.peak_memory_bytes,
        "succeeded": bool(measurement.succeeded),
        "failure_reason": measurement.failure_reason,
    }


def _measurement_from_payload(payload: Any) -> CandidateMeasurement | None:
    """Parse one cached measurement payload, returning None when malformed."""
    if not isinstance(payload, dict):
        return None
    try:
        candidate = payload["candidate"]
        throughput = payload["throughput"]
        succeeded = payload["succeeded"]
        if (
            isinstance(candidate, bool)
            or not isinstance(candidate, int)
            or isinstance(throughput, bool)
            or not isinstance(throughput, (int, float))
            or not isinstance(succeeded, bool)
        ):
            return None
        step_time = payload.get("step_time_seconds")
        predicted = payload.get("predicted_iteration_seconds")
        peak_memory = payload.get("peak_memory_bytes")
        failure_reason = payload.get("failure_reason")
        for value in (step_time, predicted):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, (int, float))
            ):
                return None
        if peak_memory is not None and (
            isinstance(peak_memory, bool) or not isinstance(peak_memory, int)
        ):
            return None
        if failure_reason is not None and not isinstance(failure_reason, str):
            return None
        return CandidateMeasurement(
            candidate=candidate,
            throughput=float(throughput),
            step_time_seconds=None if step_time is None else float(step_time),
            predicted_iteration_seconds=(
                None if predicted is None else float(predicted)
            ),
            peak_memory_bytes=peak_memory,
            succeeded=succeeded,
            failure_reason=failure_reason,
        )
    except (KeyError, TypeError, ValueError):
        return None


def _result_to_cache_payload(
    result: ParticleTuningResult,
    *,
    requested_n_swarms: int,
    swarm_size: int,
) -> dict[str, Any]:
    """Serialise one resolved tuning result into a compact cache payload."""
    return {
        "layer": _CACHE_LAYER,
        "payload_version": _CACHE_PAYLOAD_VERSION,
        "schema_version": TUNING_CACHE_SCHEMA_VERSION,
        "requested_n_swarms": requested_n_swarms,
        "swarm_size": swarm_size,
        "selected_particles": int(result.selected_particles),
        "selected_candidate": (
            None
            if result.selected_measurement is None
            else int(result.selected_measurement.candidate)
        ),
        "selected_swarm_size": result.selected_swarm_size,
        "selected_n_swarms": result.n_swarms,
        "measurements": [
            _measurement_to_payload(measurement) for measurement in result.measurements
        ],
        "predicted_iteration_seconds": result.predicted_iteration_seconds,
        "predicted_throughput": result.predicted_throughput,
        "peak_memory_bytes": result.peak_memory_bytes,
    }


def _result_from_cache_entry(
    entry: TuningCacheEntry,
    *,
    cache_key: str,
    requested_mode: str,
    requested_n_swarms: int,
    swarm_size: int,
) -> ParticleTuningResult | None:
    """Parse a cache entry into a result with cache provenance, or None on corruption."""
    payload = entry.payload
    if payload.get("layer") != _CACHE_LAYER:
        return None
    if payload.get("payload_version") != _CACHE_PAYLOAD_VERSION:
        return None
    if payload.get("requested_n_swarms") != requested_n_swarms:
        return None
    if payload.get("swarm_size") != swarm_size:
        return None
    raw_measurements = payload.get("measurements")
    if not isinstance(raw_measurements, list):
        return None
    measurements: list[CandidateMeasurement] = []
    for raw in raw_measurements:
        parsed = _measurement_from_payload(raw)
        if parsed is None:
            return None
        measurements.append(parsed)
    selected_candidate = payload.get("selected_candidate")
    selected_measurement: CandidateMeasurement | None = None
    if selected_candidate is not None:
        if isinstance(selected_candidate, bool) or not isinstance(
            selected_candidate, int
        ):
            return None
        matches = [
            measurement
            for measurement in measurements
            if measurement.candidate == selected_candidate and measurement.succeeded
        ]
        if not matches:
            return None
        selected_measurement = max(matches, key=lambda item: item.throughput)
    selected_particles = payload.get("selected_particles")
    selected_n_swarms = payload.get("selected_n_swarms")
    selected_swarm_size = payload.get("selected_swarm_size")
    predicted_iteration = payload.get("predicted_iteration_seconds")
    predicted_throughput = payload.get("predicted_throughput")
    peak_memory = payload.get("peak_memory_bytes")
    if (
        isinstance(selected_particles, bool)
        or not isinstance(selected_particles, int)
        or isinstance(selected_n_swarms, bool)
        or not isinstance(selected_n_swarms, int)
        or isinstance(selected_swarm_size, bool)
        or not isinstance(selected_swarm_size, int)
    ):
        return None
    if selected_swarm_size != swarm_size:
        return None
    if selected_n_swarms * selected_swarm_size != selected_particles:
        return None
    for value in (predicted_iteration, predicted_throughput):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, (int, float))
        ):
            return None
    if peak_memory is not None and (
        isinstance(peak_memory, bool) or not isinstance(peak_memory, int)
    ):
        return None
    cache_age_seconds = max(0.0, time.time() - entry.created_at)
    try:
        return ParticleTuningResult(
            selected_particles=selected_particles,
            provenance=TuningProvenance(
                source=TuningSource.CACHE,
                cache_key=cache_key,
                cache_age_seconds=cache_age_seconds,
                requested_mode=requested_mode,
            ),
            selected_measurement=selected_measurement,
            measurements=tuple(measurements),
            predicted_iteration_seconds=(
                None if predicted_iteration is None else float(predicted_iteration)
            ),
            predicted_throughput=(
                None if predicted_throughput is None else float(predicted_throughput)
            ),
            peak_memory_bytes=peak_memory,
            n_swarms=selected_n_swarms,
            selected_swarm_size=selected_swarm_size,
        )
    except (TypeError, ValueError):
        return None


@contextmanager
def _preserve_rng_state() -> Iterator[None]:
    """Preserve Python, NumPy and PyTorch random state across a probe."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_states = None
    if torch.cuda.is_available():
        try:
            cuda_states = torch.cuda.get_rng_state_all()
        except Exception:
            cuda_states = None
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)
        if cuda_states is not None:
            try:
                torch.cuda.set_rng_state_all(cuda_states)
            except Exception:
                pass


__all__ = [
    "DEFAULT_PROBE_CANDIDATE_START",
    "DEFAULT_PROBE_MAX_CANDIDATES",
    "DEFAULT_PROBE_PLATEAU_GAIN",
    "DEFAULT_PROBE_TIMED_STEPS",
    "DEFAULT_PROBE_WARMUP_STEPS",
    "ParticleProbeResult",
    "ParticleTuningValidationError",
    "ProbeStopReason",
    "generate_particle_candidates",
    "probe_particle_throughput",
    "tune_particle_count",
    "validate_particle_tuning_context",
]
